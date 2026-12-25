//! One job, one pipeline and one set of measurements for Pipefitter device nodes
//! on real GPUs, so that a device node written for CUDA, OpenCL, Vulkan,
//! Metal, wgpu or OpenGL can be run and compared the same way.
//!
//! A backend crate implements [`pipefitter::device::Device`] for its GPU API (and
//! the one extra method of [`Backend`]) and calls [`main`]. Everything else is
//! here: the units, the CPU stages around the device node, the checks, a raw
//! loop with no Pipefitter to compare against, and the measurements.
//!
//! **The job.** A [`Unit`] is `words` 32-bit words. The device replaces every
//! word with [`hash`]`(word, rounds)`: `rounds` sets how long the kernel runs
//! and `words` how much is copied each way. It needs 32-bit integers only, so
//! it can be written in every shading language.
//!
//! **Modes** (first argument):
//!
//! - `raw`: no Pipefitter. One thread keeps every slot of one device in flight
//!   with full batches. This is the most the device code can do.
//! - `pipe`: source, `prepare` (CPU), the device node, `check` (CPU). With
//!   the default `prep=1` the CPU stages are cheap, so the device should be
//!   the limit and the rate should be near `raw`. With a large `prep` the CPU
//!   stages want every core: that shows whether the device threads and the
//!   CPU workers starve each other.
//!
//! **Options** (`name=value`): `secs` (10), `capacity` (4096 units per
//! submission), `slots` (3), `words` (256 per unit), `rounds` (64), `lease`
//! (64 units per input), `devices` (1 device thread), `prep` (1: rounds of
//! CPU hashing per word in `prepare`), `cap` (0: no global worker cap),
//! `wait` (`default` or `native`), `tune` (0 or 1), `sample` (64: one word of
//! one unit in this many is recomputed), `queue` (4: batches of capacity that
//! the links around the device may hold), `spin` (0; `raw` only: 1 polls
//! without ever calling `wait`, for kernels shorter than a wait). Any other
//! `name=value` is handed to the backend ([`Spec::option`]) and printed, so a
//! misspelt option shows in the first line of the report.
//!
//! **The checks.** The GPU does far more hashing than the CPU can repeat, so
//! results are sampled: of every submission one unit is recomputed in full
//! (the first, the last or one between, in turn) and one word of one unit in
//! `sample`. `pipe` also counts that every unit comes out exactly once. `raw`
//! submits two different batches in turn to each slot, so a slot read before
//! its work finished shows as wrong results.
//!
//! **What the numbers leave out.** `polls` counts the loop's calls to `poll`,
//! not the polls inside a default `wait`. Rates are timed from when every
//! device has been opened and has made its slots.

use pipefitter::device::{self, Device, DeviceConfig, DeviceStats, Emit, Sizing, TuneConfig, Units};
use pipefitter::{BufferLease, NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig, Recycle, inline_node};
use std::collections::VecDeque;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// One piece of device work.
pub struct Unit {
    pub id: u64,
    /// `words` words in, the same number out.
    pub data: Vec<u32>,
}

/// The results of one submission, which is what the device node sends on:
/// one flat buffer rather than a `Vec` for every unit, so that `collect` (on
/// the device thread, where everything is serial) copies once and allocates
/// nothing.
#[derive(Default)]
pub struct Done {
    /// The units' ids, in the order they were submitted.
    pub ids: Vec<u64>,
    /// The units' result words, one unit after another.
    pub data: Vec<u32>,
}

impl Recycle for Done {
    fn recycle(&mut self) {
        self.ids.clear();
        self.data.clear();
    }
}

/// The device node's output type: a [`Done`] in a buffer that goes back to
/// the node's free list when the stage after it drops it. `collect` gets one
/// with `out.acquire()`.
pub type Out = BufferLease<Done>;

/// What the device computes for each word: `rounds` rounds of a 32-bit mix.
/// The kernel of every backend must give exactly this.
#[inline]
pub fn hash(mut x: u32, rounds: u32) -> u32 {
    for _ in 0..rounds {
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb_352d);
        x ^= x >> 15;
        x = x.wrapping_mul(0x846c_a68b);
        x ^= x >> 16;
    }
    x
}

/// Word `k` of unit `id` before the device has seen it. `prep` rounds make
/// `prepare` cost CPU time.
#[inline]
fn seed(id: u64, k: usize, prep: u32) -> u32 {
    let x = (id as u32).wrapping_mul(0x9e37_79b9) ^ ((id >> 32) as u32) ^ (k as u32).wrapping_mul(0x85eb_ca6b);
    hash(x | 1, prep)
}

/// What a backend is told when it is opened.
#[derive(Clone, Debug)]
pub struct Spec {
    /// The most units in one submission.
    pub capacity: usize,
    /// Submissions to keep in flight.
    pub slots: usize,
    /// 32-bit words per unit.
    pub words: usize,
    /// Rounds of [`hash`] per word.
    pub rounds: u32,
    /// `wait=native`: use the API's own timed wait in `Device::wait`, if it
    /// has one, instead of the default (poll every 100 µs).
    pub native_wait: bool,
    /// Which device thread this is (0 unless `devices` is above 1).
    pub index: usize,
    /// Options the harness does not know, for the backend (see
    /// [`Spec::option`]).
    pub options: Vec<(String, String)>,
}

impl Spec {
    /// Words one slot's buffers must hold.
    pub fn slot_words(&self) -> usize {
        self.capacity * self.words
    }

    /// Bytes one slot's input (or output) buffer must hold.
    pub fn slot_bytes(&self) -> usize {
        self.slot_words() * 4
    }

    /// The value of a `name=value` argument the harness itself does not use,
    /// so that a backend can take switches of its own.
    pub fn option(&self, name: &str) -> Option<&str> {
        self.options.iter().rev().find(|(n, _)| n == name).map(|(_, value)| value.as_str())
    }
}

/// A device node the harness can run: a `Device` over [`Unit`]s, plus a way
/// to read a slot's results without an `Emit` (the raw loop has none).
///
/// `collect` is the same in every backend:
///
/// ```ignore
/// let mut done = out.acquire();              // a reused buffer
/// self.read(slot, units.len() * self.spec.words, &mut done.data)?;
/// done.ids.extend(units.iter().map(|unit| unit.id));
/// out.push(done);                            // one output a submission
/// ```
pub trait Backend: Device<In = Vec<Unit>, Unit = Unit, Out = Out, Error = String> {
    /// Copies the first `words` finished words of `slot` into `into`
    /// (cleared first) and marks the slot as having nothing in flight.
    fn read(&mut self, slot: &mut Self::Slot, words: usize, into: &mut Vec<u32>) -> Result<(), String>;
}

/// Copies the units' words into a slot's input buffer, one unit after
/// another. Returns the number of words written. For `submit`.
pub fn pack(units: &[Unit], into: &mut [u32]) -> usize {
    let mut at = 0;
    for unit in units {
        into[at..at + unit.data.len()].copy_from_slice(&unit.data);
        at += unit.data.len();
    }
    at
}

// ---------------------------------------------------------------- options

#[derive(Clone, Debug)]
struct Opts {
    raw: bool,
    secs: f64,
    lease: usize,
    devices: usize,
    prep: u32,
    cap: usize,
    tune: bool,
    sample: u64,
    queue: usize,
    spin: bool,
    spec: Spec,
}

fn parse(args: impl Iterator<Item = String>) -> Result<Opts, String> {
    let mut o = Opts {
        raw: false,
        secs: 10.0,
        lease: 64,
        devices: 1,
        prep: 1,
        cap: 0,
        tune: false,
        sample: 64,
        queue: 4,
        spin: false,
        spec: Spec { capacity: 4096, slots: 3, words: 256, rounds: 64, native_wait: false, index: 0, options: Vec::new() },
    };
    let mut mode = None;
    for arg in args {
        let Some((name, value)) = arg.split_once('=') else {
            mode = Some(arg);
            continue;
        };
        let number = || value.parse::<f64>().map_err(|_| format!("`{arg}`: not a number"));
        match name {
            "secs" => o.secs = number()?,
            "capacity" => o.spec.capacity = number()? as usize,
            "slots" => o.spec.slots = number()? as usize,
            "words" => o.spec.words = number()? as usize,
            "rounds" => o.spec.rounds = number()? as u32,
            "lease" => o.lease = number()? as usize,
            "devices" => o.devices = number()? as usize,
            "prep" => o.prep = number()? as u32,
            "cap" => o.cap = number()? as usize,
            "tune" => o.tune = number()? != 0.0,
            "sample" => o.sample = (number()? as u64).max(1),
            "queue" => o.queue = (number()? as usize).max(1),
            "spin" => o.spin = number()? != 0.0,
            "wait" => match value {
                "native" => o.spec.native_wait = true,
                "default" => o.spec.native_wait = false,
                _ => return Err(format!("`{arg}`: use default or native")),
            },
            _ => o.spec.options.push((name.to_string(), value.to_string())),
        }
    }
    match mode.as_deref() {
        Some("raw") => o.raw = true,
        Some("pipe") => {}
        other => return Err(format!("mode `{}`: use raw or pipe", other.unwrap_or(""))),
    }
    if o.spec.capacity == 0 || o.spec.slots == 0 || o.spec.words == 0 || o.lease == 0 || o.devices == 0 {
        return Err("capacity, slots, words, lease and devices must be at least 1".into());
    }
    Ok(o)
}

// ------------------------------------------------------------ measurements

/// CPU time this thread has used, in nanoseconds.
fn thread_cpu_nanos() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `ts` is a valid timespec to write to.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

/// CPU time the process has used (user and system), in seconds.
fn process_cpu_seconds() -> f64 {
    // SAFETY: `usage` is a valid rusage to write to.
    let usage = unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &mut usage);
        usage
    };
    let seconds = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
    seconds(usage.ru_utime) + seconds(usage.ru_stime)
}

/// What the device code itself did, counted around every call.
#[derive(Default)]
struct Meter {
    submits: AtomicU64,
    submit_nanos: AtomicU64,
    submit_max_nanos: AtomicU64,
    polls: AtomicU64,
    waits: AtomicU64,
    wait_nanos: AtomicU64,
    collect_nanos: AtomicU64,
    /// The device thread's CPU time when it was last seen, less at start.
    cpu_nanos: AtomicU64,
    cpu_start: AtomicU64,
    /// Set when the device has been opened and has made its slots (or has
    /// failed to): the run is timed from when every device is ready.
    ready: AtomicBool,
}

/// A device that counts the calls into another and how long they took.
struct Metered<D> {
    inner: D,
    meter: Arc<Meter>,
}

impl<D> Metered<D> {
    fn new(inner: D, meter: Arc<Meter>) -> Self {
        meter.cpu_start.store(thread_cpu_nanos(), Relaxed);
        Self { inner, meter }
    }

    fn cpu(&self) {
        let used = thread_cpu_nanos().saturating_sub(self.meter.cpu_start.load(Relaxed));
        self.meter.cpu_nanos.store(used, Relaxed);
    }
}

impl<D: Backend> Device for Metered<D> {
    type In = Vec<Unit>;
    type Unit = Unit;
    type Out = Out;
    type Slot = D::Slot;
    type Error = String;

    fn slots(&mut self) -> Result<Vec<D::Slot>, String> {
        let slots = self.inner.slots();
        self.meter.ready.store(true, Relaxed);
        slots
    }
    fn capacity(&self) -> usize {
        self.inner.capacity()
    }
    fn weight(unit: &Unit) -> usize {
        D::weight(unit)
    }
    fn max_units(&self) -> Option<usize> {
        self.inner.max_units()
    }
    fn unpack(item: Vec<Unit>, units: &mut Units<'_, Unit>) {
        D::unpack(item, units)
    }
    fn submit(&mut self, slot: &mut D::Slot, units: &[Unit]) -> Result<(), String> {
        let start = Instant::now();
        let result = self.inner.submit(slot, units);
        let nanos = start.elapsed().as_nanos() as u64;
        self.meter.submits.fetch_add(1, Relaxed);
        self.meter.submit_nanos.fetch_add(nanos, Relaxed);
        self.meter.submit_max_nanos.fetch_max(nanos, Relaxed);
        result
    }
    fn poll(&mut self, slot: &mut D::Slot) -> Result<bool, String> {
        self.meter.polls.fetch_add(1, Relaxed);
        self.inner.poll(slot)
    }
    fn wait(&mut self, slot: &mut D::Slot, timeout: Duration) -> Result<bool, String> {
        let start = Instant::now();
        let result = self.inner.wait(slot, timeout);
        self.meter.waits.fetch_add(1, Relaxed);
        self.meter.wait_nanos.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
        self.cpu();
        result
    }
    fn collect(&mut self, slot: &mut D::Slot, units: &[Unit], out: &mut Emit<'_, Out>) -> Result<(), String> {
        let start = Instant::now();
        let result = self.inner.collect(slot, units, out);
        self.meter.collect_nanos.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
        self.cpu();
        result
    }
}

/// GPU utilisation, memory and power while the run lasts: `nvidia-smi` on
/// Linux, the accelerator's `ioreg` statistics on macOS (no power there).
struct GpuWatch {
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<Vec<[f64; 3]>>>,
}

impl GpuWatch {
    fn start() -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&stop);
        let thread = std::thread::spawn(move || {
            let mut samples = Vec::new();
            while !flag.load(Relaxed) {
                std::thread::sleep(Duration::from_millis(250));
                if let Some(sample) = gpu_sample() {
                    samples.push(sample);
                }
            }
            samples
        });
        Self { stop, thread: Some(thread) }
    }

    /// Mean and most utilisation (%), most memory (MiB), median power (W).
    fn finish(mut self) -> Option<[f64; 4]> {
        self.stop.store(true, Relaxed);
        let samples = self.thread.take()?.join().ok()?;
        // The first second is start-up.
        let samples = if samples.len() > 8 { &samples[4..] } else { &samples[..] };
        if samples.is_empty() {
            return None;
        }
        let n = samples.len() as f64;
        let mean = |i: usize| samples.iter().map(|s| s[i]).sum::<f64>() / n;
        let most = |i: usize| samples.iter().map(|s| s[i]).fold(0.0, f64::max);
        // The median for power: a laptop's sensor now and then reads far off.
        let mut power: Vec<f64> = samples.iter().map(|s| s[2]).collect();
        power.sort_by(f64::total_cmp);
        Some([mean(0), most(0), most(1), power[power.len() / 2]])
    }
}

/// Utilisation (%), memory in use (MiB), power (W; 0 where unknown).
#[cfg(target_os = "macos")]
fn gpu_sample() -> Option<[f64; 3]> {
    let output = std::process::Command::new("ioreg").args(["-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"]).output();
    let text = String::from_utf8(output.ok()?.stdout).ok()?;
    let field = |name: &str| -> Option<f64> {
        let rest = &text[text.find(name)? + name.len()..];
        let digits: String = rest.trim_start_matches(['"', '=']).chars().take_while(char::is_ascii_digit).collect();
        digits.parse().ok()
    };
    Some([field("Device Utilization %")?, field("In use system memory\"").unwrap_or(0.0) / 1048576.0, 0.0])
}

#[cfg(not(target_os = "macos"))]
fn gpu_sample() -> Option<[f64; 3]> {
    let query = "--query-gpu=utilization.gpu,memory.used,power.draw";
    let output = std::process::Command::new("nvidia-smi").args([query, "--format=csv,noheader,nounits"]).output();
    let text = String::from_utf8(output.ok()?.stdout).ok()?;
    let mut fields = text.lines().next()?.split(',').map(|f| f.trim().parse::<f64>().unwrap_or(0.0));
    Some([fields.next()?, fields.next()?, fields.next()?])
}

fn cores() -> usize {
    std::thread::available_parallelism().map_or(1, usize::from)
}

// ------------------------------------------------------------------- runs

/// Parses the command line, runs the mode it names on the backend `open`
/// makes, prints the report and returns a failure code if a check failed.
pub fn main<D, F>(backend: &str, open: F) -> ExitCode
where
    D: Backend,
    F: Fn(&Spec) -> Result<D, String> + Clone + Send + 'static,
{
    let opts = match parse(std::env::args().skip(1)) {
        Ok(opts) => opts,
        Err(error) => {
            eprintln!("{error}\nusage: <raw|pipe> [name=value ...]; see the gpu-harness crate docs");
            return ExitCode::from(2);
        }
    };
    let s = &opts.spec;
    println!(
        "== {backend} {}: capacity {} units, {} slots, {} words a unit ({} KiB a submission each way), {} rounds ==",
        if opts.raw { "raw" } else { "pipe" },
        s.capacity,
        s.slots,
        s.words,
        s.slot_bytes() >> 10,
        s.rounds
    );
    if !s.options.is_empty() {
        let list: Vec<String> = s.options.iter().map(|(name, value)| format!("{name}={value}")).collect();
        println!("handed to the backend (not harness options): {}", list.join(" "));
    }
    let result = if opts.raw { raw(backend, &opts, open) } else { pipe(backend, &opts, open) };
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => {
            println!("CHECK FAILED");
            ExitCode::FAILURE
        }
        Err(error) => {
            println!("FAILED: {error}");
            ExitCode::FAILURE
        }
    }
}

fn unit(id: u64, words: usize, prep: u32) -> Unit {
    Unit { id, data: (0..words).map(|k| seed(id, k, prep)).collect() }
}

/// Whether word `k` of unit `id` is what the device should have made of it.
fn right(id: u64, k: usize, word: u32, rounds: u32, prep: u32) -> bool {
    word == hash(seed(id, k, prep), rounds)
}

/// Which unit of a submission of `n` to recompute in full: the first, the
/// last or one between, in turn (`turn` is any number that changes from one
/// submission to the next). The ends are where a kernel that mishandles a
/// batch that is not a multiple of its group size goes wrong.
fn pick(turn: u64, n: usize) -> usize {
    match turn % 3 {
        0 => 0,
        1 => n - 1,
        _ => (hash(turn as u32 | 1, 1) as usize) % n,
    }
}

/// Checks one finished submission: one unit in full, and one word of every
/// unit whose id is a multiple of `sample`. Returns how many of those were
/// wrong and how many words were recomputed.
fn check(done: &Done, words: usize, rounds: u32, prep: u32, sample: u64) -> (u64, u64) {
    let n = done.ids.len();
    if n == 0 || done.data.len() != n * words {
        return (1, 0);
    }
    let unit = |i: usize| &done.data[i * words..(i + 1) * words];
    let (mut wrong, mut checked) = (0u64, 0u64);
    let full = pick(done.ids[0] / n as u64 + done.ids[0], n);
    let all = unit(full).iter().enumerate().all(|(k, &word)| right(done.ids[full], k, word, rounds, prep));
    wrong += !all as u64;
    checked += words as u64;
    for (i, &id) in done.ids.iter().enumerate() {
        if id % sample == 0 {
            let k = (id / sample) as usize % words;
            wrong += !right(id, k, unit(i)[k], rounds, prep) as u64;
            checked += 1;
        }
    }
    (wrong, checked)
}

fn print_gpu(gpu: Option<[f64; 4]>) -> String {
    match gpu {
        Some([mean, most, memory, power]) => {
            println!("gpu: utilisation mean {mean:.0} %, most {most:.0} %; memory in use at most {memory:.0} MiB; power median {power:.0} W (0: not known)");
            format!("gpu_util_mean={mean:.0} gpu_util_max={most:.0} gpu_mem_mib={memory:.0} gpu_watts={power:.0}")
        }
        None => {
            println!("gpu: utilisation not measured (no nvidia-smi or ioreg statistics)");
            "gpu_util_mean=na".to_string()
        }
    }
}

fn print_meter(label: &str, meter: &Meter, seconds: f64) -> (String, f64) {
    let load = |a: &AtomicU64| a.load(Relaxed);
    let submits = load(&meter.submits).max(1);
    let (mean, most) = (load(&meter.submit_nanos) / submits / 1000, load(&meter.submit_max_nanos) / 1000);
    let (polls, waits) = (load(&meter.polls), load(&meter.waits));
    let wait_ms = load(&meter.wait_nanos) as f64 / waits.max(1) as f64 / 1e6;
    let collect = load(&meter.collect_nanos) / submits / 1000;
    let cpu = load(&meter.cpu_nanos) as f64 / 1e9 / seconds;
    println!(
        "{label}: submit mean {mean} us, longest {most} us; collect mean {collect} us; {polls} polls; \
         {waits} waits (mean {wait_ms:.2} ms); its thread used {cpu:.2} of a core"
    );
    (format!("submit_us={mean} submit_max_us={most} collect_us={collect} polls={polls} waits={waits}"), cpu)
}

/// The backend's own options, for the `RESULT` line.
fn backend_options(spec: &Spec) -> String {
    spec.options.iter().map(|(name, value)| format!(" {name}={value}")).collect()
}

/// How long a run goes on with nothing finishing before it is called stuck.
const STUCK: Duration = Duration::from_secs(30);

/// No Pipefitter: keep every slot of one device in flight with full batches.
fn raw<D: Backend>(backend: &str, opts: &Opts, open: impl Fn(&Spec) -> Result<D, String>) -> Result<bool, String> {
    let spec = &opts.spec;
    let meter = Arc::new(Meter::default());
    let mut device = Metered::new(open(spec)?, Arc::clone(&meter));
    let mut slots = device.slots()?;
    let capacity = device.capacity();
    let words = spec.words;
    // Two batches, submitted in turn to each slot: a slot read before its new
    // work has finished then holds the other batch's results, which are wrong.
    let batches: [Vec<Unit>; 2] =
        [0, capacity as u64].map(|first| (first..first + capacity as u64).map(|id| unit(id, words, 1)).collect());
    let mut turn = vec![0usize; slots.len()];
    let mut free: Vec<usize> = (0..slots.len()).collect();
    let mut flying: VecDeque<usize> = VecDeque::new();
    let mut results = Vec::with_capacity(spec.slot_words());
    let (mut units, mut submissions, mut wrong) = (0u64, 0u64, 0u64);

    // One unit of a submission is recomputed in full on another thread, as
    // often as that thread keeps up: on this one it would hold the device up.
    let rounds = spec.rounds;
    let (to_checker, from_loop) = mpsc::sync_channel::<(u64, Vec<u32>)>(2);
    let checker = std::thread::spawn(move || {
        let (mut wrong, mut checked) = (0u64, 0u64);
        for (id, data) in from_loop {
            wrong += !data.iter().enumerate().all(|(k, &word)| right(id, k, word, rounds, 1)) as u64;
            checked += 1;
        }
        (wrong, checked)
    });

    let watch = GpuWatch::start();
    let cpu_before = process_cpu_seconds();
    device.meter.cpu_start.store(thread_cpu_nanos(), Relaxed);
    let start = Instant::now();
    let deadline = start + Duration::from_secs_f64(opts.secs);
    let mut last_finish = start;
    loop {
        while Instant::now() < deadline {
            let Some(slot) = free.pop() else { break };
            turn[slot] ^= 1;
            device.submit(&mut slots[slot], &batches[turn[slot]])?;
            flying.push_back(slot);
        }
        if flying.is_empty() {
            break;
        }
        let mut finished = false;
        for at in (0..flying.len()).rev() {
            let slot = flying[at];
            if !device.poll(&mut slots[slot])? {
                continue;
            }
            // Timed as `collect` is in `pipe`: the read is the whole of it.
            let reading = Instant::now();
            device.inner.read(&mut slots[slot], capacity * words, &mut results)?;
            device.meter.collect_nanos.fetch_add(reading.elapsed().as_nanos() as u64, Relaxed);
            device.cpu();
            // On this thread only the first word of the first and last units.
            let first = (turn[slot] * capacity) as u64;
            for which in [0, capacity - 1] {
                wrong += !right(first + which as u64, 0, results[which * words], rounds, 1) as u64;
            }
            let which = pick(submissions, capacity);
            // Dropped when the checker is still busy with the last two.
            let _ = to_checker.try_send((first + which as u64, results[which * words..(which + 1) * words].to_vec()));
            units += capacity as u64;
            submissions += 1;
            flying.remove(at);
            free.push(slot);
            finished = true;
        }
        if finished {
            last_finish = Instant::now();
        } else if last_finish.elapsed() > STUCK {
            return Err(format!("no submission finished in {} s: {} in flight", STUCK.as_secs(), flying.len()));
        } else if opts.spin {
            std::hint::spin_loop();
        } else {
            let oldest = flying[0];
            device.wait(&mut slots[oldest], Duration::from_millis(20))?;
        }
    }
    let seconds = start.elapsed().as_secs_f64();
    let process = (process_cpu_seconds() - cpu_before) / seconds;
    let gpu = watch.finish();
    drop(to_checker);
    let (wrong_in_full, in_full) = checker.join().map_err(|_| "the checking thread panicked")?;
    let ok = wrong == 0 && wrong_in_full == 0;

    let rate = units as f64 / seconds;
    let mib = rate * words as f64 * 4.0 / 1048576.0;
    println!("units: {units} in {seconds:.2} s = {rate:.0} units/s ({mib:.0} MiB/s each way)");
    println!(
        "check: two words of each of {submissions} submissions and all of {in_full} units recomputed: {}",
        if ok { "all right" } else { "WRONG RESULTS" }
    );
    let (m, thread) = print_meter("device", &meter, seconds);
    println!("cpu: the process used {process:.2} cores of {}", cores());
    let g = print_gpu(gpu);
    println!(
        "RESULT backend={backend} mode=raw capacity={} slots={} words={} rounds={} wait={}{} units_per_s={rate:.0} \
         mib_per_s={mib:.0} process_cores={process:.2} {m} thread_cores={thread:.3} {g} ok={ok}",
        spec.capacity,
        spec.slots,
        spec.words,
        spec.rounds,
        if opts.spin {
            "spin"
        } else if spec.native_wait {
            "native"
        } else {
            "default"
        },
        backend_options(spec),
    );
    Ok(ok)
}

/// What `check` sends on for one submission.
struct Checked {
    ids: Vec<u64>,
    wrong: u64,
    words: u64,
}

/// Source, `prepare`, the device node and `check`, under flow scaling.
fn pipe<D, F>(backend: &str, opts: &Opts, open: F) -> Result<bool, String>
where
    D: Backend,
    F: Fn(&Spec) -> Result<D, String> + Clone + Send + 'static,
{
    let spec = opts.spec.clone();
    let (words, rounds, prep, sample, lease) = (spec.words, spec.rounds, opts.prep, opts.sample, opts.lease);
    // What the links around the device node may hold, in inputs and outputs.
    let queue_leases = (opts.queue * spec.capacity * opts.devices).div_ceil(lease).max(2);
    let queue_batches = (opts.queue * opts.devices).max(2);

    // The input is a range of ids; `prepare` makes one lease of units of it.
    let mut builder = PipelineGraphBuilder::<(u64, usize), String>::new();
    builder.flow_scaling();
    let prepare = inline_node(
        "prepare",
        || -> Result<(), String> { Ok(()) },
        move |_: &mut (), (first, n): (u64, usize), ctx: &mut NodeContext<Vec<Unit>, String>| {
            ctx.emit((first..first + n as u64).map(|id| unit(id, words, prep)).collect());
            Ok(())
        },
    )
    .scalable_threads(1, cores());
    // Dropping `done` here is what hands its buffer back to the device node.
    let checker = inline_node(
        "check",
        || -> Result<(), String> { Ok(()) },
        move |_: &mut (), done: Out, ctx: &mut NodeContext<Checked, String>| {
            let (wrong, checked) = check(&done, words, rounds, prep, sample);
            ctx.emit(Checked { ids: done.ids.clone(), wrong, words: checked });
            Ok(())
        },
    )
    .scalable_threads(1, cores());

    let input = builder.input();
    builder.bounded_link(input, queue_leases);
    let prepared = builder.add_node(input, prepare);
    builder.bounded_link(prepared, queue_leases);
    // The device node's outputs are reused buffers: `collect` takes one with
    // `out.acquire()` and it comes back when `check` drops it.
    let (results, token) = builder.add_external_node_with_reusable_output::<Vec<Unit>, Out, Done, _>(prepared, "device", Done::default);
    builder.bounded_link(results, queue_batches);
    let output = builder.add_node(results, checker);
    builder.bounded_link(output, queue_batches);

    let mut config = PipefitterConfig::default();
    if opts.cap > 0 {
        config = config.global_worker_cap(opts.cap);
    }
    let mut pipefitter = Pipefitter::start(config, builder.finish(output)).map_err(|e| e.to_string())?;

    let meters: Vec<Arc<Meter>> = (0..opts.devices).map(|_| Arc::new(Meter::default())).collect();
    let factories: Vec<_> = (0..opts.devices)
        .map(|index| {
            let (open, meter) = (open.clone(), Arc::clone(&meters[index]));
            let spec = Spec { index, ..spec.clone() };
            move || match open(&spec) {
                Ok(device) => Ok(Metered::new(device, meter)),
                Err(error) => {
                    meter.ready.store(true, Relaxed);
                    Err(error)
                }
            }
        })
        .collect();
    let device_config = DeviceConfig {
        // A device that hangs fails the run instead of waiting for ever.
        submit_deadline: Some(STUCK),
        sizing: if opts.tune { Sizing::Tune(TuneConfig::default()) } else { Sizing::Fixed },
        ..Default::default()
    };
    let opening = Instant::now();
    let devices = device::spawn(pipefitter.take_external_node(token), factories, device_config);
    // Opening a device (compiling a kernel, allocating slots) is not part of
    // the rate. A device that panics while opening never says it is ready, so
    // this stops waiting after a while and lets the run report the failure.
    while !meters.iter().all(|meter| meter.ready.load(Relaxed)) && opening.elapsed() < Duration::from_secs(120) {
        std::thread::sleep(Duration::from_millis(1));
    }
    println!("devices: {} opened in {:.2} s", opts.devices, opening.elapsed().as_secs_f64());

    let watch = GpuWatch::start();
    let cpu_before = process_cpu_seconds();
    let start = Instant::now();
    let deadline = start + Duration::from_secs_f64(opts.secs);

    let sender = pipefitter.sender();
    let source = std::thread::spawn(move || {
        let mut next = 0u64;
        while Instant::now() < deadline {
            if sender.send((next, lease)).is_err() {
                break;
            }
            next += lease as u64;
        }
        next
    });
    let receiver = pipefitter.receiver();
    let collector = std::thread::spawn(move || {
        // One bit a unit: set when its id comes out.
        let (mut seen, mut count, mut twice, mut wrong, mut words) = (Vec::<u64>::new(), 0u64, 0u64, 0u64, 0u64);
        while let Ok(checked) = receiver.recv() {
            for id in checked.ids {
                let (at, bit) = ((id / 64) as usize, 1u64 << (id % 64));
                if at >= seen.len() {
                    seen.resize((at + 1).max(seen.len() * 2), 0);
                }
                twice += (seen[at] & bit != 0) as u64;
                seen[at] |= bit;
                count += 1;
            }
            wrong += checked.wrong;
            words += checked.words;
        }
        let highest = seen.iter().rposition(|&word| word != 0).map(|at| at as u64 * 64 + 63 - seen[at].leading_zeros() as u64);
        (count, twice, highest, wrong, words, Instant::now())
    });

    // Worker counts are sampled while it runs: afterwards there are none.
    let (mut samples, mut prepare_workers, mut check_workers) = (0u64, 0u64, 0u64);
    while !source.is_finished() {
        std::thread::sleep(Duration::from_millis(50));
        let snapshot = pipefitter.get_telemetry();
        let workers = |name| snapshot.node(name).map_or(0, |node| node.active_threads as u64);
        prepare_workers += workers("prepare");
        check_workers += workers("check");
        samples += 1;
    }
    let sent = source.join().map_err(|_| "the source thread panicked")?;
    pipefitter.shutdown();
    let (count, twice, highest, wrong, checked_words, end) = collector.join().map_err(|_| "the collector thread panicked")?;
    let seconds = (end - start).as_secs_f64();
    let process = (process_cpu_seconds() - cpu_before) / seconds;
    let gpu = watch.finish();
    let joined = pipefitter.join();
    let stats: Vec<DeviceStats> = devices.join();
    // From the last output to every thread joined: the drain's tail and the
    // devices' teardown.
    println!("teardown: {:.2} s from the last output to the device threads joined", end.elapsed().as_secs_f64());

    // Every id below `sent` exactly once, and no other id.
    let once = count == sent && twice == 0 && highest.is_none_or(|id| id < sent);
    let ok = joined.is_ok() && once && wrong == 0;
    let rate = sent as f64 / seconds;
    let mib = rate * words as f64 * 4.0 / 1048576.0;
    println!("units: {sent} in {seconds:.2} s = {rate:.0} units/s ({mib:.0} MiB/s each way)");
    if let Err(error) = &joined {
        // A stopped run leaves units behind by design: that is not a fault
        // of the device node, and the rate is of what the source sent.
        println!("the pipeline ended with: {error}");
        println!("check: the run was stopped, {count} of {sent} units came out; {checked_words} words recomputed, {wrong} checks wrong");
    } else {
        println!(
            "check: {}; {checked_words} words recomputed, {wrong} checks wrong",
            if once { "every unit came out exactly once" } else { "UNITS LOST OR DUPLICATED" }
        );
    }
    let mut meter_line = String::new();
    let (mut idle_all, mut busy_all, mut send_all, mut batch_all, mut thread_all) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (index, (s, meter)) in stats.iter().zip(&meters).enumerate() {
        let pct = |micros: u64| micros as f64 / (seconds * 1e4);
        let (idle, busy, send) = (pct(s.idle_micros), pct(s.busy_micros), pct(s.send_micros));
        let batch = s.submitted as f64 / s.submissions.max(1) as f64;
        println!(
            "device {index}: {} submissions, mean batch {batch:.0} of {}; by fill (<25 %, <50 %, <75 %, <100 %, full) {:?}",
            s.submissions, spec.capacity, s.fill
        );
        println!("  nothing in flight {idle:.1} %, every slot busy {busy:.1} %, sending {send:.1} %; target {}", s.target);
        if let Some(error) = &s.error {
            println!("  error: {error}");
        }
        if s.leaked_slots > 0 || s.leaked_device {
            println!("  leaked: {} slots{}", s.leaked_slots, if s.leaked_device { " and the device" } else { "" });
        }
        if let Some(tuning) = &s.tuning {
            println!("  tuner: {:?}, {} probes, {} moves", tuning.state, tuning.probes, tuning.moves);
        }
        let (line, thread) = print_meter("  calls", meter, seconds);
        meter_line = line;
        let share = 1.0 / stats.len() as f64;
        idle_all += idle * share;
        busy_all += busy * share;
        send_all += send * share;
        batch_all += batch * share;
        thread_all += thread * share;
    }
    let mean = |total: u64| total as f64 / samples.max(1) as f64;
    let (p, c) = (mean(prepare_workers), mean(check_workers));
    println!("cpu: the process used {process:.2} cores of {}; mean workers: prepare {p:.1}, check {c:.1}", cores());
    let g = print_gpu(gpu);
    // Per device: the means over the devices; the call times are the last device's.
    println!(
        "RESULT backend={backend} mode=pipe capacity={} slots={} words={} rounds={} devices={} prep={prep} cap={} \
         wait={} tune={}{} units_per_s={rate:.0} mib_per_s={mib:.0} mean_batch={batch_all:.0} idle_pct={idle_all:.1} \
         busy_pct={busy_all:.1} send_pct={send_all:.1} process_cores={process:.2} prepare_workers={p:.1} check_workers={c:.1} \
         {meter_line} thread_cores={thread_all:.3} {g} ok={ok}",
        spec.capacity,
        spec.slots,
        words,
        rounds,
        opts.devices,
        opts.cap,
        if spec.native_wait { "native" } else { "default" },
        opts.tune as u8,
        backend_options(&spec),
    );
    Ok(ok)
}
