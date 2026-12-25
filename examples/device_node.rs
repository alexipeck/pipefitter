//! A GPU-like device as one stage of a pipeline (feature `device`).
//!
//! `prepare` (CPU) makes a small payload per item, a device node transforms
//! the payloads in batches on two devices, and `finish` (CPU) checks every
//! result. The accelerator is simulated, so this runs on any machine, but it
//! behaves like a real one: `submit` returns at once, the work finishes later,
//! and each device keeps three submissions of up to 256 units in flight.
//!
//! ```bash
//! cargo run --release --features device --example device_node -- <mode>
//! ```
//!
//! - `base` (the default): 200,000 items in under a second. Prints, per
//!   device, how full its submissions were, how its time was spent and which
//!   side limited the run (here the device: nearly every batch full, every
//!   slot busy about 95 % of the time), then the peaks of the memory budgets.
//! - `retire`: device 1 returns an error from `submit` after its 200th
//!   submission. Device 0 takes over its units; every item still arrives once.
//! - `stuck`: one submission on device 1 never completes. After the 1 s
//!   `submit_deadline` the run ends with `PipefitterError::NodeStuck`, in about 2 s.
//! - `tune`: a device on which batches of about 90 units are the fastest. Each
//!   device's tuner tries smaller targets while it runs and moves from 256 to
//!   181, 128 and 91, in about 15 s. Prints every change of target and the
//!   final `TuneStats`.
//!
//! Every mode checks its own result (each item exactly once and correct, or
//! the expected error) and exits non-zero if the check fails.

use pipefitter::device::{self, Device, DeviceConfig, Emit, OnDeviceError, Sizing, TuneConfig, Units};
use pipefitter::{IntoNodeSpec, NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig, PipefitterError, inline_node};
use std::process::ExitCode;
use std::time::{Duration, Instant};

const DEVICES: usize = 2;
const SLOTS: usize = 3; // submissions one device keeps in flight
const CAPACITY: usize = 256; // the most units in one submission
const WORDS: usize = 64; // in one payload
const PAYLOAD_BYTES: u64 = 8 * WORDS as u64;

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Base,
    Retire,
    Stuck,
    Tune,
}

/// One item: what `prepare` makes, one unit of device work, and one result.
struct Payload {
    id: u64,
    data: Vec<u64>,
}

/// The payload of item `id`: `rounds` of hashing per word, so that `prepare`
/// does real work and `finish` can make the same words again.
fn make(id: u64, rounds: u32) -> Vec<u64> {
    let hash = |x: u64, _| (x ^ (x >> 29)).wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ id;
    let word = |word: u64| (0..rounds).fold(word << 32, hash);
    (1..=WORDS as u64).map(word).collect()
}

/// What the device computes for each word.
fn transform(word: u64) -> u64 {
    word.rotate_left(17) ^ 0xA5A5_A5A5_A5A5_A5A5
}

/// One submission's buffer, and when its work finishes (`None`: nothing in
/// flight).
struct Slot {
    words: Vec<u64>,
    done: Option<Instant>,
}

struct Accelerator {
    mode: Mode,
    id: usize,
    /// Submissions so far.
    sent: u64,
}

impl Device for Accelerator {
    type In = Payload;
    /// The link carries single units, so an input is a unit.
    type Unit = Payload;
    /// ONE output per submission: all its results in a `Vec`. That is fewer
    /// sends, and with `Sizing::Tune` it matters more: the tuner only
    /// measures while every slot is busy 95 % of the time, and time spent
    /// sending is not busy time. One output per unit was measured at 89 %
    /// busy (the tuner never ran) against 99 % with one per submission.
    type Out = Vec<Payload>;
    type Slot = Slot;
    type Error = String;

    fn slots(&mut self) -> Result<Vec<Slot>, String> {
        // Made once, at full capacity, and reused: they are never resized.
        let slot = |_| {
            let (words, done) = (Vec::with_capacity(CAPACITY * WORDS), None);
            Slot { words, done }
        };
        Ok((0..SLOTS).map(slot).collect())
    }

    fn capacity(&self) -> usize {
        CAPACITY
    }

    fn unpack(item: Payload, units: &mut Units<'_, Payload>) {
        units.push(item);
    }

    fn submit(&mut self, slot: &mut Slot, units: &[Payload]) -> Result<(), String> {
        self.sent += 1;
        // In `retire` and `stuck`, device 1 is the faulty one.
        let faulty = self.id == 1;
        if self.mode == Mode::Retire && faulty && self.sent > 200 {
            // Fails before anything is queued in the slot: after an `Err`
            // the loop must find nothing in flight there.
            return Err(format!("lost at submission {}", self.sent));
        }
        // "Upload": copy the units into the slot. The loop may move `units`
        // after this returns, so a slot keeps no pointer into them.
        slot.words.clear();
        slot.words.extend(units.iter().flat_map(|unit| &unit.data));
        let n = units.len() as u64;
        let micros = match self.mode {
            // One submission never completes (an hour is for ever here).
            Mode::Stuck if faulty && self.sent == 50 => 3_600_000_000,
            // 0.5 ms + 40 us per unit up to 96 units and 120 us beyond:
            // batches of about 96 are clearly faster than full ones.
            Mode::Tune => 500 + 40 * (n + 2 * n.saturating_sub(96)),
            // 3 ms + 4 us per unit: full batches are the fastest.
            _ => 3_000 + 4 * n,
        };
        // Start the work and return at once, as a real device does. Do not
        // sleep here: the loop has other slots to fill and to collect.
        slot.done = Some(Instant::now() + Duration::from_micros(micros));
        Ok(())
    }

    fn poll(&mut self, slot: &mut Slot) -> Result<bool, String> {
        // Never blocks; true for a slot with nothing in flight.
        Ok(slot.done.is_none_or(|done| Instant::now() >= done))
    }

    // `wait` is NOT overridden. The default polls every 100 us, which is
    // right for a device with no timed wait of its own. One long sleep until
    // the expected finish time wakes late, with every slot finished and
    // waiting: it was measured to cost 28 % of the throughput.

    fn collect(
        &mut self,
        slot: &mut Slot,
        units: &[Payload],
        out: &mut Emit<'_, Vec<Payload>>,
    ) -> Result<(), String> {
        // "Download": `units` are those given to `submit`, in the same order.
        let mut results = Vec::with_capacity(units.len());
        for (unit, words) in units.iter().zip(slot.words.chunks(WORDS)) {
            let data = words.iter().map(|word| transform(*word)).collect();
            results.push(Payload { id: unit.id, data });
        }
        out.push(results);
        slot.done = None;
        Ok(())
    }
}

/// Runs one mode; returns whether its check passed.
fn run(mode: Mode) -> Result<bool, Box<dyn std::error::Error>> {
    // `tune` runs for longer, and with cheap CPU stages so that the device
    // is the limit: the tuner only measures then.
    let tune = mode == Mode::Tune;
    let (items, rounds) = (
        if tune { 1_300_000 } else { 200_000 },
        if tune { 1 } else { 40 },
    );

    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    // Flow scaling sizes the CPU nodes from their measured cost.
    builder.flow_scaling();
    // Memory: the link into the device node and the link out of it are
    // charged to two SEPARATE budgets. With one budget on both sides a fast
    // producer fills it with inputs, the device node then cannot send its
    // outputs, and the run deadlocks.
    let prepared_budget = builder.budget("prepared", 4 << 20);
    let results_budget = builder.budget("results", 4 << 20);
    // A link's charge ends when the device node receives the item, so what
    // the device node itself holds is outside every budget. Size it from
    // capacity x slots x devices: one staged batch, and per device one batch
    // being gathered, SLOTS batches in flight (held twice: the units, and
    // their copy in the slot) and one batch of outputs waiting to be sent.
    let device_holds = (CAPACITY + DEVICES * (2 + 2 * SLOTS) * CAPACITY) as u64 * PAYLOAD_BYTES;

    let prepare = inline_node(
        "prepare",
        || -> Result<(), String> { Ok(()) },
        move |_: &mut (), id: u64, ctx: &mut NodeContext<Payload, String>| {
            let data = make(id, rounds);
            ctx.emit(Payload { id, data });
            Ok(())
        },
    )
    // No thread counts: flow scaling sizes the CPU stages.
    .into_node_spec();

    let finish = inline_node(
        "finish",
        || -> Result<(), String> { Ok(()) },
        move |_: &mut (), results: Vec<Payload>, ctx: &mut NodeContext<Vec<u64>, String>| {
            for result in &results {
                let expected = make(result.id, rounds).into_iter().map(transform);
                if !expected.eq(result.data.iter().copied()) {
                    return Err(format!("item {}: wrong result", result.id));
                }
            }
            ctx.emit(results.iter().map(|result| result.id).collect());
            Ok(())
        },
    )
    // No thread counts: flow scaling sizes the CPU stages.
    .into_node_spec();

    let input = builder.input();
    // The feeder waits here instead of queueing every id at once.
    builder.bounded_link(input, 16 * CAPACITY);
    let prepared = builder.add_node(input, prepare);
    builder.weigh_link(prepared, |_| PAYLOAD_BYTES);
    builder.charge_link(prepared, &prepared_budget);
    // A device node is an external node: add it here, take its handle from
    // the running pipeline with the token, and give that to `device::spawn`.
    let (results, token) = builder.add_external_node::<Payload, Vec<Payload>>(prepared, "device");
    builder.weigh_link(results, |batch| batch.len() as u64 * PAYLOAD_BYTES);
    builder.charge_link(results, &results_budget);
    let output = builder.add_node(results, finish);
    let mut pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output))?;

    let mut config = DeviceConfig {
        // A slot that stays the oldest in flight for this long is a device
        // failure. Without it a stuck device waits for ever; set it whenever
        // the graph has budgets.
        submit_deadline: Some(Duration::from_secs(1)),
        // How long to wait for busy slots on the way out before leaking them
        // (default 5 s): shorter, so that `stuck` ends sooner.
        settle_timeout: Duration::from_secs(1),
        ..Default::default()
    };
    if mode == Mode::Retire {
        // Stop only the device that failed and hand its units to the others.
        // The default, `Fail`, ends the run with the device's error.
        config.on_error = OnDeviceError::Retire;
    }
    if tune {
        // Search at run time for a target below `capacity` that is faster
        // (the default, `Fixed`, fills to `capacity`). The default window is
        // 500 ms; 100 ms decides sooner and is noisier, for a short run.
        config.sizing = Sizing::Tune(TuneConfig {
            window: Duration::from_millis(100),
            ..Default::default()
        });
    }
    // One factory per device; each runs on its own device thread. `spawn`
    // takes a `Vec` of ONE closure type: build it with `map` and `collect`,
    // because a `vec![..]` of two different capturing closures does not
    // compile.
    let factories = (0..DEVICES)
        .map(|id| move || Ok::<_, String>(Accelerator { mode, id, sent: 0 }))
        .collect::<Vec<_>>();
    let devices = device::spawn(pipefitter.take_external_node(token), factories, config);

    let (sender, receiver) = (pipefitter.sender(), pipefitter.receiver());
    let started = Instant::now();
    // The output closes when the run is over, also after a failure.
    let collector = std::thread::spawn(move || {
        let mut seen = vec![0u32; items as usize];
        while let Ok(ids) = receiver.recv() {
            ids.into_iter().for_each(|id| seen[id as usize] += 1);
        }
        (seen, started.elapsed().as_secs_f64())
    });
    let (mut most_prepare, mut most_finish) = (0, 0);
    let mut targets = [CAPACITY; DEVICES];
    for id in 0..items {
        if sender.send(id).is_err() {
            break; // the run has failed; `join` says why
        }
        if id % 2048 != 0 {
            continue;
        }
        // Worker counts and the tuner's target are sampled while the
        // pipeline runs: afterwards the telemetry shows no workers.
        let snapshot = pipefitter.get_telemetry();
        let workers = |name| snapshot.node(name).map_or(0, |node| node.active_threads);
        most_prepare = most_prepare.max(workers("prepare"));
        most_finish = most_finish.max(workers("finish"));
        for (device, stats) in devices.stats().iter().enumerate() {
            if tune && stats.target != targets[device] {
                targets[device] = stats.target;
                let at = started.elapsed().as_secs_f64();
                println!("{at:6.2} s: device {device} fills towards {}", stats.target);
            }
        }
    }
    // Stops input; everything queued and in flight still finishes.
    pipefitter.shutdown();
    let (seen, seconds) = collector.join().unwrap();
    // `join` waits for the device threads and returns their errors.
    let joined = pipefitter.join();
    let stats = devices.join();

    let arrived = seen.iter().filter(|&&count| count > 0).count();
    let rate = arrived as f64 / seconds;
    println!("{arrived} of {items} items in {seconds:.2} s ({rate:.0} per second)");
    println!("most workers at once: prepare {most_prepare}, finish {most_finish}");
    for (device, s) in stats.iter().enumerate() {
        let pct = |micros: u64| micros as f64 / (seconds * 1e4);
        let (idle, busy, send) = (pct(s.idle_micros), pct(s.busy_micros), pct(s.send_micros));
        let (n, fill) = (s.submissions, s.fill);
        let per_submission = |count: u64| count as f64 / n.max(1) as f64;
        let (batch, full) = (per_submission(s.submitted), per_submission(fill[4]));
        // Read `fill` TOGETHER with `busy_micros`. Busy alone misleads: a
        // finished slot that has not been collected yet still counts as busy,
        // and small batches keep every slot busy too. Mostly full batches
        // with every slot busy: the device is the limit. Small batches:
        // supply is. A large share of time sending: the stage after it is.
        let limit = match (full >= 0.75, busy >= 90.0) {
            _ if s.failed => "it failed",
            (true, true) => "the device was the limit",
            (false, _) if full < 0.5 => "supply was the limit",
            _ => "no side was clearly the limit",
        };
        println!(
            "device {device}: {n} submissions, mean batch {batch:.0} of {CAPACITY}, \
             by fill (<25 %, <50 %, <75 %, <100 %, full) {fill:?}"
        );
        println!("  idle {idle:.1} %, every slot busy {busy:.1} %, sending {send:.1} %: {limit}");
        if let (Some(error), back) = (&s.error, s.handed_back) {
            println!("  error: {error}; handed {back} units to the others");
        }
        if let Some(tuning) = &s.tuning {
            println!("  {tuning:?}");
        }
    }
    let (input, output) = (prepared_budget.peak() >> 10, results_budget.peak() >> 10);
    println!("budget peaks: `prepared` {input} KiB, `results` {output} KiB, of 4096 KiB each");
    println!(
        "the device node can hold {} KiB more, outside both",
        device_holds >> 10
    );

    if let Err(error) = &joined {
        println!("the pipeline ended with: {error}");
    }
    let once = seen.iter().all(|&count| count == 1);
    Ok(match mode {
        Mode::Stuck => matches!(joined, Err(PipefitterError::NodeStuck { .. })),
        Mode::Retire => joined.is_ok() && once && stats[1].failed && stats[1].handed_back > 0,
        Mode::Base | Mode::Tune => joined.is_ok() && once,
    })
}

fn main() -> Result<ExitCode, Box<dyn std::error::Error>> {
    let name = std::env::args().nth(1).unwrap_or("base".to_string());
    let mode = match name.as_str() {
        "base" => Mode::Base,
        "retire" => Mode::Retire,
        "stuck" => Mode::Stuck,
        "tune" => Mode::Tune,
        other => {
            eprintln!("unknown mode `{other}`: use base, retire, stuck or tune");
            return Ok(ExitCode::from(2));
        }
    };
    let ok = run(mode)?;
    println!("{name}: {}", if ok { "ok" } else { "CHECK FAILED" });
    Ok(ExitCode::from(!ok as u8))
}
