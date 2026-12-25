//! Runs a job through a Pipefitter device node and reports what the node did.
//!
//! Settings (all `key=value`, all optional):
//! - `job`, and the job overrides in `Args::job`.
//! - `sizing=fixed|tune|spread`, `window_ms`, `dead_band`.
//! - `slots` (streams per device, default 3), `devices` (device threads on
//!   the one GPU, default 1), `lease` (units per input, default 64).
//! - `supply`: segments joined by `+`, each `kind@seconds`:
//!   `sat` (as fast as the node takes it), `rate:<units/s>` (steady
//!   trickle), `bursts:<units>:<ms>` (one burst every ms). Default `sat@30`.
//! - `consumer=<units/s>`: the stage after the device reads only this fast.
//! - `fail_at=<n>`: device 0 fails its n-th collect, under `Retire`.
//! - `deadline_ms`: `submit_deadline`.
//! - `interfere=<start s>:<seconds>`: a second process burns the GPU then.
//! - `report=<s>`: progress line every s seconds (default 5).
//! - `depth` (input link, in inputs, default 64), `out_depth` (output
//!   link, in batches, default 64).
//! - `check_every`: host check of one unit in this many (default 256).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use pipefitter::device::{self, DeviceConfig, DeviceStats, OnDeviceError, Sizing, TuneConfig};
use pipefitter::{PipelineGraphBuilder, Pipefitter, PipefitterConfig, RecvOutputError};

use crate::Args;
use crate::gpu::{Checks, GpuDevice, Options, payload_prefix, start_checker};
use crate::jobs::{Job, unit_weight};

#[derive(Clone, Debug)]
enum Segment {
    Sat,
    Rate(f64),
    Bursts(u64, Duration),
}

fn parse_supply(s: &str) -> Vec<(Segment, Duration)> {
    s.split('+')
        .map(|part| {
            let (kind, secs) = part.split_once('@').unwrap_or((part, "30"));
            let secs = Duration::from_secs_f64(secs.parse().expect("supply seconds"));
            let mut f = kind.split(':');
            let seg = match f.next() {
                Some("sat") => Segment::Sat,
                Some("rate") => Segment::Rate(f.next().expect("rate:<units/s>").parse().expect("rate")),
                Some("bursts") => Segment::Bursts(
                    f.next().expect("bursts:<units>:<ms>").parse().expect("burst units"),
                    Duration::from_secs_f64(f.next().expect("bursts:<units>:<ms>").parse::<f64>().expect("ms") / 1e3),
                ),
                other => panic!("supply kind {other:?}"),
            };
            (seg, secs)
        })
        .collect()
}

/// GPU utilisation, power and SM clock, sampled by `nvidia-smi` every
/// 200 ms while a run lasts.
struct GpuMonitor {
    child: Option<std::process::Child>,
    samples: Arc<pipefitter::parking_lot::Mutex<Vec<(f64, f64, f64, f64)>>>,
}

impl GpuMonitor {
    fn start() -> Self {
        use std::io::BufRead;
        let samples = Arc::new(pipefitter::parking_lot::Mutex::new(Vec::new()));
        let child = std::process::Command::new("nvidia-smi")
            .args([
                "--query-gpu=utilization.gpu,power.draw,clocks.sm,memory.used",
                "--format=csv,noheader,nounits",
                "-lms",
                "200",
            ])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
            .ok();
        let mut child = child;
        if let Some(out) = child.as_mut().and_then(|c| c.stdout.take()) {
            let samples = samples.clone();
            std::thread::spawn(move || {
                for line in std::io::BufReader::new(out).lines().map_while(Result::ok) {
                    let v: Vec<f64> = line.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                    if v.len() == 4 {
                        samples.lock().push((v[0], v[1], v[2], v[3]));
                    }
                }
            });
        }
        Self { child, samples }
    }

    /// Mean utilisation, power and clock since `from` samples were taken.
    fn mean_since(&self, from: usize) -> (f64, f64, f64, f64, usize) {
        let s = self.samples.lock();
        let tail = &s[from.min(s.len())..];
        let n = tail.len().max(1) as f64;
        let sum = tail.iter().fold((0.0f64, 0.0f64, 0.0f64, 0.0f64), |a, x| (a.0 + x.0, a.1 + x.1, a.2 + x.2, a.3.max(x.3)));
        (sum.0 / n, sum.1 / n, sum.2 / n, sum.3, s.len())
    }
}

impl Drop for GpuMonitor {
    fn drop(&mut self) {
        if let Some(c) = self.child.as_mut() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

/// Exactly-once: a bit per id.
struct Seen {
    bits: Vec<u64>,
    duplicates: u64,
    count: u64,
}

impl Seen {
    fn new() -> Self {
        Self { bits: Vec::new(), duplicates: 0, count: 0 }
    }
    fn add(&mut self, id: u64) {
        let (w, b) = ((id / 64) as usize, id % 64);
        if w >= self.bits.len() {
            self.bits.resize((w + 1).next_power_of_two(), 0);
        }
        if self.bits[w] & (1 << b) != 0 {
            self.duplicates += 1;
        } else {
            self.bits[w] |= 1 << b;
            self.count += 1;
        }
    }
}

pub struct Report {
    pub label: String,
    pub secs: f64,
    pub units: u64,
    pub weight: u64,
    pub sent: u64,
    pub missing: u64,
    pub duplicates: u64,
    pub checked: u64,
    pub wrong: u64,
    pub dropped: u64,
    pub joined: String,
    pub stats: Vec<DeviceStats>,
    pub gpu: (f64, f64, f64, f64),
}

impl Report {
    pub fn line(&self) -> String {
        let s = self.stats.first();
        let tuning = s.and_then(|s| s.tuning.as_ref());
        let spreading = s.and_then(|s| s.spreading.as_ref());
        format!(
            "{} | {:.1} s | {:.0} units/s | {:.0} weight/s | gpu {:.0} % {:.0} W {:.0} MHz {:.0} MiB | sent {} missing {} dup {} | checked {} wrong {} unchecked {} | target {} | sizer {} | spread {} | fill {:?} | {}",
            self.label,
            self.secs,
            self.units as f64 / self.secs,
            self.weight as f64 / self.secs,
            self.gpu.0,
            self.gpu.1,
            self.gpu.2,
            self.gpu.3,
            self.sent,
            self.missing,
            self.duplicates,
            self.checked,
            self.wrong,
            self.dropped,
            s.map_or(0, |s| s.target),
            tuning.map_or("-".into(), |t| format!(
                "{:?} set {} probes {} moves {} rev {} void {} cut {} drift {}",
                t.state, t.setting, t.probes, t.moves, t.reversals, t.voided, t.cut, t.drifts
            )),
            spreading.map_or("-".into(), |t| format!("{:?} set {} probes {} moves {}", t.state, t.setting, t.probes, t.moves)),
            s.map(|s| s.fill).unwrap_or_default(),
            self.joined,
        )
    }
}

fn config(args: &Args) -> DeviceConfig {
    let tune = TuneConfig {
        window: Duration::from_millis(args.num("window_ms", 500)),
        window_completions: args.num("window_completions", 32),
        dead_band: args.num("dead_band", 0.05),
        spread: args.get("sizing") == Some("spread"),
        ..TuneConfig::default()
    };
    DeviceConfig {
        sizing: match args.get("sizing").unwrap_or("fixed") {
            "fixed" => Sizing::Fixed,
            "tune" | "spread" => Sizing::Tune(tune),
            other => panic!("sizing={other}"),
        },
        on_error: if args.get("fail_at").is_some() { OnDeviceError::Retire } else { OnDeviceError::Fail },
        submit_deadline: args.get("deadline_ms").map(|v| Duration::from_millis(v.parse().expect("deadline_ms"))),
        ..DeviceConfig::default()
    }
}

/// One run of `job` through a device node.
pub fn run(args: &Args, job: Job, label: String) -> Report {
    let job = Arc::new(job);
    let slots: usize = args.num("slots", 3);
    let devices: usize = args.num("devices", 1);
    let lease: u64 = args.num("lease", 64);
    let report_every: f64 = args.num("report", 5.0);
    let supply = parse_supply(args.get("supply").unwrap_or("sat@30"));
    let consumer: Option<f64> = args.get("consumer").map(|v| v.parse().expect("consumer"));
    let checks = Arc::new(Checks::default());
    let prefix = Arc::new(payload_prefix(&job));
    let grid = Arc::new(job.grid());

    let mut builder = PipelineGraphBuilder::<Vec<u64>, String>::new();
    let input = builder.input();
    // Bounded both ways, so a saturating feeder waits rather than queueing
    // gigabytes, and a slow consumer pushes back on the device.
    builder.bounded_link(input, args.num("depth", 64));
    let (output, token) = builder.add_external_node::<Vec<u64>, Vec<u64>>(input, "gpu");
    builder.bounded_link(output, args.num("out_depth", 64));
    let mut pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).expect("start");
    let samples = start_checker(job.clone(), grid.clone(), checks.clone(), args.num("checkers", 8));
    let factories: Vec<_> = (0..devices)
        .map(|i| {
            let opts = Options {
                job: job.clone(),
                slots,
                check_every: args.num("check_every", 256),
                samples: Some(samples.clone()),
                fail_collect_at: if i == 0 { args.get("fail_at").map(|v| v.parse().expect("fail_at")) } else { None },
                spin_wait: args.flag("spin", true),
                checks: checks.clone(),
            };
            let (grid, prefix) = (grid.clone(), prefix.clone());
            move || GpuDevice::new(opts, grid, prefix)
        })
        .collect();
    let handle = device::spawn(pipefitter.take_external_node(token), factories, config(args));
    let monitor = GpuMonitor::start();

    // Interference: a second process burning the GPU for a while.
    let interfere = args.get("interfere").map(|v| {
        let (start, secs) = v.split_once(':').expect("interfere=<start>:<secs>");
        let (start, secs): (f64, f64) = (start.parse().expect("start"), secs.parse().expect("secs"));
        let exe = std::env::current_exe().expect("exe");
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs_f64(start));
            let _ = std::process::Command::new(exe)
                .args(["burn", &format!("secs={secs}"), "capacity=512", "iters=16384"])
                .stdout(std::process::Stdio::null())
                .status();
        })
    });

    // Reader: counts, checks exactly once, and paces itself if asked.
    let receiver = pipefitter.receiver();
    let done = Arc::new(AtomicU64::new(0));
    let done_weight = Arc::new(AtomicU64::new(0));
    let reader = {
        let (done, done_weight, job) = (done.clone(), done_weight.clone(), job.clone());
        std::thread::spawn(move || {
            let mut seen = Seen::new();
            let started = Instant::now();
            loop {
                match receiver.recv_timeout(Duration::from_secs(60)) {
                    Ok(ids) => {
                        let mut weight = 0u64;
                        for &id in &ids {
                            seen.add(id);
                            weight += unit_weight(job.make_unit(id)) as u64;
                        }
                        done.fetch_add(ids.len() as u64, Ordering::Relaxed);
                        done_weight.fetch_add(weight, Ordering::Relaxed);
                        if let Some(rate) = consumer {
                            let due = Duration::from_secs_f64(seen.count as f64 / rate);
                            while started.elapsed() < due {
                                std::hint::spin_loop();
                            }
                        }
                    }
                    Err(RecvOutputError::Closed) => break,
                    Err(e) => panic!("output stalled: {e}"),
                }
            }
            seen
        })
    };

    // Feeder: the supply segments, in order.
    let sender = pipefitter.sender();
    let sent = Arc::new(AtomicU64::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let feeder = {
        let (sent, stop, job) = (sent.clone(), stop.clone(), job.clone());
        std::thread::spawn(move || {
            let mut id = 0u64;
            let lease_of = |n: u64, id: &mut u64| -> Vec<u64> {
                let v = (*id..*id + n).map(|i| job.make_unit(i)).collect();
                *id += n;
                v
            };
            for (seg, secs) in supply {
                let start = Instant::now();
                let mut segment_sent = 0u64;
                let mut next_burst = start;
                while start.elapsed() < secs && !stop.load(Ordering::Relaxed) {
                    match seg {
                        Segment::Sat => {
                            if sender.send(lease_of(lease, &mut id)).is_err() {
                                return;
                            }
                            segment_sent += lease;
                        }
                        Segment::Rate(rate) => {
                            let due = Duration::from_secs_f64(segment_sent as f64 / rate);
                            let now = start.elapsed();
                            if now < due {
                                let gap = due - now;
                                if gap > Duration::from_micros(200) {
                                    std::thread::sleep(gap - Duration::from_micros(100));
                                } else {
                                    std::hint::spin_loop();
                                }
                                continue;
                            }
                            let n = lease.min(((rate * 1e-3).ceil() as u64).max(1));
                            if sender.send(lease_of(n, &mut id)).is_err() {
                                return;
                            }
                            segment_sent += n;
                        }
                        Segment::Bursts(units, every) => {
                            let now = Instant::now();
                            if now < next_burst {
                                std::thread::sleep(next_burst - now);
                                continue;
                            }
                            if sender.send(lease_of(units, &mut id)).is_err() {
                                return;
                            }
                            segment_sent += units;
                            next_burst += every;
                        }
                    }
                }
                sent.fetch_add(segment_sent, Ordering::Relaxed);
            }
        })
    };

    // Progress lines while it runs.
    let started = Instant::now();
    let (mut last_done, mut last_t, mut last_sample) = (0u64, 0.0f64, 0usize);
    while !feeder.is_finished() {
        std::thread::sleep(Duration::from_millis(200));
        let t = started.elapsed().as_secs_f64();
        if t - last_t >= report_every {
            let d = done.load(Ordering::Relaxed);
            let (util, power, clock, _, samples) = monitor.mean_since(last_sample);
            let stats = handle.stats();
            let line: Vec<String> = stats
                .iter()
                .map(|s| {
                    let t = s.tuning.as_ref();
                    let sp = s.spreading.as_ref();
                    format!(
                        "target {}{}{}",
                        s.target,
                        t.map_or(String::new(), |t| format!(" sizer {:?}/{} p{} m{}", t.state, t.setting, t.probes, t.moves)),
                        sp.map_or(String::new(), |t| format!(" spread {:?}/{} p{} m{}", t.state, t.setting, t.probes, t.moves))
                    )
                })
                .collect();
            println!(
                "  {:6.1} s  {:>10.0} units/s  gpu {:3.0} % {:3.0} W {:4.0} MHz  {}",
                t,
                (d - last_done) as f64 / (t - last_t),
                util,
                power,
                clock,
                line.join(" | ")
            );
            (last_done, last_t, last_sample) = (d, t, samples);
        }
    }
    feeder.join().expect("feeder");
    pipefitter.shutdown();
    let seen = reader.join().expect("reader");
    let secs = started.elapsed().as_secs_f64();
    let joined = match pipefitter.join() {
        Ok(()) => "ok".to_string(),
        Err(e) => format!("join: {e}"),
    };
    let stats = handle.join();
    stop.store(true, Ordering::Relaxed);
    // Let the checkers finish what is queued.
    drop(samples);
    std::thread::sleep(Duration::from_millis(500));
    if let Some(i) = interfere {
        let _ = i.join();
    }
    let (util, power, clock, mem, _) = monitor.mean_since(0);
    let sent = sent.load(Ordering::Relaxed);
    Report {
        label,
        secs,
        units: seen.count,
        weight: done_weight.load(Ordering::Relaxed),
        sent,
        missing: sent.saturating_sub(seen.count),
        duplicates: seen.duplicates,
        checked: checks.checked.load(Ordering::Relaxed),
        wrong: checks.wrong.load(Ordering::Relaxed),
        dropped: checks.dropped.load(Ordering::Relaxed),
        joined,
        stats,
        gpu: (util, power, clock, mem),
    }
}

pub fn run_and_print(args: &Args) {
    let job = args.job();
    let label = format!(
        "{} {} cap {} slots {} dev {} supply {}",
        job.kind.name(),
        args.get("sizing").unwrap_or("fixed"),
        job.capacity,
        args.num("slots", 3usize),
        args.num("devices", 1usize),
        args.get("supply").unwrap_or("sat@30")
    );
    let report = run(args, job, label);
    println!("{}", report.line());
    for (i, s) in report.stats.iter().enumerate() {
        for t in [s.tuning.as_ref(), s.spreading.as_ref()].into_iter().flatten() {
            for d in &t.recent {
                println!("  dev {i} decision {} -> {} windows {:?}", d.from, d.to, d.windows.map(|w| w.round()));
            }
        }
        if s.failed || s.leaked_slots > 0 {
            println!("  dev {i} failed {} error {:?} handed_back {} leaked {}", s.failed, s.error, s.handed_back, s.leaked_slots);
        }
    }
}

/// Fixed at every ladder step (the reference), then Tune from capacity.
pub fn sweep(args: &Args) {
    let job = args.job();
    let secs: f64 = args.num("secs", 20.0);
    let tune_secs: f64 = args.num("tune_secs", 120.0);
    let mut results = Vec::new();
    for step in crate::ladder(job.capacity) {
        let mut a = args.0.clone();
        a.insert("sizing".into(), "fixed".into());
        a.insert("supply".into(), format!("sat@{secs}"));
        let a = Args(a);
        let mut j = job.clone();
        j.capacity = step;
        let r = run(&a, j, format!("{} fixed {step}", job.kind.name()));
        println!("{}", r.line());
        results.push((step, r.weight as f64 / r.secs));
    }
    let mut a = args.0.clone();
    a.insert("sizing".into(), args.get("sizing").filter(|s| *s != "fixed").unwrap_or("tune").into());
    a.insert("supply".into(), format!("sat@{tune_secs}"));
    let a = Args(a);
    let r = run(&a, job.clone(), format!("{} tune from {}", job.kind.name(), job.capacity));
    println!("{}", r.line());
    let best = results.iter().cloned().fold((0, 0.0), |a, b| if b.1 > a.1 { b } else { a });
    println!("\nsweep {} (weight/s, fixed):", job.kind.name());
    for (step, rate) in &results {
        println!("  {step:>8}  {rate:>14.0}  {:5.1} %", rate / best.1 * 100.0);
    }
    let tuned = r.weight as f64 / r.secs;
    println!(
        "  tuned: settled at {} ({:?}), {:.0} weight/s over the whole run = {:.1} % of the best fixed ({})",
        r.stats[0].tuning.as_ref().map_or(0, |t| t.setting),
        r.stats[0].tuning.as_ref().map(|t| t.state),
        tuned,
        tuned / best.1 * 100.0,
        best.0
    );
    for (i, s) in r.stats.iter().enumerate() {
        if let Some(t) = s.tuning.as_ref() {
            for d in &t.recent {
                println!("  dev {i} decision {} -> {} windows {:?}", d.from, d.to, d.windows.map(|w| w.round()));
            }
        }
    }
}
