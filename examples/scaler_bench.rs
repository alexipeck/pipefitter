//! Scaler benchmark: one workload, one scaling mode, one result line.
//!
//! ```text
//! scaler_bench <workload> <mode> [--cap N] [--scale F] [--sample-ms N]
//!              [--bound N] [--bound-input N] [--series]
//! ```
//!
//! Modes:
//! - `anchor`        the workload's hand-placed anchor(s), other nodes default
//! - `default`       no anchors, no thread hints (every node is implicit support)
//! - `scalable`      no anchors, every node `max_threads(cores)`
//! - `flow`          the anchor-free flow scaler (`PipelineGraphBuilder::flow_scaling`)
//! - `fixed:a,b,..`  fixed mode with the given worker count per node
//!
//! The result line is tab-separated `key=value` pairs.

use pipefitter::{NodeContext, NodeSpec, PipelineGraphBuilder, Pipefitter, PipefitterConfig, anchor, inline_node};
use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
struct Item {
    id: u64,
    /// Nanoseconds since the run started when the item was sent.
    sent: u64,
}

#[derive(Clone, Copy)]
struct Stage {
    name: &'static str,
    /// Mixing rounds of processor work per item (about a nanosecond each).
    rounds: u64,
    /// Rounds used instead once the item id passes `switch_at`.
    late_rounds: Option<u64>,
    /// Blocking sleep per item.
    sleep: Duration,
    /// Outputs per `den` inputs.
    num: u64,
    den: u64,
    anchor: bool,
    /// The work is done holding one lock shared by all of the node's workers.
    locked: bool,
}

const fn cpu(name: &'static str, rounds: u64) -> Stage {
    Stage {
        name,
        rounds,
        late_rounds: None,
        sleep: Duration::ZERO,
        num: 1,
        den: 1,
        anchor: false,
        locked: false,
    }
}

impl Stage {
    const fn anchor(mut self) -> Self {
        self.anchor = true;
        self
    }
    const fn locked(mut self) -> Self {
        self.locked = true;
        self
    }
    const fn late(mut self, rounds: u64) -> Self {
        self.late_rounds = Some(rounds);
        self
    }
    const fn sleep(mut self, micros: u64) -> Self {
        self.sleep = Duration::from_micros(micros);
        self
    }
    const fn ratio(mut self, num: u64, den: u64) -> Self {
        self.num = num;
        self.den = den;
        self
    }
}

struct Workload {
    stages: Vec<Stage>,
    /// Items sent as fast as possible, or paced when `rate` is set.
    items: u64,
    /// Items per second for a paced producer.
    rate: Option<f64>,
}

fn workload(name: &str, scale: f64) -> Option<Workload> {
    let n = |items: u64| ((items as f64) * scale) as u64;
    let w = match name {
        // The case anchors were made for: one heavy node among cheap ones.
        "one_heavy" => Workload {
            stages: vec![
                cpu("a", 200),
                cpu("b", 200),
                cpu("heavy", 50_000).anchor(),
                cpu("d", 200),
            ],
            items: n(500_000),
            rate: None,
        },
        // Two heavy nodes of unequal cost; the anchor is on the heavier one.
        "two_heavy" => Workload {
            stages: vec![
                cpu("a", 200),
                cpu("mid", 30_000),
                cpu("heavy", 90_000).anchor(),
                cpu("d", 200),
            ],
            items: n(250_000),
            rate: None,
        },
        // The bottleneck moves from `first` to `second` halfway through.
        "moving" => Workload {
            stages: vec![
                cpu("a", 200),
                cpu("first", 60_000).late(8_000).anchor(),
                cpu("second", 8_000).late(60_000),
                cpu("d", 200),
            ],
            items: n(400_000),
            rate: None,
        },
        // Four outputs per input ahead of the heavy node.
        "fanout" => Workload {
            stages: vec![
                cpu("a", 200),
                cpu("expand", 4_000).ratio(4, 1),
                cpu("heavy", 20_000).anchor(),
                cpu("d", 200),
            ],
            items: n(300_000),
            rate: None,
        },
        // A heavy filter keeps one item in four for a second heavy node.
        "filter" => Workload {
            stages: vec![
                cpu("a", 200),
                cpu("filter", 30_000).ratio(1, 4).anchor(),
                cpu("after", 60_000),
                cpu("d", 200),
            ],
            items: n(600_000),
            rate: None,
        },
        // A node that blocks (as on I/O) ahead of a processor-bound node.
        "blocking" => Workload {
            stages: vec![
                cpu("a", 200),
                cpu("io", 0).sleep(400),
                cpu("heavy", 40_000).anchor(),
                cpu("d", 200),
            ],
            items: n(500_000),
            rate: None,
        },
        // Every node is cheap: hops dominate and extra workers only hurt.
        "all_cheap" => Workload {
            stages: vec![cpu("a", 150), cpu("b", 150).anchor(), cpu("c", 150), cpu("d", 150)],
            items: n(8_000_000),
            rate: None,
        },
        // One heavy node fed well below what the machine can do.
        "paced" => Workload {
            stages: vec![
                cpu("a", 200),
                cpu("b", 200),
                cpu("heavy", 50_000).anchor(),
                cpu("d", 200),
            ],
            items: n(300_000),
            rate: Some(50_000.0),
        },
        // Paced load that steps up threefold a third of the way in and back
        // down for the last third.
        "step" => Workload {
            stages: vec![
                cpu("a", 200),
                cpu("b", 200),
                cpu("heavy", 50_000).anchor(),
                cpu("d", 200),
            ],
            items: n(400_000),
            rate: Some(-1.0),
        },
        // A node whose work is serialised by a lock: more workers bring
        // nothing, so the best count is one.
        "locked" => Workload {
            stages: vec![
                cpu("a", 200),
                cpu("serial", 20_000).locked().anchor(),
                cpu("after", 20_000),
                cpu("d", 200),
            ],
            items: n(150_000),
            rate: None,
        },
        _ => return None,
    };
    Some(w)
}

#[inline(never)]
fn spin(rounds: u64, seed: u64) -> u64 {
    let mut acc = seed | 1;
    for round in 0..rounds {
        acc = acc
            .wrapping_mul(0x9e37_79b1_85eb_ca87)
            .rotate_left(((acc ^ round) & 31) as u32)
            ^ round.wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
    }
    black_box(acc)
}

static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

type Spec = NodeSpec<Item, Item, String>;

fn stage_spec(stage: Stage, switch_at: u64) -> Spec {
    use pipefitter::IntoNodeSpec;
    inline_node(
        stage.name,
        || -> Result<(), String> { Ok(()) },
        move |_state: &mut (), item: Item, ctx: &mut NodeContext<Item, String>| {
            let rounds = match stage.late_rounds {
                Some(late) if item.id >= switch_at => late,
                _ => stage.rounds,
            };
            if rounds > 0 {
                if stage.locked {
                    let _held = LOCK.lock().unwrap();
                    spin(rounds, item.id);
                } else {
                    spin(rounds, item.id);
                }
            }
            if !stage.sleep.is_zero() {
                thread::sleep(stage.sleep);
            }
            if stage.den == 1 {
                for _ in 0..stage.num {
                    ctx.emit(item);
                }
            } else if item.id % stage.den < stage.num {
                ctx.emit(item);
            }
            Ok(())
        },
    )
    .into_node_spec()
}

fn cores() -> usize {
    thread::available_parallelism().map(|v| v.get()).unwrap_or(1)
}

fn percentile(sorted: &[u64], p: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    sorted[((sorted.len() - 1) as f64 * p) as usize]
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: scaler_bench <workload> <mode> [--cap N] [--scale F] [--sample-ms N] [--bound N] [--bound-input N] [--series]");
        std::process::exit(2);
    }
    let workload_name = args[0].clone();
    let mode = args[1].clone();
    let mut cap = None;
    let mut scale = 1.0;
    let mut series = false;
    // Capacity of the links between nodes, and of the input link.
    let mut bound: Option<usize> = None;
    let mut bound_input: Option<usize> = None;
    let mut sample_ms = 10u64;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--cap" => {
                cap = Some(args[i + 1].parse::<usize>().expect("cap"));
                i += 1;
            }
            "--scale" => {
                scale = args[i + 1].parse::<f64>().expect("scale");
                i += 1;
            }
            "--sample-ms" => {
                sample_ms = args[i + 1].parse::<u64>().expect("sample-ms");
                i += 1;
            }
            "--bound" => {
                bound = Some(args[i + 1].parse::<usize>().expect("bound"));
                i += 1;
            }
            "--bound-input" => {
                bound_input = Some(args[i + 1].parse::<usize>().expect("bound-input"));
                i += 1;
            }
            "--series" => series = true,
            other => panic!("unknown argument {other}"),
        }
        i += 1;
    }
    let Some(work) = workload(&workload_name, scale) else {
        eprintln!("unknown workload {workload_name}");
        std::process::exit(2);
    };

    let fixed: Option<Vec<usize>> = mode.strip_prefix("fixed:").map(|list| {
        list.split(',')
            .map(|v| v.parse::<usize>().expect("fixed count"))
            .collect()
    });
    if let Some(fixed) = &fixed {
        assert_eq!(fixed.len(), work.stages.len(), "one count per node");
    }

    let switch_at = work.items / 2;
    let mut builder = PipelineGraphBuilder::<Item, String>::new();
    let mut link = builder.input();
    if let Some(capacity) = bound_input {
        builder.bounded_link(link, capacity);
    }
    for (index, stage) in work.stages.iter().enumerate() {
        let spec = stage_spec(*stage, switch_at);
        let spec = match (mode.as_str(), &fixed) {
            (_, Some(fixed)) => spec.fixed_threads(fixed[index]),
            ("anchor", _) if stage.anchor => anchor(spec).max_threads(cores()),
            ("anchor", _) | ("default", _) | ("flow", _) => spec,
            ("scalable", _) => spec.scalable_threads(1, cores()),
            (other, _) => panic!("unknown mode {other}"),
        };
        link = builder.add_node(link, spec);
        if let (Some(capacity), true) = (bound, index + 1 < work.stages.len()) {
            builder.bounded_link(link, capacity);
        }
    }
    if fixed.is_some() {
        builder.fixed_mode();
    }
    if mode == "flow" {
        builder.flow_scaling();
    }
    let graph = builder.finish(link);
    let config = PipefitterConfig {
        sample_interval: Duration::from_millis(sample_ms),
        poll_interval: Duration::from_millis(5),
        global_worker_cap: cap,
        csv_telemetry: None,
    };
    let pipefitter = Pipefitter::start(config, graph).expect("pipeline starts");
    let pipefitter = Arc::new(pipefitter);

    let started = Instant::now();
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    let items = work.items;
    let rate = work.rate;
    let producer = {
        thread::spawn(move || {
            match rate {
                None => {
                    for id in 0..items {
                        sender.send(Item { id, sent: 0 }).expect("input open");
                    }
                }
                Some(rate) => {
                    // A negative rate is the `step` profile: 20k, 60k, 20k.
                    let rate_at = |id: u64| -> f64 {
                        if rate > 0.0 {
                            rate
                        } else if id < items / 5 || id >= items * 4 / 5 {
                            20_000.0
                        } else {
                            60_000.0
                        }
                    };
                    let mut due = 0.0f64;
                    let mut id = 0;
                    while id < items {
                        let now = started.elapsed().as_secs_f64();
                        while id < items && due <= now {
                            let sent = started.elapsed().as_nanos() as u64;
                            sender.send(Item { id, sent }).expect("input open");
                            due += 1.0 / rate_at(id);
                            id += 1;
                        }
                        thread::sleep(Duration::from_micros(200));
                    }
                }
            }
        })
    };

    // Telemetry sampler.
    let stop = Arc::new(AtomicBool::new(false));
    let node_count = work.stages.len();
    let sampler = {
        let pipefitter = Arc::clone(&pipefitter);
        let stop = Arc::clone(&stop);
        thread::spawn(move || {
            let mut worker_seconds = 0.0f64;
            let mut active_sum = vec![0.0f64; node_count];
            let mut service_sum = vec![0.0f64; node_count];
            let mut service_samples = vec![0u64; node_count];
            let mut last_active = vec![0usize; node_count];
            let mut peak_active = vec![0usize; node_count];
            let mut ops = 0u64;
            let mut peak_queue = 0usize;
            let mut peak_total = 0usize;
            let mut samples = 0u64;
            let mut last = Instant::now();
            let mut trace = Vec::new();
            while !stop.load(Ordering::Acquire) {
                thread::sleep(Duration::from_millis(5));
                let now = Instant::now();
                let dt = now.duration_since(last).as_secs_f64();
                last = now;
                let snap = pipefitter.get_telemetry();
                worker_seconds += snap.total_active_workers as f64 * dt;
                peak_total = peak_total.max(snap.total_active_workers);
                samples += 1;
                for node in &snap.nodes {
                    let k = node.index;
                    active_sum[k] += node.active_threads as f64;
                    peak_active[k] = peak_active[k].max(node.active_threads);
                    if samples > 1 && node.active_threads != last_active[k] {
                        ops += node.active_threads.abs_diff(last_active[k]) as u64;
                    }
                    last_active[k] = node.active_threads;
                    if node.service_time > Duration::ZERO {
                        service_sum[k] += node.service_time.as_nanos() as f64;
                        service_samples[k] += 1;
                    }
                }
                for link in snap.links.iter().skip(1) {
                    peak_queue = peak_queue.max(link.len);
                }
                if samples.is_multiple_of(20) {
                    trace.push((
                        now,
                        snap.nodes.iter().map(|n| n.active_threads).collect::<Vec<_>>(),
                        snap.nodes
                            .iter()
                            .map(|n| n.service_time.as_nanos() as u64)
                            .collect::<Vec<_>>(),
                        snap.links.iter().map(|l| l.len).collect::<Vec<_>>(),
                    ));
                }
            }
            let mean_active: Vec<f64> = active_sum.iter().map(|s| s / samples.max(1) as f64).collect();
            let mean_service: Vec<f64> = service_sum
                .iter()
                .zip(&service_samples)
                .map(|(s, n)| if *n > 0 { s / *n as f64 } else { 0.0 })
                .collect();
            (
                worker_seconds,
                mean_active,
                peak_active,
                mean_service,
                ops,
                peak_queue,
                peak_total,
                trace,
            )
        })
    };

    // Expected outputs, from the stage ratios.
    let mut expected = work.items;
    for stage in &work.stages {
        expected = if stage.den == 1 {
            expected * stage.num
        } else {
            // ids are kept when id % den < num; ids are dense from zero.
            (expected / stage.den) * stage.num + (expected % stage.den).min(stage.num)
        };
    }

    const BUCKET: Duration = Duration::from_millis(50);
    let mut buckets: Vec<u64> = Vec::new();
    let mut latencies: Vec<u64> = Vec::new();
    let mut received = 0u64;
    let mut wall = 0.0f64;
    let checksum = AtomicU64::new(0);
    loop {
        match receiver.recv_timeout(Duration::from_millis(20)) {
            Ok(item) => {
                received += 1;
                checksum.fetch_add(item.id, Ordering::Relaxed);
                let elapsed = started.elapsed();
                let bucket = (elapsed.as_nanos() / BUCKET.as_nanos()) as usize;
                if buckets.len() <= bucket {
                    buckets.resize(bucket + 1, 0);
                }
                buckets[bucket] += 1;
                if item.sent != 0 && received.is_multiple_of(8) {
                    latencies.push((elapsed.as_nanos() as u64).saturating_sub(item.sent));
                }
                if received == expected {
                    // Scaling stops at shutdown, so only shut down at the end.
                    wall = started.elapsed().as_secs_f64();
                    pipefitter.shutdown();
                }
            }
            Err(pipefitter::RecvOutputError::Timeout) => {}
            Err(_) => break,
        }
    }
    stop.store(true, Ordering::Release);
    producer.join().expect("producer");
    let (worker_seconds, mean_active, peak_active, mean_service, ops, peak_queue, peak_total, trace) =
        sampler.join().expect("sampler");
    let pipefitter = Arc::try_unwrap(pipefitter).ok();
    if let Some(pipefitter) = pipefitter {
        pipefitter.join().expect("pipeline joins");
    }

    // Steady rate: median of the full buckets; ramp: first bucket at 90% of it.
    let mut full: Vec<u64> = buckets
        .iter()
        .take(buckets.len().saturating_sub(1))
        .copied()
        .collect();
    full.sort_unstable();
    let median = percentile(&full, 0.5) as f64;
    let ramp = buckets
        .iter()
        .position(|count| *count as f64 >= 0.9 * median)
        .unwrap_or(0) as f64
        * BUCKET.as_secs_f64();
    latencies.sort_unstable();

    let fmt = |v: &[f64]| {
        v.iter()
            .map(|x| format!("{x:.2}"))
            .collect::<Vec<_>>()
            .join(",")
    };
    println!(
        "workload={workload_name}\tmode={mode}\tscale={scale}\tbound={}\tcap={}\tok={}\twall_s={wall:.3}\trate={:.0}\tsteady_rate={:.0}\tramp_s={ramp:.2}\tworker_s={worker_seconds:.1}\tpeak_workers={peak_total}\tmean_active={}\tpeak_active={}\tservice_us={}\tops={ops}\tpeak_queue={peak_queue}\tlat_p50_ms={:.3}\tlat_p99_ms={:.3}\tlat_max_ms={:.3}",
        match (bound, bound_input) {
            (None, None) => "none".to_string(),
            (links, input) => format!(
                "{}/{}",
                links.map(|c| c.to_string()).unwrap_or_else(|| "-".into()),
                input.map(|c| c.to_string()).unwrap_or_else(|| "-".into())
            ),
        },
        cap.map(|c| c.to_string()).unwrap_or_else(|| "default".into()),
        received == expected,
        received as f64 / wall,
        median / BUCKET.as_secs_f64(),
        fmt(&mean_active),
        peak_active
            .iter()
            .map(|x| x.to_string())
            .collect::<Vec<_>>()
            .join(","),
        fmt(&mean_service.iter().map(|ns| ns / 1000.0).collect::<Vec<_>>()),
        percentile(&latencies, 0.5) as f64 / 1e6,
        percentile(&latencies, 0.99) as f64 / 1e6,
        latencies.last().copied().unwrap_or(0) as f64 / 1e6,
    );
    if series {
        let t0 = trace.first().map(|t| t.0);
        for (at, active, service, lens) in &trace {
            eprintln!(
                "t={:.2}\tactive={:?}\tservice_ns={:?}\tqueues={:?}",
                at.duration_since(t0.unwrap()).as_secs_f64(),
                active,
                service,
                lens
            );
        }
    }
}
