//! Large items under memory budgets.
//!
//! Many pipelines move items that are large next to the memory they may use:
//! images, audio buffers, point clouds, tiles of a raster. Adding a worker to
//! such a stage adds an item's worth of memory, and a scheduler that only
//! counts threads cannot see that. This example runs a pipeline of 25 MiB
//! items through budgets and shows that it stays within them, slows down as
//! they shrink, and does not deadlock.
//!
//! ```text
//! groups ─► admit     (reserves the group's result buffer, emits one job per blob)
//!        ─► load      (scalable, 20 ms CPU, makes a 25 MiB blob; `blobs` budget, blob cache)
//!        ─► transform (scalable, 5 ms per blob, emits a 2 MiB part; charged link)
//!        ─► combine   (keyed by group, fills the group's buffer, emits at the group's end)
//! ```
//!
//! ```text
//! large_items run [--blobs-mib N] [--work-mib N] [--unbounded] [--check]
//!                 [--groups N] [--overlap PERCENT] [--cache-mib N] [--fixed] [--series]
//! large_items deadlock        a deliberate budget cycle, reported instead of hanging
//! large_items abort           abort with 100 workers blocked on a budget
//! ```
//!
//! `run` prints one tab-separated line of `key=value` pairs. `--unbounded`
//! builds the same graph with no budgets, weights or reservations at all.
//! `--check` exits with status 1 if a budget's peak passed its capacity, or
//! the live heap (counted by `pipefitter::testing::CountingAllocator`) passed the
//! budgets' sum by more than 15%. Resident memory is checked the same way
//! everywhere except with glibc on Linux, whose allocator keeps freed memory
//! resident: there the live heap peaked at 149–189 MiB under 256 MiB of
//! budgets while resident memory read 232–445 MiB, and once 834 MiB.
//!
//! ```bash
//! cargo run --release --example large_items -- run --blobs-mib 256 --work-mib 256 --check
//! ```

use pipefitter::{
    Budget, BudgetError, Cache, Charge, KeyStep, KeyedNode, NodeContext, NodeScalingState,
    PipelineGraphBuilder, Pipefitter, PipefitterConfig, PipefitterError, inline_node, keyed_node,
};
use pipefitter::IntoNodeSpec;
use pipefitter::testing::{CountingAllocator, HeapWatch};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

// Counts live heap bytes, so the run can report what Pipefitter and the nodes
// actually hold next to resident memory, which also includes memory the
// allocator has been given back but keeps (glibc does this on Linux).
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator::new();

const MIB: u64 = 1 << 20;
const BLOB_BYTES: usize = 25 * MIB as usize;
const PART_BYTES: usize = 2 * MIB as usize;
const BLOBS_PER_GROUP: u64 = 10;
const LOAD_CPU: Duration = Duration::from_millis(20);
const TRANSFORM_CPU: Duration = Duration::from_millis(5);

struct Ticket {
    group: u64,
    /// The group's buffer, reserved when the group was admitted.
    reservation: Mutex<Option<Charge>>,
}

struct Job {
    ticket: Arc<Ticket>,
    blob: u64,
}

struct BlobJob {
    ticket: Arc<Ticket>,
    blob: Arc<Vec<u8>>,
}

struct Part {
    ticket: Arc<Ticket>,
    data: Vec<u8>,
}

struct Budgets {
    blobs: Budget,
    work: Budget,
    buffers: Budget,
    parts: Budget,
    cache: Cache<u64, Vec<u8>>,
}

/// Uses a processor until `until`.
fn spin_until(until: Instant) {
    let mut acc = 1u64;
    while Instant::now() < until {
        acc = std::hint::black_box(acc.wrapping_mul(0x9e37_79b1_85eb_ca87) ^ 3);
    }
}

fn load_blob(blob: u64) -> Vec<u8> {
    let until = Instant::now() + LOAD_CPU;
    // Every page is written, so the blob is resident.
    let data = vec![(blob % 251) as u8 + 1; BLOB_BYTES];
    spin_until(until);
    data
}

struct Combine;

struct GroupState {
    buffer: Vec<u8>,
    seen: u64,
    _reservation: Option<Charge>,
}

impl KeyedNode for Combine {
    type Input = Part;
    type Output = (u64, u64);
    type Error = String;
    type Key = u64;
    type KeyState = GroupState;

    fn key(&self, input: &Part) -> u64 {
        input.ticket.group
    }

    fn partition(&self, key: &u64) -> u64 {
        *key
    }

    fn start_key(&self, _key: &u64) -> Result<GroupState, String> {
        Ok(GroupState {
            buffer: Vec::with_capacity(PART_BYTES * BLOBS_PER_GROUP as usize),
            seen: 0,
            _reservation: None,
        })
    }

    fn process(
        &self,
        _key: &u64,
        state: &mut GroupState,
        input: Part,
        _ctx: &mut NodeContext<(u64, u64), String>,
    ) -> Result<KeyStep, String> {
        if state.seen == 0 {
            state._reservation = input.ticket.reservation.lock().unwrap().take();
        }
        state.buffer.extend_from_slice(&input.data);
        state.seen += 1;
        Ok(if state.seen == BLOBS_PER_GROUP {
            KeyStep::End
        } else {
            KeyStep::Continue
        })
    }

    fn end_key(
        &self,
        key: u64,
        state: GroupState,
        ctx: &mut NodeContext<(u64, u64), String>,
    ) -> Result<(), String> {
        let sum = state
            .buffer
            .iter()
            .step_by(4096)
            .fold(0u64, |sum, byte| sum + *byte as u64);
        ctx.emit((key, sum));
        Ok(())
    }

    fn state_bytes(&self, state: &GroupState) -> u64 {
        state.buffer.capacity() as u64
    }
}

struct Options {
    blobs_mib: u64,
    work_mib: u64,
    unbounded: bool,
    groups: u64,
    overlap: u64,
    /// The blob cache's own ceiling; without it the cache may fill the
    /// blobs budget.
    cache_mib: Option<u64>,
    /// Fixed worker counts (load: one per core, transform: 4, combine: 1)
    /// instead of flow scaling, to compare without the scaler's variation.
    fixed: bool,
    series: bool,
    /// Exit with status 1 if a budget, or resident memory, was exceeded.
    check: bool,
}

fn parse(args: &[String]) -> Options {
    let mut options = Options {
        blobs_mib: 2048,
        work_mib: 2048,
        unbounded: false,
        groups: 300,
        overlap: 0,
        cache_mib: None,
        fixed: false,
        series: false,
        check: false,
    };
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut number = || -> u64 {
            args.next()
                .and_then(|value| value.parse().ok())
                .unwrap_or_else(|| panic!("{arg} needs a number"))
        };
        match arg.as_str() {
            "--blobs-mib" => options.blobs_mib = number(),
            "--work-mib" => options.work_mib = number(),
            "--groups" => options.groups = number(),
            "--overlap" => options.overlap = number(),
            "--cache-mib" => options.cache_mib = Some(number()),
            "--unbounded" => options.unbounded = true,
            "--fixed" => options.fixed = true,
            "--series" => options.series = true,
            "--check" => options.check = true,
            other => panic!("unknown argument {other}"),
        }
    }
    options
}

fn run(options: Options) {
    let cores = thread::available_parallelism().map(|v| v.get()).unwrap_or(1);
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    if options.fixed {
        builder.fixed_mode();
    } else {
        builder.flow_scaling();
    }
    let fixed = options.fixed;

    let budgets = (!options.unbounded).then(|| {
        let blobs = builder.budget("blobs", options.blobs_mib * MIB);
        let work = builder.budget("work", options.work_mib * MIB);
        // Parts in flight and group buffers share `work`; each has a
        // part of its own, so buffers can never take the room parts need.
        let parts_share = (options.work_mib * MIB / 8).max(4 * PART_BYTES as u64);
        let parts = builder.budget_within(&work, "parts", parts_share);
        let buffers = builder.budget_within(
            &work,
            "buffers",
            (options.work_mib * MIB).saturating_sub(parts_share),
        );
        let cache = Cache::with_limits(
            "blob-cache",
            &blobs,
            0,
            options.cache_mib.map(|mib| mib * MIB).unwrap_or(u64::MAX),
        );
        builder.track_cache(&cache);
        Arc::new(Budgets {
            blobs,
            work,
            buffers,
            parts,
            cache,
        })
    });

    // Consecutive groups share `overlap` percent of their blobs.
    let step = (BLOBS_PER_GROUP * (100 - options.overlap) / 100).max(1);
    let group_bytes = PART_BYTES as u64 * BLOBS_PER_GROUP;

    let admit = {
        let budgets = budgets.clone();
        inline_node(
            "admit",
            || -> Result<(), String> { Ok(()) },
            move |_state: &mut (), group: u64, ctx: &mut NodeContext<Job, String>| {
                let reservation = match &budgets {
                    Some(budgets) => Some(
                        budgets
                            .buffers
                            .reserve(group_bytes)
                            .map_err(|error| error.to_string())?,
                    ),
                    None => None,
                };
                let ticket = Arc::new(Ticket {
                    group,
                    reservation: Mutex::new(reservation),
                });
                for index in 0..BLOBS_PER_GROUP {
                    ctx.emit(Job {
                        ticket: Arc::clone(&ticket),
                        blob: group * step + index,
                    });
                }
                Ok(())
            },
        )
        .into_node_spec()
        .fixed_threads(1)
    };
    let admit = match &budgets {
        Some(budgets) => admit.requires(&budgets.buffers, group_bytes),
        None => admit,
    };

    let load = {
        let budgets = budgets.clone();
        inline_node(
            "load",
            || -> Result<(), String> { Ok(()) },
            move |_state: &mut (), job: Job, ctx: &mut NodeContext<BlobJob, String>| {
                let blob = match &budgets {
                    Some(budgets) => budgets
                        .cache
                        // Charged before the blob is allocated.
                        .get_or_make(&job.blob, BLOB_BYTES as u64, || -> Result<_, BudgetError> {
                            Ok(load_blob(job.blob))
                        })
                        .map_err(|error| error.to_string())?,
                    None => Arc::new(load_blob(job.blob)),
                };
                ctx.emit(BlobJob {
                    ticket: job.ticket,
                    blob,
                });
                Ok(())
            },
        )
        .into_node_spec()
    };
    let load = if fixed {
        load.fixed_threads(cores)
    } else {
        load.scalable_threads(1, cores)
    };
    let load = match &budgets {
        Some(budgets) => load.requires(&budgets.blobs, BLOB_BYTES as u64),
        None => load,
    };

    let transform = inline_node(
        "transform",
        || -> Result<(), String> { Ok(()) },
        |_state: &mut (), job: BlobJob, ctx: &mut NodeContext<Part, String>| {
            let until = Instant::now() + TRANSFORM_CPU;
            let mut data = vec![0u8; PART_BYTES];
            for (index, byte) in data.iter_mut().enumerate().step_by(64) {
                *byte = job.blob[(index * 11) % BLOB_BYTES];
            }
            spin_until(until);
            drop(job.blob);
            ctx.emit(Part {
                ticket: job.ticket,
                data,
            });
            Ok(())
        },
    )
    .into_node_spec();
    let transform = if fixed {
        transform.fixed_threads(4)
    } else {
        transform.scalable_threads(1, cores)
    };

    let input = builder.input();
    let jobs = builder.add_node(input, admit);
    builder.bounded_link(jobs, 4 * BLOBS_PER_GROUP as usize);
    let blobs = builder.add_node(jobs, load);
    builder.bounded_link(blobs, 2 * cores);
    let parts = builder.add_node(blobs, transform);
    if let Some(budgets) = &budgets {
        builder.weigh_link(parts, |part: &Part| part.data.capacity() as u64);
        builder.charge_link(parts, &budgets.parts);
        builder.max_item_bytes(parts, PART_BYTES as u64);
    } else {
        builder.bounded_link(parts, 4 * cores);
    }
    let combine = keyed_node("combine", Combine);
    let output = builder.add_node(
        parts,
        if fixed {
            combine.fixed_threads(1)
        } else {
            combine.scalable_threads(1, 4)
        },
    );

    let pipefitter = Arc::new(
        Pipefitter::start(
            PipefitterConfig {
                sample_interval: Duration::from_millis(5),
                poll_interval: Duration::from_millis(2),
                global_worker_cap: Some(4 * cores),
                csv_telemetry: None,
            },
            builder.finish(output),
        )
        .unwrap(),
    );

    // Watches worker counts and the scaling state while the pipeline runs.
    let stop = Arc::new(AtomicBool::new(false));
    let watch = {
        let pipefitter = Arc::clone(&pipefitter);
        let stop = Arc::clone(&stop);
        let series = options.series;
        thread::spawn(move || {
            let started = Instant::now();
            let mut peak = vec![0usize; 4];
            let mut bound_samples = vec![0u64; 4];
            let mut samples = 0u64;
            let mut peak_rss = 0u64;
            let mut worker_sum = vec![0u64; 4];
            while !stop.load(Ordering::Acquire) {
                let snapshot = pipefitter.get_telemetry();
                samples += 1;
                for node in &snapshot.nodes {
                    peak[node.index] = peak[node.index].max(node.active_threads);
                    worker_sum[node.index] += node.active_threads as u64;
                    if node.scaling_state == NodeScalingState::MemoryBound {
                        bound_samples[node.index] += 1;
                    }
                }
                peak_rss = peak_rss.max(snapshot.process_rss_bytes.unwrap_or(0));
                if series {
                    eprintln!(
                        "t={:.2} workers={:?} charged_mib={} rss_mib={}",
                        started.elapsed().as_secs_f64(),
                        snapshot
                            .nodes
                            .iter()
                            .map(|node| node.active_threads)
                            .collect::<Vec<_>>(),
                        snapshot.charged_bytes / MIB,
                        snapshot.process_rss_bytes.unwrap_or(0) / MIB,
                    );
                }
                thread::sleep(Duration::from_millis(if series { 250 } else { 20 }));
            }
            (peak, bound_samples, samples, peak_rss, worker_sum)
        })
    };

    let heap = HeapWatch::start();
    let started = Instant::now();
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    let groups = options.groups;
    let feeder = thread::spawn(move || {
        for group in 0..groups {
            if sender.send(group).is_err() {
                break;
            }
        }
    });
    let mut received = 0u64;
    let mut checksum = 0u64;
    let mut failure = None;
    while received < groups {
        match receiver.recv() {
            Ok((group, sum)) => {
                received += 1;
                checksum = checksum.wrapping_add(sum.wrapping_mul(group + 1));
            }
            Err(error) => {
                failure = Some(error.to_string());
                break;
            }
        }
    }
    let wall = started.elapsed();
    let heap = heap.finish();
    let _ = feeder.join();
    // The snapshot is refreshed every sample interval.
    thread::sleep(Duration::from_millis(30));
    let snapshot = pipefitter.get_telemetry();
    stop.store(true, Ordering::Release);
    let (peak, bound_samples, samples, peak_rss, worker_sum) = watch.join().unwrap();
    pipefitter.shutdown();
    let joined = Arc::try_unwrap(pipefitter)
        .ok()
        .expect("pipeline handle is not shared any more")
        .join();

    let blobs_done = received * BLOBS_PER_GROUP;
    let mut fields = vec![
        format!(
            "mode={}",
            if options.unbounded {
                "unbounded".to_string()
            } else {
                format!("blobs{}_work{}", options.blobs_mib, options.work_mib)
            }
        ),
        format!("groups={received}/{groups}"),
        format!("overlap={}", options.overlap),
        format!("wall_s={:.3}", wall.as_secs_f64()),
        format!("blobs_per_s={:.1}", blobs_done as f64 / wall.as_secs_f64()),
        format!("checksum={checksum}"),
        format!("peak_rss_mib={}", peak_rss / MIB),
        format!("heap_peak_mib={}", heap.peak as u64 / MIB),
    ];
    let mut within = true;
    let mut rss_within = true;
    let mut heap_within = true;
    if let Some(budgets) = &budgets {
        for budget in [
            &budgets.blobs,
            &budgets.work,
            &budgets.buffers,
            &budgets.parts,
        ] {
            within &= budget.peak() <= budget.capacity();
            fields.push(format!(
                "{}_peak_mib={}/{}",
                budget.name(),
                budget.peak() / MIB,
                budget.capacity() / MIB
            ));
        }
        fields.push(format!("within_budgets={within}"));
        let limit = (options.blobs_mib + options.work_mib) * MIB;
        heap_within = heap.peak as f64 <= 1.15 * limit as f64;
        // Resident memory is known on unix only; elsewhere it reads 0. glibc
        // keeps freed memory resident, so there it is reported, not checked.
        rss_within = cfg!(all(target_os = "linux", target_env = "gnu"))
            || peak_rss as f64 <= 1.15 * limit as f64;
        fields.push(format!(
            "rss_over_budgets={:.3}",
            peak_rss as f64 / limit as f64
        ));
        let cache = budgets.cache.snapshot();
        let lookups = cache.hits + cache.misses;
        fields.push(format!(
            "cache_hit_rate={:.3}",
            if lookups > 0 {
                cache.hits as f64 / lookups as f64
            } else {
                0.0
            }
        ));
        fields.push(format!("cache_evictions={}", cache.evictions));
    }
    for node in &snapshot.nodes {
        let time = &node.time;
        let total = time.computing
            + time.waiting_for_input
            + time.blocked_on_output
            + time.blocked_on_budget
            + time.blocked_on_pool
            + time.waiting_for_key_handoff;
        let share = |part: Duration| -> f64 {
            if total.is_zero() {
                0.0
            } else {
                100.0 * part.as_secs_f64() / total.as_secs_f64()
            }
        };
        fields.push(format!(
            "{}[workers_mean={:.1} peak={} membound={:.0}% compute={:.0}% input={:.0}% output={:.0}% budget={:.0}% handoff={:.1}%{}]",
            node.name,
            worker_sum[node.index] as f64 / samples.max(1) as f64,
            peak[node.index],
            100.0 * bound_samples[node.index] as f64 / samples.max(1) as f64,
            share(time.computing),
            share(time.waiting_for_input),
            share(time.blocked_on_output),
            share(time.blocked_on_budget),
            share(time.waiting_for_key_handoff),
            time.budgets
                .iter()
                .map(|(name, wait)| format!(" {name}={:.2}s", wait.as_secs_f64()))
                .collect::<String>(),
        ));
        if let Some(keys) = &node.keys {
            fields.push(format!(
                "keys[started={} ended={} moved={} bytes_max_mib={}]",
                keys.keys_started,
                keys.keys_ended,
                keys.keys_moved,
                keys.key_bytes_max / MIB
            ));
        }
    }
    match (failure, joined) {
        (None, Ok(())) => fields.push("result=ok".to_string()),
        (failure, joined) => fields.push(format!(
            "result=FAILED({} / {})",
            failure.unwrap_or_default(),
            joined.err().map(|error| error.to_string()).unwrap_or_default()
        )),
    }
    let ok = fields.last().is_some_and(|field| field == "result=ok");
    println!("{}", fields.join("\t"));
    if options.check && !(ok && within && heap_within && rss_within) {
        eprintln!(
            "check FAILED: result ok {ok}, charged peaks within budgets {within}, live heap within budgets + 15% {heap_within}, resident memory within budgets + 15% {rss_within}"
        );
        std::process::exit(1);
    }
}

/// The deliberate budget cycle: a holds blobs and waits for work, b the other way round.
fn deadlock() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let blobs = builder.budget("blobs", 100 * MIB);
    let work = builder.budget("work", 100 * MIB);
    builder.budget_deadlock_timeout(Duration::from_secs(2));
    let cycle = |name: &'static str, first: Budget, second: Budget, emit_first: bool| {
        inline_node(
            name,
            || -> Result<(), String> { Ok(()) },
            move |_state: &mut (), item: u64, ctx: &mut NodeContext<u64, String>| {
                let _first = first.reserve(60 * MIB).map_err(|error| error.to_string())?;
                if emit_first {
                    ctx.emit(item);
                }
                thread::sleep(Duration::from_millis(100));
                let _second = second.reserve(60 * MIB).map_err(|error| error.to_string())?;
                if !emit_first {
                    ctx.emit(item);
                }
                Ok(())
            },
        )
        .into_node_spec()
        .fixed_threads(1)
    };
    let input = builder.input();
    let mid = builder.add_node(input, cycle("a", blobs.clone(), work.clone(), true));
    let output = builder.add_node(mid, cycle("b", work, blobs, false));
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    pipefitter.sender().send(1).unwrap();
    let started = Instant::now();
    match pipefitter.join() {
        Err(PipefitterError::BudgetDeadlock { report }) => {
            println!(
                "deadlock diagnosed after {:.2} s (timeout 2 s)\n{report}",
                started.elapsed().as_secs_f64()
            );
        }
        other => println!("FAILED: expected a deadlock report, got {:?}", other.err()),
    }
}

/// Abort while 100 workers are blocked on a budget.
fn abort() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let budget = builder.budget("buffers", 100);
    let held = budget.reserve(100).unwrap();
    let blocked = Arc::new(AtomicU64::new(0));
    let work = {
        let budget = budget.clone();
        inline_node(
            "work",
            || -> Result<(), String> { Ok(()) },
            move |_state: &mut (), item: u64, ctx: &mut NodeContext<u64, String>| {
                if budget.reserve(50).is_ok() {
                    ctx.emit(item);
                }
                Ok(())
            },
        )
        .into_node_spec()
        .fixed_threads(100)
    };
    let input = builder.input();
    let output = builder.add_node(input, work);
    let pipefitter = Pipefitter::start(
        PipefitterConfig {
            global_worker_cap: Some(128),
            ..PipefitterConfig::default()
        },
        builder.finish(output),
    )
    .unwrap();
    for item in 0..100 {
        pipefitter.sender().send(item).unwrap();
    }
    while budget.snapshot().waiters < 100 {
        thread::sleep(Duration::from_millis(1));
    }
    blocked.store(budget.snapshot().waiters as u64, Ordering::Relaxed);
    let started = Instant::now();
    pipefitter.abort();
    let _ = pipefitter.join();
    let elapsed = started.elapsed();
    drop(held);
    println!(
        "abort with {} workers blocked on a budget returned in {:.1} ms (limit 200 ms): {}",
        blocked.load(Ordering::Relaxed),
        elapsed.as_secs_f64() * 1000.0,
        if elapsed < Duration::from_millis(200) {
            "ok"
        } else {
            "FAILED"
        }
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("run") => run(parse(&args[1..])),
        Some("deadlock") => deadlock(),
        Some("abort") => abort(),
        _ => {
            eprintln!("usage: large_items run [options] | deadlock | abort (see the file header)");
            std::process::exit(2);
        }
    }
}
