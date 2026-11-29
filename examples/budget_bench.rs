//! Budget benchmark: a colourization-shaped graph under memory budgets.
//!
//! ```text
//! batches ─► admit  (reserves the batch's buffer, emits one job per frame)
//!         ─► decode (scalable, 20 ms CPU, a 25 MiB frame, frames budget, frame cache)
//!         ─► sample (scalable, 5 ms per frame-batch pair, emits a candidate chunk)
//!         ─► reduce (keyed by batch, fills the batch's buffer, emits at key end)
//! ```
//!
//! ```text
//! budget_bench run [--frames-mib N] [--candidates-mib N] [--unbounded]
//!                  [--batches N] [--overlap PERCENT] [--cache-mib N] [--fixed] [--series]
//! budget_bench deadlock        the deliberate budget cycle (MEM-8)
//! budget_bench abort           abort with 100 workers blocked on a budget
//! ```
//!
//! `run` prints one tab-separated line of `key=value` pairs. `--unbounded`
//! builds the same graph with no budgets, weights or reservations at all.

use piper::{
    Budget, BudgetError, Cache, Charge, KeyStep, KeyedNode, NodeContext, NodeScalingState,
    PipelineGraphBuilder, Piper, PiperConfig, PiperError, inline_node, keyed_node,
};
use piper::IntoNodeSpec;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const MIB: u64 = 1 << 20;
const FRAME_BYTES: usize = 25 * MIB as usize;
const CHUNK_BYTES: usize = 2 * MIB as usize;
const FRAMES_PER_BATCH: u64 = 10;
const DECODE_CPU: Duration = Duration::from_millis(20);
const SAMPLE_CPU: Duration = Duration::from_millis(5);

struct Ticket {
    batch: u64,
    /// The batch's buffer, reserved when the batch was admitted.
    reservation: Mutex<Option<Charge>>,
}

struct Job {
    ticket: Arc<Ticket>,
    frame: u64,
}

struct FrameJob {
    ticket: Arc<Ticket>,
    frame: Arc<Vec<u8>>,
}

struct Chunk {
    ticket: Arc<Ticket>,
    data: Vec<u8>,
}

struct Budgets {
    frames: Budget,
    candidates: Budget,
    buffers: Budget,
    chunks: Budget,
    cache: Cache<u64, Vec<u8>>,
}

/// Uses a processor until `until`.
fn spin_until(until: Instant) {
    let mut acc = 1u64;
    while Instant::now() < until {
        acc = std::hint::black_box(acc.wrapping_mul(0x9e37_79b1_85eb_ca87) ^ 3);
    }
}

fn decode_frame(frame: u64) -> Vec<u8> {
    let until = Instant::now() + DECODE_CPU;
    // Every page is written, so the frame is resident.
    let data = vec![(frame % 251) as u8 + 1; FRAME_BYTES];
    spin_until(until);
    data
}

struct Reduce;

struct BatchState {
    buffer: Vec<u8>,
    seen: u64,
    _reservation: Option<Charge>,
}

impl KeyedNode for Reduce {
    type Input = Chunk;
    type Output = (u64, u64);
    type Error = String;
    type Key = u64;
    type KeyState = BatchState;

    fn key(&self, input: &Chunk) -> u64 {
        input.ticket.batch
    }

    fn partition(&self, key: &u64) -> u64 {
        *key
    }

    fn start_key(&self, _key: &u64) -> Result<BatchState, String> {
        Ok(BatchState {
            buffer: Vec::with_capacity(CHUNK_BYTES * FRAMES_PER_BATCH as usize),
            seen: 0,
            _reservation: None,
        })
    }

    fn process(
        &self,
        _key: &u64,
        state: &mut BatchState,
        input: Chunk,
        _ctx: &mut NodeContext<(u64, u64), String>,
    ) -> Result<KeyStep, String> {
        if state.seen == 0 {
            state._reservation = input.ticket.reservation.lock().unwrap().take();
        }
        state.buffer.extend_from_slice(&input.data);
        state.seen += 1;
        Ok(if state.seen == FRAMES_PER_BATCH {
            KeyStep::End
        } else {
            KeyStep::Continue
        })
    }

    fn end_key(
        &self,
        key: u64,
        state: BatchState,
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

    fn state_bytes(&self, state: &BatchState) -> u64 {
        state.buffer.capacity() as u64
    }
}

struct Options {
    frames_mib: u64,
    candidates_mib: u64,
    unbounded: bool,
    batches: u64,
    overlap: u64,
    /// The frame cache's own ceiling; without it the cache may fill the
    /// frames budget.
    cache_mib: Option<u64>,
    /// Fixed worker counts (decode: one per core, sample: 4, reduce: 1)
    /// instead of flow scaling, to compare without the scaler's variation.
    fixed: bool,
    series: bool,
}

fn parse(args: &[String]) -> Options {
    let mut options = Options {
        frames_mib: 2048,
        candidates_mib: 2048,
        unbounded: false,
        batches: 300,
        overlap: 0,
        cache_mib: None,
        fixed: false,
        series: false,
    };
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut number = || -> u64 {
            args.next()
                .and_then(|value| value.parse().ok())
                .unwrap_or_else(|| panic!("{arg} needs a number"))
        };
        match arg.as_str() {
            "--frames-mib" => options.frames_mib = number(),
            "--candidates-mib" => options.candidates_mib = number(),
            "--batches" => options.batches = number(),
            "--overlap" => options.overlap = number(),
            "--cache-mib" => options.cache_mib = Some(number()),
            "--unbounded" => options.unbounded = true,
            "--fixed" => options.fixed = true,
            "--series" => options.series = true,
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
        let frames = builder.budget("frames", options.frames_mib * MIB);
        let candidates = builder.budget("candidates", options.candidates_mib * MIB);
        // Chunks in flight and batch buffers share `candidates`; each has a
        // part of its own, so buffers can never take the room chunks need.
        let chunk_part = (options.candidates_mib * MIB / 8).max(4 * CHUNK_BYTES as u64);
        let chunks = builder.budget_within(&candidates, "chunks", chunk_part);
        let buffers = builder.budget_within(
            &candidates,
            "buffers",
            (options.candidates_mib * MIB).saturating_sub(chunk_part),
        );
        let cache = Cache::with_limits(
            "frame-cache",
            &frames,
            0,
            options.cache_mib.map(|mib| mib * MIB).unwrap_or(u64::MAX),
        );
        builder.track_cache(&cache);
        Arc::new(Budgets {
            frames,
            candidates,
            buffers,
            chunks,
            cache,
        })
    });

    // Consecutive batches share `overlap` percent of their frames.
    let step = (FRAMES_PER_BATCH * (100 - options.overlap) / 100).max(1);
    let batch_bytes = CHUNK_BYTES as u64 * FRAMES_PER_BATCH;

    let admit = {
        let budgets = budgets.clone();
        inline_node(
            "admit",
            || -> Result<(), String> { Ok(()) },
            move |_state: &mut (), batch: u64, ctx: &mut NodeContext<Job, String>| {
                let reservation = match &budgets {
                    Some(budgets) => Some(
                        budgets
                            .buffers
                            .reserve(batch_bytes)
                            .map_err(|error| error.to_string())?,
                    ),
                    None => None,
                };
                let ticket = Arc::new(Ticket {
                    batch,
                    reservation: Mutex::new(reservation),
                });
                for index in 0..FRAMES_PER_BATCH {
                    ctx.emit(Job {
                        ticket: Arc::clone(&ticket),
                        frame: batch * step + index,
                    });
                }
                Ok(())
            },
        )
        .into_node_spec()
        .fixed_threads(1)
    };
    let admit = match &budgets {
        Some(budgets) => admit.requires(&budgets.buffers, batch_bytes),
        None => admit,
    };

    let decode = {
        let budgets = budgets.clone();
        inline_node(
            "decode",
            || -> Result<(), String> { Ok(()) },
            move |_state: &mut (), job: Job, ctx: &mut NodeContext<FrameJob, String>| {
                let frame = match &budgets {
                    Some(budgets) => budgets
                        .cache
                        // Charged before the frame is allocated.
                        .get_or_make(&job.frame, FRAME_BYTES as u64, || -> Result<_, BudgetError> {
                            Ok(decode_frame(job.frame))
                        })
                        .map_err(|error| error.to_string())?,
                    None => Arc::new(decode_frame(job.frame)),
                };
                ctx.emit(FrameJob {
                    ticket: job.ticket,
                    frame,
                });
                Ok(())
            },
        )
        .into_node_spec()
    };
    let decode = if fixed {
        decode.fixed_threads(cores)
    } else {
        decode.scalable_threads(1, cores)
    };
    let decode = match &budgets {
        Some(budgets) => decode.requires(&budgets.frames, FRAME_BYTES as u64),
        None => decode,
    };

    let sample = inline_node(
        "sample",
        || -> Result<(), String> { Ok(()) },
        |_state: &mut (), job: FrameJob, ctx: &mut NodeContext<Chunk, String>| {
            let until = Instant::now() + SAMPLE_CPU;
            let mut data = vec![0u8; CHUNK_BYTES];
            for (index, byte) in data.iter_mut().enumerate().step_by(64) {
                *byte = job.frame[(index * 11) % FRAME_BYTES];
            }
            spin_until(until);
            drop(job.frame);
            ctx.emit(Chunk {
                ticket: job.ticket,
                data,
            });
            Ok(())
        },
    )
    .into_node_spec();
    let sample = if fixed {
        sample.fixed_threads(4)
    } else {
        sample.scalable_threads(1, cores)
    };

    let input = builder.input();
    let jobs = builder.add_node(input, admit);
    builder.bounded_link(jobs, 4 * FRAMES_PER_BATCH as usize);
    let frames = builder.add_node(jobs, decode);
    builder.bounded_link(frames, 2 * cores);
    let chunks = builder.add_node(frames, sample);
    if let Some(budgets) = &budgets {
        builder.weigh_link(chunks, |chunk: &Chunk| chunk.data.capacity() as u64);
        builder.charge_link(chunks, &budgets.chunks);
        builder.max_item_bytes(chunks, CHUNK_BYTES as u64);
    } else {
        builder.bounded_link(chunks, 4 * cores);
    }
    let reduce = keyed_node("reduce", Reduce);
    let output = builder.add_node(
        chunks,
        if fixed {
            reduce.fixed_threads(1)
        } else {
            reduce.scalable_threads(1, 4)
        },
    );

    let piper = Arc::new(
        Piper::start(
            PiperConfig {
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
        let piper = Arc::clone(&piper);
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
                let snapshot = piper.get_telemetry();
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

    let started = Instant::now();
    let sender = piper.sender();
    let receiver = piper.receiver();
    let batches = options.batches;
    let feeder = thread::spawn(move || {
        for batch in 0..batches {
            if sender.send(batch).is_err() {
                break;
            }
        }
    });
    let mut received = 0u64;
    let mut checksum = 0u64;
    let mut failure = None;
    while received < batches {
        match receiver.recv() {
            Ok((batch, sum)) => {
                received += 1;
                checksum = checksum.wrapping_add(sum.wrapping_mul(batch + 1));
            }
            Err(error) => {
                failure = Some(error.to_string());
                break;
            }
        }
    }
    let wall = started.elapsed();
    let _ = feeder.join();
    // The snapshot is refreshed every sample interval.
    thread::sleep(Duration::from_millis(30));
    let snapshot = piper.get_telemetry();
    stop.store(true, Ordering::Release);
    let (peak, bound_samples, samples, peak_rss, worker_sum) = watch.join().unwrap();
    piper.shutdown();
    let joined = Arc::try_unwrap(piper)
        .ok()
        .expect("pipeline handle is not shared any more")
        .join();

    let frames_done = received * FRAMES_PER_BATCH;
    let mut fields = vec![
        format!(
            "mode={}",
            if options.unbounded {
                "unbounded".to_string()
            } else {
                format!("frames{}_candidates{}", options.frames_mib, options.candidates_mib)
            }
        ),
        format!("batches={received}/{batches}"),
        format!("overlap={}", options.overlap),
        format!("wall_s={:.3}", wall.as_secs_f64()),
        format!("frames_per_s={:.1}", frames_done as f64 / wall.as_secs_f64()),
        format!("checksum={checksum}"),
        format!("peak_rss_mib={}", peak_rss / MIB),
    ];
    let mut within = true;
    if let Some(budgets) = &budgets {
        for budget in [
            &budgets.frames,
            &budgets.candidates,
            &budgets.buffers,
            &budgets.chunks,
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
        let limit = (options.frames_mib + options.candidates_mib) * MIB;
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
    println!("{}", fields.join("\t"));
}

/// MEM-8: a holds frames and waits for candidates, b the other way round.
fn deadlock() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let frames = builder.budget("frames", 100 * MIB);
    let candidates = builder.budget("candidates", 100 * MIB);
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
    let mid = builder.add_node(input, cycle("a", frames.clone(), candidates.clone(), true));
    let output = builder.add_node(mid, cycle("b", candidates, frames, false));
    let piper = Piper::start(PiperConfig::default(), builder.finish(output)).unwrap();
    piper.sender().send(1).unwrap();
    let started = Instant::now();
    match piper.join() {
        Err(PiperError::BudgetDeadlock { report }) => {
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
    let piper = Piper::start(
        PiperConfig {
            global_worker_cap: Some(128),
            ..PiperConfig::default()
        },
        builder.finish(output),
    )
    .unwrap();
    for item in 0..100 {
        piper.sender().send(item).unwrap();
    }
    while budget.snapshot().waiters < 100 {
        thread::sleep(Duration::from_millis(1));
    }
    blocked.store(budget.snapshot().waiters as u64, Ordering::Relaxed);
    let started = Instant::now();
    piper.abort();
    let _ = piper.join();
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
            eprintln!("usage: budget_bench run [options] | deadlock | abort (see the file header)");
            std::process::exit(2);
        }
    }
}
