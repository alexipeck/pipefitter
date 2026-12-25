//! Where does the per-item time go on an unbatched link?
//!
//! The first rows rebuild, one piece at a time, what a link hop used to cost
//! before the link path was reworked, so the difference between two adjacent
//! rows is that piece's cost. The last row is the real thing as it is now.
//!
//! - `raw`      crossbeam-channel itself, `u64` payload (needs `channel-crossbeam`)
//! - `wrapper`  `pipefitter::channel` with the selected backend, `u64` payload
//! - `raw64`, `wrapper64`  the same two with a 64-byte payload, the size of a
//!              link message
//! - `boxed`    payload is a `Box<dyn Any + Send>`, downcast on receipt
//!              (links now carry an inline `Message` instead)
//! - `timeout`  receive with `recv_timeout(10ms)` instead of `recv`
//! - `stats`    plus arrivals/drains counters shared by every endpoint
//!              (each endpoint now has its own, on its own cache line)
//! - `worker`   plus two clock reads per item on each side of the receive
//!              (workers now read the clock once per run of queued items)
//! - `pipefitter`    a real one-stage Pipefitter graph (two links, so two hops per item)
//!
//! Topologies are producers x consumers. `saturated` streams items as fast as
//! possible; `ping-pong` sends one item and waits for it to come back, so the
//! consumer is always asleep when the item arrives (the wake-up path).
//!
//! ```bash
//! cargo run --release --example channel_bench
//! CHANNEL_BENCH_ITEMS=4000000 CHANNEL_BENCH_RUNS=7 cargo run --release --example channel_bench
//! ```

use pipefitter::{Node, NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig, channel, node};
use std::any::Any;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

type Message = Box<dyn Any + Send>;
type Producer = Box<dyn FnOnce(u64) + Send>;
type Consumer = Box<dyn FnOnce() -> u64 + Send>;

const POLL: Duration = Duration::from_millis(10);

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

#[derive(Default)]
struct LinkStats {
    arrivals: AtomicU64,
    drains: AtomicU64,
}

#[derive(Default)]
struct WorkerStats {
    wait_nanos: AtomicU64,
    process_nanos: AtomicU64,
    processed_items: AtomicU64,
}

/// Runs `producers` and `consumers` to completion, returns seconds elapsed.
fn run(items: u64, producers: Vec<Producer>, consumers: Vec<Consumer>) -> f64 {
    let per_producer = items / producers.len() as u64;
    let expected = per_producer * producers.len() as u64;
    let started = Instant::now();
    let consumer_handles: Vec<_> = consumers.into_iter().map(thread::spawn).collect();
    let producer_handles: Vec<_> = producers
        .into_iter()
        .map(|p| thread::spawn(move || p(per_producer)))
        .collect();
    for handle in producer_handles {
        handle.join().unwrap();
    }
    let received: u64 = consumer_handles.into_iter().map(|h| h.join().unwrap()).sum();
    let elapsed = started.elapsed().as_secs_f64();
    assert_eq!(received, expected, "items lost or duplicated");
    elapsed
}

#[cfg(feature = "channel-crossbeam")]
fn layer_raw<const N: usize>(p: usize, c: usize) -> (Vec<Producer>, Vec<Consumer>) {
    let (tx, rx) = crossbeam_channel::unbounded::<[u64; N]>();
    let producers = (0..p)
        .map(|_| {
            let tx = tx.clone();
            Box::new(move |n: u64| {
                for i in 0..n {
                    tx.send([i; N]).unwrap();
                }
            }) as Producer
        })
        .collect();
    let consumers = (0..c)
        .map(|_| {
            let rx = rx.clone();
            Box::new(move || {
                let mut count = 0u64;
                while let Ok(v) = rx.recv() {
                    std::hint::black_box(v);
                    count += 1;
                }
                count
            }) as Consumer
        })
        .collect();
    (producers, consumers)
}

fn layer_wrapper<const N: usize>(p: usize, c: usize) -> (Vec<Producer>, Vec<Consumer>) {
    let (tx, rx) = channel::unbounded::<[u64; N]>();
    let producers = (0..p)
        .map(|_| {
            let tx = tx.clone();
            Box::new(move |n: u64| {
                for i in 0..n {
                    tx.send([i; N]).unwrap();
                }
            }) as Producer
        })
        .collect();
    let consumers = (0..c)
        .map(|_| {
            let rx = rx.clone();
            Box::new(move || {
                let mut count = 0u64;
                while let Ok(v) = rx.recv() {
                    std::hint::black_box(v);
                    count += 1;
                }
                count
            }) as Consumer
        })
        .collect();
    (producers, consumers)
}

#[derive(Clone, Copy, PartialEq)]
enum Boxed {
    Recv,
    Timeout,
    Stats,
    Worker,
}

fn layer_boxed(p: usize, c: usize, mode: Boxed) -> (Vec<Producer>, Vec<Consumer>) {
    let (tx, rx) = channel::unbounded::<Message>();
    let link = Arc::new(LinkStats::default());
    let abort = Arc::new(AtomicBool::new(false));
    let producers = (0..p)
        .map(|_| {
            let tx = tx.clone();
            let link = Arc::clone(&link);
            Box::new(move |n: u64| {
                for i in 0..n {
                    tx.send(Box::new(i)).unwrap();
                    if mode == Boxed::Stats || mode == Boxed::Worker {
                        link.arrivals.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }) as Producer
        })
        .collect();
    let consumers = (0..c)
        .map(|_| {
            let rx = rx.clone();
            let link = Arc::clone(&link);
            let abort = Arc::clone(&abort);
            Box::new(move || {
                let stats = WorkerStats::default();
                let mut count = 0u64;
                loop {
                    if mode == Boxed::Worker && abort.load(Ordering::Acquire) {
                        break;
                    }
                    let wait_started = (mode == Boxed::Worker).then(Instant::now);
                    let message = if mode == Boxed::Recv {
                        match rx.recv() {
                            Ok(message) => message,
                            Err(_) => break,
                        }
                    } else {
                        match rx.recv_timeout(POLL) {
                            Ok(message) => message,
                            Err(channel::RecvTimeoutError::Timeout) => continue,
                            Err(channel::RecvTimeoutError::Closed) => break,
                        }
                    };
                    if let Some(wait_started) = wait_started {
                        stats
                            .wait_nanos
                            .fetch_add(wait_started.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    if mode == Boxed::Stats || mode == Boxed::Worker {
                        link.drains.fetch_add(1, Ordering::Relaxed);
                    }
                    let process_started = (mode == Boxed::Worker).then(Instant::now);
                    let value = *message.downcast::<u64>().unwrap();
                    std::hint::black_box(value);
                    if let Some(process_started) = process_started {
                        stats.process_nanos.fetch_add(
                            process_started.elapsed().as_nanos() as u64,
                            Ordering::Relaxed,
                        );
                        stats.processed_items.fetch_add(1, Ordering::Relaxed);
                    }
                    count += 1;
                }
                count
            }) as Consumer
        })
        .collect();
    (producers, consumers)
}

struct Forward;

impl Node for Forward {
    type Input = u64;
    type Output = u64;
    type Error = String;
    type State = ();

    fn init(&self) -> Result<(), String> {
        Ok(())
    }

    fn process(&self, _: &mut (), input: u64, ctx: &mut NodeContext<u64, String>) -> Result<(), String> {
        ctx.emit(input);
        Ok(())
    }
}

fn start_pipefitter(workers: usize) -> Pipefitter<u64, u64, String> {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.fixed_mode();
    let input = builder.input();
    let stage = builder.add_node(input, node("forward", Forward).fixed_threads(workers));
    Pipefitter::start(
        PipefitterConfig {
            sample_interval: POLL,
            poll_interval: POLL,
            global_worker_cap: Some(64),
            csv_telemetry: None,
        },
        builder.finish(stage),
    )
    .expect("start")
}

/// `p` sender threads, `c` stage workers, one drain thread. Seconds elapsed.
fn run_pipefitter(items: u64, p: usize, c: usize) -> f64 {
    let pipefitter = start_pipefitter(c);
    let receiver = pipefitter.receiver();
    let per_producer = items / p as u64;
    let expected = per_producer * p as u64;
    let started = Instant::now();
    let handles: Vec<_> = (0..p)
        .map(|_| {
            let sender = pipefitter.sender();
            thread::spawn(move || {
                for i in 0..per_producer {
                    sender.send(i).unwrap();
                }
            })
        })
        .collect();
    for _ in 0..expected {
        receiver.recv().unwrap();
    }
    let elapsed = started.elapsed().as_secs_f64();
    for handle in handles {
        handle.join().unwrap();
    }
    pipefitter.join().unwrap();
    elapsed
}

fn summarize(mut samples: Vec<f64>) -> (f64, f64, f64) {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (samples[samples.len() / 2], samples[0], samples[samples.len() - 1])
}

fn report(layer: &str, topology: &str, items: u64, seconds: Vec<f64>) {
    let per_item: Vec<f64> = seconds.iter().map(|s| s * 1e9 / items as f64).collect();
    let (median, min, max) = summarize(per_item);
    println!(
        "{layer:<9} {topology:<6} {median:>9.1} {min:>9.1} {max:>9.1} {:>10.2}",
        1e3 / median
    );
}

fn percentile(samples: &mut [Duration], p: f64) -> f64 {
    samples.sort_unstable();
    samples[((samples.len() - 1) as f64 * p) as usize].as_secs_f64() * 1e9
}

/// One 64-byte item out and back through two channels built by `make`.
fn ping_pong<S, R>(round_trips: usize, make: fn() -> (S, R)) -> (f64, f64)
where
    S: Fn([u64; 8]) + Send + 'static,
    R: Fn() -> Option<[u64; 8]> + Send + 'static,
{
    let (send, echo_recv) = make();
    let (echo_send, recv) = make();
    let echo = thread::spawn(move || {
        while let Some(message) = echo_recv() {
            echo_send(message);
        }
    });
    let mut samples = Vec::with_capacity(round_trips);
    for i in 0..round_trips as u64 {
        let started = Instant::now();
        send([i; 8]);
        std::hint::black_box(recv().unwrap());
        samples.push(started.elapsed());
    }
    drop(send);
    echo.join().unwrap();
    (percentile(&mut samples, 0.5), percentile(&mut samples, 0.99))
}

#[cfg(feature = "channel-crossbeam")]
fn raw_pair() -> (impl Fn([u64; 8]) + Send, impl Fn() -> Option<[u64; 8]> + Send) {
    let (tx, rx) = crossbeam_channel::unbounded::<[u64; 8]>();
    (move |m| tx.send(m).unwrap(), move || rx.recv().ok())
}

fn wrapper_pair() -> (impl Fn([u64; 8]) + Send, impl Fn() -> Option<[u64; 8]> + Send) {
    let (tx, rx) = channel::unbounded::<[u64; 8]>();
    (move |m| tx.send(m).unwrap(), move || rx.recv().ok())
}

fn ping_pong_pipefitter(round_trips: usize) -> (f64, f64) {
    let pipefitter = start_pipefitter(1);
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    let mut samples = Vec::with_capacity(round_trips);
    for i in 0..round_trips as u64 {
        let started = Instant::now();
        sender.send(i).unwrap();
        std::hint::black_box(receiver.recv().unwrap());
        samples.push(started.elapsed());
    }
    drop(sender);
    pipefitter.join().unwrap();
    (percentile(&mut samples, 0.5), percentile(&mut samples, 0.99))
}

fn main() {
    let items = env_u64("CHANNEL_BENCH_ITEMS", 2_000_000);
    let runs = env_u64("CHANNEL_BENCH_RUNS", 5) as usize;
    let round_trips = env_u64("CHANNEL_BENCH_ROUND_TRIPS", 20_000) as usize;
    let backend = if cfg!(feature = "channel-kanal") {
        "kanal"
    } else {
        "crossbeam"
    };

    println!("backend: {backend}; saturated: {items} items, {runs} runs, wall ns per item");
    println!(
        "{:<10} {:<6} {:>9} {:>9} {:>9} {:>10}",
        "layer", "PxC", "median", "min", "max", "M items/s"
    );
    for (p, c) in [(1, 1), (4, 1), (1, 4), (4, 4)] {
        let topology = format!("{p}x{c}");
        #[cfg(feature = "channel-crossbeam")]
        report(
            "raw",
            &topology,
            items,
            (0..runs)
                .map(|_| {
                    let (producers, consumers) = layer_raw::<1>(p, c);
                    run(items, producers, consumers)
                })
                .collect(),
        );
        report(
            "wrapper",
            &topology,
            items,
            (0..runs)
                .map(|_| {
                    let (producers, consumers) = layer_wrapper::<1>(p, c);
                    run(items, producers, consumers)
                })
                .collect(),
        );
        #[cfg(feature = "channel-crossbeam")]
        report(
            "raw64",
            &topology,
            items,
            (0..runs)
                .map(|_| {
                    let (producers, consumers) = layer_raw::<8>(p, c);
                    run(items, producers, consumers)
                })
                .collect(),
        );
        report(
            "wrapper64",
            &topology,
            items,
            (0..runs)
                .map(|_| {
                    let (producers, consumers) = layer_wrapper::<8>(p, c);
                    run(items, producers, consumers)
                })
                .collect(),
        );
        for (name, mode) in [
            ("boxed", Boxed::Recv),
            ("timeout", Boxed::Timeout),
            ("stats", Boxed::Stats),
            ("worker", Boxed::Worker),
        ] {
            report(
                name,
                &topology,
                items,
                (0..runs)
                    .map(|_| {
                        let (producers, consumers) = layer_boxed(p, c, mode);
                        run(items, producers, consumers)
                    })
                    .collect(),
            );
        }
        report(
            "pipefitter",
            &topology,
            items,
            (0..runs).map(|_| run_pipefitter(items, p, c)).collect(),
        );
        println!();
    }

    println!("ping-pong: {round_trips} round trips, ns per round trip (two hops)");
    println!("{:<10} {:>10} {:>10}", "layer", "p50", "p99");
    #[cfg(feature = "channel-crossbeam")]
    {
        let (p50, p99) = ping_pong(round_trips, raw_pair);
        println!("{:<10} {p50:>10.0} {p99:>10.0}", "raw64");
    }
    let (p50, p99) = ping_pong(round_trips, wrapper_pair);
    println!("{:<10} {p50:>10.0} {p99:>10.0}", "wrapper64");
    let (p50, p99) = ping_pong_pipefitter(round_trips);
    println!("{:<10} {p50:>10.0} {p99:>10.0}", "pipefitter");
}
