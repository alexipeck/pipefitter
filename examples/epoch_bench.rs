//! Per-item overhead of Pipefitter, untagged and tagged (epoch mode).
//!
//! A 3-stage graph (`input -> s1 -> s2 -> s3 -> output`, each stage adds 1)
//! runs with 1 and with 8 workers per stage. For each case it reports
//! throughput (items per second, a sender thread streaming into the graph
//! while the main thread drains it) and the round trip (one item in, the same
//! item out, median and p99).
//!
//! ```bash
//! cargo run --release --example epoch_bench
//! ```

use pipefitter::{Node, NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig, node};
use std::time::{Duration, Instant};

struct AddOne;

impl Node for AddOne {
    type Input = u64;
    type Output = u64;
    type Error = String;
    type State = ();

    fn init(&self) -> Result<(), String> {
        Ok(())
    }

    fn process(&self, _: &mut (), input: u64, ctx: &mut NodeContext<u64, String>) -> Result<(), String> {
        ctx.emit(input + 1);
        Ok(())
    }
}

fn config() -> PipefitterConfig {
    PipefitterConfig {
        sample_interval: Duration::from_millis(10),
        poll_interval: Duration::from_millis(10),
        global_worker_cap: Some(64),
        csv_telemetry: None,
    }
}

fn start(workers: usize, tagged: bool, fixed_mode: bool) -> Pipefitter<u64, u64, String> {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    if tagged {
        builder.enable_epochs();
    }
    if fixed_mode {
        builder.fixed_mode();
    }
    let input = builder.input();
    let s1 = builder.add_node(input, node("s1", AddOne).fixed_threads(workers));
    let s2 = builder.add_node(s1, node("s2", AddOne).fixed_threads(workers));
    let s3 = builder.add_node(s2, node("s3", AddOne).fixed_threads(workers));
    Pipefitter::start(config(), builder.finish(s3)).expect("start")
}

const ITEMS: u64 = 1_000_000;
const EPOCH_ITEMS: u64 = 1_000;
const ROUND_TRIPS: usize = 20_000;

fn throughput_untagged(workers: usize, fixed_mode: bool) -> f64 {
    let pipefitter = start(workers, false, fixed_mode);
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    let started = Instant::now();
    let feeder = std::thread::spawn(move || {
        for i in 0..ITEMS {
            sender.send(i).unwrap();
        }
    });
    for _ in 0..ITEMS {
        receiver.recv().unwrap();
    }
    let elapsed = started.elapsed();
    feeder.join().unwrap();
    pipefitter.join().unwrap();
    ITEMS as f64 / elapsed.as_secs_f64()
}

fn throughput_tagged(workers: usize, fixed_mode: bool) -> f64 {
    let pipefitter = start(workers, true, fixed_mode);
    let mut sender = pipefitter.epoch_sender().unwrap();
    let mut receiver = pipefitter.epoch_receiver();
    let started = Instant::now();
    let feeder = std::thread::spawn(move || {
        for epoch in 0..ITEMS / EPOCH_ITEMS {
            for i in 0..EPOCH_ITEMS {
                sender.send(i).unwrap();
            }
            sender.close_epoch(epoch).unwrap();
        }
    });
    let mut received = 0;
    while received < ITEMS {
        let (_, items) = receiver.recv_epoch().unwrap();
        received += items.len() as u64;
    }
    let elapsed = started.elapsed();
    feeder.join().unwrap();
    pipefitter.join().unwrap();
    ITEMS as f64 / elapsed.as_secs_f64()
}

fn percentile(samples: &mut [Duration], p: f64) -> Duration {
    samples.sort_unstable();
    samples[((samples.len() - 1) as f64 * p) as usize]
}

fn round_trip_untagged(workers: usize, fixed_mode: bool) -> (Duration, Duration) {
    let pipefitter = start(workers, false, fixed_mode);
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    let mut samples = Vec::with_capacity(ROUND_TRIPS);
    for i in 0..ROUND_TRIPS as u64 {
        let started = Instant::now();
        sender.send(i).unwrap();
        receiver.recv().unwrap();
        samples.push(started.elapsed());
    }
    pipefitter.join().unwrap();
    (percentile(&mut samples, 0.5), percentile(&mut samples, 0.99))
}

/// One tagged item per epoch: send, close the epoch, wait for the released epoch.
fn round_trip_tagged(workers: usize, fixed_mode: bool) -> (Duration, Duration) {
    let pipefitter = start(workers, true, fixed_mode);
    let mut sender = pipefitter.epoch_sender().unwrap();
    let mut receiver = pipefitter.epoch_receiver();
    let mut samples = Vec::with_capacity(ROUND_TRIPS);
    for epoch in 0..ROUND_TRIPS as u64 {
        let started = Instant::now();
        sender.send(epoch).unwrap();
        sender.close_epoch(epoch).unwrap();
        receiver.recv_epoch().unwrap();
        samples.push(started.elapsed());
    }
    pipefitter.join().unwrap();
    (percentile(&mut samples, 0.5), percentile(&mut samples, 0.99))
}

fn main() {
    println!("3 stages, AddOne; {ITEMS} items for throughput ({EPOCH_ITEMS} per epoch when tagged), {ROUND_TRIPS} round trips");
    println!("{:<8} {:<9} {:<11} {:>14} {:>12} {:>12}", "workers", "items", "supervisor", "items/s", "rt p50 us", "rt p99 us");
    for fixed_mode in [false, true] {
        for workers in [1, 8] {
            for tagged in [false, true] {
                let rate = if tagged {
                    throughput_tagged(workers, fixed_mode)
                } else {
                    throughput_untagged(workers, fixed_mode)
                };
                let (p50, p99) = if tagged {
                    round_trip_tagged(workers, fixed_mode)
                } else {
                    round_trip_untagged(workers, fixed_mode)
                };
                println!(
                    "{:<8} {:<9} {:<11} {:>14.0} {:>12.1} {:>12.1}",
                    workers,
                    if tagged { "tagged" } else { "untagged" },
                    if fixed_mode { "fixed" } else { "sampling" },
                    rate,
                    p50.as_secs_f64() * 1e6,
                    p99.as_secs_f64() * 1e6,
                );
            }
        }
    }
}
