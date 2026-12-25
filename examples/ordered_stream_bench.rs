//! Ways to get a stream out in the order it went in, compared on a scaled
//! stage with uneven work (one item in five takes 8x longer).
//!
//! - `unordered`     plain sender and receiver, no order
//! - `user reorder`  send `(seq, x)`, hold results until `seq` is next
//! - `epoch/item`    epoch mode, one epoch per item
//! - `epoch/64`      epoch mode, 64 items per epoch
//!
//! ```bash
//! cargo run --release --example ordered_stream_bench
//! ```

use pipefitter::{EpochEvent, NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig, inline_node};
use std::collections::BTreeMap;
use std::thread;
use std::time::{Duration, Instant};

const WORKERS: usize = 8;

fn spin(nanos: u64) {
    let until = Instant::now() + Duration::from_nanos(nanos);
    while Instant::now() < until {
        std::hint::spin_loop();
    }
}

/// Mean work per item is `unit * 2.4`.
fn work(x: u64, unit: u64) -> u64 {
    spin(if x % 5 == 0 { unit * 8 } else { unit });
    x
}

/// Returns ns per item and the most results the reorder buffer held.
fn plain(items: u64, unit: u64, reorder: bool) -> (f64, usize) {
    let mut builder = PipelineGraphBuilder::<(u64, u64), String>::new();
    builder.fixed_mode();
    let input = builder.input();
    let output = builder.add_node(
        input,
        inline_node(
            "work",
            || -> Result<(), String> { Ok(()) },
            move |_: &mut (), (seq, x): (u64, u64), ctx: &mut NodeContext<(u64, u64), String>| {
                ctx.emit((seq, work(x, unit)));
                Ok(())
            },
        )
        .fixed_threads(WORKERS),
    );
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    let started = Instant::now();
    let feeder = thread::spawn(move || {
        for x in 0..items {
            sender.send((x, x)).unwrap();
        }
    });
    let (mut next, mut held, mut most) = (0, BTreeMap::new(), 0);
    for _ in 0..items {
        let (seq, y) = receiver.recv().unwrap();
        if reorder {
            held.insert(seq, y);
            most = most.max(held.len());
            while let Some(y) = held.remove(&next) {
                std::hint::black_box(y);
                next += 1;
            }
        }
    }
    let seconds = started.elapsed().as_secs_f64();
    feeder.join().unwrap();
    pipefitter.shutdown();
    pipefitter.join().unwrap();
    (seconds * 1e9 / items as f64, most)
}

fn epochs(items: u64, unit: u64, per_epoch: u64) -> f64 {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.fixed_mode().enable_epochs().epoch_window(256);
    let input = builder.input();
    let output = builder.add_node(
        input,
        inline_node(
            "work",
            || -> Result<(), String> { Ok(()) },
            move |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                ctx.emit(work(x, unit));
                Ok(())
            },
        )
        .fixed_threads(WORKERS),
    );
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    let mut receiver = pipefitter.epoch_receiver();
    let started = Instant::now();
    let feeder = thread::spawn(move || {
        let mut epoch = 0;
        for x in 0..items {
            sender.send(x).unwrap();
            if (x + 1) % per_epoch == 0 || x + 1 == items {
                sender.close_epoch(epoch).unwrap();
                epoch += 1;
            }
        }
    });
    let mut seen = 0;
    while seen < items {
        if let EpochEvent::Item { value, .. } = receiver.recv().unwrap() {
            std::hint::black_box(value);
            seen += 1;
        }
    }
    let seconds = started.elapsed().as_secs_f64();
    feeder.join().unwrap();
    pipefitter.shutdown();
    pipefitter.join().unwrap();
    seconds * 1e9 / items as f64
}

fn median(mut runs: Vec<f64>) -> f64 {
    runs.sort_by(f64::total_cmp);
    runs[runs.len() / 2]
}

fn main() {
    const RUNS: usize = 7;
    println!("{WORKERS} workers, median ns/item of {RUNS} runs");
    println!(
        "{:>10} {:>10} {:>13} {:>9} {:>11} {:>9}",
        "mean work", "unordered", "user reorder", "most held", "epoch/item", "epoch/64"
    );
    for (unit, items) in [(1_000u64, 100_000u64), (10_000, 20_000)] {
        let unordered = median((0..RUNS).map(|_| plain(items, unit, false).0).collect());
        let mut most = 0;
        let reorder = median(
            (0..RUNS)
                .map(|_| {
                    let (ns, held) = plain(items, unit, true);
                    most = most.max(held);
                    ns
                })
                .collect(),
        );
        let per_item = median((0..RUNS).map(|_| epochs(items, unit, 1)).collect());
        let per_64 = median((0..RUNS).map(|_| epochs(items, unit, 64)).collect());
        println!(
            "{:>8.1}us {unordered:>10.0} {reorder:>13.0} {most:>9} {per_item:>11.0} {per_64:>9.0}",
            unit as f64 * 2.4 / 1_000.0
        );
    }
}
