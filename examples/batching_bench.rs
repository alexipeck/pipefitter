//! What batching and fusing stages save on items that need almost no work.
//!
//! - `3 stages`     three nodes in a row, one `u64` per item
//! - `fused`        the same three steps in one node
//! - `Vec of 64`    three nodes, items sent 64 to a `Vec`
//! - `Vec of 1024`  three nodes, items sent 1,024 to a `Vec`
//!
//! ```bash
//! cargo run --release --example batching_bench
//! ```

use pipefitter::{IntoNodeSpec, NodeContext, NodeSpec, PipelineGraphBuilder, Pipefitter, PipefitterConfig, inline_node};
use std::thread;
use std::time::Instant;

const ITEMS: u64 = 2_000_000;

fn step(x: u64) -> u64 {
    x.wrapping_mul(3).wrapping_add(1)
}

fn one_step(name: String) -> NodeSpec<u64, u64, String> {
    inline_node(
        name,
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
            ctx.emit(step(x));
            Ok(())
        },
    )
    .into_node_spec()
}

fn items(fused: bool, workers: usize) -> f64 {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.fixed_mode();
    let mut link = builder.input();
    if fused {
        link = builder.add_node(
            link,
            inline_node(
                "fused",
                || -> Result<(), String> { Ok(()) },
                |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                    ctx.emit(step(step(step(x))));
                    Ok(())
                },
            )
            .fixed_threads(workers),
        );
    } else {
        for i in 0..3 {
            link = builder.add_node(link, one_step(format!("step{i}")).fixed_threads(workers));
        }
    }
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(link)).unwrap();
    let (sender, receiver) = (pipefitter.sender(), pipefitter.receiver());
    let started = Instant::now();
    let feeder = thread::spawn(move || {
        for x in 0..ITEMS {
            sender.send(x).unwrap();
        }
    });
    for _ in 0..ITEMS {
        std::hint::black_box(receiver.recv().unwrap());
    }
    let seconds = started.elapsed().as_secs_f64();
    feeder.join().unwrap();
    pipefitter.shutdown();
    pipefitter.join().unwrap();
    seconds * 1e9 / ITEMS as f64
}

fn batches(batch: u64, workers: usize) -> f64 {
    let mut builder = PipelineGraphBuilder::<Vec<u64>, String>::new();
    builder.fixed_mode();
    let mut link = builder.input();
    for i in 0..3 {
        link = builder.add_node(
            link,
            inline_node(
                format!("step{i}"),
                || -> Result<(), String> { Ok(()) },
                |_: &mut (), mut xs: Vec<u64>, ctx: &mut NodeContext<Vec<u64>, String>| {
                    for x in &mut xs {
                        *x = step(*x);
                    }
                    ctx.emit(xs);
                    Ok(())
                },
            )
            .fixed_threads(workers),
        );
    }
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(link)).unwrap();
    let (sender, receiver) = (pipefitter.sender(), pipefitter.receiver());
    let count = ITEMS / batch;
    let started = Instant::now();
    let feeder = thread::spawn(move || {
        for i in 0..count {
            sender.send((i * batch..(i + 1) * batch).collect()).unwrap();
        }
    });
    for _ in 0..count {
        std::hint::black_box(receiver.recv().unwrap());
    }
    let seconds = started.elapsed().as_secs_f64();
    feeder.join().unwrap();
    pipefitter.shutdown();
    pipefitter.join().unwrap();
    seconds * 1e9 / ITEMS as f64
}

fn median(run: impl Fn() -> f64) -> f64 {
    let mut runs: Vec<f64> = (0..5).map(|_| run()).collect();
    runs.sort_by(f64::total_cmp);
    runs[2]
}

fn main() {
    println!("median ns/item of 5 runs");
    println!("{:<8} {:>9} {:>7} {:>10} {:>12}", "workers", "3 stages", "fused", "Vec of 64", "Vec of 1024");
    for workers in [1, 4] {
        println!(
            "{workers:<8} {:>9.1} {:>7.1} {:>10.1} {:>12.1}",
            median(|| items(false, workers)),
            median(|| items(true, workers)),
            median(|| batches(64, workers)),
            median(|| batches(1024, workers)),
        );
    }
}
