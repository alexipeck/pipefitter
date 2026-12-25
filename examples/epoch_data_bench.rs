//! Step data read through `ctx.epoch_data` against the workaround of putting
//! an `Arc` of it in every item (feature `epoch-data`).
//!
//! ```bash
//! cargo run --release --features epoch-data --example epoch_data_bench
//! ```

use pipefitter::{NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig, inline_node};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

struct Step {
    offset: u64,
}

const EPOCHS: u64 = 2_000;
const PER_EPOCH: u64 = 500;

fn with_epoch_data(workers: usize, by_ref: bool) -> f64 {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.enable_epochs().fixed_mode();
    let input = builder.input();
    let output = builder.add_node(
        input,
        inline_node(
            "apply",
            || -> Result<(), String> { Ok(()) },
            move |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                let offset = if by_ref {
                    ctx.epoch_data_ref::<Step>().ok_or("no data")?.offset
                } else {
                    ctx.epoch_data::<Step>().ok_or("no data")?.offset
                };
                ctx.emit(x + offset);
                Ok(())
            },
        )
        .fixed_threads(workers),
    );
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    let mut receiver = pipefitter.epoch_receiver();
    let started = Instant::now();
    let feeder = thread::spawn(move || {
        for epoch in 0..EPOCHS {
            sender.set_epoch_data(Step { offset: epoch }).unwrap();
            for x in 0..PER_EPOCH {
                sender.send(x).unwrap();
            }
            sender.close_epoch(epoch).unwrap();
        }
    });
    for _ in 0..EPOCHS {
        std::hint::black_box(receiver.recv_epoch().unwrap());
    }
    let seconds = started.elapsed().as_secs_f64();
    feeder.join().unwrap();
    pipefitter.shutdown();
    pipefitter.join().unwrap();
    seconds
}

fn with_arc_per_item(workers: usize) -> f64 {
    let mut builder = PipelineGraphBuilder::<(Arc<Step>, u64), String>::new();
    builder.enable_epochs().fixed_mode();
    let input = builder.input();
    let output = builder.add_node(
        input,
        inline_node(
            "apply",
            || -> Result<(), String> { Ok(()) },
            |_: &mut (), (step, x): (Arc<Step>, u64), ctx: &mut NodeContext<u64, String>| {
                ctx.emit(x + step.offset);
                Ok(())
            },
        )
        .fixed_threads(workers),
    );
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    let mut receiver = pipefitter.epoch_receiver();
    let started = Instant::now();
    let feeder = thread::spawn(move || {
        for epoch in 0..EPOCHS {
            let step = Arc::new(Step { offset: epoch });
            for x in 0..PER_EPOCH {
                sender.send((Arc::clone(&step), x)).unwrap();
            }
            sender.close_epoch(epoch).unwrap();
        }
    });
    for _ in 0..EPOCHS {
        std::hint::black_box(receiver.recv_epoch().unwrap());
    }
    let seconds = started.elapsed().as_secs_f64();
    feeder.join().unwrap();
    pipefitter.shutdown();
    pipefitter.join().unwrap();
    seconds
}

fn main() {
    let items = (EPOCHS * PER_EPOCH) as f64;
    println!(
        "median ns/item of 7 runs\n{:<8} {:>15} {:>11} {:>9}",
        "workers", "epoch_data_ref", "epoch_data", "Arc/item"
    );
    let median = |f: &dyn Fn() -> f64| {
        let mut runs: Vec<f64> = (0..7).map(|_| f() * 1e9 / items).collect();
        runs.sort_by(f64::total_cmp);
        runs[3]
    };
    for workers in [1, 4, 8] {
        let by_ref = median(&|| with_epoch_data(workers, true));
        let cloned = median(&|| with_epoch_data(workers, false));
        let per_item = median(&|| with_arc_per_item(workers));
        println!("{workers:<8} {by_ref:>15.1} {cloned:>11.1} {per_item:>9.1}");
    }
}
