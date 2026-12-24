//! A feeder link against a standard (crossbeam or kanal) link, in the same
//! graph: `input -> produce -> middle -> consume -> output`, where `middle`
//! is the link under test. Both nodes have fixed worker counts, so the only
//! difference between rows is the middle link.
//!
//! On an M-series Mac (2 Dec 2026), medians of 5 runs, ns per item:
//!
//! ```text
//! topology work   standard   feeder
//! 1x1      0µs       160.1   5425.5   (34x slower)
//! 1x1      2µs      2325.2   3524.2   (1.5x)
//! 1x1     20µs     20412.4  20883.1   (1.02x)
//! 1x4      0µs       161.8   1429.7   (8.8x)
//! 1x4      2µs       572.1   1641.7   (2.9x)
//! 1x4     20µs      5367.3   6251.0   (1.16x)
//! ```
//!
//! ```bash
//! cargo run --release --features feeder --example feeder_bench
//! ```

use piper::{
    FeederLinkConfig, IntoNodeSpec, NodeContext, PipelineGraphBuilder, Piper, PiperConfig,
    inline_node,
};
use std::time::{Duration, Instant};

fn spin(nanos: u64) {
    if nanos == 0 {
        return;
    }
    let until = Instant::now() + Duration::from_nanos(nanos);
    while Instant::now() < until {
        std::hint::spin_loop();
    }
}

fn run(feeder: bool, producers: usize, consumers: usize, work_ns: u64, items: u64) -> f64 {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    let middle = builder.link();
    let produce = inline_node(
        "produce",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
            ctx.emit(x);
            Ok(())
        },
    )
    .into_node_spec()
    .fixed_threads(producers);
    let consume = inline_node(
        "consume",
        || -> Result<(), String> { Ok(()) },
        move |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
            spin(work_ns);
            ctx.emit(x);
            Ok(())
        },
    )
    .into_node_spec()
    .fixed_threads(consumers);
    builder.add_node_to(input, produce, middle);
    let output = builder.add_node(middle, consume);
    if feeder {
        builder.feeder_link(middle, FeederLinkConfig::default());
    }
    builder.fixed_mode();
    let piper = Piper::start(PiperConfig::default(), builder.finish(output)).unwrap();
    let started = Instant::now();
    let outputs = piper.run_all(0..items).unwrap();
    let elapsed = started.elapsed();
    if (outputs.len() as u64) < items {
        // Known bug (tests/feeder_no_loss.rs): a feeder link can lose items
        // at shutdown. Report it rather than time a run that did less work.
        println!("  lost {} of {items} items", items - outputs.len() as u64);
    }
    elapsed.as_nanos() as f64 / items as f64
}

fn main() {
    let runs: usize = std::env::var("FEEDER_BENCH_RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
    println!("{:<8} {:>6} {:>8} {:>12} {:>12} {:>8}", "topology", "work", "items", "standard ns", "feeder ns", "ratio");
    for (producers, consumers) in [(1, 1), (1, 4), (4, 4)] {
        for (work_ns, items) in [(0u64, 1_000_000u64), (2_000, 200_000), (20_000, 40_000)] {
            let mut standard = Vec::new();
            let mut feeder = Vec::new();
            // Alternate so drift in the machine's state hits both alike.
            for _ in 0..runs {
                standard.push(run(false, producers, consumers, work_ns, items));
                feeder.push(run(true, producers, consumers, work_ns, items));
            }
            let median = |v: &mut Vec<f64>| {
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                v[v.len() / 2]
            };
            let (s, f) = (median(&mut standard), median(&mut feeder));
            println!(
                "{:<8} {:>5}µs {:>8} {:>12.1} {:>12.1} {:>7.2}x",
                format!("{producers}x{consumers}"),
                work_ns / 1000,
                items,
                s,
                f,
                f / s
            );
        }
    }
}
