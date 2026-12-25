//! A flowline link against a standard (crossbeam or kanal) link, in the same
//! graph: `input -> produce -> middle -> consume -> output`, where `middle`
//! is the link under test. Both nodes have fixed worker counts, so the only
//! difference between rows is the middle link.
//!
//! On a Linux laptop in ordinary use (25 Dec 2026), medians of 3 runs, ns per
//! item. Compare the two columns of a row; other rows and runs differ by more.
//!
//! ```text
//! topology work   standard   flowline
//! 1x1      0µs       365.9    271.6   (0.74x)
//! 1x1      2µs      2764.9   2452.3   (0.89x)
//! 1x1     20µs     21301.7  21041.3   (0.99x)
//! 1x4      0µs       290.0    267.8   (0.92x)
//! 1x4      2µs      1016.5    746.3   (0.73x)
//! 1x4     20µs      7719.3   5872.8   (0.76x)
//! 4x4      0µs       285.3    245.4   (0.86x)
//! 4x4      2µs      1642.6    826.5   (0.50x)
//! 4x4     20µs      5341.9   5324.0   (1.00x)
//! ```
//!
//! ```bash
//! cargo run --release --features flowline --example flowline_bench
//! ```

use pipefitter::{
    FlowlineLinkConfig, IntoNodeSpec, NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig,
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

fn run(flowline: bool, producers: usize, consumers: usize, work_ns: u64, items: u64) -> f64 {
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
    if flowline {
        builder.flowline_link(middle, FlowlineLinkConfig::default());
    }
    builder.fixed_mode();
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let started = Instant::now();
    let outputs = pipefitter.run_all(0..items).unwrap();
    let elapsed = started.elapsed();
    assert_eq!(outputs.len() as u64, items);
    elapsed.as_nanos() as f64 / items as f64
}

fn main() {
    let runs: usize = std::env::var("FLOWLINE_BENCH_RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
    println!("{:<8} {:>6} {:>8} {:>12} {:>12} {:>8}", "topology", "work", "items", "standard ns", "flowline ns", "ratio");
    for (producers, consumers) in [(1, 1), (1, 4), (4, 4)] {
        for (work_ns, items) in [(0u64, 1_000_000u64), (2_000, 200_000), (20_000, 40_000)] {
            let mut standard = Vec::new();
            let mut flowline = Vec::new();
            // Alternate so drift in the machine's state hits both alike.
            for _ in 0..runs {
                standard.push(run(false, producers, consumers, work_ns, items));
                flowline.push(run(true, producers, consumers, work_ns, items));
            }
            let median = |v: &mut Vec<f64>| {
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                v[v.len() / 2]
            };
            let (s, f) = (median(&mut standard), median(&mut flowline));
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
