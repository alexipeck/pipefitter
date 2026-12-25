//! The shortest useful Pipefitter programs.
//!
//! 1. `parallel_map`: a function over many items, in parallel, results in
//!    input order.
//! 2. A two-stage pipeline whose worker counts follow the work, fed and
//!    drained with `run_all`.
//! 3. What the pipeline did, from its telemetry.
//!
//! ```bash
//! cargo run --release --example quickstart
//! ```

use pipefitter::{IntoNodeSpec, NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig, inline_node};
use std::time::{Duration, Instant};

/// Something that takes a while: here, spinning for `micros`.
fn busy(micros: u64) -> u64 {
    let until = Instant::now() + Duration::from_micros(micros);
    let mut x = 1u64;
    while Instant::now() < until {
        x = std::hint::black_box(x.wrapping_mul(6364136223846793005).wrapping_add(1));
    }
    x
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. A parallel map. Up to 8 threads; results come back in input order.
    let started = Instant::now();
    let lengths = pipefitter::parallel_map(0..2_000u64, 8, |n| {
        busy(200);
        Ok::<_, String>(n * n)
    })?;
    println!(
        "parallel_map: {} results in {:.2} s, last = {}",
        lengths.len(),
        started.elapsed().as_secs_f64(),
        lengths.last().unwrap()
    );

    // 2. A pipeline: parse (cheap) -> score (expensive).
    let mut builder = PipelineGraphBuilder::<String, String>::new();
    // Flow scaling sizes every node from its measured cost; no tuning.
    builder.flow_scaling();

    let parse = inline_node(
        "parse",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), line: String, ctx: &mut NodeContext<u64, String>| {
            let value = line.trim().parse::<u64>().map_err(|e| format!("{line:?}: {e}"))?;
            ctx.emit(value);
            Ok(())
        },
    )
    .into_node_spec()
    .scalable_threads(1, 2);

    let score = inline_node(
        "score",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), value: u64, ctx: &mut NodeContext<(u64, u64), String>| {
            ctx.emit((value, busy(500) % 1000));
            Ok(())
        },
    )
    .into_node_spec()
    .scalable_threads(1, 16);

    let input = builder.input();
    let parsed = builder.add_node(input, parse);
    let output = builder.add_node(parsed, score);

    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output))?;
    let lines = (0..4_000).map(|n| format!("{n}\n"));
    let started = Instant::now();
    // Sends every line, waits for the pipeline to drain, returns every output.
    let scored = pipefitter.run_all(lines)?;
    println!(
        "pipeline: {} items scored in {:.2} s",
        scored.len(),
        started.elapsed().as_secs_f64()
    );

    // 3. The expensive stage again, fed by hand this time, so its telemetry
    //    can be read while it runs.
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.flow_scaling();
    let score = inline_node(
        "score",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), value: u64, ctx: &mut NodeContext<u64, String>| {
            ctx.emit(busy(500) ^ value);
            Ok(())
        },
    )
    .into_node_spec()
    .scalable_threads(1, 16);
    let input = builder.input();
    let output = builder.add_node(input, score);
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output))?;
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    let feeder = std::thread::spawn(move || {
        for n in 0..6_000u64 {
            sender.send(n).ok();
        }
    });
    let mut received = 0;
    let mut most_workers = 0;
    while received < 6_000 {
        receiver.recv()?;
        received += 1;
        if received % 500 == 0 {
            let snapshot = pipefitter.get_telemetry();
            if let Some(node) = snapshot.node("score") {
                most_workers = most_workers.max(node.active_threads);
                println!(
                    "  {received:>5} done: score has {:>2} workers, {:>4} queued, busy {:.0}%",
                    node.active_threads,
                    snapshot.links[node.input_link].len,
                    100.0 * node.busy_ratio
                );
            }
        }
    }
    feeder.join().unwrap();
    pipefitter.shutdown();
    pipefitter.join()?;
    println!("score grew to {most_workers} workers while there was work queued");
    Ok(())
}
