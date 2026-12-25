//! Large items under a memory budget.
//!
//! A loader makes 8 MiB buffers faster than a slow consumer can use them.
//! Without a bound, they pile up in the queue between the two. With a budget
//! charged on that link, the loader waits whenever the queued bytes would
//! pass the budget, and the scaler does not add loaders that could not get
//! memory anyway.
//!
//! The run is done twice, without and with the budget, and prints the heap's
//! peak for each (counted exactly by `pipefitter::testing::CountingAllocator`).
//!
//! ```bash
//! cargo run --release --example memory_budget
//! ```
//!
//! For a larger graph with reservations, a cache and a keyed stage, see
//! `examples/large_items.rs`.

use pipefitter::testing::{CountingAllocator, HeapWatch};
use pipefitter::{IntoNodeSpec, NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig, inline_node};
use std::time::{Duration, Instant};

#[global_allocator]
static HEAP: CountingAllocator = CountingAllocator::new();

const MIB: u64 = 1 << 20;
const ITEM: usize = 8 * MIB as usize;
const ITEMS: u64 = 60;

fn run(budget_mib: Option<u64>) -> Result<(), Box<dyn std::error::Error>> {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.flow_scaling();
    let budget = budget_mib.map(|mib| builder.budget("buffers", mib * MIB));

    let load = inline_node(
        "load",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), n: u64, ctx: &mut NodeContext<Vec<u8>, String>| {
            ctx.emit(vec![(n % 250) as u8 + 1; ITEM]);
            Ok(())
        },
    )
    .into_node_spec()
    .scalable_threads(1, 4);

    let consume = inline_node(
        "consume",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), buffer: Vec<u8>, ctx: &mut NodeContext<u64, String>| {
            std::thread::sleep(Duration::from_millis(5));
            ctx.emit(buffer.iter().step_by(4096).map(|b| *b as u64).sum());
            Ok(())
        },
    )
    .into_node_spec()
    .fixed_threads(1);

    let input = builder.input();
    let buffers = builder.add_node(input, load);
    if let Some(budget) = &budget {
        // Each item weighs its capacity in bytes and is charged to the budget
        // from when it is emitted until `consume` has processed it.
        builder.weigh_link(buffers, |buffer: &Vec<u8>| buffer.capacity() as u64);
        builder.charge_link(buffers, budget);
    }
    let output = builder.add_node(buffers, consume);

    let watch = HeapWatch::start();
    let started = Instant::now();
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output))?;
    let results = pipefitter.run_all(0..ITEMS)?;
    let report = watch.finish();
    println!(
        "{:<18} {} items in {:.2} s, heap peak {:>4} MiB{}",
        match budget_mib {
            Some(mib) => format!("budget {mib} MiB:"),
            None => "no budget:".to_string(),
        },
        results.len(),
        started.elapsed().as_secs_f64(),
        report.growth() as u64 / MIB,
        match &budget {
            Some(budget) => format!(", budget peak {} MiB", budget.peak() / MIB),
            None => String::new(),
        }
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run(None)?;
    run(Some(64))?;
    run(Some(32))?;
    Ok(())
}
