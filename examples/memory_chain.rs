//! A chain of stages that handle large items, kept under a memory cap.
//!
//! ```text
//! ids ─► decode (makes a 4 MiB buffer) ─► filter (4 MiB in, 4 MiB out) ─► reduce (a checksum)
//! ```
//!
//! `filter` holds its input buffer while it makes its output buffer, so it
//! needs room for both. That makes a chain harder to bound than the single
//! charged link of `examples/memory_budget.rs`. Here 200 items go through
//! under a cap of 64 MiB for the buffers of both links.
//!
//! ```bash
//! cargo run --release --example memory_chain -- links         # the default
//! cargo run --release --example memory_chain -- charge-first
//! cargo run --release --example memory_chain -- unbounded
//! cargo run --release --example memory_chain -- too-small
//! ```
//!
//! - `links`: each buffer link is weighed and charged to a budget of its own
//!   (36 + 28 MiB). The rule that makes this hold is in `start`.
//! - `charge-first`: plain links. Each stage charges its budget inside
//!   `process` before it allocates, and the charge travels in the item.
//! - `unbounded`: the same graph with no budgets (heap peak 600 to 750 MiB).
//! - `too-small`: budgets smaller than one item; the pipeline refuses to start.
//!
//! Every run is compared with a single-threaded reference. `links` and
//! `charge-first` also check that the live heap, counted by
//! `pipefitter::testing::CountingAllocator`, stayed within the budgets plus one
//! item. A failed check exits with status 1. `links` prints about this:
//!
//! ```text
//! links: 200 items in 0.33 s (613 items/s), same as reference: true
//!   heap peak 64.3 MiB, limit 68 MiB: ok
//!   budget decoded: peak 36 of 36 MiB        (and `filtered`: 28 of 28)
//!   node filter: 7.4 workers (mean), 0.22 s blocked on budgets   (one per node)
//! ```

use pipefitter::testing::{CountingAllocator, HeapWatch};
use pipefitter::{Budget, Charge, NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig};
use pipefitter::{RecvOutputError, inline_node};
use std::process::ExitCode;
use std::time::{Duration, Instant};

// Counts the heap itself, so the check also sees what was never charged.
#[global_allocator]
static HEAP: CountingAllocator = CountingAllocator::new();

const MIB: u64 = 1 << 20;
const ITEM: usize = 4 * MIB as usize;
const ITEMS: u64 = 200;
/// The cap, split between the buffer links: 9 decoded buffers, 7 filtered. A
/// filter worker holds one of each, so 7 can run while decode works 2 ahead.
const BUDGETS: [u64; 2] = [36 * MIB, 28 * MIB];
const SAMPLE: Duration = Duration::from_millis(5);

#[derive(Clone, Copy, PartialEq)]
enum Layout {
    Links,
    ChargeFirst,
    Unbounded,
}

/// What the two large links carry.
struct Buffer {
    id: u64,
    bytes: Vec<u8>,
    /// `charge-first` only: the room taken from a budget before `bytes` was
    /// allocated. Dropping the item gives it back.
    _charge: Option<Charge>,
}

/// (id, checksum of the filtered buffer).
type Summary = (u64, u64);

fn decode_into(id: u64, bytes: &mut [u8]) {
    let mut state = id + 1;
    for chunk in bytes.chunks_exact_mut(8) {
        state = (state ^ (state >> 29)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        chunk.copy_from_slice(&state.to_le_bytes());
    }
}

/// Real work per byte: each output byte depends on all the input before it.
fn filter_into(input: &[u8], output: &mut [u8]) {
    let mut state = 0x1234_5678u32;
    for (out, &byte) in output.iter_mut().zip(input) {
        state = (state ^ byte as u32).wrapping_mul(0x9E37_79B1);
        state = state.rotate_left(5).wrapping_mul(0x0101_0193);
        *out = (state >> 24) as u8;
    }
}

fn reduce(bytes: &[u8]) -> u64 {
    bytes.iter().map(|&byte| byte as u64).sum()
}

/// The same work on one thread, with two buffers that are reused.
fn reference() -> Vec<Summary> {
    let (mut decoded, mut filtered) = (vec![0u8; ITEM], vec![0u8; ITEM]);
    let summary = |id| {
        decode_into(id, &mut decoded);
        filter_into(&decoded, &mut filtered);
        (id, reduce(&filtered))
    };
    (0..ITEMS).map(summary).collect()
}

/// Makes one buffer. Given a budget (`charge-first`), it charges before it
/// allocates: `charge` waits while the budget is full, so no buffer exists
/// that is not paid for. This is the exact way to hold a cap. Prefer it to
/// charged links when thread counts are fixed, when item sizes are mixed, and
/// wherever memory must not pass the budgets at all.
fn new_buffer(budget: &Option<Budget>) -> Result<(Vec<u8>, Option<Charge>), String> {
    // The wait ends with an error if the pipeline aborts.
    let charge = budget.as_ref().map(|budget| budget.charge(ITEM as u64));
    let charge = charge.transpose().map_err(|error| error.to_string())?;
    Ok((vec![0u8; ITEM], charge))
}

/// Builds the graph for `layout` and starts it. `sizes` are the capacities of
/// the budgets for the decoded and the filtered link.
fn start(layout: Layout, sizes: [u64; 2]) -> pipefitter::Result<(Pipefitter<u64, Summary>, Vec<Budget>)> {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    // Flow scaling starts each node with one worker and adds workers from
    // measured rates, but not one that could not get memory anyway. Starting
    // with one matters in `links`: until a link has carried its first item
    // the weight to pay ahead is not known, so a worker that starts before
    // then makes its first item unpaid. With `fixed_threads(8)` on each node
    // (eight workers from the start) this graph peaked at 80 to 85 MiB.
    builder.flow_scaling();

    // THE RULE: one budget for each link that carries large items. Do not put
    // the input link and the output link of one stage under a shared parent
    // budget (`budget_within`), and do not charge both to one budget.
    // Why: on a charged link a worker pays for its output before `process`
    // runs, and waits if there is no room. When the input it holds is charged
    // to the same budget or parent, that wait could last for ever (the input
    // may be all the room there is), so the worker does not wait: it makes
    // the output unpaid and pays at `emit`. The heap then runs over by up to
    // an item per worker: this graph peaked at 76 to 88 MiB under one 64 MiB
    // parent, and at 64.3 MiB as written. The price is that no budget states
    // the whole cap: you split it between the links yourself (`BUDGETS`).
    // A budget made by the builder shows in telemetry and gives up on abort.
    let mut budgets = Vec::new();
    if layout != Layout::Unbounded {
        budgets.push(builder.budget("decoded", sizes[0]));
        budgets.push(builder.budget("filtered", sizes[1]));
    }
    // In `charge-first` the nodes charge the budgets themselves.
    let own = |link: usize| (layout == Layout::ChargeFirst).then(|| budgets[link].clone());
    let (decoded_budget, filtered_budget) = (own(0), own(1));

    let mut decode = inline_node(
        "decode",
        || -> Result<(), String> { Ok(()) },
        move |_: &mut (), id: u64, ctx: &mut NodeContext<Buffer, String>| {
            let (mut bytes, _charge) = new_buffer(&decoded_budget)?;
            decode_into(id, &mut bytes);
            ctx.emit(Buffer { id, bytes, _charge });
            Ok(())
        },
    )
    .scalable_threads(1, 8);
    let mut filter = inline_node(
        "filter",
        || -> Result<(), String> { Ok(()) },
        move |_: &mut (), input: Buffer, ctx: &mut NodeContext<Buffer, String>| {
            let (mut bytes, _charge) = new_buffer(&filtered_budget)?;
            filter_into(&input.bytes, &mut bytes);
            let id = input.id;
            // `input` and its charge are released when `process` returns.
            ctx.emit(Buffer { id, bytes, _charge });
            Ok(())
        },
    )
    .scalable_threads(1, 8);
    let reduce = inline_node(
        "reduce",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), input: Buffer, ctx: &mut NodeContext<Summary, String>| {
            ctx.emit((input.id, reduce(&input.bytes)));
            Ok(())
        },
    )
    .scalable_threads(1, 8);
    if layout == Layout::ChargeFirst {
        // Declares what one item takes from each budget, so a smaller budget
        // is refused at start (as `max_item_bytes` does for charged links).
        decode = decode.requires(&budgets[0], ITEM as u64);
        filter = filter.requires(&budgets[1], ITEM as u64);
    }

    let input = builder.input();
    let decoded = builder.add_node(input, decode);
    let filtered = builder.add_node(decoded, filter);
    let output = builder.add_node(filtered, reduce);
    if layout == Layout::Links {
        for (link, budget) in [decoded, filtered].into_iter().zip(&budgets) {
            // An item's weight in bytes. The link charges it to the budget
            // from `emit` until the next stage's `process` has returned.
            builder.weigh_link(link, |buffer: &Buffer| buffer.bytes.capacity() as u64);
            builder.charge_link(link, budget);
            // A charge larger than a whole budget is let in when the budget
            // is empty, so a budget smaller than one item neither stops the
            // run nor bounds memory. With the item size declared,
            // `Pipefitter::start` refuses such a budget instead.
            builder.max_item_bytes(link, ITEM as u64);
        }
    }
    // Sampled often, because the whole run takes well under a second.
    let config = PipefitterConfig::default().sample_interval(SAMPLE);
    Ok((Pipefitter::start(config, builder.finish(output))?, budgets))
}

fn run(mode: &str, layout: Layout) -> Result<bool, Box<dyn std::error::Error>> {
    // Made before the watch starts, so its two buffers are not in the peak.
    let expected = reference();
    let watch = HeapWatch::start();
    let started = Instant::now();
    let (pipefitter, budgets) = start(layout, BUDGETS)?;

    // `run_all` consumes the pipeline, so reading telemetry during the run
    // needs this loop: a feeder thread, a drain loop, `shutdown`, `join`.
    let sender = pipefitter.sender();
    let feeder = std::thread::spawn(move || (0..ITEMS).all(|id| sender.send(id).is_ok()));
    let receiver = pipefitter.receiver();
    let mut results: Vec<Summary> = Vec::with_capacity(ITEMS as usize);
    let (mut nodes, mut workers, mut samples) = (Vec::new(), [0usize; 3], 0u32);
    while results.len() < ITEMS as usize {
        match receiver.recv_timeout(SAMPLE) {
            Ok(summary) => results.push(summary),
            Err(RecvOutputError::Timeout) => {}
            // The pipeline has stopped. `join` below returns the reason.
            Err(_) => break,
        }
        // The snapshot is refreshed once per sample interval.
        if started.elapsed() >= SAMPLE * samples {
            nodes = pipefitter.get_telemetry().nodes;
            for (sum, node) in workers.iter_mut().zip(&nodes) {
                *sum += node.active_threads;
            }
            samples += 1;
        }
    }
    let secs = started.elapsed().as_secs_f64();
    feeder.join().expect("the feeder does not panic");
    // `shutdown` lets queued work finish; `join` returns a node's error.
    pipefitter.shutdown();
    pipefitter.join()?;
    let heap = watch.finish();

    results.sort_unstable();
    let (n, same) = (results.len(), results == expected);
    let rate = n as f64 / secs;
    println!("{mode}: {n} items in {secs:.2} s ({rate:.0} items/s), same as reference: {same}");

    // `HeapReport` has the fields `baseline`, `peak` and `end`, in bytes.
    // `peak` is absolute, which is what a cap on the process needs.
    // `growth()` and `assert_within` are relative to `baseline`.
    let peak = heap.peak as f64 / MIB as f64;
    // One item of slack, for what is not a buffer (queues, threads, results)
    // and for the first item on a charged link, made before it can be paid.
    let limit = (budgets.iter().map(Budget::capacity).sum::<u64>() + ITEM as u64) / MIB;
    let within = budgets.is_empty() || peak <= limit as f64;
    let verdict = if within { "ok" } else { "EXCEEDED" };
    match budgets.is_empty() {
        true => println!("  heap peak {peak:.1} MiB (no budgets, so no limit)"),
        false => println!("  heap peak {peak:.1} MiB, limit {limit} MiB: {verdict}"),
    }
    for budget in &budgets {
        // `peak` is the most that was charged at one time.
        let (peak, capacity) = (budget.peak() / MIB, budget.capacity() / MIB);
        println!("  budget {}: peak {peak} of {capacity} MiB", budget.name());
    }
    for (node, sum) in nodes.iter().zip(workers) {
        let (name, mean) = (&node.name, sum as f64 / samples.max(1) as f64);
        // `time` is summed over the node's workers, since the start.
        let blocked = node.time.blocked_on_budget.as_secs_f64();
        println!("  node {name}: {mean:.1} workers (mean), {blocked:.2} s blocked on budgets");
    }
    Ok(same && within)
}

fn main() -> Result<ExitCode, Box<dyn std::error::Error>> {
    let mode = std::env::args().nth(1).unwrap_or("links".to_string());
    let passed = match mode.as_str() {
        "links" => run(&mode, Layout::Links)?,
        "charge-first" => run(&mode, Layout::ChargeFirst)?,
        "unbounded" => run(&mode, Layout::Unbounded)?,
        "too-small" => {
            // Half an item per budget, in the `links` layout: refusal passes.
            let refusal = start(Layout::Links, [ITEM as u64 / 2; 2]).err();
            let error = refusal.ok_or("too-small: started with budgets it cannot use")?;
            println!("too-small: refused at start: {error}");
            true
        }
        _ => return Err("unknown mode: use links, charge-first, unbounded or too-small".into()),
    };
    // A non-zero status when a check failed, so the example can run in CI.
    Ok(ExitCode::from(!passed as u8))
}
