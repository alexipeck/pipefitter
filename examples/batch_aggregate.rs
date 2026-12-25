//! The ordinary batch job: parse lines of text, do something expensive with
//! each record, aggregate them all, and get one result at the end, with a
//! report of what the pipeline did.
//!
//! - `parse` returns `Err` on a malformed line. Its error policy skips and
//!   counts the line instead of stopping the pipeline.
//! - `score` is the expensive, uneven work. No node sets a thread count:
//!   flow scaling measures each node and sizes it.
//! - `totals` keeps one map per worker and emits nothing. `join_merged()`
//!   returns the workers' maps merged into one.
//!
//! The same job runs on one thread first, and the program exits non-zero
//! unless the totals and the skipped-line count equal that reference.
//!
//! ```bash
//! cargo run --release --features error-policy --example batch_aggregate
//! ```
//!
//! It takes a few seconds and prints something like this (times and worker
//! counts vary by machine and run; the rest does not):
//!
//! ```text
//! 150000 lines, 4000 customers, 781 malformed lines skipped
//! one thread 3.35 s, pipeline 0.60 s (5.6x) on 10 cores
//! node    workers: peak  mean  computing  waiting for input  blocked on output
//! parse                1   0.1     0.01 s             0.01 s             0.00 s
//! score               10   8.2     5.40 s             0.00 s             0.00 s
//! totals               1   1.0     0.02 s             0.56 s             0.00 s
//! top 5 of the 20 largest customers by total:
//!   customer  497: 154379.90 in 54 orders, mean score 487.7
//!   ...
//! totals and skipped lines equal the single-threaded reference
//! ```

use pipefitter::{
    ErrorCount, Node, NodeContext, OnError, PipelineGraphBuilder, PipefitterConfig, PipefitterWithState,
    RecvOutputError, inline_node, node_with_state_merge,
};
use std::collections::HashMap;
use std::time::{Duration, Instant};

const LINES: u64 = 150_000;
const CUSTOMERS: u64 = 4_000;
const REGIONS: [&str; 4] = ["north", "south", "east", "west"];
const NODES: [&str; 3] = ["parse", "score", "totals"];
/// Pipefitter's default sample interval: how often its telemetry is refreshed.
const TICK: Duration = Duration::from_millis(10);

struct Order {
    customer: u64,
    amount_cents: u64,
}

/// Sums over some of one customer's orders: (amount in cents, orders, score).
/// They are integers, so partial sums add up to the same totals in any order.
type Sums = (u64, u64, u64);
/// A customer id and sums to add to that customer's totals.
type Entry = (u64, Sums);
type Totals = HashMap<u64, Sums>;

fn mix(x: u64) -> u64 {
    let x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^ (x >> 31)
}

/// The input: `order_id,customer_id,amount_cents,region`, made up in memory.
/// Three lines in 600 are malformed.
fn make_lines() -> Vec<String> {
    let line = |order_id: u64| {
        let r = mix(mix(order_id + 1));
        let (customer, amount) = (r % CUSTOMERS, 100 + (r >> 12) % 500_000);
        let region = REGIONS[(r >> 32) as usize % REGIONS.len()];
        match (r >> 40) % 600 {
            0 => format!("{order_id},{customer},{amount}"),
            1 => format!("{order_id},{customer},{amount}x,{region}"),
            2 => format!("{order_id},{customer},{amount},nowhere"),
            _ => format!("{order_id},{customer},{amount},{region}"),
        }
    };
    (0..LINES).map(line).collect()
}

fn parse_line(line: &str) -> Result<Order, String> {
    let number = |field: &str| field.parse::<u64>().map_err(|e| format!("{e}: {line:?}"));
    match line.split(',').collect::<Vec<_>>()[..] {
        [order_id, customer, amount, region] if REGIONS.contains(&region) => {
            number(order_id)?; // checked, not kept
            Ok(Order { customer: number(customer)?, amount_cents: number(amount)? })
        }
        _ => Err(format!("expected 4 fields and a known region: {line:?}")),
    }
}

/// Deliberately expensive and uneven: 2,000 to 20,000 hash steps per order.
/// Returns the order as an entry for its customer.
fn score(order: Order) -> Entry {
    let mut h = mix(order.customer << 32 ^ order.amount_cents);
    for step in 0..2_000 + h % 18_001 {
        h = mix(h ^ step);
    }
    (order.customer, (order.amount_cents, 1, h % 1_000))
}

/// Adds an entry to a map: one scored order, or an entry of another map.
fn add(totals: &mut Totals, (customer, (amount, orders, score)): Entry) {
    let sums = totals.entry(customer).or_default();
    *sums = (sums.0 + amount, sums.1 + orders, sums.2 + score);
}

/// The same job on one thread: what the pipeline is checked and timed against.
fn reference(lines: &[String]) -> (Totals, u64) {
    let (mut totals, mut skipped) = (Totals::new(), 0);
    for line in lines {
        match parse_line(line) {
            Ok(order) => add(&mut totals, score(order)),
            Err(_) => skipped += 1,
        }
    }
    (totals, skipped)
}

/// The aggregating node. It is a struct with `impl Node` because
/// `node_with_state_merge` takes a `Node`, not an `inline_node(..)`.
struct Aggregate;

impl Node for Aggregate {
    type Input = Entry;
    type Output = (); // nothing is emitted: the result is the state
    type Error = String;
    type State = Totals; // one map per worker, so no lock

    fn init(&self) -> Result<Totals, String> {
        Ok(Totals::new())
    }

    fn process(&self, totals: &mut Totals, entry: Entry, _: &mut NodeContext<(), String>) -> Result<(), String> {
        add(totals, entry);
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let lines = make_lines();
    let started = Instant::now();
    let (expected, expected_skipped) = reference(&lines);
    let reference_s = started.elapsed().as_secs_f64();

    let started = Instant::now();
    let mut builder = PipelineGraphBuilder::<String, String>::new();
    // Flow scaling sizes every node from its measured cost, so no node below
    // sets a thread count. Such a node starts with one worker and may grow to
    // the pipeline's worker cap (`PipefitterConfig::global_worker_cap`, by default
    // 16 threads per core under flow scaling). What limits it in practice is
    // processor time: one core's worth per core, shared among the nodes.
    builder.flow_scaling();

    let parse = inline_node(
        "parse",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), line: String, ctx: &mut NodeContext<Order, String>| {
            ctx.emit(parse_line(&line)?);
            Ok(())
        },
    )
    // Without a policy the first `Err` stops the pipeline. `Skip` drops the
    // line, counts it (see `error_counts()` below) and carries on.
    .on_error(OnError::Skip);
    let score_node = inline_node(
        "score",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), order: Order, ctx: &mut NodeContext<Entry, String>| {
            ctx.emit(score(order));
            Ok(())
        },
    );
    // The closure folds one worker's map into another's. Pipefitter calls it when
    // scaling retires a worker of this node, so that its map goes to a worker
    // that stays, and in `join_merged()` to make one map of those left. The
    // order of the merges changes from run to run. Integer sums do not depend
    // on it; a result that does (a floating-point sum) needs epoch mode and
    // an `ordered_node` instead.
    let totals = node_with_state_merge("totals", Aggregate, |into: &mut Totals, from: Totals| {
        from.into_iter().for_each(|entry| add(into, entry));
        Ok(())
    });

    let input = builder.input();
    let parsed = builder.add_node(input, parse);
    let scored = builder.add_node(parsed, score_node);
    let output = builder.add_node(scored, totals);
    // `finish_with_merged_state::<Out, State>` returns the state of the LAST
    // node (the one that writes `output`) and of no other node. `State` must
    // be that node's `Node::State`. This is not checked at compile time: a
    // wrong type compiles and starts, and `join_merged()` then returns an
    // error. `Pipefitter::start` does not accept this kind of graph;
    // `PipefitterWithState::start` does.
    let graph = builder.finish_with_merged_state::<(), Totals>(output);
    // The sample interval is the default, written out because the loop below
    // reads the telemetry at the rate Pipefitter refreshes it.
    let pipefitter = PipefitterWithState::start(PipefitterConfig::default().sample_interval(TICK), graph)?;

    // `run_all` would do the feeding and draining, but it consumes the
    // pipeline and exists only on `Pipefitter`. A batch that wants the state, the
    // telemetry or the skip counts writes this loop instead.
    let sender = pipefitter.sender();
    let feeder = std::thread::spawn(move || {
        for line in lines {
            if sender.send(line).is_err() {
                break; // the pipeline has stopped; `join_merged()` says why
            }
        }
    });
    // The main thread reads the output until it closes, which it does once
    // the pipeline has shut down and the last node's workers have finished.
    // `totals` emits nothing, so nothing arrives, and the pipeline would
    // finish without this read (`join_merged()` alone waits for it). The
    // close is the "all done" signal that leaves `pipefitter` usable for the skip
    // counts and the telemetry, which the join would consume. With no output,
    // each pass of this loop is one timeout: the 10 ms monitor tick.
    let receiver = pipefitter.receiver();
    let (mut peak, mut sum, mut samples) = ([0; 3], [0; 3], 0);
    let mut shut_down = false;
    while !matches!(receiver.recv_timeout(TICK), Err(RecvOutputError::Closed)) {
        if !shut_down && feeder.is_finished() {
            // Every line is queued: stop taking input and drain. Nodes can
            // still be given more workers while the queues drain.
            pipefitter.shutdown();
            shut_down = true;
        }
        let snapshot = pipefitter.get_telemetry();
        samples += 1;
        for (i, name) in NODES.iter().enumerate() {
            let workers = snapshot.node(name).map_or(0, |node| node.active_threads);
            peak[i] = peak[i].max(workers);
            sum[i] += workers;
        }
    }
    feeder.join().expect("the feeder thread panicked");

    // Read after the output has closed, when `parse` has finished and its
    // count is final, and before the join, which consumes `pipefitter`.
    let error_counts: Vec<ErrorCount> = pipefitter.error_counts(); // one per node with a policy
    let skipped: u64 = error_counts.iter().map(|count| count.skipped).sum();
    // The snapshot is refreshed once per sample interval, so the one current
    // as the output closes can be a sample old. The one that shows no workers
    // left has every node's whole time split.
    let last = loop {
        let snapshot = pipefitter.get_telemetry();
        if snapshot.nodes.iter().all(|node| node.active_threads == 0) {
            break snapshot;
        }
        std::thread::sleep(Duration::from_millis(1));
    };
    // The first error if a node failed; otherwise the workers' maps as one.
    let totals: Totals = pipefitter.join_merged()?;
    let pipeline_s = started.elapsed().as_secs_f64();

    // The pipeline has ended: the top 20 is ordinary code on its result.
    let mut top: Vec<Entry> = totals.iter().map(|(&customer, &sums)| (customer, sums)).collect();
    top.sort_by_key(|&(customer, (amount, ..))| (std::cmp::Reverse(amount), customer));
    top.truncate(20);

    let (cores, speedup) = (std::thread::available_parallelism()?.get(), reference_s / pipeline_s);
    println!("{LINES} lines, {} customers, {skipped} malformed lines skipped", totals.len());
    println!("one thread {reference_s:.2} s, pipeline {pipeline_s:.2} s ({speedup:.1}x) on {cores} cores");
    // Worker-seconds, summed over a node's workers. `computing` is wall-clock
    // time inside `process`, not processor time: on a busy machine it includes
    // time a worker was descheduled. Time blocked on output is counted only
    // where the output link can fill, so it is 0 on unbounded links like these.
    println!("node    workers: peak  mean  computing  waiting for input  blocked on output");
    for (i, name) in NODES.iter().enumerate() {
        let time = &last.node(name).ok_or("a node is missing from the telemetry")?.time;
        let [computing, waiting, blocked] =
            [time.computing, time.waiting_for_input, time.blocked_on_output].map(|d| d.as_secs_f64());
        let (peak, mean) = (peak[i], sum[i] as f64 / samples.max(1) as f64);
        println!("{name:<8} {peak:>13} {mean:>5.1} {computing:>8.2} s {waiting:>16.2} s {blocked:>16.2} s");
    }
    println!("top 5 of the {} largest customers by total:", top.len());
    for (customer, (amount, orders, score)) in top.iter().take(5) {
        let (whole, cents, mean) = (amount / 100, amount % 100, *score as f64 / *orders as f64);
        println!("  customer {customer:>4}: {whole}.{cents:02} in {orders} orders, mean score {mean:.1}");
    }
    if totals != expected || skipped != expected_skipped {
        return Err("the result differs from the single-threaded reference".into());
    }
    println!("totals and skipped lines equal the single-threaded reference");
    Ok(())
}
