//! Routing by kind, two consumers for every item, and items too small to send singly.
//!
//! Pipefitter has no broadcast and no routing by content: a link read by two nodes
//! is a fork, and each item goes to one of them. Three patterns take their
//! place, shown here on 8,000,000 small events of kinds A, B and C:
//!
//! 1. **Batching.** Events travel as `Vec<Event>`, because most events need
//!    less work than it costs to pass one item along.
//! 2. **Pass-through routing.** Every batch visits every stage. A stage
//!    handles the kind it is for and leaves the other kinds as they are.
//! 3. **Chained consumers.** The aggregator hands each batch on to the
//!    archive, so both sinks see every event.
//!
//! Both sinks give their state back, and `main` checks it against a
//! single-threaded reference: the exit code is 1 if they differ. Expect output
//! of this shape, with times and a speed-up that depend on the machine:
//!
//! ```text
//! $ cargo run --release --example routing
//! reference: 2.19 s,  3.7 M events/s
//! pipeline:  0.34 s, 23.4 M events/s
//! speed-up:  6.4x
//! aggregator equal: true, archive equal: true, 6398560 events archived
//! ```

use pipefitter::{Node, NodeContext, PipelineGraphBuilder, PipefitterConfig, PipefitterWithState};
use pipefitter::{inline_node, node_with_state_merge};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const EVENTS: usize = 8_000_000;
const KEYS: usize = 1024;
/// Events per batch. Kind A is a few nanoseconds of work, and an item costs
/// about 50 to pass through a pipeline, so events sent one at a time would
/// cost mostly queueing: batch whenever an item is under about a microsecond
/// of work. The size is a trade, not a recommended number. A larger batch costs
/// less per event, but events wait longer for it to fill and queues hold more.
const BATCH: usize = 4096;

#[derive(Clone, Copy)]
enum Kind {
    A,
    B,
    C,
}

#[derive(Clone, Copy)]
struct Event {
    kind: Kind,
    key: u32,
    value: u64,
}

type Batch = Vec<Event>;
/// What the aggregator builds, indexed by key: (sum of values, event count).
type Totals = Vec<(u64, u64)>;

fn tally(totals: &mut Totals, event: &Event) {
    let (sum, count) = &mut totals[event.key as usize];
    *sum = sum.wrapping_add(event.value);
    *count += 1;
}

/// What the archive builds. XOR makes the digest independent of arrival order.
#[derive(Clone, Copy, Default, PartialEq)]
struct Archive {
    count: u64,
    digest: u64,
}

fn archive(into: &mut Archive, event: &Event) {
    into.count += 1;
    into.digest ^= mix(event.value ^ mix(event.key as u64));
}

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// 60 % kind A, 20 % kind B, 20 % kind C.
fn generate() -> Vec<Event> {
    let kinds = [Kind::A, Kind::A, Kind::A, Kind::B, Kind::C];
    let event = |r: u64| Event { kind: kinds[r as usize % 5], key: (r >> 8) as u32 % KEYS as u32, value: r >> 20 };
    (1..=EVENTS as u64).map(mix).map(event).collect()
}

/// Kind A's transform: a few nanoseconds.
fn cheap(value: u64) -> u64 {
    value.wrapping_mul(3) ^ (value >> 7)
}

/// Kind B's transform: between 1 and 2 microseconds.
fn heavy(value: u64) -> u64 {
    (0..400).fold(value, |value, round| mix(value ^ round))
}

/// The whole job on one thread: what the pipeline's two results must equal.
fn reference(events: &[Event]) -> (Totals, Archive) {
    let (mut totals, mut archived) = (vec![(0, 0); KEYS], Archive::default());
    for &event in events {
        let value = match event.kind {
            Kind::A => cheap(event.value),
            Kind::B => heavy(event.value),
            Kind::C => continue,
        };
        let event = Event { value, ..event };
        tally(&mut totals, &event);
        archive(&mut archived, &event);
    }
    (totals, archived)
}

/// The second sink. It is a type and not an `inline_node` because
/// `node_with_state_merge`, which the last node needs here, takes a `Node`.
struct ArchiveSink;
impl Node for ArchiveSink {
    type Input = Batch;
    type Output = (); // it emits nothing
    type Error = String;
    type State = Archive; // one per worker
    fn init(&self) -> Result<Archive, String> {
        Ok(Archive::default())
    }
    fn process(&self, state: &mut Archive, batch: Batch, _: &mut NodeContext<(), String>) -> Result<(), String> {
        batch.iter().for_each(|event| archive(state, event));
        Ok(())
    }
}

fn pipeline(events: &[Event]) -> Result<(Totals, Archive), Box<dyn std::error::Error>> {
    let mut builder = PipelineGraphBuilder::<Batch, String>::new();
    // Flow scaling measures what each node costs per batch and hands out
    // workers to match. No node below sets a thread count: `heavy` ends up
    // with most of the cores because that is where the time goes.
    builder.flow_scaling();

    // Routing by kind. A link cannot send kind A to one node and kind B to
    // another, so the stages stand in a row and every batch passes through
    // both. This one drops kind C, transforms kind A and leaves kind B alone.
    // (With one event per item, make the item an enum of the kinds and `match`
    // on it in each stage in the same way.)
    let cheap_stage = inline_node(
        "cheap",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), mut batch: Batch, ctx: &mut NodeContext<Batch, String>| {
            batch.retain(|event| !matches!(event.kind, Kind::C));
            for event in batch.iter_mut().filter(|event| matches!(event.kind, Kind::A)) {
                event.value = cheap(event.value);
            }
            ctx.emit(batch);
            Ok(())
        },
    );

    // This one transforms kind B and passes kind A through unchanged. The
    // extra hop costs a batch one more queue and a look at each event's kind,
    // which is little next to the work on either side of it.
    let heavy_stage = inline_node(
        "heavy",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), mut batch: Batch, ctx: &mut NodeContext<Batch, String>| {
            for event in batch.iter_mut().filter(|event| matches!(event.kind, Kind::B)) {
                event.value = heavy(event.value);
            }
            ctx.emit(batch);
            Ok(())
        },
    );

    // Two consumers. If both sinks read the link out of `heavy`, that would be
    // a fork, and each batch would reach only one of them. So they are chained:
    // the aggregator emits every batch again, for the archive.
    //
    // The aggregator is not the last node, so the pipeline does not return its
    // state. Each worker fills a table of its own and `cleanup` adds it to a
    // shared one. For a plain node like this one, Pipefitter calls `cleanup` once
    // for each worker's state, on that worker's thread: when scaling retires
    // the worker, and when the worker ends at a graceful shutdown, after the
    // queued input has been processed. All of those calls are over before
    // `join` returns. `cleanup` is not called after `abort()` or a node's
    // error, so after a failed run the shared table is incomplete.
    let totals = Arc::new(Mutex::new(vec![(0u64, 0u64); KEYS]));
    let shared = Arc::clone(&totals);
    let aggregate = inline_node(
        "aggregate",
        || -> Result<Totals, String> { Ok(vec![(0, 0); KEYS]) },
        |own: &mut Totals, batch: Batch, ctx: &mut NodeContext<Batch, String>| {
            batch.iter().for_each(|event| tally(own, event));
            ctx.emit(batch);
            Ok(())
        },
    )
    .with_cleanup(move |own: Totals| {
        for (all, own) in shared.lock().unwrap().iter_mut().zip(own) {
            *all = (all.0.wrapping_add(own.0), all.1 + own.1);
        }
        Ok(())
    });

    // The archive is the last node, so its state comes back from the join. The
    // merge function makes one state of two: Pipefitter calls it when scaling
    // retires a worker, and at the join to return a single `Archive`.
    let archive_sink = node_with_state_merge("archive", ArchiveSink, |into: &mut Archive, from: Archive| {
        into.count += from.count;
        into.digest ^= from.digest;
        Ok(())
    });

    let input = builder.input();
    let routed = builder.add_node(input, cheap_stage);
    let transformed = builder.add_node(routed, heavy_stage);
    let aggregated = builder.add_node(transformed, aggregate);
    let output = builder.add_node(aggregated, archive_sink);
    // Links are unbounded unless bounded. Holding 32 batches each, a full link
    // makes its writer wait, so the loop below cannot queue all of the events.
    for link in [input, routed, transformed, aggregated] {
        builder.bounded_link(link, 32);
    }

    // `finish_with_merged_state` returns the state of the last node only, and
    // its graph starts as a `PipefitterWithState`. Nothing checks the state type
    // named here against the node until the join, where a wrong one is an error.
    let graph = builder.finish_with_merged_state::<(), Archive>(output);
    let pipefitter = PipefitterWithState::start(PipefitterConfig::default(), graph)?;
    let sender = pipefitter.sender();
    for chunk in events.chunks(BATCH) {
        sender.send(chunk.to_vec())?;
    }
    // Stop taking input and finish what is queued. The archive emits nothing,
    // so there is no output to read.
    pipefitter.shutdown();
    let archived = pipefitter.join_merged()?;
    // Only now is the shared table complete: the last `cleanup` ran in the join.
    let totals = std::mem::take(&mut *totals.lock().unwrap());
    Ok((totals, archived))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let events = generate();
    let started = Instant::now();
    let expected = reference(&events);
    let reference_seconds = started.elapsed().as_secs_f64();
    let started = Instant::now();
    let got = pipeline(&events)?;
    let pipeline_seconds = started.elapsed().as_secs_f64();
    let rate = |seconds: f64| EVENTS as f64 / seconds / 1e6;
    let (same_totals, same_archive) = (got.0 == expected.0, got.1 == expected.1);
    println!("reference: {reference_seconds:.2} s, {:>4.1} M events/s", rate(reference_seconds));
    println!("pipeline:  {pipeline_seconds:.2} s, {:>4.1} M events/s", rate(pipeline_seconds));
    println!("speed-up:  {:.1}x", reference_seconds / pipeline_seconds);
    println!("aggregator equal: {same_totals}, archive equal: {same_archive}, {} events archived", got.1.count);
    // A wrong result fails the run, so this example can be a CI check. The
    // speed-up is printed and not checked: it depends on the cores that are free.
    if !(same_totals && same_archive) {
        return Err("the pipeline's results differ from the reference".into());
    }
    Ok(())
}
