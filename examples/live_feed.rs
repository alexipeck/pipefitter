//! A live source that must never be delayed, feeding a pipeline that can be slower.
//!
//! `source (fixed schedule) -> decode (CPU, 1 % of events fail) -> store (blocking I/O)`
//!
//! - The source keeps its schedule (2,000 events/s for 4 s, 10,000 events/s during
//!   the second second) because it sends with `try_send` into a bounded input:
//!   when the input is full the event comes straight back and the source drops it.
//! - `decode` skips the events it cannot decode (`OnError::Skip`); Pipefitter counts them.
//! - Flow scaling chooses the worker counts; a monitor thread prints them once a
//!   second, with each node's queue and where its workers' time went.
//! - Two ways to stop. `graceful` (the default) lets the queued work finish and
//!   checks that every event is accounted for; `cancel` aborts at 2.5 s and times it.
//!
//! ```bash
//! cargo run --release --features error-policy --example live_feed -- graceful
//! cargo run --release --features error-policy --example live_feed -- cancel
//! ```
//!
//! Expect two lines a second, like these for the burst (numbers vary by machine):
//!
//! ```text
//!  t  node    workers  queued  computing  waiting for input  blocked on output
//! 2s  decode        1       0     0.43 s             0.57 s             0.00 s
//! 2s  store         6       0     4.02 s             2.24 s             0.00 s
//! ```
//!
//! then `produced 16000 = dropped 114 + skipped 160 + stored 15726` (graceful) or
//! `abort() to join(): 14.4 ms; join() returned Ok(())` (cancel), and one `ok:` line
//! per check. A failed check prints `FAILED:` and the program exits with status 1.

use pipefitter::{
    ErrorCount, NodeContext, NodeTimeSplit, OnError, PipelineGraphBuilder, Pipefitter, PipefitterConfig,
    PipefitterSender, TrySendInputError, inline_node,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

const EVENTS: u64 = 16_000;
const CANCEL_AT: Duration = Duration::from_millis(2_500);

// Link bounds. These are not recommended numbers: the right bound depends on what
// moves through the link (how big an item is, how long its reader takes over one).
// A bound trades memory and latency against throughput: whatever is queued is held
// in memory and waits its turn, but a longer queue rides out a longer burst before
// the source has to drop. A link should hold at least a few scheduler wake-ups'
// worth of work for the stage that reads it: a bound much smaller than that makes
// both sides of the link sleep at once, the writer on a full link and the reader on
// an empty one. These are small (64 events are 2.5 ms of work for one `decode`
// worker) so that the burst overflows them for a moment and the output shows drops.
const INPUT_BOUND: usize = 64;
const DECODED_BOUND: usize = 64;

struct Event {
    id: u64,
}

/// When event `i` is due: 2,000 events/s, and 10,000 events/s from 1 s to 2 s.
fn due(i: u64) -> Duration {
    Duration::from_micros(match i {
        0..2_000 => i * 500,
        2_000..12_000 => 1_000_000 + (i - 2_000) * 100,
        _ => 2_000_000 + (i - 12_000) * 500,
    })
}

/// Real CPU work: spins for `micros`.
fn busy(micros: u64) -> u64 {
    let until = Instant::now() + Duration::from_micros(micros);
    let mut x = 1u64;
    while Instant::now() < until {
        x = std::hint::black_box(x.wrapping_mul(6364136223846793005).wrapping_add(1));
    }
    x
}

/// The source thread; nothing in it waits for the pipeline. Returns how many events
/// it offered, how many of those it dropped, and its largest lateness.
fn run_source(sender: PipefitterSender<Event>, started: Instant) -> (u64, u64, Duration) {
    let (mut produced, mut dropped, mut max_late) = (0, 0, Duration::ZERO);
    for id in 0..EVENTS {
        // A real source waits on its device. This one spins, because `thread::sleep`
        // can overshoot by milliseconds and that would be measured as lateness.
        while started.elapsed() < due(id) {
            std::hint::spin_loop();
        }
        max_late = max_late.max(started.elapsed() - due(id));
        // `try_send` returns at once. `send` would wait for room on the bounded
        // input, and the source would fall behind its schedule.
        match sender.try_send(Event { id }) {
            Ok(()) => {}
            // No room: the event comes back. Drop it and count it. (A source could
            // instead keep only the newest, or offer it again later.)
            Err(TrySendInputError::Full(_event)) => dropped += 1,
            // The pipeline has shut down or stopped: nothing more can be sent.
            Err(TrySendInputError::Closed(_event)) => break,
        }
        produced += 1;
    }
    (produced, dropped, max_late)
}

/// The monitor thread: one line per node at each whole second, `reports` times.
fn monitor(pipefitter: &Pipefitter<Event, (), String>, started: Instant, reports: u64) {
    println!(" t  node    workers  queued  computing  waiting for input  blocked on output");
    // `time` in the snapshot is cumulative since the pipeline started, so the
    // monitor keeps each node's previous value and subtracts it: the three times
    // printed are worker time over the last second (2 workers have 2 s of it).
    let mut previous = [NodeTimeSplit::default(), NodeTimeSplit::default()];
    let spent = |now: Duration, before: Duration| now.saturating_sub(before).as_secs_f64();
    for second in 1..=reports {
        thread::sleep(Duration::from_secs(second).saturating_sub(started.elapsed()));
        // A copy of the telemetry, refreshed once per sample interval (10 ms).
        let snapshot = pipefitter.get_telemetry();
        for (node, before) in snapshot.nodes.iter().zip(&mut previous) {
            // `time.computing` is wall-clock time inside `process`, not processor
            // time: a stage that sleeps or blocks on I/O there reads as computing.
            // `store` only sleeps, yet its time in `process` is in that column.
            println!(
                "{second}s  {:<6}  {:>7}  {:>6}  {:>7.2} s  {:>15.2} s  {:>15.2} s",
                node.name,
                node.active_threads,
                snapshot.links[node.input_link].len,
                spent(node.time.computing, before.computing),
                spent(node.time.waiting_for_input, before.waiting_for_input),
                spent(node.time.blocked_on_output, before.blocked_on_output),
            );
            *before = node.time.clone();
        }
    }
}

/// Prints every check. An `Err` returned from `main` makes the exit status 1.
fn verdict(checks: &[(bool, &str)]) -> Result<(), Box<dyn std::error::Error>> {
    for (ok, what) in checks {
        println!("{}: {what}", if *ok { "ok" } else { "FAILED" });
    }
    let all = checks.iter().all(|(ok, _)| *ok);
    all.then_some(()).ok_or_else(|| "a check failed".into())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cancel = match std::env::args().nth(1).as_deref() {
        None | Some("graceful") => false,
        Some("cancel") => true,
        Some(other) => return Err(format!("unknown mode {other:?}: graceful or cancel").into()),
    };

    let mut builder = PipelineGraphBuilder::<Event, String>::new();
    // Flow scaling sizes every node from its measured cost, so no node below is
    // given a thread count. It grows `store` when the burst arrives.
    builder.flow_scaling();

    let decode = inline_node(
        "decode",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), event: Event, ctx: &mut NodeContext<u64, String>| {
            busy(40);
            // One event in a hundred stands in for a payload that does not decode.
            if event.id % 100 == 37 {
                return Err(format!("event {} is corrupt", event.id));
            }
            ctx.emit(event.id);
            Ok(())
        },
    )
    // Without a policy the first `Err` stops the whole pipeline. With `Skip` the
    // failed event is dropped and counted, and the node carries on.
    .on_error(OnError::Skip);

    let stored = Arc::new(AtomicU64::new(0));
    let store = {
        let stored = Arc::clone(&stored);
        inline_node(
            "store",
            || -> Result<(), String> { Ok(()) },
            move |_: &mut (), _record: u64, _ctx: &mut NodeContext<(), String>| {
                thread::sleep(Duration::from_micros(300)); // stands in for blocking I/O
                stored.fetch_add(1, Ordering::Relaxed);
                Ok(())
            },
        )
    };

    let input = builder.input();
    // Only a bounded input can be full; on an unbounded one `try_send` never
    // refuses, and a slow pipeline queues events without limit.
    builder.bounded_link(input, INPUT_BOUND);
    let decoded = builder.add_node(input, decode);
    // Bounded too, so that a slow `store` holds `decode` back (blocked on output)
    // and the input fills, instead of the backlog growing here out of sight.
    builder.bounded_link(decoded, DECODED_BOUND);
    let output = builder.add_node(decoded, store);
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output))?;

    let started = Instant::now();
    let sender = pipefitter.sender();
    let source = thread::spawn(move || run_source(sender, started));

    // The monitor reads telemetry through `&pipefitter`, and `join()` consumes the
    // pipeline, so the monitor is a scoped thread: the scope ends when it has made
    // its last report. (One that runs until told to stop needs a stop flag.)
    thread::scope(|scope| {
        scope.spawn(|| monitor(&pipefitter, started, if cancel { 2 } else { 4 }));
    });

    if cancel {
        thread::sleep(CANCEL_AT.saturating_sub(started.elapsed()));
        let aborted = Instant::now();
        // `abort()` stops at once: a worker finishes the event it holds, and what
        // is still queued is not processed.
        pipefitter.abort();
        // After an abort `join()` returns `Ok(())` when no node failed: an abort is
        // not an error, so the caller has to remember that it aborted.
        let joined = pipefitter.join();
        let took = aborted.elapsed();
        // The source needs no stop flag: its next `try_send` returned `Closed`.
        let (produced, dropped, late) = source.join().unwrap();
        let stored = stored.load(Ordering::Relaxed);
        println!("abort() to join(): {took:.1?}; join() returned {joined:?}");
        println!("the source stopped after {produced} of {EVENTS} events, at most {late:.1?} late");
        println!("dropped {dropped}, stored {stored}; the rest was skipped or abandoned");
        verdict(&[
            (joined.is_ok(), "join() returned Ok(()) after the abort"),
            (
                took < Duration::from_secs(2),
                "abort() to join() took under 2 s",
            ),
            (produced < EVENTS, "the source saw Closed and stopped early"),
            (
                0 < stored && dropped + stored <= produced,
                "events were stored until the abort",
            ),
        ])
    } else {
        // The schedule has ended. Joining the source first means no send races
        // the shutdown (one that did would get its event back in `Closed`).
        let (produced, dropped, late) = source.join().unwrap();
        // `shutdown()` closes the input and lets the queued work finish.
        pipefitter.shutdown();
        // `store` emits nothing, so nothing arrives here: `recv` fails with
        // `Closed` once the pipeline has drained, which is what this waits for.
        let receiver = pipefitter.receiver();
        while receiver.recv().is_ok() {}
        // One entry per node with an error policy: here only `decode`. Read them
        // now: they are final once the output has closed, and `join()` consumes
        // the pipeline.
        let counts: Vec<ErrorCount> = pipefitter.error_counts();
        let skipped: u64 = counts.iter().map(|count| count.skipped).sum();
        pipefitter.join()?;
        let stored = stored.load(Ordering::Relaxed);
        println!("the source offered {produced} events, at most {late:.1?} late");
        println!("produced {produced} = dropped {dropped} + skipped {skipped} + stored {stored}");
        verdict(&[
            (produced == EVENTS, "the source ran its whole schedule"),
            // Three independent counts: the source's, Pipefitter's and `store`'s.
            (
                produced == dropped + skipped + stored,
                "the accounting closes",
            ),
        ])
    }
}
