//! Patterns that need no feature of their own, checked against what a
//! project needs from them: live totals while running, a source that stops
//! when the pipeline does, and several kinds of input and output.

use pipefitter::{
    EpochEvent, Node, NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig, PipefitterWithState,
    inline_node, node_with_state_merge,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

fn spin(micros: u64) {
    let until = Instant::now() + Duration::from_micros(micros);
    while Instant::now() < until {
        std::hint::spin_loop();
    }
}

const FLUSH_EVERY: u64 = 256;

/// Each worker counts in its own state and adds its count to a shared
/// total every `FLUSH_EVERY` items, so a reader sees a running total with
/// no lock per item. What is left in the workers' states at the end comes
/// back merged at join.
struct Count {
    total: Arc<AtomicU64>,
}

impl Node for Count {
    type Input = u64;
    type Output = u64;
    type Error = String;
    type State = u64;

    fn init(&self) -> Result<u64, String> {
        Ok(0)
    }

    fn process(&self, local: &mut u64, x: u64, ctx: &mut NodeContext<u64, String>) -> Result<(), String> {
        spin(5);
        *local += 1;
        // `>=`, not `==`: a retired worker's count merged in can take the
        // count past the interval.
        if *local >= FLUSH_EVERY {
            self.total.fetch_add(std::mem::take(local), Ordering::Relaxed);
        }
        ctx.emit(x);
        Ok(())
    }
}

/// Live totals: monotonic, never more than was sent, behind what came out
/// by a few intervals, and exact once the merged rest is added at join. A
/// pause in the middle makes the scaler retire workers, whose counts are
/// merged into those that stay.
#[test]
fn live_totals_from_periodic_flushes() {
    const ITEMS: u64 = 60_000;
    let total = Arc::new(AtomicU64::new(0));
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.flow_scaling();
    let input = builder.input();
    let output = builder.add_node(
        input,
        node_with_state_merge("count", Count { total: Arc::clone(&total) }, |into: &mut u64, from: u64| {
            *into += from;
            Ok(())
        })
        .scalable_threads(1, 8),
    );
    let pipefitter = PipefitterWithState::start(
        PipefitterConfig::default().sample_interval(Duration::from_millis(5)),
        builder.finish_with_merged_state::<u64, u64>(output),
    )
    .unwrap();
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    let fed = Arc::new(AtomicU64::new(0));
    let (resume, resumed) = std::sync::mpsc::channel::<()>();
    let feeder = {
        let fed = Arc::clone(&fed);
        thread::spawn(move || {
            for x in 0..ITEMS {
                if x == ITEMS / 2 {
                    resumed.recv().unwrap();
                }
                fed.fetch_add(1, Ordering::Relaxed);
                sender.send(x).unwrap();
            }
        })
    };
    let workers = || pipefitter.get_telemetry().node("count").unwrap().active_threads;
    let (mut out, mut last, mut most_workers) = (0u64, 0u64, 0);
    while out < ITEMS {
        receiver.recv().unwrap();
        out += 1;
        if out == ITEMS / 2 {
            // The pause: wait for the idle node to be scaled back to one
            // worker, then go on.
            let until = Instant::now() + Duration::from_secs(10);
            while workers() > 1 && Instant::now() < until {
                thread::sleep(Duration::from_millis(5));
            }
            assert_eq!(workers(), 1, "no worker was retired during the pause");
            resume.send(()).unwrap();
        }
        if out % 997 == 0 {
            most_workers = most_workers.max(workers());
            let now = total.load(Ordering::Relaxed);
            assert!(now >= last, "went back from {last} to {now}");
            // Never more than was sent. Behind what came out by what the
            // workers hold: less than an interval each, plus counts merged
            // in from retired workers until the next item flushes them.
            assert!(now <= fed.load(Ordering::Relaxed), "{now} counted, more than was sent");
            assert!(out <= now + 16 * FLUSH_EVERY, "{now} lags {out} out");
            last = now;
        }
    }
    feeder.join().unwrap();
    pipefitter.shutdown();
    let rest: u64 = pipefitter.join_merged().unwrap();
    assert!(most_workers > 1, "the node never scaled up, so nothing was merged");
    assert_eq!(total.load(Ordering::Relaxed) + rest, ITEMS);
}

/// A source thread that runs until the pipeline stops: a bounded input
/// holds it back to the pace of the pipeline, and its next send fails once
/// the pipeline aborts, so it ends without a flag of its own.
#[test]
fn a_source_thread_follows_backpressure_and_abort() {
    let processed = Arc::new(AtomicU64::new(0));
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    builder.bounded_link(input, 64);
    let counter = Arc::clone(&processed);
    let output = builder.add_node(
        input,
        inline_node(
            "slow",
            || -> Result<(), String> { Ok(()) },
            move |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                spin(200);
                counter.fetch_add(1, Ordering::Relaxed);
                ctx.emit(x);
                Ok(())
            },
        )
        .fixed_threads(2),
    );
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let receiver = pipefitter.receiver();
    let drain = thread::spawn(move || while receiver.recv().is_ok() {});
    let sent = Arc::new(AtomicU64::new(0));
    let ended = Arc::new(AtomicBool::new(false));
    let source = {
        let sender = pipefitter.sender();
        let (sent, ended) = (Arc::clone(&sent), Arc::clone(&ended));
        thread::spawn(move || {
            let mut x = 0;
            while sender.send(x).is_ok() {
                sent.fetch_add(1, Ordering::Relaxed);
                x += 1;
            }
            ended.store(true, Ordering::Release);
        })
    };
    thread::sleep(Duration::from_millis(300));
    let (sent_now, done_now) = (sent.load(Ordering::Relaxed), processed.load(Ordering::Relaxed));
    assert!(done_now > 100, "only {done_now} processed");
    assert!(
        sent_now <= done_now + 64 + 2 + 4,
        "the source ran ahead: {sent_now} sent, {done_now} processed"
    );
    pipefitter.abort();
    let stopped = Instant::now();
    source.join().unwrap();
    assert!(ended.load(Ordering::Acquire));
    assert!(stopped.elapsed() < Duration::from_secs(1), "the source took {:?} to stop", stopped.elapsed());
    pipefitter.join().unwrap();
    drain.join().unwrap();
}

/// Two sources of different kinds, two kinds of result: one enum each way,
/// and `epoch_sources(2)` keeps the merged stream identical at any worker
/// count.
#[derive(Clone, Copy, Debug, PartialEq)]
enum In {
    Reading(f64),
    Setpoint(u32),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Out {
    Value(u64),
    Ack(u32),
}

fn mixed(workers: usize) -> Vec<(u64, Vec<Out>)> {
    let mut builder = PipelineGraphBuilder::<In, String>::new();
    builder.epoch_sources(2);
    let input = builder.input();
    let output = builder.add_node(
        input,
        inline_node(
            "handle",
            || -> Result<(), String> { Ok(()) },
            |_: &mut (), item: In, ctx: &mut NodeContext<Out, String>| {
                match item {
                    In::Reading(r) => {
                        if (r as u64) % 4 == 0 {
                            spin(50);
                        }
                        ctx.emit(Out::Value((r.sqrt() * 1e6) as u64));
                    }
                    In::Setpoint(s) => ctx.emit(Out::Ack(s)),
                }
                Ok(())
            },
        )
        .fixed_threads(workers),
    );
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let mut sensor = pipefitter.epoch_sender().unwrap();
    let mut operator = pipefitter.epoch_sender().unwrap();
    let sensor = thread::spawn(move || {
        for epoch in 0..30u64 {
            for i in 0..25 {
                sensor.send(In::Reading((epoch * 100 + i) as f64)).unwrap();
            }
            sensor.close_epoch(epoch).unwrap();
        }
    });
    let operator = thread::spawn(move || {
        for epoch in 0..30u64 {
            if epoch % 3 == 0 {
                operator.send(In::Setpoint(epoch as u32)).unwrap();
            }
            operator.close_epoch(epoch).unwrap();
        }
    });
    let mut receiver = pipefitter.epoch_receiver();
    let mut out = Vec::new();
    let mut current = Vec::new();
    while out.len() < 30 {
        match receiver.recv().unwrap() {
            EpochEvent::Item { value, .. } => current.push(value),
            EpochEvent::EndOfEpoch { epoch } => out.push((epoch, std::mem::take(&mut current))),
            EpochEvent::Untagged(_) => unreachable!(),
        }
    }
    sensor.join().unwrap();
    operator.join().unwrap();
    pipefitter.shutdown();
    pipefitter.join().unwrap();
    out
}

#[test]
fn several_kinds_of_input_and_output() {
    let one = mixed(1);
    assert_eq!(one[3].1[1], Out::Ack(3), "the setpoint follows the first reading");
    assert_eq!(one[3].1.iter().filter(|o| matches!(o, Out::Value(_))).count(), 25);
    assert_eq!(mixed(8), one);
}
