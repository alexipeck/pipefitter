//! Several epoch senders feeding the same epochs (`epoch_sources`).

use pipefitter::{
    EpochEvent, Node, NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig, inline_node,
    ordered_node,
};
use std::thread;
use std::time::Duration;

const SOURCES: u64 = 3;

/// A scalable stage that takes a while, then an ordered floating-point sum
/// per epoch: its result depends on the order it sees items in.
struct FloatSum;

impl Node for FloatSum {
    type Input = f64;
    type Output = f64;
    type Error = String;
    type State = f64;

    fn init(&self) -> Result<f64, String> {
        Ok(0.0)
    }

    fn process(&self, sum: &mut f64, x: f64, _: &mut NodeContext<f64, String>) -> Result<(), String> {
        *sum = *sum * 0.999 + x;
        Ok(())
    }

    fn end_epoch(&self, sum: &mut f64, _: u64, ctx: &mut NodeContext<f64, String>) -> Result<(), String> {
        ctx.emit(std::mem::take(sum));
        Ok(())
    }
}

fn pipeline(workers: usize, window: usize) -> Pipefitter<f64, f64, String> {
    let mut builder = PipelineGraphBuilder::<f64, String>::new();
    builder.epoch_sources(SOURCES as usize).epoch_window(window);
    let input = builder.input();
    let scaled = builder.add_node(
        input,
        inline_node(
            "work",
            || -> Result<(), String> { Ok(()) },
            |_: &mut (), x: f64, ctx: &mut NodeContext<f64, String>| {
                // Uneven work, so workers finish out of order.
                if (x as u64) % 5 == 0 {
                    thread::sleep(Duration::from_micros(200));
                }
                ctx.emit(x.sqrt());
                Ok(())
            },
        )
        .fixed_threads(workers),
    );
    let sums = builder.add_node(scaled, ordered_node("sum", FloatSum));
    Pipefitter::start(PipefitterConfig::default(), builder.finish(sums)).unwrap()
}

/// Each source runs on its own thread at its own pace; `lag` slows one down.
fn run(workers: usize, window: usize, epochs: u64, lag: bool) -> Vec<(u64, Vec<u64>)> {
    let pipefitter = pipeline(workers, window);
    let feeders: Vec<_> = (0..SOURCES)
        .map(|source| {
            let mut sender = pipefitter.epoch_sender().unwrap();
            thread::spawn(move || {
                for epoch in 0..epochs {
                    // Different counts per source and per epoch, some empty.
                    let count = (epoch + source * 7) % 13;
                    for i in 0..count {
                        sender.send((epoch * 1_000 + source * 100 + i) as f64).unwrap();
                    }
                    if lag && source == 2 {
                        thread::sleep(Duration::from_millis(2));
                    }
                    sender.close_epoch(epoch).unwrap();
                }
            })
        })
        .collect();
    assert!(pipefitter.epoch_sender().is_err(), "only {SOURCES} senders");
    let mut receiver = pipefitter.epoch_receiver();
    let mut out = Vec::new();
    for _ in 0..epochs {
        let (epoch, sums) = receiver.recv_epoch().unwrap();
        out.push((epoch, sums.into_iter().map(f64::to_bits).collect()));
    }
    for feeder in feeders {
        feeder.join().unwrap();
    }
    pipefitter.shutdown();
    pipefitter.join().unwrap();
    out
}

#[test]
fn results_are_identical_at_any_worker_count() {
    let one = run(1, 64, 60, false);
    assert_eq!(one.len(), 60);
    for (index, (epoch, sums)) in one.iter().enumerate() {
        assert_eq!(*epoch, index as u64);
        assert_eq!(sums.len(), 1);
    }
    for workers in [2, 8] {
        assert_eq!(run(workers, 64, 60, false), one, "{workers} workers");
    }
    // A slow source and a small window: epochs wait for it, nothing is lost
    // and nothing changes.
    assert_eq!(run(8, 4, 60, true), one, "lagging source, window 4");
}

/// The order of an epoch's items is by seq, then by source: the k-th item
/// of every source comes before any source's (k+1)-th.
#[test]
fn items_interleave_by_seq_then_source() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.epoch_sources(SOURCES as usize);
    let input = builder.input();
    let output = builder.add_node(
        input,
        inline_node(
            "pass",
            || -> Result<(), String> { Ok(()) },
            |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                ctx.emit(x);
                Ok(())
            },
        )
        .fixed_threads(4),
    );
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let mut senders: Vec<_> = (0..SOURCES).map(|_| pipefitter.epoch_sender().unwrap()).collect();
    for (source, sender) in senders.iter_mut().enumerate() {
        for i in 0..3u64 {
            sender.send(source as u64 * 10 + i).unwrap();
        }
        sender.close_epoch(0).unwrap();
    }
    let mut receiver = pipefitter.epoch_receiver();
    let mut items = Vec::new();
    loop {
        match receiver.recv().unwrap() {
            EpochEvent::Item { value, .. } => items.push(value),
            EpochEvent::EndOfEpoch { epoch } => {
                assert_eq!(epoch, 0);
                break;
            }
            EpochEvent::Untagged(_) => unreachable!(),
        }
    }
    assert_eq!(items, vec![0, 10, 20, 1, 11, 21, 2, 12, 22]);
    pipefitter.shutdown();
    pipefitter.join().unwrap();
}

/// An epoch is not released until every source closed it.
#[test]
fn an_epoch_waits_for_every_source() {
    let pipefitter = pipeline(2, 8);
    let mut a = pipefitter.epoch_sender().unwrap();
    let mut b = pipefitter.epoch_sender().unwrap();
    let mut c = pipefitter.epoch_sender().unwrap();
    a.send(4.0).unwrap();
    a.close_epoch(0).unwrap();
    b.close_epoch(0).unwrap();
    let mut receiver = pipefitter.epoch_receiver();
    assert!(
        receiver.recv_timeout(Duration::from_millis(200)).is_err(),
        "released before the third source closed"
    );
    c.send(9.0).unwrap();
    c.close_epoch(0).unwrap();
    let mut events = Vec::new();
    while events.len() < 2 {
        events.push(receiver.recv_timeout(Duration::from_secs(2)).unwrap());
    }
    assert!(matches!(events[1], EpochEvent::EndOfEpoch { epoch: 0 }));
    pipefitter.shutdown();
    pipefitter.join().unwrap();
}

#[test]
fn zero_sources_is_refused() {
    let mut builder = PipelineGraphBuilder::<f64, String>::new();
    builder.epoch_sources(0);
    let input = builder.input();
    let sums = builder.add_node(input, ordered_node("sum", FloatSum));
    assert!(Pipefitter::start(PipefitterConfig::default(), builder.finish(sums)).is_err());
}
