//! Per-node error policy: skip or report a failed item instead of stopping.
#![cfg(feature = "error-policy")]

use pipefitter::{
    EpochEvent, KeyStep, KeyedNode, Node, NodeContext, OnError, PipelineGraphBuilder, Pipefitter,
    PipefitterConfig, PipefitterError, inline_node, keyed_node, node, ordered_node,
};
use std::time::Duration;

/// Parses a record; every record whose number is a multiple of `bad_every`
/// is "corrupt".
fn parser(bad_every: u64) -> impl Fn(&mut (), u64, &mut NodeContext<u64, String>) -> Result<(), String>
+ Send
+ Sync
+ 'static {
    move |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
        if x % bad_every == 0 {
            return Err(format!("record {x} is corrupt"));
        }
        ctx.emit(x);
        Ok(())
    }
}

fn one_node(policy: OnError, limit: Option<u64>, scaled: bool) -> Pipefitter<u64, u64, String> {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    if scaled {
        builder.flow_scaling();
    }
    let input = builder.input();
    let mut spec = inline_node("parse", || -> Result<(), String> { Ok(()) }, parser(10))
        .scalable_threads(1, if scaled { 4 } else { 1 })
        .on_error(policy);
    if let Some(limit) = limit {
        spec = spec.error_limit(limit);
    }
    let output = builder.add_node(input, spec);
    Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap()
}

#[test]
fn skip_drops_failed_items_and_counts_them() {
    for scaled in [false, true] {
        let pipefitter = one_node(OnError::Skip, None, scaled);
        assert!(pipefitter.errors().is_none(), "nothing reports");
        let counts = {
            let sender = pipefitter.sender();
            for x in 1..=1_000 {
                sender.send(x).unwrap();
            }
            let receiver = pipefitter.receiver();
            let mut out: Vec<u64> = (0..900)
                .map(|_| receiver.recv_timeout(Duration::from_secs(5)).unwrap())
                .collect();
            out.sort();
            assert_eq!(out, (1..=1_000).filter(|x| x % 10 != 0).collect::<Vec<_>>());
            pipefitter.error_counts()
        };
        assert_eq!(counts.len(), 1);
        assert_eq!(counts[0].node, "parse");
        assert_eq!(counts[0].skipped, 100);
        pipefitter.shutdown();
        pipefitter.join().unwrap();
    }
}

#[test]
fn report_sends_each_error_with_its_node() {
    let pipefitter = one_node(OnError::Report, None, true);
    let errors = pipefitter.errors().expect("a node reports");
    let outputs = pipefitter.run_all(1..=1_000u64).unwrap();
    assert_eq!(outputs.len(), 900);
    let mut reported = Vec::new();
    while let Some(error) = errors.recv_timeout(Duration::from_secs(1)) {
        assert_eq!(error.node, "parse");
        assert!(error.worker.starts_with("parse/"), "{}", error.worker);
        assert_eq!(error.epoch, None);
        reported.push(error.error);
    }
    reported.sort();
    let mut expected: Vec<String> = (1..=100u64)
        .map(|k| format!("record {} is corrupt", k * 10))
        .collect();
    expected.sort();
    assert_eq!(reported, expected);
    // The pipeline has finished: the receiver ends.
    assert!(errors.recv().is_none());
}

#[test]
fn the_error_past_the_limit_stops_the_pipeline() {
    let pipefitter = one_node(OnError::Skip, Some(5), false);
    let error = pipefitter.run_all(1..=1_000u64).unwrap_err();
    assert_eq!(error.source_name(), Some("parse/pipe-worker-0"));
    assert_eq!(error.into_user_error().ok().as_deref(), Some("record 60 is corrupt"));
}

#[test]
fn stop_is_the_default() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    let output = builder.add_node(
        input,
        inline_node("parse", || -> Result<(), String> { Ok(()) }, parser(10)).fixed_threads(1),
    );
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    assert!(pipefitter.run_all(1..=100u64).is_err());
}

#[test]
fn a_panic_still_stops_the_pipeline() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    let spec = inline_node(
        "explode",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
            assert!(x != 50, "boom");
            ctx.emit(x);
            Ok(())
        },
    )
    .fixed_threads(1)
    .on_error(OnError::Skip);
    let output = builder.add_node(input, spec);
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    assert!(matches!(
        pipefitter.run_all(1..=100u64),
        Err(PipefitterError::NodePanicked { .. })
    ));
}

#[test]
fn unread_reports_are_counted_not_queued() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    let spec = inline_node("parse", || -> Result<(), String> { Ok(()) }, parser(1))
        .fixed_threads(1)
        .on_error(OnError::Report);
    let output = builder.add_node(input, spec);
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let sender = pipefitter.sender();
    for x in 1..=3_000u64 {
        sender.send(x).unwrap();
    }
    let since = std::time::Instant::now();
    while pipefitter.error_counts()[0].skipped < 3_000 {
        assert!(since.elapsed() < Duration::from_secs(30), "{:?}", pipefitter.error_counts());
        std::thread::sleep(Duration::from_millis(5));
    }
    let count = pipefitter.error_counts().remove(0);
    assert_eq!(count.unreported, 3_000 - pipefitter::REPORT_QUEUE as u64);
    pipefitter.shutdown();
    pipefitter.join().unwrap();
}

struct Sum;

impl Node for Sum {
    type Input = u64;
    type Output = u64;
    type Error = String;
    type State = u64;

    fn init(&self) -> Result<u64, String> {
        Ok(0)
    }

    fn process(&self, sum: &mut u64, x: u64, _: &mut NodeContext<u64, String>) -> Result<(), String> {
        *sum += x;
        Ok(())
    }

    fn end_epoch(&self, sum: &mut u64, _: u64, ctx: &mut NodeContext<u64, String>) -> Result<(), String> {
        ctx.emit(std::mem::take(sum));
        Ok(())
    }
}

/// In epoch mode a skipped item still finishes its epoch, so the epoch
/// closes and the ordered sum covers exactly the items that passed.
#[test]
fn skipped_items_still_close_their_epoch() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.enable_epochs();
    let input = builder.input();
    let parsed = builder.add_node(
        input,
        inline_node("parse", || -> Result<(), String> { Ok(()) }, parser(10))
            .scalable_threads(2, 4)
            .on_error(OnError::Report),
    );
    let sums = builder.add_node(parsed, ordered_node("sum", Sum));
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(sums)).unwrap();
    let errors = pipefitter.errors().unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    let mut receiver = pipefitter.epoch_receiver();
    for epoch in 0..20u64 {
        for x in 1..=100 {
            sender.send(epoch * 1_000 + x).unwrap();
        }
        sender.close_epoch(epoch).unwrap();
    }
    for epoch in 0..20u64 {
        let (got, values) = receiver.recv_epoch().unwrap();
        assert_eq!(got, epoch);
        let expected: u64 = (1..=100)
            .map(|x| epoch * 1_000 + x)
            .filter(|x| x % 10 != 0)
            .sum();
        assert_eq!(values, vec![expected]);
    }
    pipefitter.shutdown();
    pipefitter.join().unwrap();
    let mut epochs = Vec::new();
    while let Some(error) = errors.try_recv() {
        epochs.push(error.epoch.unwrap());
    }
    assert_eq!(epochs.len(), 200);
    assert!(epochs.iter().all(|&e| e < 20));
    // Unused: keep the EpochEvent import honest.
    let _ = EpochEvent::<u64>::EndOfEpoch { epoch: 0 };
}

#[test]
fn ordered_nodes_refuse_a_policy() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.enable_epochs();
    let input = builder.input();
    let sums = builder.add_node(input, ordered_node("sum", Sum).on_error(OnError::Skip));
    let result = Pipefitter::start(PipefitterConfig::default(), builder.finish(sums));
    assert!(matches!(result, Err(PipefitterError::InvalidGraph { .. })));
}

struct CountPerKey;

impl KeyedNode for CountPerKey {
    type Input = (u64, u64);
    type Output = (u64, u64);
    type Error = String;
    type Key = u64;
    type KeyState = u64;

    fn key(&self, item: &(u64, u64)) -> u64 {
        item.0
    }

    fn start_key(&self, _: &u64) -> Result<u64, String> {
        Ok(0)
    }

    fn process(
        &self,
        _: &u64,
        count: &mut u64,
        (_, x): (u64, u64),
        _: &mut NodeContext<(u64, u64), String>,
    ) -> Result<KeyStep, String> {
        if x == u64::MAX {
            return Ok(KeyStep::End);
        }
        if x % 7 == 0 {
            return Err(format!("bad {x}"));
        }
        *count += 1;
        Ok(KeyStep::Continue)
    }

    fn end_key(&self, key: u64, count: u64, ctx: &mut NodeContext<(u64, u64), String>) -> Result<(), String> {
        ctx.emit((key, count));
        Ok(())
    }
}

/// A keyed node skips the bad item and the key's state carries on.
#[test]
fn keyed_nodes_skip_an_item_and_keep_the_key() {
    let mut builder = PipelineGraphBuilder::<(u64, u64), String>::new();
    let input = builder.input();
    let output = builder.add_node(
        input,
        keyed_node("count", CountPerKey)
            .scalable_threads(2, 4)
            .on_error(OnError::Skip),
    );
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let mut items = Vec::new();
    for key in 0..10u64 {
        for x in 1..=70 {
            items.push((key, x));
        }
        items.push((key, u64::MAX));
    }
    let mut out = pipefitter.run_all(items).unwrap();
    out.sort();
    assert_eq!(out, (0..10).map(|k| (k, 60)).collect::<Vec<_>>());
}

/// The feature is per node: one node skips, a later one still stops.
#[test]
fn policies_are_per_node() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    let parsed = builder.add_node(
        input,
        inline_node("parse", || -> Result<(), String> { Ok(()) }, parser(10))
            .fixed_threads(1)
            .on_error(OnError::Skip),
    );
    let checked = builder.add_node(
        parsed,
        node(
            "check",
            pipefitter_test_strict(),
        )
        .fixed_threads(1),
    );
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(checked)).unwrap();
    let error = pipefitter.run_all(1..=100u64).unwrap_err();
    assert_eq!(error.into_user_error().ok().as_deref(), Some("53 is not allowed"));
}

struct Strict;

impl Node for Strict {
    type Input = u64;
    type Output = u64;
    type Error = String;
    type State = ();

    fn init(&self) -> Result<(), String> {
        Ok(())
    }

    fn process(&self, _: &mut (), x: u64, ctx: &mut NodeContext<u64, String>) -> Result<(), String> {
        if x == 53 {
            return Err("53 is not allowed".into());
        }
        ctx.emit(x);
        Ok(())
    }
}

fn pipefitter_test_strict() -> Strict {
    Strict
}

/// In epoch mode, a keyed node that skips bad items still closes every
/// epoch, and each epoch's results are the same at any worker count.
#[test]
fn keyed_nodes_skip_in_epoch_mode() {
    let run = |workers: usize| {
        let mut builder = PipelineGraphBuilder::<(u64, u64), String>::new();
        builder.enable_epochs();
        let input = builder.input();
        let output = builder.add_node(
            input,
            keyed_node("count", CountPerKey)
                .fixed_threads(workers)
                .on_error(OnError::Report),
        );
        let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
        let errors = pipefitter.errors().unwrap();
        let mut sender = pipefitter.epoch_sender().unwrap();
        let mut receiver = pipefitter.epoch_receiver();
        let feeder = std::thread::spawn(move || {
            for epoch in 0..30u64 {
                for key in 0..6u64 {
                    for x in 1..=14 {
                        sender.send((key, epoch * 100 + x)).unwrap();
                    }
                    sender.send((key, u64::MAX)).unwrap();
                }
                sender.close_epoch(epoch).unwrap();
            }
        });
        let mut out = Vec::new();
        for epoch in 0..30u64 {
            let mut values = Vec::new();
            loop {
                match receiver
                    .recv_timeout(Duration::from_secs(5))
                    .expect("an epoch with skipped items never closed")
                {
                    EpochEvent::Item { value, .. } => values.push(value),
                    EpochEvent::EndOfEpoch { epoch: got } => {
                        assert_eq!(got, epoch);
                        break;
                    }
                    EpochEvent::Untagged(_) => unreachable!(),
                }
            }
            out.push(values);
        }
        feeder.join().unwrap();
        pipefitter.shutdown();
        pipefitter.join().unwrap();
        let mut reported = 0;
        while let Some(error) = errors.try_recv() {
            assert!(error.epoch.is_some());
            reported += 1;
        }
        (out, reported)
    };
    let (one, reported) = run(1);
    let bad_per_epoch = |epoch: u64| (1..=14).filter(|x| (epoch * 100 + x) % 7 == 0).count() as u64;
    assert_eq!(reported, (0..30).map(|e| 6 * bad_per_epoch(e)).sum::<u64>());
    for (epoch, values) in one.iter().enumerate() {
        let good = 14 - bad_per_epoch(epoch as u64);
        assert_eq!(*values, (0..6).map(|k| (k, good)).collect::<Vec<_>>());
    }
    assert_eq!(run(4).0, one);
}
