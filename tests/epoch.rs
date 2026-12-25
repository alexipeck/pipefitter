//! Epoch mode, panics, bounded links, fixed mode and affinity.

use pipefitter::{
    EpochEvent, IntoNodeSpec, Node, NodeContext, NodeScalePolicy, PipelineGraphBuilder, Pipefitter,
    PipefitterConfig, PipefitterError, PipefitterWithState, epoch_join, inline_node, node, ordered_node,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use thiserror::Error;

#[derive(Debug, Error)]
#[allow(dead_code)]
enum TestError {
    #[error("test error")]
    Test,
}

fn config() -> PipefitterConfig {
    PipefitterConfig {
        sample_interval: Duration::from_millis(1),
        poll_interval: Duration::from_millis(1),
        global_worker_cap: Some(32),
        csv_telemetry: None,
    }
}

/// Mixed-magnitude values: their f64 sum depends on the summation order.
fn value(epoch: u64, i: u64) -> f64 {
    let x = (epoch * 1_000 + i) as f64;
    (x * 1.37).sin() * 10f64.powi(((i % 7) as i32) * 4 - 8)
}

/// An identical (but non-trivial) transform on both fork branches.
struct Transform;

impl Node for Transform {
    type Input = f64;
    type Output = f64;
    type Error = TestError;
    type State = ();

    fn init(&self) -> Result<(), TestError> {
        Ok(())
    }

    fn process(&self, _: &mut (), input: f64, ctx: &mut NodeContext<f64, TestError>) -> Result<(), TestError> {
        // A little jitter so workers interleave differently from run to run.
        // ~20 us of work, plus jitter, so the scaler has something to scale.
        let until = Instant::now() + Duration::from_micros(15 + (input.to_bits() & 15));
        while Instant::now() < until {
            std::hint::spin_loop();
        }
        if (input.to_bits() & 7) == 0 {
            std::thread::yield_now();
        }
        ctx.emit(input * 1.000_001 + input.abs().sqrt() * 1e-3);
        Ok(())
    }
}

/// Ordered per-epoch f64 sum, emitted at the end of each epoch.
struct EpochSum;

impl Node for EpochSum {
    type Input = f64;
    type Output = f64;
    type Error = TestError;
    type State = f64;

    fn init(&self) -> Result<f64, TestError> {
        Ok(0.0)
    }

    fn process(&self, sum: &mut f64, input: f64, _: &mut NodeContext<f64, TestError>) -> Result<(), TestError> {
        *sum += input;
        Ok(())
    }

    fn end_epoch(&self, sum: &mut f64, _epoch: u64, ctx: &mut NodeContext<f64, TestError>) -> Result<(), TestError> {
        ctx.emit(*sum);
        *sum = 0.0;
        Ok(())
    }
}

const EPOCHS: u64 = 12;
const ITEMS: u64 = 200;

/// Auto-scaling from 1 worker up to `workers`, with a fast policy.
fn scaling(workers: usize) -> NodeScalePolicy {
    NodeScalePolicy {
        initial_threads: 1,
        max_threads: workers,
        target_queue_seconds: 0.001,
        low_queue_seconds: 0.001,
        scale_down_after: Duration::from_millis(10),
        underutilized_busy_ratio: 0.95,
    }
}

/// Returns the per-epoch sum bits and the most workers any node had.
fn run_fork_join(workers: usize) -> (Vec<u64>, usize) {
    run_fork_join_with(workers, false)
}

/// The same graph under the default scaler or under flow scaling.
fn run_fork_join_with(workers: usize, flow_scaling: bool) -> (Vec<u64>, usize) {
    let mut builder = PipelineGraphBuilder::<f64, TestError>::new();
    builder.enable_epochs();
    if flow_scaling {
        builder.flow_scaling();
    }
    let input = builder.input();
    let prepared = builder.add_node(input, node("prepare", Transform).with_scale_policy(scaling(workers)));
    let joined = builder.link::<f64>();
    builder.add_node_to(prepared, node("left", Transform).with_scale_policy(scaling(workers)), joined);
    builder.add_node_to(prepared, node("right", Transform).with_scale_policy(scaling(workers)), joined);
    let resequenced = builder.add_node(joined, epoch_join::<f64, TestError>("join"));
    let sums = builder.add_node(resequenced, ordered_node("sum", EpochSum).with_scale_policy(scaling(workers)));
    let pipefitter = Pipefitter::start(config(), builder.finish(sums)).unwrap();
    let mut max_threads = 0;

    let mut sender = pipefitter.epoch_sender().unwrap();
    let mut receiver = pipefitter.epoch_receiver();
    for epoch in 0..EPOCHS {
        for i in 0..ITEMS {
            sender.send(value(epoch, i)).unwrap();
        }
        sender.close_epoch(epoch).unwrap();
    }
    let mut bits = Vec::new();
    for expected in 0..EPOCHS {
        let (epoch, items) = receiver.recv_epoch().unwrap();
        assert_eq!(epoch, expected);
        assert_eq!(items.len(), 1);
        bits.push(items[0].to_bits());
        let telemetry = pipefitter.get_telemetry();
        for node in &telemetry.nodes[..3] {
            max_threads = max_threads.max(node.active_threads);
        }
    }
    pipefitter.join().unwrap();
    (bits, max_threads)
}

#[test]
fn fork_join_epoch_sums_are_bit_identical_across_runs_and_worker_counts() {
    // The test can fail: the sum depends on the order.
    let forward: f64 = (0..ITEMS).map(|i| value(0, i)).sum();
    let backward: f64 = (0..ITEMS).rev().map(|i| value(0, i)).sum();
    assert_ne!(forward.to_bits(), backward.to_bits(), "values must be order-sensitive");

    let (reference, _) = run_fork_join(1);
    for workers in [1, 2, 8] {
        let mut most = 0;
        for _ in 0..20 {
            let (bits, max_threads) = run_fork_join(workers);
            assert_eq!(bits, reference, "workers = {workers}");
            most = most.max(max_threads);
        }
        assert!(most <= workers);
        if workers > 1 {
            assert!(most > 1, "auto-scaling never added a worker (workers = {workers})");
        }
    }
}

#[test]
fn fork_join_epoch_sums_are_bit_identical_under_flow_scaling() {
    let (reference, _) = run_fork_join(1);
    let mut most = 0;
    for _ in 0..20 {
        let (bits, max_threads) = run_fork_join_with(8, true);
        assert_eq!(bits, reference);
        most = most.max(max_threads);
    }
    assert!(most <= 8);
    assert!(most > 1, "flow scaling never added a worker");
}

struct SlowTag;

impl Node for SlowTag {
    type Input = u64;
    type Output = (u64, u64);
    type Error = TestError;
    type State = ();

    fn init(&self) -> Result<(), TestError> {
        Ok(())
    }

    fn process(&self, _: &mut (), input: u64, ctx: &mut NodeContext<(u64, u64), TestError>) -> Result<(), TestError> {
        std::thread::sleep(Duration::from_micros(200 + (input * 37 % 5) * 150));
        // Emit (epoch the item says it belongs to, value).
        ctx.emit((input / 1_000, input));
        Ok(())
    }
}

#[test]
fn stoppers_release_whole_epochs_in_order_with_several_in_flight() {
    let mut builder = PipelineGraphBuilder::<u64, TestError>::new();
    builder.enable_epochs();
    let input = builder.input();
    let output = builder.add_node(input, node("slow", SlowTag).fixed_threads(4));
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    let mut receiver = pipefitter.epoch_receiver();

    const PER_EPOCH: u64 = 25;
    let mut max_open = 0;
    for epoch in 0..8u64 {
        for i in 0..PER_EPOCH {
            sender.send(epoch * 1_000 + i).unwrap();
        }
        sender.close_epoch(epoch).unwrap();
        max_open = max_open.max(pipefitter.open_epochs());
    }
    assert!(max_open > 1, "several epochs should be in flight, saw {max_open}");

    for expected in 0..8u64 {
        let mut seen = Vec::new();
        loop {
            match receiver.recv_timeout(Duration::from_secs(5)).unwrap() {
                EpochEvent::Item { tag, value } => {
                    assert_eq!(tag.epoch, expected, "epochs must not mix");
                    assert_eq!(value.0, expected, "item from another epoch");
                    seen.push(tag.seq);
                }
                EpochEvent::EndOfEpoch { epoch } => {
                    assert_eq!(epoch, expected);
                    break;
                }
                EpochEvent::Untagged(_) => panic!("unexpected untagged item"),
            }
        }
        assert_eq!(seen, (0..PER_EPOCH).collect::<Vec<_>>(), "all items, in seq order");
    }
    let started = Instant::now();
    pipefitter.join().unwrap();
    assert!(started.elapsed() < Duration::from_secs(1));
}

#[test]
fn close_out_of_order_is_rejected() {
    let mut builder = PipelineGraphBuilder::<u64, TestError>::new();
    builder.enable_epochs();
    let input = builder.input();
    let output = builder.add_node(input, node("slow", SlowTag));
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    assert!(pipefitter.epoch_sender().is_err(), "only one epoch sender");
    assert!(sender.close_epoch(3).is_err());
    sender.close_epoch(0).unwrap();
    assert_eq!(sender.current_epoch(), 1);
    pipefitter.join().unwrap();
}

#[test]
fn untagged_items_still_flow_in_epoch_mode() {
    let mut builder = PipelineGraphBuilder::<u64, TestError>::new();
    builder.enable_epochs();
    let input = builder.input();
    let output = builder.add_node(input, node("slow", SlowTag));
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    let plain = pipefitter.sender();
    let receiver = pipefitter.receiver();
    let mut epochs = pipefitter.epoch_sender().unwrap();
    epochs.send(5).unwrap();
    epochs.close_epoch(0).unwrap();
    plain.send(7).unwrap();
    let mut got = vec![receiver.recv().unwrap().1, receiver.recv().unwrap().1];
    got.sort();
    assert_eq!(got, vec![5, 7], "plain receiver skips the end-of-epoch marker");
    pipefitter.join().unwrap();
}

/// Emits its epoch number at the end of each epoch.
struct EpochNumber;

impl Node for EpochNumber {
    type Input = u32;
    type Output = u64;
    type Error = TestError;
    type State = ();

    fn init(&self) -> Result<(), TestError> {
        Ok(())
    }

    fn process(&self, _: &mut (), _: u32, _: &mut NodeContext<u64, TestError>) -> Result<(), TestError> {
        Ok(())
    }

    fn end_epoch(&self, _: &mut (), epoch: u64, ctx: &mut NodeContext<u64, TestError>) -> Result<(), TestError> {
        ctx.emit(epoch);
        Ok(())
    }
}

/// Emits a label for each epoch.
struct EpochLabel;

impl Node for EpochLabel {
    type Input = u32;
    type Output = String;
    type Error = TestError;
    type State = u32;

    fn init(&self) -> Result<u32, TestError> {
        Ok(0)
    }

    fn process(&self, count: &mut u32, _: u32, _: &mut NodeContext<String, TestError>) -> Result<(), TestError> {
        *count += 1;
        Ok(())
    }

    fn end_epoch(&self, count: &mut u32, epoch: u64, ctx: &mut NodeContext<String, TestError>) -> Result<(), TestError> {
        ctx.emit(format!("e{epoch}"));
        *count = 0;
        Ok(())
    }
}

#[test]
fn zip_by_epoch_pairs_one_result_from_each_input() {
    let mut builder = PipelineGraphBuilder::<u32, TestError>::new();
    let input = builder.input();
    let numbers = builder.add_node(input, ordered_node("numbers", EpochNumber).fixed_threads(2));
    let labels = builder.add_node(input, ordered_node("labels", EpochLabel).fixed_threads(2));
    let zipped = builder.add_epoch_zip2(numbers, labels, "zip");
    let pipefitter = Pipefitter::start(config(), builder.finish(zipped)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    let mut receiver = pipefitter.epoch_receiver();
    for epoch in 0..20u64 {
        for i in 0..(epoch as u32 % 4) {
            sender.send(i).unwrap();
        }
        sender.close_epoch(epoch).unwrap();
    }
    for expected in 0..20u64 {
        let (epoch, pairs) = receiver.recv_epoch().unwrap();
        assert_eq!(epoch, expected);
        assert_eq!(pairs, vec![(expected, format!("e{expected}"))]);
    }
    pipefitter.join().unwrap();
}

#[test]
fn zip3_pairs_three_inputs() {
    let mut builder = PipelineGraphBuilder::<u32, TestError>::new();
    let input = builder.input();
    let a = builder.add_node(input, ordered_node("a", EpochNumber));
    let b = builder.add_node(input, ordered_node("b", EpochLabel));
    let c = builder.add_node(input, ordered_node("c", EpochNumber));
    let zipped = builder.add_epoch_zip3(a, b, c, "zip3");
    let pipefitter = Pipefitter::start(config(), builder.finish(zipped)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    let mut receiver = pipefitter.epoch_receiver();
    for epoch in 0..5u64 {
        sender.send(1).unwrap();
        sender.close_epoch(epoch).unwrap();
    }
    for expected in 0..5u64 {
        let (_, triples) = receiver.recv_epoch().unwrap();
        assert_eq!(triples, vec![(expected, format!("e{expected}"), expected)]);
    }
    pipefitter.join().unwrap();
}

#[test]
fn ordered_node_applies_epochs_and_seqs_in_order() {
    struct Record;
    impl Node for Record {
        type Input = u64;
        type Output = Vec<(u64, u64)>;
        type Error = TestError;
        type State = Vec<(u64, u64)>;
        fn init(&self) -> Result<Self::State, TestError> {
            Ok(Vec::new())
        }
        fn process(&self, log: &mut Self::State, input: u64, ctx: &mut NodeContext<Self::Output, TestError>) -> Result<(), TestError> {
            log.push((ctx.epoch().unwrap(), input));
            Ok(())
        }
    }
    let mut builder = PipelineGraphBuilder::<u64, TestError>::new();
    let input = builder.input();
    let jittered = builder.add_node(
        input,
        inline_node(
            "jitter",
            || Ok::<_, TestError>(()),
            |_: &mut (), x: u64, ctx: &mut NodeContext<u64, TestError>| {
                std::thread::sleep(Duration::from_micros((x * 7919) % 400));
                ctx.emit(x);
                Ok(())
            },
        )
        .into_node_spec_fixed(4),
    );
    let recorded = builder.add_node(jittered, ordered_node("record", Record).fixed_threads(4));
    let pipefitter = PipefitterWithState::start(config(), builder.finish_with_state::<_, Vec<(u64, u64)>>(recorded)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    for epoch in 0..6u64 {
        for i in 0..40u64 {
            sender.send(i).unwrap();
        }
        sender.close_epoch(epoch).unwrap();
    }
    let since = Instant::now();
    while pipefitter.open_epochs() > 0 {
        assert!(since.elapsed() < Duration::from_secs(30), "{} epochs stay open", pipefitter.open_epochs());
        std::thread::sleep(Duration::from_millis(2));
    }
    let states = pipefitter.join().unwrap();
    assert_eq!(states.len(), 1, "an ordered node has one shared state");
    let expected: Vec<(u64, u64)> = (0..6u64).flat_map(|e| (0..40u64).map(move |i| (e, i))).collect();
    assert_eq!(states[0], expected);
}

trait FixedSpec {
    fn into_node_spec_fixed(self, n: usize) -> pipefitter::NodeSpec<u64, u64, TestError>;
}

impl<T> FixedSpec for T
where
    T: IntoNodeSpec<TestError, Input = u64, Output = u64>,
{
    fn into_node_spec_fixed(self, n: usize) -> pipefitter::NodeSpec<u64, u64, TestError> {
        self.into_node_spec().fixed_threads(n)
    }
}

#[test]
fn fanout_outputs_get_derived_seqs_and_overflowing_fanout_fails() {
    struct Split;
    impl Node for Split {
        type Input = u64;
        type Output = u64;
        type Error = TestError;
        type State = ();
        fn init(&self) -> Result<(), TestError> {
            Ok(())
        }
        fn process(&self, _: &mut (), x: u64, ctx: &mut NodeContext<u64, TestError>) -> Result<(), TestError> {
            for k in 0..3 {
                ctx.emit(x * 10 + k);
            }
            Ok(())
        }
    }
    let mut builder = PipelineGraphBuilder::<u64, TestError>::new();
    builder.enable_epochs();
    let input = builder.input();
    let output = builder.add_node(input, node("split", Split).max_outputs_per_item(3).fixed_threads(3));
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    let mut receiver = pipefitter.epoch_receiver();
    for x in 0..5 {
        sender.send(x).unwrap();
    }
    sender.close_epoch(0).unwrap();
    let (_, values) = receiver.recv_epoch().unwrap();
    let expected: Vec<u64> = (0..5).flat_map(|x| (0..3).map(move |k| x * 10 + k)).collect();
    assert_eq!(values, expected);
    pipefitter.join().unwrap();

    // Without max_outputs_per_item, a 1:3 node is an epoch error.
    let mut builder = PipelineGraphBuilder::<u64, TestError>::new();
    builder.enable_epochs();
    let input = builder.input();
    let output = builder.add_node(input, node("split", Split));
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    sender.send(1).unwrap();
    let _ = sender.close_epoch(0);
    std::thread::sleep(Duration::from_millis(50));
    let error = pipefitter.join().expect_err("fanout above the declared maximum must fail");
    assert!(matches!(error, PipefitterError::Epoch { .. }), "{error}");
}

struct PanicOn(u64);

impl Node for PanicOn {
    type Input = u64;
    type Output = u64;
    type Error = TestError;
    type State = ();

    fn init(&self) -> Result<(), TestError> {
        Ok(())
    }

    fn process(&self, _: &mut (), input: u64, ctx: &mut NodeContext<u64, TestError>) -> Result<(), TestError> {
        if input == self.0 {
            panic!("boom on {input}");
        }
        ctx.emit(input);
        Ok(())
    }
}

#[test]
fn panic_in_tagged_process_fails_join_within_one_second() {
    let mut builder = PipelineGraphBuilder::<u64, TestError>::new();
    builder.enable_epochs();
    let input = builder.input();
    let output = builder.add_node(input, node("panicky", PanicOn(7)).scalable_threads(2, 4));
    let joined = builder.add_node(output, epoch_join::<u64, TestError>("join"));
    let pipefitter = Pipefitter::start(config(), builder.finish(joined)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    let mut receiver = pipefitter.epoch_receiver();
    for epoch in 0..3u64 {
        for i in 0..5 {
            sender.send(epoch * 5 + i).unwrap();
        }
        sender.close_epoch(epoch).unwrap();
    }
    std::thread::sleep(Duration::from_millis(50));
    let started = Instant::now();
    let error = pipefitter.join().expect_err("panic must fail join");
    assert!(started.elapsed() < Duration::from_secs(1), "join took {:?}", started.elapsed());
    match error {
        PipefitterError::NodePanicked { node, epoch, message, .. } => {
            assert_eq!(node, "panicky");
            assert_eq!(epoch, Some(1));
            assert!(message.contains("boom on 7"), "{message}");
        }
        other => panic!("unexpected error {other}"),
    }
    // The receiver sees the end of the stream instead of hanging.
    let deadline = Instant::now() + Duration::from_secs(1);
    loop {
        match receiver.recv_timeout(Duration::from_millis(100)) {
            Err(pipefitter::RecvOutputError::Closed) => break,
            Ok(_) => {}
            Err(other) => panic!("receiver should close, got {other}"),
        }
        assert!(Instant::now() < deadline, "receiver did not close");
    }
}

#[test]
fn panic_in_untagged_pipeline_no_longer_hangs() {
    let mut builder = PipelineGraphBuilder::<u64, TestError>::new();
    let input = builder.input();
    let output = builder.add_node(input, node("panicky", PanicOn(3)));
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    let sender = pipefitter.sender();
    for i in 0..5 {
        let _ = sender.send(i);
    }
    std::thread::sleep(Duration::from_millis(20));
    let started = Instant::now();
    let error = pipefitter.join().expect_err("panic must fail join");
    assert!(started.elapsed() < Duration::from_secs(1));
    assert!(matches!(error, PipefitterError::NodePanicked { epoch: None, .. }), "{error}");
}

#[test]
fn panic_in_init_and_in_ordered_release_are_reported() {
    struct PanicInit;
    impl Node for PanicInit {
        type Input = u64;
        type Output = u64;
        type Error = TestError;
        type State = ();
        fn init(&self) -> Result<(), TestError> {
            panic!("init boom")
        }
        fn process(&self, _: &mut (), _: u64, _: &mut NodeContext<u64, TestError>) -> Result<(), TestError> {
            Ok(())
        }
    }
    let mut builder = PipelineGraphBuilder::<u64, TestError>::new();
    let input = builder.input();
    let output = builder.add_node(input, node("init", PanicInit));
    let started = Instant::now();
    let result = Pipefitter::start(config(), builder.finish(output)).and_then(|pipefitter| pipefitter.join());
    assert!(matches!(result, Err(PipefitterError::NodePanicked { .. })), "{result:?}");
    assert!(started.elapsed() < Duration::from_secs(1));

    // A panic inside an ordered node's release (run outside the worker loop).
    let mut builder = PipelineGraphBuilder::<u64, TestError>::new();
    let input = builder.input();
    let output = builder.add_node(input, ordered_node("ordered", PanicOn(2)));
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    for i in 0..4 {
        sender.send(i).unwrap();
    }
    sender.close_epoch(0).unwrap();
    std::thread::sleep(Duration::from_millis(30));
    let started = Instant::now();
    let error = pipefitter.join().expect_err("panic must fail join");
    assert!(started.elapsed() < Duration::from_secs(1));
    assert!(matches!(error, PipefitterError::NodePanicked { epoch: Some(0), .. }), "{error}");
}

#[test]
fn a_node_scales_down_while_an_epoch_is_open() {
    let policy = NodeScalePolicy {
        initial_threads: 4,
        max_threads: 4,
        target_queue_seconds: 1.0,
        low_queue_seconds: 10.0,
        // Long enough that the count read after the start is the starting one.
        scale_down_after: Duration::from_millis(100),
        underutilized_busy_ratio: 0.99,
    };
    let mut builder = PipelineGraphBuilder::<u64, TestError>::new();
    builder.enable_epochs();
    let input = builder.input();
    let output = builder.add_node(input, node("idle", SlowTag).with_scale_policy(policy));
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    assert_eq!(pipefitter.get_telemetry().nodes[0].active_threads, 4);
    let mut sender = pipefitter.epoch_sender().unwrap();
    let mut receiver = pipefitter.epoch_receiver();
    // Drain the output as it arrives so output growth does not block scaling.
    let drained = std::thread::spawn(move || receiver.recv_epoch());

    let mut min_threads = usize::MAX;
    let started = Instant::now();
    // Epoch 0 stays open; a trickle of items lets the scaler settle and go on.
    // A second and a half, and as long as it takes to see a worker go.
    let mut i = 0;
    while started.elapsed() < Duration::from_millis(1_500)
        || min_threads == 4 && started.elapsed() < Duration::from_secs(20)
    {
        if i % 4 == 0 {
            sender.send(i).unwrap();
        }
        i += 1;
        assert_eq!(pipefitter.open_epochs(), 1);
        let threads = pipefitter.get_telemetry().nodes[0].active_threads;
        min_threads = min_threads.min(threads);
        assert!(threads >= 1, "node dropped to zero workers with an open epoch");
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(min_threads < 4, "the node should have scaled down (min {min_threads})");
    sender.close_epoch(0).unwrap();
    let (epoch, items) = drained.join().unwrap().unwrap();
    assert_eq!(epoch, 0);
    assert_eq!(items.len() as u64, i.div_ceil(4));
    pipefitter.join().unwrap();
}

#[test]
fn bounded_link_applies_backpressure_and_abort_unblocks() {
    let slow = || {
        inline_node(
            "slow",
            || Ok::<_, TestError>(()),
            |_: &mut (), x: u64, ctx: &mut NodeContext<u64, TestError>| {
                std::thread::sleep(Duration::from_millis(20));
                ctx.emit(x);
                Ok(())
            },
        )
        .into_node_spec_fixed(1)
    };
    let mut builder = PipelineGraphBuilder::<u64, TestError>::new();
    let input = builder.input();
    builder.bounded_link(input, 2);
    let output = builder.add_node(input, slow());
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    let started = Instant::now();
    for i in 0..10 {
        sender.send(i).unwrap();
        assert!(pipefitter.get_telemetry().links[0].len <= 2);
    }
    // 10 items, capacity 2, one in service: at least 7 waits of ~20 ms.
    assert!(started.elapsed() >= Duration::from_millis(120), "{:?}", started.elapsed());
    let got: Vec<u64> = (0..10).map(|_| receiver.recv().unwrap()).collect();
    assert_eq!(got, (0..10).collect::<Vec<_>>());
    pipefitter.join().unwrap();

    // A sender blocked on a full link wakes on abort.
    let mut builder = PipelineGraphBuilder::<u64, TestError>::new();
    let input = builder.input();
    builder.bounded_link(input, 1);
    let output = builder.add_node(input, slow());
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    let sender = pipefitter.sender();
    let blocked = std::thread::spawn(move || {
        let mut sent = 0;
        while sender.send(sent).is_ok() {
            sent += 1;
        }
        sent
    });
    std::thread::sleep(Duration::from_millis(50));
    pipefitter.abort();
    let started = Instant::now();
    pipefitter.join().expect("an abort that was asked for is not a failure");
    let sent = blocked.join().unwrap();
    assert!((1..=6).contains(&sent), "{sent} sends went into a link of one");
    assert!(started.elapsed() < Duration::from_secs(1));
}

#[test]
fn bounded_link_capacity_zero_is_rejected() {
    let mut builder = PipelineGraphBuilder::<u64, TestError>::new();
    let input = builder.input();
    builder.bounded_link(input, 0);
    let output = builder.add_node(input, node("slow", PanicOn(u64::MAX)));
    assert!(matches!(
        Pipefitter::start(config(), builder.finish(output)),
        Err(PipefitterError::InvalidGraph { .. })
    ));
}

/// The processors the calling thread may use, as Linux writes them: `0-7`.
#[cfg(target_os = "linux")]
fn allowed_processors() -> String {
    let status = std::fs::read_to_string("/proc/thread-self/status").unwrap();
    let list = status.lines().find_map(|line| line.strip_prefix("Cpus_allowed_list:"));
    list.expect("a list of processors").trim().to_string()
}

#[test]
fn fixed_mode_runs_without_scaling_and_shuts_down_promptly() {
    let processed = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&processed);
    let mut builder = PipelineGraphBuilder::<u64, TestError>::new();
    builder.fixed_mode();
    let input = builder.input();
    let output = builder.add_node(
        input,
        inline_node(
            "count",
            || Ok::<_, TestError>(()),
            move |_: &mut (), x: u64, ctx: &mut NodeContext<u64, TestError>| {
                // Linux tells a thread which processors it may use.
                #[cfg(target_os = "linux")]
                assert_eq!(allowed_processors(), "0", "the affinity was not applied");
                counter.fetch_add(1, Ordering::Relaxed);
                ctx.emit(x);
                Ok(())
            },
        )
        .into_node_spec()
        .scalable_threads(3, 8)
        .core_affinity([0]),
    );
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    for i in 0..1_000 {
        sender.send(i).unwrap();
    }
    let mut got: Vec<u64> = (0..1_000).map(|_| receiver.recv().unwrap()).collect();
    got.sort();
    assert_eq!(got, (0..1_000).collect::<Vec<_>>());
    let telemetry = pipefitter.get_telemetry();
    assert_eq!(telemetry.parked_threads, 0, "fixed mode keeps no spare workers");
    assert_eq!(telemetry.nodes[0].active_threads, 3);
    let started = Instant::now();
    pipefitter.join().unwrap();
    assert!(started.elapsed() < Duration::from_secs(5));
    assert_eq!(processed.load(Ordering::Relaxed), 1_000);
}

#[test]
fn graceful_join_with_epoch_join_does_not_hang() {
    let mut builder = PipelineGraphBuilder::<u64, TestError>::new();
    let input = builder.input();
    let a = builder.link::<u64>();
    builder.add_node_to(input, node("a", PanicOn(u64::MAX)), a);
    builder.add_node_to(input, node("b", PanicOn(u64::MAX)), a);
    let joined = builder.add_node(a, epoch_join::<u64, TestError>("join"));
    let doubled = builder.add_node(joined, node("c", PanicOn(u64::MAX)));
    let pipefitter = Pipefitter::start(config(), builder.finish(doubled)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    let mut receiver = pipefitter.epoch_receiver();
    for epoch in 0..4u64 {
        for i in 0..10 {
            sender.send(i).unwrap();
        }
        sender.close_epoch(epoch).unwrap();
    }
    for expected in 0..4u64 {
        let (epoch, values) = receiver.recv_epoch().unwrap();
        assert_eq!(epoch, expected);
        assert_eq!(values.len(), 10);
    }
    let started = Instant::now();
    pipefitter.join().unwrap();
    assert!(started.elapsed() < Duration::from_secs(5), "{:?}", started.elapsed());
    assert!(matches!(
        receiver.recv_timeout(Duration::from_millis(200)),
        Err(pipefitter::RecvOutputError::Closed)
    ));
}

#[test]
fn epoch_mode_rejects_external_nodes() {
    let mut builder = PipelineGraphBuilder::<u64, TestError>::new();
    builder.enable_epochs();
    let input = builder.input();
    let (output, _token) = builder.add_external_node::<u64, u64>(input, "ext");
    assert!(matches!(
        Pipefitter::start(config(), builder.finish(output)),
        Err(PipefitterError::InvalidGraph { .. })
    ));
}

#[test]
fn epoch_sender_requires_epoch_mode() {
    let mut builder = PipelineGraphBuilder::<u64, TestError>::new();
    let input = builder.input();
    let output = builder.add_node(input, node("plain", PanicOn(u64::MAX)));
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    assert!(pipefitter.epoch_sender().is_err());
    pipefitter.join().unwrap();
}


#[test]
fn epoch_join_by_input_orders_by_producer_then_seq() {
    let offset = |name: &'static str, by: u64| {
        inline_node(
            name,
            || Ok::<_, TestError>(()),
            move |_: &mut (), x: u64, ctx: &mut NodeContext<u64, TestError>| {
                ctx.emit(x + by);
                Ok(())
            },
        )
        .into_node_spec_fixed(2)
    };
    let mut builder = PipelineGraphBuilder::<u64, TestError>::new();
    let input = builder.input();
    let joined = builder.link::<u64>();
    builder.add_node_to(input, offset("first", 1_000), joined);
    builder.add_node_to(input, offset("second", 2_000), joined);
    let ordered = builder.add_node(joined, pipefitter::epoch_join_by_input::<u64, TestError>("join"));
    let pipefitter = Pipefitter::start(config(), builder.finish(ordered)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    let mut receiver = pipefitter.epoch_receiver();
    for epoch in 0..5u64 {
        for i in 0..50 {
            sender.send(i).unwrap();
        }
        sender.close_epoch(epoch).unwrap();
    }
    for _ in 0..5 {
        let (_, values) = receiver.recv_epoch().unwrap();
        assert_eq!(values.len(), 50);
        let split = values.iter().position(|v| *v >= 2_000).unwrap_or(values.len());
        assert!(values[..split].iter().all(|v| (1_000..2_000).contains(v)), "input 0 first");
        assert!(values[split..].iter().all(|v| *v >= 2_000), "then input 1");
        assert!(values[..split].windows(2).all(|w| w[0] < w[1]), "seq order within input 0");
        assert!(values[split..].windows(2).all(|w| w[0] < w[1]), "seq order within input 1");
    }
    pipefitter.join().unwrap();
}

#[test]
fn commutative_ordered_node_still_applies_epochs_in_order() {
    struct Sum;
    impl Node for Sum {
        type Input = u64;
        type Output = (u64, u64);
        type Error = TestError;
        type State = (u64, u64);
        fn init(&self) -> Result<Self::State, TestError> {
            Ok((0, 0))
        }
        fn process(&self, state: &mut Self::State, x: u64, ctx: &mut NodeContext<Self::Output, TestError>) -> Result<(), TestError> {
            // Items of a later epoch must never be applied before this one ends.
            assert_eq!(ctx.epoch(), Some(state.1), "epochs applied out of order");
            state.0 += x;
            Ok(())
        }
        fn end_epoch(&self, state: &mut Self::State, epoch: u64, ctx: &mut NodeContext<Self::Output, TestError>) -> Result<(), TestError> {
            ctx.emit((epoch, state.0));
            *state = (0, epoch + 1);
            Ok(())
        }
    }
    let mut builder = PipelineGraphBuilder::<u64, TestError>::new();
    let input = builder.input();
    let jittered = builder.add_node(input, node("prepare", Transform2).fixed_threads(4));
    let sums = builder.add_node(jittered, ordered_node("sum", Sum).commutative().fixed_threads(4));
    let pipefitter = Pipefitter::start(config(), builder.finish(sums)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    let mut receiver = pipefitter.epoch_receiver();
    for epoch in 0..10u64 {
        for i in 0..100 {
            sender.send(epoch * 100 + i).unwrap();
        }
        sender.close_epoch(epoch).unwrap();
    }
    for expected in 0..10u64 {
        let (_, sums) = receiver.recv_epoch().unwrap();
        let want: u64 = (0..100).map(|i| expected * 100 + i).sum();
        assert_eq!(sums, vec![(expected, want)]);
    }
    pipefitter.join().unwrap();
}

/// u64 pass-through with jitter.
struct Transform2;

impl Node for Transform2 {
    type Input = u64;
    type Output = u64;
    type Error = TestError;
    type State = ();
    fn init(&self) -> Result<(), TestError> {
        Ok(())
    }
    fn process(&self, _: &mut (), x: u64, ctx: &mut NodeContext<u64, TestError>) -> Result<(), TestError> {
        std::thread::sleep(Duration::from_micros((x * 7919) % 300));
        ctx.emit(x);
        Ok(())
    }
}

#[test]
fn weighted_branch_forwards_tags_and_stoppers() {
    let mut builder = PipelineGraphBuilder::<u64, TestError>::new();
    builder.enable_epochs();
    let input = builder.input();
    let arms = builder.add_single_thread_weighted_branch(input, "branch", Default::default());
    let joined = builder.link::<u64>();
    builder.add_node_to(arms.left, node("left", Transform2).fixed_threads(2), joined);
    builder.add_node_to(arms.right, node("right", Transform2).fixed_threads(2), joined);
    let ordered = builder.add_node(joined, epoch_join::<u64, TestError>("join"));
    let pipefitter = Pipefitter::start(config(), builder.finish(ordered)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    let mut receiver = pipefitter.epoch_receiver();
    for epoch in 0..6u64 {
        for i in 0..30 {
            sender.send(epoch * 100 + i).unwrap();
        }
        sender.close_epoch(epoch).unwrap();
    }
    for expected in 0..6u64 {
        let (epoch, values) = receiver.recv_epoch().unwrap();
        assert_eq!(epoch, expected);
        assert_eq!(values, (0..30).map(|i| expected * 100 + i).collect::<Vec<_>>());
    }
    pipefitter.join().unwrap();
}

#[test]
fn epoch_window_limits_epochs_in_flight_and_reuses_slots() {
    let mut builder = PipelineGraphBuilder::<u64, TestError>::new();
    builder.enable_epochs().epoch_window(2);
    let input = builder.input();
    let output = builder.add_node(input, node("slow", Transform2).fixed_threads(2));
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    let mut receiver = pipefitter.epoch_receiver();
    let drained = std::thread::spawn(move || {
        (0..25u64)
            .map(|_| receiver.recv_epoch().unwrap())
            .collect::<Vec<_>>()
    });
    let mut max_open = 0;
    for epoch in 0..25u64 {
        for i in 0..3 {
            sender.send(epoch * 10 + i).unwrap();
            max_open = max_open.max(pipefitter.open_epochs());
        }
        sender.close_epoch(epoch).unwrap();
        max_open = max_open.max(pipefitter.open_epochs());
    }
    assert!(max_open <= 2, "window of 2, saw {max_open} open");
    let epochs = drained.join().unwrap();
    for (expected, (epoch, values)) in epochs.into_iter().enumerate() {
        assert_eq!(epoch, expected as u64);
        assert_eq!(values, (0..3).map(|i| expected as u64 * 10 + i).collect::<Vec<_>>());
    }
    pipefitter.join().unwrap();
}

#[test]
fn explicit_seqs_order_the_output() {
    struct Twice;
    impl Node for Twice {
        type Input = u64;
        type Output = u64;
        type Error = TestError;
        type State = ();
        fn init(&self) -> Result<(), TestError> {
            Ok(())
        }
        fn process(&self, _: &mut (), x: u64, ctx: &mut NodeContext<u64, TestError>) -> Result<(), TestError> {
            let seq = ctx.tag().unwrap().seq;
            ctx.emit_with_seq(x, seq * 2);
            Ok(())
        }
    }
    let mut builder = PipelineGraphBuilder::<u64, TestError>::new();
    builder.enable_epochs();
    let input = builder.input();
    let output = builder.add_node(input, node("twice", Twice).fixed_threads(3));
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    let mut receiver = pipefitter.epoch_receiver();
    for i in 0..20u64 {
        // Sent in increasing value, numbered in decreasing seq.
        sender.send_with_seq(100 - i, i).unwrap();
    }
    sender.close_epoch(0).unwrap();
    let mut tags = Vec::new();
    let mut values = Vec::new();
    loop {
        match receiver.recv().unwrap() {
            EpochEvent::Item { tag, value } => {
                tags.push(tag.seq);
                values.push(value);
            }
            EpochEvent::EndOfEpoch { .. } => break,
            EpochEvent::Untagged(_) => unreachable!(),
        }
    }
    assert_eq!(values, (0..20u64).rev().collect::<Vec<_>>());
    assert_eq!(tags, (81..=100u64).map(|s| s * 2).collect::<Vec<_>>());
    pipefitter.join().unwrap();
}

#[test]
fn panic_while_blocked_in_recv_epoch_closes_the_receiver() {
    let mut builder = PipelineGraphBuilder::<u64, TestError>::new();
    builder.enable_epochs();
    let input = builder.input();
    let output = builder.add_node(input, node("panicky", PanicOn(13)).fixed_threads(2));
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    let mut receiver = pipefitter.epoch_receiver();
    for i in 0..10 {
        sender.send(i).unwrap();
    }
    sender.close_epoch(0).unwrap();
    assert_eq!(receiver.recv_epoch().unwrap().1.len(), 10);
    for i in 10..20 {
        sender.send(i).unwrap();
    }
    sender.close_epoch(1).unwrap();
    let started = Instant::now();
    assert!(matches!(receiver.recv_epoch(), Err(pipefitter::RecvOutputError::Closed)));
    assert!(started.elapsed() < Duration::from_secs(1), "{:?}", started.elapsed());
    let error = pipefitter.join().expect_err("panic must fail join");
    assert!(matches!(error, PipefitterError::NodePanicked { epoch: Some(1), .. }), "{error}");
}
