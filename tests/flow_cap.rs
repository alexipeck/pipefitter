//! Flow scaling with the thread cap full: a node far above its target gives
//! workers up to a node below its own, several at a time, and nothing is
//! lost or done twice while it does.

mod support;

use pipefitter::{
    KeyStep, KeyedNode, Node, NodeContext, NodeSpec, PipelineGraphBuilder, Pipefitter, PipefitterConfig,
    PipefitterWithState, inline_node, keyed_node, node, node_with_state_merge,
};
use std::time::{Duration, Instant};

const CAP: usize = 16;
const ITEMS: u64 = 12_000;

fn config() -> PipefitterConfig {
    PipefitterConfig::default().global_worker_cap(CAP)
}

/// Sleeps a millisecond per item: worth every thread it can get.
fn waiting() -> NodeSpec<u64, u64, String> {
    inline_node(
        "wait",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
            std::thread::sleep(Duration::from_millis(1));
            ctx.emit(x);
            Ok(())
        },
    )
    .scalable_threads(1, CAP)
}

/// Passes items on; every `slow_every`-th item takes 50 ms, so that some of
/// its workers are in the middle of an item when they are asked to leave.
struct Pass {
    slow_every: u64,
}

impl Node for Pass {
    type Input = u64;
    type Output = u64;
    type Error = String;
    type State = u64;

    fn init(&self) -> Result<u64, String> {
        Ok(0)
    }

    fn process(&self, seen: &mut u64, x: u64, ctx: &mut NodeContext<u64, String>) -> Result<(), String> {
        *seen += 1;
        if self.slow_every > 0 && x.is_multiple_of(self.slow_every) {
            std::thread::sleep(Duration::from_millis(50));
        }
        ctx.emit(x);
        Ok(())
    }
}

struct PassByKey;

impl KeyedNode for PassByKey {
    type Input = u64;
    type Output = u64;
    type Error = String;
    type Key = u64;
    type KeyState = ();

    fn key(&self, x: &u64) -> u64 {
        x % 64
    }

    fn start_key(&self, _: &u64) -> Result<(), String> {
        Ok(())
    }

    fn process(&self, _: &u64, _: &mut (), x: u64, ctx: &mut NodeContext<u64, String>) -> Result<KeyStep, String> {
        ctx.emit(x);
        Ok(KeyStep::Continue)
    }

    fn end_key(&self, _: u64, _: (), _: &mut NodeContext<u64, String>) -> Result<(), String> {
        Ok(())
    }
}

fn expected() -> Vec<u64> {
    (0..ITEMS).collect()
}

/// The first node starts with all but two of the cap's threads and needs
/// about one; the waiting node starts with one and wants them all.
fn graph(first: NodeSpec<u64, u64, String>) -> (PipelineGraphBuilder<u64, String>, pipefitter::GraphLink<u64>) {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.flow_scaling();
    let input = builder.input();
    builder.bounded_link(input, 4_096);
    let passed = builder.add_node(input, first.scalable_threads(CAP - 2, CAP));
    let out = builder.add_node(passed, waiting());
    (builder, out)
}

/// Runs all items through and returns the outputs. The node called `wait` can only have more than the two
/// threads left over at the start if the other one gave some up.
fn run_and_watch(
    sender: pipefitter::PipefitterSender<u64>,
    receiver: &pipefitter::PipefitterReceiver<u64>,
    waiting_workers: impl Fn() -> usize,
) -> Vec<u64> {
    let feeder = std::thread::spawn(move || {
        for x in 0..ITEMS {
            sender.send(x).unwrap();
        }
    });
    let mut outputs = Vec::new();
    let mut most = 0;
    while outputs.len() < ITEMS as usize {
        outputs.push(receiver.recv_timeout(Duration::from_secs(30)).expect("an item is missing"));
        if outputs.len().is_multiple_of(16) {
            most = most.max(waiting_workers());
        }
    }
    feeder.join().unwrap();
    assert!(most > 2, "the waiting node had {most} workers: the other gave none up");
    outputs
}

/// Checks the outputs of a run that has been joined: every item once.
fn check(mut outputs: Vec<u64>, receiver: &pipefitter::PipefitterReceiver<u64>) {
    while let Ok(x) = receiver.recv() {
        outputs.push(x);
    }
    outputs.sort_unstable();
    assert_eq!(outputs, expected());
}

#[test]
fn a_full_cap_moves_threads_to_the_node_that_needs_them() {
    let _alone = support::alone();
    support::load_sensitive("threads move under a full cap", || {
        let (builder, out) = graph(node("pass", Pass { slow_every: 0 }));
        let pipefitter = Pipefitter::start(config(), builder.finish(out)).unwrap();
        let (sender, receiver) = (pipefitter.sender(), pipefitter.receiver());
        let feeder = std::thread::spawn(move || {
            for x in 0..ITEMS {
                sender.send(x).unwrap();
            }
        });
        let collector = std::thread::spawn(move || {
            let mut outputs = Vec::new();
            while let Ok(x) = receiver.recv() {
                outputs.push(x);
            }
            outputs
        });
        let started = Instant::now();
        let mut moved = None;
        let mut most = 0;
        while started.elapsed() < Duration::from_secs(2) {
            let snapshot = pipefitter.get_telemetry();
            assert!(snapshot.total_active_workers <= CAP, "{} workers over a cap of {CAP}", snapshot.total_active_workers);
            let wait = snapshot.node("wait").unwrap().active_threads;
            most = most.max(wait);
            if wait >= CAP - 4 && moved.is_none() {
                moved = Some(started.elapsed());
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        feeder.join().unwrap();
        pipefitter.shutdown();
        let mut outputs = collector.join().unwrap();
        pipefitter.join().unwrap();
        outputs.sort_unstable();
        assert_eq!(outputs, expected());
        let limit = Duration::from_millis(500).mul_f64(support::timer_stretch());
        match moved {
            Some(after) if after < limit => Ok(()),
            Some(after) => Err(format!("the waiting node had its threads only after {after:?} (limit {limit:?})")),
            None => Err(format!("the waiting node never got past {most} workers")),
        }
    });
}

#[test]
fn workers_in_the_middle_of_an_item_leave_without_loss() {
    let (builder, out) = graph(node("pass", Pass { slow_every: 40 }));
    let pipefitter = Pipefitter::start(config(), builder.finish(out)).unwrap();
    let receiver = pipefitter.receiver();
    let outputs =
        run_and_watch(pipefitter.sender(), &receiver, || pipefitter.get_telemetry().node("wait").unwrap().active_threads);
    pipefitter.shutdown();
    pipefitter.join().unwrap();
    check(outputs, &receiver);
}

#[test]
fn a_keyed_node_gives_threads_up_under_a_full_cap() {
    let (builder, out) = graph(keyed_node("pass", PassByKey));
    let pipefitter = Pipefitter::start(config(), builder.finish(out)).unwrap();
    let receiver = pipefitter.receiver();
    let outputs =
        run_and_watch(pipefitter.sender(), &receiver, || pipefitter.get_telemetry().node("wait").unwrap().active_threads);
    pipefitter.shutdown();
    pipefitter.join().unwrap();
    check(outputs, &receiver);
}

#[test]
fn merged_state_survives_shedding_under_a_full_cap() {
    // Here the node that is over its target is the last one, and its state
    // (a count of the items it saw) comes back merged.
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.flow_scaling();
    let input = builder.input();
    builder.bounded_link(input, 4_096);
    let waited = builder.add_node(input, waiting());
    let out = builder.add_node(
        waited,
        node_with_state_merge("count", Pass { slow_every: 40 }, |into: &mut u64, from: u64| {
            *into += from;
            Ok(())
        })
        .scalable_threads(CAP - 2, CAP),
    );
    let pipefitter =
        PipefitterWithState::start(config(), builder.finish_with_merged_state::<u64, u64>(out)).unwrap();
    let receiver = pipefitter.receiver();
    let outputs =
        run_and_watch(pipefitter.sender(), &receiver, || pipefitter.get_telemetry().node("wait").unwrap().active_threads);
    pipefitter.shutdown();
    let seen = pipefitter.join_merged().unwrap();
    check(outputs, &receiver);
    assert_eq!(seen, ITEMS);
}
