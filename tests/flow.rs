//! Flow scaling (`PipelineGraphBuilder::flow_scaling`): anchor-free scaling.

mod support;

use pipefitter::{
    IntoNodeSpec, Node, NodeContext, NodeSpec, PipelineGraphBuilder, Pipefitter, PipefitterConfig, PipefitterWithState,
    RecvOutputError, inline_node, node_with_state_merge,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

fn config(cap: Option<usize>) -> PipefitterConfig {
    PipefitterConfig {
        sample_interval: Duration::from_millis(2),
        poll_interval: Duration::from_millis(1),
        global_worker_cap: cap,
        csv_telemetry: None,
    }
}

fn cores() -> usize {
    thread::available_parallelism().map(|v| v.get()).unwrap_or(1)
}

/// Uses a processor for about `micros`.
fn compute(micros: u64) {
    let until = Instant::now() + Duration::from_micros(micros);
    let mut acc = 1u64;
    while Instant::now() < until {
        acc = std::hint::black_box(acc.wrapping_mul(0x9e37_79b1_85eb_ca87) ^ 3);
    }
}

fn computing(name: &str, micros: u64) -> NodeSpec<u64, u64, String> {
    inline_node(
        name,
        || -> Result<(), String> { Ok(()) },
        move |_state: &mut (), item: u64, ctx: &mut NodeContext<u64, String>| {
            if micros > 0 {
                compute(micros);
            }
            ctx.emit(item);
            Ok(())
        },
    )
    .into_node_spec()
}

fn sleeping(name: &str, micros: u64) -> NodeSpec<u64, u64, String> {
    inline_node(
        name,
        || -> Result<(), String> { Ok(()) },
        move |_state: &mut (), item: u64, ctx: &mut NodeContext<u64, String>| {
            thread::sleep(Duration::from_micros(micros));
            ctx.emit(item);
            Ok(())
        },
    )
    .into_node_spec()
}

/// Watches worker counts while a pipeline runs.
struct Watch {
    stop: Arc<AtomicBool>,
    handle: thread::JoinHandle<Observed>,
}

#[derive(Default)]
struct Observed {
    peak: Vec<usize>,
    low: Vec<usize>,
    peak_total: usize,
    /// Sum over the samples of each node's worker count.
    sum: Vec<usize>,
    samples: usize,
}

impl Observed {
    /// A node's worker count averaged over the samples taken.
    fn mean(&self, node: usize) -> f64 {
        self.sum[node] as f64 / self.samples.max(1) as f64
    }

    /// Peak and mean worker count of every node, for a failure message.
    fn describe(&self) -> String {
        (0..self.peak.len())
            .map(|node| format!("node {node}: peak {} mean {:.2}", self.peak[node], self.mean(node)))
            .collect::<Vec<_>>()
            .join(", ")
            + &format!(" ({} samples, {} cores)", self.samples, cores())
    }
}

impl Watch {
    fn start(pipefitter: &Arc<Pipefitter<u64, u64, String>>) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let handle = {
            let pipefitter = Arc::clone(pipefitter);
            let stop = Arc::clone(&stop);
            thread::spawn(move || {
                let mut seen = Observed::default();
                while !stop.load(Ordering::Acquire) {
                    let snapshot = pipefitter.get_telemetry();
                    if seen.peak.is_empty() {
                        seen.peak = vec![0; snapshot.nodes.len()];
                        seen.low = vec![usize::MAX; snapshot.nodes.len()];
                        seen.sum = vec![0; snapshot.nodes.len()];
                    }
                    seen.samples += 1;
                    for node in &snapshot.nodes {
                        seen.peak[node.index] = seen.peak[node.index].max(node.active_threads);
                        seen.low[node.index] = seen.low[node.index].min(node.active_threads);
                        seen.sum[node.index] += node.active_threads;
                    }
                    seen.peak_total = seen.peak_total.max(snapshot.total_active_workers);
                    thread::sleep(Duration::from_millis(1));
                }
                seen
            })
        };
        Self { stop, handle }
    }

    fn finish(self) -> Observed {
        self.stop.store(true, Ordering::Release);
        self.handle.join().expect("watcher")
    }
}

/// Sends `0..items`, waits for `expected` outputs, shuts down, and returns
/// the sum of the outputs with what the watcher saw.
fn run(pipefitter: Pipefitter<u64, u64, String>, items: u64, expected: u64) -> (u64, Observed) {
    let pipefitter = Arc::new(pipefitter);
    let watch = Watch::start(&pipefitter);
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    for item in 0..items {
        sender.send(item).expect("input open");
    }
    let mut sum = 0u64;
    let mut received = 0u64;
    let deadline = Instant::now() + Duration::from_secs(60);
    while received < expected {
        match receiver.recv_timeout(Duration::from_millis(100)) {
            Ok(item) => {
                sum += item;
                received += 1;
            }
            Err(RecvOutputError::Timeout) => {
                assert!(Instant::now() < deadline, "only {received} of {expected} arrived");
            }
            Err(other) => panic!("output failed: {other}"),
        }
    }
    let seen = watch.finish();
    pipefitter.shutdown();
    assert!(matches!(
        receiver.recv_timeout(Duration::from_secs(5)),
        Err(RecvOutputError::Closed)
    ));
    Arc::try_unwrap(pipefitter)
        .ok()
        .expect("pipeline handle is unique")
        .join()
        .expect("pipeline joins");
    (sum, seen)
}

#[test]
fn the_slow_node_grows_and_the_fast_ones_stay_small() {
    // How many workers each node gets depends on what else the machine is
    // doing: alone, the fast nodes have one each and the slow one has about
    // one per core. On a crowded machine the counts move (a fast node has
    // averaged 3.6 of 10 cores for a whole run), so the counts are tried
    // again; the sum never is.
    support::load_sensitive("slow node grows, fast nodes stay small", || {
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        let mut link = builder.input();
        link = builder.add_node(link, computing("before", 0));
        link = builder.add_node(link, computing("slow", 200));
        link = builder.add_node(link, computing("after", 0));
        // At its share: the last check below is of a pipeline that does not
        // ask for more threads when other work holds its workers off the
        // processors. One that does may have up to four times as many.
        builder.flow_scaling().fair_share();
        let pipefitter = Pipefitter::start(config(None), builder.finish(link)).unwrap();

        let items = 6_000;
        let (sum, seen) = run(pipefitter, items, items);
        assert_eq!(sum, items * (items - 1) / 2);
        // Averages over the run, not peaks: one sample with more workers is
        // not a node that failed to stay small.
        let few = (cores() / 2 + 1) as f64;
        support::expect(seen.mean(0) <= few, || format!("node before: {}", seen.describe()))?;
        support::expect(seen.mean(2) <= few, || format!("node after: {}", seen.describe()))?;
        support::expect(seen.peak[1] >= 2.min(cores()), || format!("slow node: {}", seen.describe()))?;
        if cores() >= 2 {
            support::expect(seen.mean(1) > seen.mean(0).max(seen.mean(2)), || {
                format!("the slow node did not have the most workers: {}", seen.describe())
            })?;
        }
        // Processor-bound work is not given many more workers than processors.
        support::expect(seen.mean(1) <= (cores() * 2) as f64, || format!("slow node: {}", seen.describe()))
    });
}

#[test]
fn fixed_and_max_threads_are_respected() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let mut link = builder.input();
    link = builder.add_node(link, computing("fixed", 150).fixed_threads(2));
    link = builder.add_node(link, computing("limited", 300).max_threads(3));
    builder.flow_scaling();
    let pipefitter = Pipefitter::start(config(None), builder.finish(link)).unwrap();

    let items = 4_000;
    let (sum, seen) = run(pipefitter, items, items);
    assert_eq!(sum, items * (items - 1) / 2);
    assert_eq!((seen.low[0], seen.peak[0]), (2, 2));
    assert!(seen.peak[1] <= 3, "limited node peaked at {}", seen.peak[1]);
}

#[test]
fn the_worker_cap_is_kept() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let mut link = builder.input();
    link = builder.add_node(link, sleeping("waits", 1_000));
    link = builder.add_node(link, computing("after", 0));
    builder.flow_scaling();
    let pipefitter = Pipefitter::start(config(Some(4)), builder.finish(link)).unwrap();

    let items = 3_000;
    let (sum, seen) = run(pipefitter, items, items);
    assert_eq!(sum, items * (items - 1) / 2);
    assert!(seen.peak_total <= 4, "{} workers at once", seen.peak_total);
    assert!(
        seen.peak[0] >= 2,
        "the waiting node should grow within the cap, peaked at {}",
        seen.peak[0]
    );
}

#[cfg(unix)]
#[test]
fn a_node_that_waits_gets_more_threads_than_there_are_processors() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let mut link = builder.input();
    link = builder.add_node(link, sleeping("waits", 2_000));
    link = builder.add_node(link, computing("after", 0));
    builder.flow_scaling();
    let pipefitter = Pipefitter::start(config(None), builder.finish(link)).unwrap();

    let items = 30_000;
    let (sum, seen) = run(pipefitter, items, items);
    assert_eq!(sum, items * (items - 1) / 2);
    assert!(
        seen.peak[0] > cores(),
        "waiting node peaked at {} on {} cores",
        seen.peak[0],
        cores()
    );
}

#[test]
fn filters_and_fan_out_deliver_every_output() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    // Three outputs per input, then one in two kept.
    let expanded = builder.add_node(
        input,
        inline_node(
            "expand",
            || -> Result<(), String> { Ok(()) },
            |_state: &mut (), item: u64, ctx: &mut NodeContext<u64, String>| {
                compute(20);
                for copy in 0..3 {
                    ctx.emit(item * 3 + copy);
                }
                Ok(())
            },
        ),
    );
    let kept = builder.add_node(
        expanded,
        inline_node(
            "keep-even",
            || -> Result<(), String> { Ok(()) },
            |_state: &mut (), item: u64, ctx: &mut NodeContext<u64, String>| {
                compute(60);
                if item.is_multiple_of(2) {
                    ctx.emit(item);
                }
                Ok(())
            },
        ),
    );
    builder.flow_scaling();
    let pipefitter = Pipefitter::start(config(None), builder.finish(kept)).unwrap();

    let items = 4_000u64;
    let total = items * 3;
    let (sum, _) = run(pipefitter, items, total / 2);
    // The even numbers below `total`.
    assert_eq!(sum, (0..total).filter(|v| v % 2 == 0).sum::<u64>());
}

/// Counts what it sees, and waits a little for each, so that it is worth
/// several workers on any machine.
struct Count;

impl Node for Count {
    type Input = u64;
    type Output = u64;
    type Error = String;
    type State = u64;

    fn init(&self) -> Result<Self::State, Self::Error> {
        Ok(0)
    }

    fn process(
        &self,
        state: &mut Self::State,
        item: Self::Input,
        ctx: &mut NodeContext<Self::Output, Self::Error>,
    ) -> Result<(), Self::Error> {
        thread::sleep(Duration::from_micros(200));
        *state += 1;
        ctx.emit(item);
        Ok(())
    }
}

#[test]
fn state_is_merged_when_a_node_shrinks() {
    let merges = Arc::new(AtomicUsize::new(0));
    let merges_in_node = Arc::clone(&merges);
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    let output = builder.add_node(
        input,
        node_with_state_merge("count", Count, move |target: &mut u64, source: u64| {
            merges_in_node.fetch_add(1, Ordering::Relaxed);
            *target += source;
            Ok(())
        }),
    );
    builder.flow_scaling();
    let pipefitter = PipefitterWithState::<u64, u64, u64, String, true>::start(
        config(None),
        builder.finish_with_merged_state::<u64, u64>(output),
    )
    .unwrap();

    let items = 5_000u64;
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    for item in 0..items {
        sender.send(item).unwrap();
    }
    let mut peak = 0;
    for _ in 0..items {
        receiver.recv_timeout(Duration::from_secs(30)).unwrap();
        peak = peak.max(pipefitter.get_telemetry().nodes[0].active_threads);
    }
    // With nothing left to do the node gives its extra workers back.
    let deadline = Instant::now() + Duration::from_secs(20);
    while pipefitter.get_telemetry().nodes[0].active_threads > 1 {
        assert!(Instant::now() < deadline, "node did not shrink");
        thread::sleep(Duration::from_millis(5));
    }
    pipefitter.shutdown();
    assert_eq!(pipefitter.join_merged().unwrap(), items);
    assert!(peak >= 2, "node peaked at {peak}");
    assert!(merges.load(Ordering::Relaxed) >= 1, "no worker's count was merged");
}

#[test]
fn two_nodes_sharing_a_link_and_a_join_deliver_everything() {
    support::load_sensitive("the node before the fork stays small", || {
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        let input = builder.input();
        let fork = builder.add_node(input, computing("prepare", 0));
        let merged = builder.link();
        builder.add_node_to(fork, computing("left", 100), merged);
        builder.add_node_to(fork, computing("right", 300), merged);
        let output = builder.add_node(merged, computing("finish", 20));
        builder.flow_scaling();
        let pipefitter = Pipefitter::start(config(None), builder.finish(output)).unwrap();

        let items = 5_000;
        let (sum, seen) = run(pipefitter, items, items);
        assert_eq!(sum, items * (items - 1) / 2);
        // An average over the run, not a peak. The run is short, and a node that
        // took workers for the first burst gives them back slowly once it has
        // nothing to do, so where the burst falls decides it.
        let few = (cores() / 2 + 1) as f64;
        support::expect(seen.mean(0) <= few, || format!("prepare: {}", seen.describe()))
    });
}

#[test]
fn a_weighted_branch_keeps_its_single_worker() {
    use pipefitter::SingleThreadWeightedBranchConfig;

    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    let branch = builder.add_single_thread_weighted_branch(
        input,
        "branch",
        SingleThreadWeightedBranchConfig {
            target_queue_seconds: 0.5,
            ewma_half_life: Duration::from_millis(25),
        },
    );
    let merged = builder.link();
    builder.add_node_to(branch.left, computing("left", 100), merged);
    builder.add_node_to(branch.right, computing("right", 200), merged);
    let output = builder.add_node(merged, computing("finish", 0));
    builder.flow_scaling();
    let pipefitter = Pipefitter::start(config(None), builder.finish(output)).unwrap();

    let items = 5_000;
    let (sum, seen) = run(pipefitter, items, items);
    assert_eq!(sum, items * (items - 1) / 2);
    // Node 0 is the branch.
    assert_eq!((seen.low[0], seen.peak[0]), (1, 1));
}

/// A merge node in the middle of a pipeline, built with plain `finish`: its
/// state is not returned, only cleaned up.
fn merge_node_mid_pipeline(flow_scaling: bool) -> Pipefitter<u64, u64, String> {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    let counted = builder.add_node(
        input,
        node_with_state_merge("count", Count, |target: &mut u64, source: u64| {
            *target += source;
            Ok(())
        })
        .scalable_threads(1, 8),
    );
    let output = builder.add_node(counted, computing("after", 0));
    if flow_scaling {
        builder.flow_scaling();
    }
    Pipefitter::start(config(None), builder.finish(output)).unwrap()
}

/// Shuts down while the node is giving workers back, many times over.
fn shutdown_while_shrinking(flow_scaling: bool) {
    for round in 0..20u64 {
        let pipefitter = merge_node_mid_pipeline(flow_scaling);
        let workers = || pipefitter.get_telemetry().nodes[0].active_threads;
        let sender = pipefitter.sender();
        let receiver = pipefitter.receiver();
        // Batches until the node has grown: one is not always enough for the
        // default scaler, which adds workers to a node that is no anchor
        // with some patience.
        let mut peak = 0;
        let since = Instant::now();
        while peak < 2 {
            assert!(since.elapsed() < Duration::from_secs(20), "round {round}: the node never grew");
            for item in 0..1_500 {
                sender.send(item).unwrap();
            }
            for _ in 0..1_500 {
                receiver.recv_timeout(Duration::from_secs(30)).unwrap();
                peak = peak.max(workers());
            }
        }
        // Idle now: the node hands workers back after its hold. Shut down as
        // soon as the first is seen to have gone, and on every other round a
        // little into it.
        let deadline = Instant::now() + Duration::from_secs(20);
        while workers() >= peak {
            assert!(Instant::now() < deadline, "round {round}: the node kept its {peak} workers");
            thread::sleep(Duration::from_micros(200));
        }
        thread::sleep(Duration::from_millis(round % 2 * round));
        pipefitter.shutdown();
        pipefitter.join().unwrap_or_else(|error| panic!("round {round}: {error}"));
    }
}

#[test]
fn shutdown_while_a_merge_node_shrinks_is_clean() {
    shutdown_while_shrinking(true);
}

#[test]
fn shutdown_while_a_merge_node_shrinks_is_clean_under_the_default_scaler() {
    shutdown_while_shrinking(false);
}

#[test]
fn an_external_node_in_the_middle_keeps_the_flow_going() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    let prepared = builder.add_node(input, computing("before", 100));
    let (bridged, token) = builder.add_external_node::<u64, u64>(prepared, "bridge");
    let output = builder.add_node(bridged, sleeping("after", 400));
    builder.flow_scaling();
    let mut pipefitter = Pipefitter::start(config(None), builder.finish(output)).unwrap();
    let external = pipefitter.take_external_node(token);
    let bridge = thread::spawn(move || {
        while let Ok(item) = external.recv() {
            if external.send(item).is_err() {
                break;
            }
        }
    });

    let items = 4_000;
    let (sum, seen) = run(pipefitter, items, items);
    assert_eq!(sum, items * (items - 1) / 2);
    bridge.join().unwrap();
    // Node 2 is the managed node after the bridge; it is the slower one.
    assert!(seen.peak[2] >= 2, "node after the bridge peaked at {}", seen.peak[2]);
}

#[test]
fn fair_share_runs_the_same_work() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.flow_scaling().fair_share();
    let input = builder.input();
    let output = builder.add_node(input, pipefitter::map_stage(|x: u64| Ok(x + 1)));
    let pipefitter = Pipefitter::start(config(None), builder.finish(output)).unwrap();
    let mut outputs = pipefitter.run_all(0..2_000u64).unwrap();
    outputs.sort_unstable();
    assert_eq!(outputs, (1..=2_000u64).collect::<Vec<_>>());
}
