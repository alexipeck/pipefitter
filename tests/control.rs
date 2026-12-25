//! `PipefitterControl`: changing worker limits while a pipeline runs.
#![cfg(feature = "control")]

use pipefitter::{
    ControlError, KeyStep, KeyedNode, Node, NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig,
    anchor, inline_node, keyed_node, node_with_state_merge, PipefitterWithState,
};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

/// How long a wait may take before it counts as never: long, so that a
/// crowded machine does not fail a test that says nothing of speed.
const LIMIT: Duration = Duration::from_secs(10);

fn spin(micros: u64) {
    let until = Instant::now() + Duration::from_micros(micros);
    while Instant::now() < until {
        std::hint::spin_loop();
    }
}

fn workers(pipefitter: &Pipefitter<u64, u64, String>, name: &str) -> usize {
    pipefitter.get_telemetry().node(name).unwrap().active_threads
}

/// Waits until `check` holds, for at most `timeout`.
fn eventually(timeout: Duration, mut check: impl FnMut() -> bool) -> bool {
    let until = Instant::now() + timeout;
    while Instant::now() < until {
        if check() {
            return true;
        }
        thread::sleep(Duration::from_millis(5));
    }
    check()
}

/// Keeps `pipefitter` loaded with work that would grow `name` to its maximum.
fn keep_busy(pipefitter: &Pipefitter<u64, u64, String>, seconds: f64) -> thread::JoinHandle<u64> {
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    let drain = thread::spawn(move || {
        let mut n = 0;
        while receiver.recv().is_ok() {
            n += 1;
        }
        n
    });
    thread::spawn(move || {
        let until = Instant::now() + Duration::from_secs_f64(seconds);
        let mut i = 0;
        while Instant::now() < until {
            for _ in 0..200 {
                if sender.send(i).is_err() {
                    break;
                }
                i += 1;
            }
            thread::sleep(Duration::from_millis(1));
        }
    });
    drain
}

fn busy_pipeline(flow: bool) -> Pipefitter<u64, u64, String> {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    if flow {
        builder.flow_scaling();
    }
    let input = builder.input();
    let work = inline_node(
        "work",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
            spin(200);
            ctx.emit(x);
            Ok(())
        },
    )
    .scalable_threads(1, 8);
    let work = if flow { work } else { anchor(work) };
    let output = builder.add_node(input, work);
    Pipefitter::start(
        PipefitterConfig::default().sample_interval(Duration::from_millis(5)),
        builder.finish(output),
    )
    .unwrap()
}

/// Pinning holds a busy node at a count its scaler would exceed, and
/// clearing the pin hands it back.
#[test]
fn a_pin_holds_against_the_scaler_and_clears() {
    for flow in [true, false] {
        let pipefitter = busy_pipeline(flow);
        let control = pipefitter.control();
        // Two: on three cores the scaler itself stops at three or four.
        control.set_worker_limits("work", 2, 2).unwrap();
        let drain = keep_busy(&pipefitter, 1.5);
        assert!(
            eventually(LIMIT, || workers(&pipefitter, "work") == 2),
            "flow={flow}: reached {}",
            workers(&pipefitter, "work")
        );
        // It stays there while the queue grows.
        for _ in 0..20 {
            thread::sleep(Duration::from_millis(10));
            assert_eq!(workers(&pipefitter, "work"), 2, "flow={flow}");
        }
        control.clear_worker_limits("work").unwrap();
        assert!(
            eventually(LIMIT, || workers(&pipefitter, "work") > 2),
            "flow={flow}: the scaler took over again"
        );
        pipefitter.shutdown();
        pipefitter.join().unwrap();
        drain.join().unwrap();
    }
}

/// A minimum adds workers to an idle node, which no scaler would do.
#[test]
fn a_minimum_holds_workers_on_an_idle_node() {
    for flow in [true, false] {
        let pipefitter = busy_pipeline(flow);
        let control = pipefitter.control();
        control.set_worker_limits("work", 4, 6).unwrap();
        assert!(eventually(LIMIT, || workers(&pipefitter, "work") == 4), "flow={flow}");
        // Longer than an anchor waits before it gives a worker back.
        for _ in 0..300 {
            thread::sleep(Duration::from_millis(5));
            assert_eq!(workers(&pipefitter, "work"), 4, "flow={flow}: idle, but held at its minimum");
        }
        pipefitter.shutdown();
        pipefitter.join().unwrap();
    }
}

/// Lowering the global cap takes workers away across the pipeline;
/// raising it lets the scaler grow again.
#[test]
fn the_global_cap_can_be_lowered_and_raised() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.flow_scaling();
    let input = builder.input();
    let stage = |name: &str| {
        inline_node(
            name,
            || -> Result<(), String> { Ok(()) },
            |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                spin(150);
                ctx.emit(x);
                Ok(())
            },
        )
        .scalable_threads(1, 8)
    };
    let a = builder.add_node(input, stage("a"));
    let output = builder.add_node(a, stage("b"));
    let pipefitter = Pipefitter::start(
        PipefitterConfig::default().sample_interval(Duration::from_millis(5)),
        builder.finish(output),
    )
    .unwrap();
    let control = pipefitter.control();
    // Computing workers are not grown much past the cores: four on three.
    let cores = thread::available_parallelism().map_or(1, |cores| cores.get());
    let many = 6.min(cores + 1);
    let drain = keep_busy(&pipefitter, 2.0);
    let total = |pipefitter: &Pipefitter<u64, u64, String>| pipefitter.get_telemetry().total_active_workers;
    assert!(eventually(LIMIT, || total(&pipefitter) >= many), "grew to {}", total(&pipefitter));

    control.set_global_worker_cap(3).unwrap();
    assert!(eventually(LIMIT, || total(&pipefitter) <= 3), "still {}", total(&pipefitter));
    assert_eq!(pipefitter.get_telemetry().global_worker_cap, 3);
    for _ in 0..20 {
        thread::sleep(Duration::from_millis(10));
        assert!(total(&pipefitter) <= 3);
    }
    // Below the node count, each node keeps one worker.
    control.set_global_worker_cap(1).unwrap();
    assert!(eventually(LIMIT, || total(&pipefitter) == 2));

    control.set_global_worker_cap(64).unwrap();
    assert!(eventually(LIMIT, || total(&pipefitter) >= many), "back to {}", total(&pipefitter));
    pipefitter.shutdown();
    pipefitter.join().unwrap();
    drain.join().unwrap();
}

#[test]
fn bad_requests_are_refused() {
    let pipefitter = busy_pipeline(true);
    let control = pipefitter.control();
    assert_eq!(
        control.set_worker_limits("nope", 1, 2),
        Err(ControlError::UnknownNode("nope".into()))
    );
    assert_eq!(
        control.set_worker_limits("work", 0, 2),
        Err(ControlError::InvalidLimits { min: 0, max: 2 })
    );
    assert_eq!(
        control.set_worker_limits("work", 3, 2),
        Err(ControlError::InvalidLimits { min: 3, max: 2 })
    );
    assert_eq!(control.set_global_worker_cap(0), Err(ControlError::InvalidCap));
    pipefitter.shutdown();
    pipefitter.join().unwrap();
    assert_eq!(control.set_global_worker_cap(4), Err(ControlError::Stopped));

    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.fixed_mode();
    let input = builder.input();
    let output = builder.add_node(input, busy_node("work").fixed_threads(1));
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    assert_eq!(
        pipefitter.control().set_worker_limits("work", 2, 2),
        Err(ControlError::FixedMode)
    );
    pipefitter.shutdown();
    pipefitter.join().unwrap();
}

/// A minimum on the input node does not keep the pipeline from ending. At
/// shutdown the node's idle workers leave one by one, each at its own poll;
/// a worker put back to keep the minimum would itself wait a whole poll, so
/// the node would always have one, and `join` would not return.
#[test]
fn a_minimum_does_not_hold_a_shut_down_pipeline_open() {
    for flow in [true, false] {
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        if flow {
            builder.flow_scaling();
        }
        let input = builder.input();
        let work = busy_node("work").scalable_threads(1, 8);
        let work = if flow { work } else { anchor(work) };
        let output = builder.add_node(input, work);
        let pipefitter = Pipefitter::start(
            PipefitterConfig::default()
                .sample_interval(Duration::from_millis(2))
                .poll_interval(Duration::from_millis(40)),
            builder.finish(output),
        )
        .unwrap();
        let control = pipefitter.control();
        // One worker more every 11 ms: their polls then end at different
        // times, as they do in a pipeline that has been running a while.
        for count in 2..=4 {
            control.set_worker_limits("work", count, count).unwrap();
            assert!(
                eventually(LIMIT, || workers(&pipefitter, "work") == count),
                "flow={flow}: reached {}",
                workers(&pipefitter, "work")
            );
            thread::sleep(Duration::from_millis(11));
        }
        pipefitter.shutdown();
        let (done, joined) = std::sync::mpsc::channel();
        thread::spawn(move || {
            let _ = done.send(pipefitter.join());
        });
        let result = joined
            .recv_timeout(LIMIT)
            .unwrap_or_else(|_| panic!("flow={flow}: join had not returned 10 s after shutdown"));
        result.unwrap();
    }
}

fn busy_node(name: &str) -> pipefitter::NodeSpec<u64, u64, String> {
    use pipefitter::IntoNodeSpec;
    inline_node(
        name,
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
            spin(20);
            ctx.emit(x);
            Ok(())
        },
    )
    .into_node_spec()
}

/// Counts what it sees; workers retired by a limit merge their counts.
struct Tally;

impl Node for Tally {
    type Input = u64;
    type Output = u64;
    type Error = String;
    type State = u64;

    fn init(&self) -> Result<u64, String> {
        Ok(0)
    }

    fn process(&self, seen: &mut u64, x: u64, ctx: &mut NodeContext<u64, String>) -> Result<(), String> {
        spin(30);
        *seen += 1;
        ctx.emit(x);
        Ok(())
    }
}

struct PerKey;

impl KeyedNode for PerKey {
    type Input = u64;
    type Output = u64;
    type Error = String;
    type Key = u64;
    type KeyState = u64;

    fn key(&self, x: &u64) -> u64 {
        x % 64
    }

    fn start_key(&self, _: &u64) -> Result<u64, String> {
        Ok(0)
    }

    fn process(&self, _: &u64, n: &mut u64, x: u64, ctx: &mut NodeContext<u64, String>) -> Result<KeyStep, String> {
        spin(20);
        *n += 1;
        ctx.emit(x);
        Ok(KeyStep::Continue)
    }

    fn end_key(&self, _: u64, _: u64, _: &mut NodeContext<u64, String>) -> Result<(), String> {
        Ok(())
    }
}

/// Every item comes out exactly once, and merged state is whole, while
/// limits on a plain, a state-merging and a keyed node change every few
/// milliseconds.
#[test]
fn items_and_state_survive_limit_churn() {
    for flow in [true, false] {
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        if flow {
            builder.flow_scaling();
        }
        let input = builder.input();
        let a = builder.add_node(input, anchor(busy_node("plain").scalable_threads(1, 6)));
        let b = builder.add_node(a, keyed_node("keyed", PerKey).scalable_threads(1, 6));
        let output = builder.add_node(
            b,
            node_with_state_merge("tally", Tally, |into: &mut u64, from: u64| {
                *into += from;
                Ok(())
            })
            .scalable_threads(1, 6),
        );
        let pipefitter = PipefitterWithState::start(
            PipefitterConfig::default().sample_interval(Duration::from_millis(2)),
            builder.finish_with_merged_state::<u64, u64>(output),
        )
        .unwrap();
        let control = pipefitter.control();
        let churn = thread::spawn(move || {
            let mut k = 0usize;
            let until = Instant::now() + Duration::from_millis(1_500);
            while Instant::now() < until {
                let name = ["plain", "tally", "keyed"][k % 3];
                let (min, max) = [(1, 1), (2, 5), (4, 4), (1, 6), (3, 3)][k % 5];
                if control.set_worker_limits(name, min, max).is_err() {
                    break;
                }
                if k % 7 == 0 {
                    let _ = control.set_global_worker_cap([3, 8, 64][k % 3]);
                }
                k += 1;
                thread::sleep(Duration::from_millis(3));
            }
            k
        });
        const ITEMS: u64 = 30_000;
        let sender = pipefitter.sender();
        let receiver = pipefitter.receiver();
        let feed = thread::spawn(move || {
            for x in 0..ITEMS {
                sender.send(x).unwrap();
                if x % 500 == 0 {
                    thread::sleep(Duration::from_millis(1));
                }
            }
        });
        let mut seen = HashMap::new();
        for _ in 0..ITEMS {
            let x = receiver.recv_timeout(Duration::from_secs(10)).unwrap();
            *seen.entry(x).or_insert(0) += 1;
        }
        feed.join().unwrap();
        let changes = churn.join().unwrap();
        pipefitter.shutdown();
        let tally: u64 = pipefitter.join_merged().unwrap();
        assert!(changes > 50, "only {changes} changes");
        assert_eq!(seen.len() as u64, ITEMS, "flow={flow}");
        assert!(seen.values().all(|&n| n == 1), "flow={flow}: an item came out twice");
        assert_eq!(tally, ITEMS, "flow={flow}: merged state lost counts");
    }
}

/// A node that feeds a keyed node in epoch mode in order keeps one worker.
#[test]
fn a_node_that_orders_a_keyed_node_keeps_one_worker() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.enable_epochs();
    let input = builder.input();
    let up = builder.add_node(input, busy_node("up").fixed_threads(1));
    let output = builder.add_node(up, keyed_node("keyed", PerKey));
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let control = pipefitter.control();
    assert_eq!(
        control.set_worker_limits("up", 1, 4),
        Err(ControlError::OrderPinned("up".into()))
    );
    assert_eq!(control.set_worker_limits("up", 1, 1), Ok(()));
    assert_eq!(control.set_worker_limits("keyed", 1, 4), Ok(()), "the keyed node itself may scale");
    pipefitter.shutdown();
    pipefitter.join().unwrap();
}


/// A worker asked to leave does so between two items. While it is still in a
/// long one, the other nodes are scaled as ever.
#[test]
fn a_worker_in_a_long_item_does_not_hold_up_other_nodes() {
    for flow in [true, false] {
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        if flow {
            builder.flow_scaling();
        }
        let (started, stop) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicBool::new(false)));
        let (inside, stopped) = (Arc::clone(&started), Arc::clone(&stop));
        let input = builder.input();
        let long = inline_node(
            "long",
            || -> Result<(), String> { Ok(()) },
            move |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                inside.fetch_add(1, Ordering::Relaxed);
                while !stopped.load(Ordering::Relaxed) {
                    thread::sleep(Duration::from_millis(1));
                }
                ctx.emit(x);
                Ok(())
            },
        )
        .fixed_threads(4);
        let a = builder.add_node(input, long);
        let output = builder.add_node(a, busy_node("other"));
        let pipefitter = Pipefitter::start(PipefitterConfig::default().global_worker_cap(64), builder.finish(output)).unwrap();
        let (control, sender, receiver) = (pipefitter.control(), pipefitter.sender(), pipefitter.receiver());
        for x in 0..4 {
            sender.send(x).unwrap();
        }
        assert!(eventually(LIMIT, || started.load(Ordering::Relaxed) == 4), "four long items");
        control.set_worker_limits("long", 1, 2).unwrap();
        control.set_worker_limits("other", 5, 8).unwrap();
        assert!(eventually(LIMIT, || pipefitter.get_telemetry().node("other").unwrap().active_threads >= 5), "the other node's workers");
        assert_eq!(pipefitter.get_telemetry().node("long").unwrap().active_threads, 4, "flow={flow}");
        // The two leave once their items are done, and no more than two.
        stop.store(true, Ordering::Relaxed);
        assert!(eventually(LIMIT, || pipefitter.get_telemetry().node("long").unwrap().active_threads == 2), "two workers to leave");
        for _ in 0..4 {
            receiver.recv_timeout(Duration::from_secs(10)).unwrap();
        }
        pipefitter.shutdown();
        pipefitter.join().unwrap();
    }
}

/// Limits for a node that has no workers of the pipeline's own are refused:
/// they would do nothing.
#[test]
fn limits_for_an_external_node_are_refused() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    let (output, token) = builder.add_external_node::<u64, u64>(input, "outside");
    let output = builder.add_node(output, busy_node("inside"));
    let mut pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let node = pipefitter.take_external_node(token);
    let control = pipefitter.control();
    let refused = Err(ControlError::NotScaled("outside".into()));
    assert_eq!(control.set_worker_limits("outside", 1, 4), refused);
    assert_eq!(control.clear_worker_limits("outside"), refused);
    assert_eq!(control.set_worker_limits("inside", 1, 4), Ok(()));
    drop(node);
    pipefitter.abort();
    pipefitter.join().unwrap();
}
