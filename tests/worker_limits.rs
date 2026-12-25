//! Worker limits are rules: a node never runs more items at once than its
//! maximum, and the pipeline never more than the global cap. Measured inside
//! `process` (how many calls are running at the same moment), not from the
//! supervisor's own count of its workers.

use pipefitter::{NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig, inline_node};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Default)]
struct Concurrency {
    now: AtomicUsize,
    most: AtomicUsize,
    /// When set, the last time more than this many ran at once.
    over: AtomicUsize,
    last_over: std::sync::Mutex<Option<Instant>>,
}

impl Concurrency {
    fn enter(&self) {
        let now = self.now.fetch_add(1, Ordering::AcqRel) + 1;
        self.most.fetch_max(now, Ordering::AcqRel);
        let over = self.over.load(Ordering::Acquire);
        if over > 0 && now > over {
            *self.last_over.lock().unwrap() = Some(Instant::now());
        }
    }

    fn leave(&self) {
        self.now.fetch_sub(1, Ordering::AcqRel);
    }

    fn most(&self) -> usize {
        self.most.load(Ordering::Acquire)
    }
}

fn spin(time: Duration) {
    let until = Instant::now() + time;
    while Instant::now() < until {
        std::hint::spin_loop();
    }
}

fn config(cap: Option<usize>) -> PipefitterConfig {
    PipefitterConfig {
        sample_interval: Duration::from_millis(5),
        global_worker_cap: cap,
        ..PipefitterConfig::default()
    }
}

/// Two busy nodes in a row, each counting its own and the shared concurrency.
/// `work` is what an item does for 200 µs: compute, or wait.
fn two_busy_nodes(
    work: fn(Duration),
    flow: bool,
    max: [usize; 2],
    cap: Option<usize>,
    per_node: [Arc<Concurrency>; 2],
    all: Arc<Concurrency>,
) -> Pipefitter<u64, u64, String> {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    if flow {
        builder.flow_scaling();
    }
    let mut link = builder.input();
    // Bounded, so the feeder keeps pace and shutdown has little to drain;
    // long enough that what waits calls for more workers.
    builder.bounded_link(link, 1_024);
    for (index, (node, max)) in per_node.into_iter().zip(max).enumerate() {
        let all = Arc::clone(&all);
        let spec = inline_node(
            format!("work{index}"),
            || -> Result<(), String> { Ok(()) },
            move |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                node.enter();
                all.enter();
                work(Duration::from_micros(200));
                all.leave();
                node.leave();
                ctx.emit(x);
                Ok(())
            },
        )
        .scalable_threads(1, max);
        link = builder.add_node(link, spec);
    }
    Pipefitter::start(config(cap), builder.finish(link)).unwrap()
}

fn feed(pipefitter: &Pipefitter<u64, u64, String>, duration: Duration) {
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    let drain = thread::spawn(move || while receiver.recv().is_ok() {});
    let until = Instant::now() + duration;
    let mut x = 0;
    while Instant::now() < until {
        for _ in 0..64 {
            sender.send(x).unwrap();
            x += 1;
        }
    }
    drop(sender);
    pipefitter.shutdown();
    drain.join().unwrap();
}

#[test]
fn nodes_never_exceed_their_maximum_or_the_global_cap() {
    for flow in [false, true] {
        for (max, cap) in [([3, 2], None), ([8, 8], Some(4)), ([8, 8], Some(2))] {
            let per_node = [Arc::new(Concurrency::default()), Arc::new(Concurrency::default())];
            let all = Arc::new(Concurrency::default());
            let pipefitter = two_busy_nodes(spin, flow, max, cap, per_node.clone(), Arc::clone(&all));
            feed(&pipefitter, Duration::from_millis(600));
            pipefitter.join().unwrap();
            let most = [per_node[0].most(), per_node[1].most()];
            eprintln!("flow={flow} max={max:?} cap={cap:?}: most at once {most:?}, all {}", all.most());
            assert!(most[0] <= max[0] && most[1] <= max[1], "flow={flow}: {most:?} over {max:?}");
            if let Some(cap) = cap {
                assert!(all.most() <= cap, "flow={flow}: {} at once over the cap {cap}", all.most());
            }
            if cap.is_none_or(|cap| cap > 2) {
                assert!(most.iter().any(|&n| n > 1), "flow={flow}: the nodes grew");
            }
        }
    }
}

#[cfg(feature = "control")]
#[test]
fn a_lowered_limit_holds_once_workers_have_retired() {
    for flow in [false, true] {
        let per_node = [Arc::new(Concurrency::default()), Arc::new(Concurrency::default())];
        let all = Arc::new(Concurrency::default());
        // Waiting, so that the nodes grow however few cores there are.
        let pipefitter = two_busy_nodes(thread::sleep, flow, [8, 8], None, per_node.clone(), Arc::clone(&all));
        let control = pipefitter.control();
        let sender = pipefitter.sender();
        let receiver = pipefitter.receiver();
        let drain = thread::spawn(move || while receiver.recv().is_ok() {});
        let feeder = thread::spawn(move || {
            let until = Instant::now() + Duration::from_millis(1500);
            let mut x = 0;
            while Instant::now() < until {
                for _ in 0..64 {
                    sender.send(x).unwrap();
                    x += 1;
                }
            }
        });
        // Grow first: wait until the first node runs more than 2 at once.
        let started = Instant::now();
        while per_node[0].most() <= 2 && started.elapsed() < Duration::from_secs(2) {
            thread::sleep(Duration::from_millis(5));
        }
        let grown = per_node[0].most();
        all.over.store(3, Ordering::Release);
        let changed = Instant::now();
        control.set_worker_limits("work0", 1, 2).unwrap();
        control.set_global_worker_cap(3).unwrap();
        // Workers above a lowered limit retire one per sample, each after
        // finishing the item it holds, so the change takes a few samples
        // (measured 4 to 63 ms here with 5 ms samples, more on a machine
        // busy with other work). From when the workers have left, the
        // limits hold without exception.
        let retired = || {
            let snapshot = pipefitter.get_telemetry();
            // The new cap in a sample says that it is from after the change.
            snapshot.global_worker_cap == 3
                && snapshot.node("work0").unwrap().active_threads <= 2
                && snapshot.total_active_workers <= 3
        };
        while !retired() && changed.elapsed() < Duration::from_secs(1) {
            thread::sleep(Duration::from_millis(1));
        }
        assert!(retired(), "flow={flow}: the workers above the limits had not left after a second");
        let settled = changed.elapsed();
        per_node[0].most.store(per_node[0].now.load(Ordering::Acquire), Ordering::Release);
        all.most.store(all.now.load(Ordering::Acquire), Ordering::Release);
        thread::sleep(Duration::from_millis(400));
        let after = (per_node[0].most(), all.most());
        feeder.join().unwrap();
        pipefitter.shutdown();
        drain.join().unwrap();
        pipefitter.join().unwrap();
        let last_over = all.last_over.lock().unwrap().map(|at| at.duration_since(changed));
        eprintln!(
            "flow={flow}: grew to {grown}, settled in {settled:?}, after lowering: work0 {}, all {}; last over the cap {last_over:?} after the change",
            after.0, after.1
        );
        assert!(grown > 2, "flow={flow}: grew to {grown} first");
        assert!(
            last_over.is_some_and(|at| at < settled) || last_over.is_none(),
            "flow={flow}: over the cap {last_over:?} after the change, though settled at {settled:?}"
        );
        assert!(after.0 <= 2, "flow={flow}: work0 ran {} at once after its limit became 2", after.0);
        assert!(after.1 <= 3, "flow={flow}: {} at once after the cap became 3", after.1);
    }
}
