//! Budgets on a running pipeline: weighted and byte-bounded links, charged
//! links, pools, the start-up check, the deadlock report, abort, telemetry.

mod support;

use pipefitter::{
    Budget, Charge, IntoNodeSpec, NodeContext, NodeSpec, PipelineGraphBuilder, Pipefitter, PipefitterConfig,
    PipefitterError, Pool, PoolLease, PoolLimits, TelemetryLogConfig, forward_input_charge, inline_node,
    take_input_charge,
};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

fn config() -> PipefitterConfig {
    PipefitterConfig {
        sample_interval: Duration::from_millis(2),
        poll_interval: Duration::from_millis(1),
        global_worker_cap: None,
        csv_telemetry: None,
    }
}

fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !done() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        thread::sleep(Duration::from_millis(1));
    }
}

fn pass<T: Send + 'static>(name: &str, sleep: Duration) -> NodeSpec<T, T, String> {
    inline_node(
        name,
        || -> Result<(), String> { Ok(()) },
        move |_state: &mut (), item: T, ctx: &mut NodeContext<T, String>| {
            if !sleep.is_zero() {
                thread::sleep(sleep);
            }
            ctx.emit(item);
            Ok(())
        },
    )
    .into_node_spec()
}

/// The bytes in flight on a link are the sum of its queued items'
/// weights.
#[test]
fn link_bytes_equal_the_weights_of_queued_items() {
    let release = Arc::new(AtomicBool::new(false));
    let taken = Arc::new(AtomicUsize::new(0));
    let mut builder = PipelineGraphBuilder::<Vec<u8>, String>::new();
    let input = builder.input();
    builder.weighted_link(input);
    let hold = {
        let release = Arc::clone(&release);
        let taken = Arc::clone(&taken);
        inline_node(
            "hold",
            || -> Result<(), String> { Ok(()) },
            move |_state: &mut (), item: Vec<u8>, ctx: &mut NodeContext<usize, String>| {
                taken.fetch_add(1, Ordering::SeqCst);
                while !release.load(Ordering::Acquire) {
                    thread::sleep(Duration::from_millis(1));
                }
                ctx.emit(item.capacity());
                Ok(())
            },
        )
        .into_node_spec()
        .fixed_threads(1)
    };
    let output = builder.add_node(input, hold);
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    let sender = pipefitter.sender();
    let sizes = [10usize, 200, 3000, 45, 70_000];
    for size in sizes {
        sender.send(Vec::with_capacity(size)).unwrap();
    }
    // The node holds the first item; the other four are queued.
    wait_until("the first item to be taken", || taken.load(Ordering::SeqCst) == 1);
    let queued: u64 = sizes[1..].iter().map(|size| *size as u64).sum();
    wait_until("the snapshot to show the queue", || {
        let link = &pipefitter.get_telemetry().links[0];
        link.len == 4 && link.bytes == queued
    });
    release.store(true, Ordering::Release);
    let receiver = pipefitter.receiver();
    for size in sizes {
        assert_eq!(receiver.recv().unwrap(), size);
    }
    wait_until("the link to empty", || pipefitter.get_telemetry().links[0].bytes == 0);
    // The peak includes the first item only if the worker had not taken it
    // yet when the last one arrived; both orders are correct.
    let peak = pipefitter.get_telemetry().links[0].peak_bytes;
    let all: u64 = sizes.iter().map(|size| *size as u64).sum();
    assert!(
        peak == all || peak == queued,
        "peak {peak}: expected all items ({all}) or all but the first ({queued})"
    );
    pipefitter.shutdown();
    pipefitter.join().unwrap();
}

/// A byte-bounded link holds senders back, and an item heavier than
/// the whole bound still gets through.
#[test]
fn byte_bounded_link_stays_within_its_bound() {
    const BOUND: u64 = 64 << 20;
    const LARGEST: u64 = 100 << 20;
    let sizes: Vec<u64> = (0..600u64)
        .map(|index| match index % 6 {
            0 => 1,
            1 => LARGEST,
            2 => 4096,
            3 => 25 << 20,
            4 => 60 << 20,
            _ => 1 << 20,
        })
        .collect();
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    let mid = builder.add_node(input, pass::<u64>("make", Duration::ZERO).fixed_threads(4));
    builder.weigh_link(mid, |size: &u64| *size);
    builder.byte_bounded_link(mid, BOUND);
    let output = builder.add_node(
        mid,
        pass::<u64>("take", Duration::from_micros(200)).fixed_threads(1),
    );
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    let feeder = {
        let sizes = sizes.clone();
        thread::spawn(move || {
            for size in sizes {
                sender.send(size).unwrap();
            }
        })
    };
    let mut total = 0u64;
    for _ in 0..sizes.len() {
        total += receiver.recv().unwrap();
    }
    feeder.join().unwrap();
    assert_eq!(total, sizes.iter().sum::<u64>());
    let snapshot = pipefitter.get_telemetry();
    let link = &snapshot.links[1];
    assert!(link.peak_bytes <= BOUND.max(LARGEST), "peak {}", link.peak_bytes);
    assert!(link.peak_bytes > BOUND / 2);
    // The producer was held up by the link, and it shows as such.
    assert!(snapshot.nodes[0].time.blocked_on_output > Duration::from_millis(5));
    pipefitter.shutdown();
    pipefitter.join().unwrap();
}

/// A charge to a nested budget shows in both budgets, the
/// tighter of the two is what blocks, and the wait is reported by name.
#[test]
fn nested_budget_is_charged_in_both_and_blocks_at_the_tighter() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let total = builder.budget("total", 3_000);
    let frames = builder.budget_within(&total, "frames", 4_000);
    let input = builder.input();
    let mid = builder.add_node(input, pass::<u64>("make", Duration::ZERO).fixed_threads(2));
    builder.weigh_link(mid, |_: &u64| 1_000);
    builder.charge_link(mid, &frames);
    let output = builder.add_node(
        mid,
        pass::<u64>("slow", Duration::from_millis(3)).fixed_threads(1),
    );
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    for item in 0..60 {
        sender.send(item).unwrap();
    }
    let mut peak_both = (0u64, 0u64);
    for _ in 0..60 {
        receiver.recv().unwrap();
        let snapshot = pipefitter.get_telemetry();
        let total_now = snapshot.budgets.iter().find(|b| b.name == "total").unwrap();
        let frames_now = snapshot.budgets.iter().find(|b| b.name == "frames").unwrap();
        assert_eq!(frames_now.parent.as_deref(), Some("total"));
        peak_both = (peak_both.0.max(total_now.charged), peak_both.1.max(frames_now.charged));
    }
    wait_until("the charges to be released", || total.charged() == 0);
    // The snapshot is refreshed every sample interval.
    wait_until("the snapshot to catch up", || pipefitter.get_telemetry().charged_bytes == 0);
    let snapshot = pipefitter.get_telemetry();
    // The outer budget is the smaller one: neither ever held more.
    assert_eq!(total.peak(), 3_000);
    assert_eq!(frames.peak(), 3_000);
    assert!(peak_both.0 > 0 && peak_both.1 > 0);
    let frames_now = snapshot.budgets.iter().find(|b| b.name == "frames").unwrap();
    assert!(frames_now.wait > Duration::from_millis(20));
    let make = &snapshot.nodes[0].time;
    assert!(make.blocked_on_budget > Duration::from_millis(20));
    assert_eq!(make.budgets.len(), 1);
    assert_eq!(make.budgets[0].0, "frames");
    // Waiting for a budget is not computing.
    assert!(make.computing < make.blocked_on_budget);
    assert!(snapshot.charged_bytes == 0);
    #[cfg(any(target_os = "linux", target_vendor = "apple"))]
    assert!(snapshot.process_rss_bytes.is_some_and(|rss| rss > 1 << 20));
    pipefitter.shutdown();
    pipefitter.join().unwrap();
}

/// A node that keeps an item takes over its charge; one that re-emits it
/// passes the charge on instead of charging twice.
#[test]
fn kept_and_forwarded_items_keep_one_charge() {
    let kept: Arc<Mutex<Vec<Charge>>> = Arc::new(Mutex::new(Vec::new()));
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    // Room for exactly one item: charging an item twice could never fit.
    let budget = builder.budget("items", 100);
    builder.budget_deadlock_timeout(Duration::from_millis(500));
    let input = builder.input();
    builder.weigh_link(input, |_: &u64| 100);
    builder.charge_link(input, &budget);
    let relay = inline_node(
        "relay",
        || -> Result<(), String> { Ok(()) },
        |_state: &mut (), item: u64, ctx: &mut NodeContext<u64, String>| {
            forward_input_charge();
            ctx.emit(item);
            Ok(())
        },
    )
    .into_node_spec()
    .fixed_threads(1);
    let mid = builder.add_node(input, relay);
    builder.weigh_link(mid, |_: &u64| 100);
    builder.charge_link(mid, &budget);
    let keep = {
        let kept = Arc::clone(&kept);
        inline_node(
            "keep",
            || -> Result<(), String> { Ok(()) },
            move |_state: &mut (), item: u64, ctx: &mut NodeContext<u64, String>| {
                if item == 7 {
                    kept.lock().unwrap().push(take_input_charge().expect("item is charged"));
                }
                ctx.emit(item);
                Ok(())
            },
        )
        .into_node_spec()
        .fixed_threads(1)
    };
    let output = builder.add_node(mid, keep);
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    let feeder = thread::spawn(move || {
        for item in 0..8 {
            sender.send(item).unwrap();
        }
    });
    for item in 0..8 {
        assert_eq!(receiver.recv().unwrap(), item);
    }
    feeder.join().unwrap();
    assert_eq!(budget.peak(), 100);
    // The last item's charge lives on with the node that kept it.
    assert_eq!(budget.charged(), 100);
    assert_eq!(kept.lock().unwrap()[0].amount(), 100);
    kept.lock().unwrap().clear();
    assert_eq!(budget.charged(), 0);
    pipefitter.shutdown();
    pipefitter.join().unwrap();
}

/// A pool capped at three frames never has more out,
/// and the node that waits for one is reported as blocked on the pool.
#[test]
fn bounded_pool_caps_frames_in_flight() {
    let out = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let pool: Pool<Vec<u8>> = Pool::new(
        "frames",
        PoolLimits::default().max_buffers(3).buffer_bytes(1 << 16),
        || vec![0u8; 1 << 16],
    );
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.track_pool(&pool);
    let input = builder.input();
    let decode = {
        let pool = pool.clone();
        let out = Arc::clone(&out);
        let peak = Arc::clone(&peak);
        inline_node(
            "decode",
            || -> Result<(), String> { Ok(()) },
            move |_state: &mut (), item: u64, ctx: &mut NodeContext<PoolLease<Vec<u8>>, String>| {
                let mut frame = pool.acquire().map_err(|error| error.to_string())?;
                peak.fetch_max(out.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                frame[0] = item as u8;
                ctx.emit(frame);
                Ok(())
            },
        )
        .into_node_spec()
        .fixed_threads(4)
    };
    let frames = builder.add_node(input, decode);
    let sample = {
        let out = Arc::clone(&out);
        inline_node(
            "sample",
            || -> Result<(), String> { Ok(()) },
            move |_state: &mut (), frame: PoolLease<Vec<u8>>, ctx: &mut NodeContext<u64, String>| {
                thread::sleep(Duration::from_millis(1));
                let value = frame[0] as u64;
                out.fetch_sub(1, Ordering::SeqCst);
                drop(frame);
                ctx.emit(value);
                Ok(())
            },
        )
        .into_node_spec()
        .fixed_threads(1)
    };
    let output = builder.add_node(frames, sample);
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    for item in 0..100 {
        sender.send(item).unwrap();
    }
    for _ in 0..100 {
        receiver.recv().unwrap();
    }
    assert!(peak.load(Ordering::SeqCst) <= 3);
    let snapshot = pipefitter.get_telemetry();
    assert_eq!(snapshot.pools[0].name, "frames");
    assert_eq!(snapshot.pools[0].peak_buffers, 3);
    assert_eq!(snapshot.pools[0].max_buffers, Some(3));
    let decode_time = &snapshot.nodes[0].time;
    assert!(decode_time.blocked_on_pool > Duration::from_millis(20));
    assert_eq!(decode_time.pools[0].0, "frames");
    pipefitter.shutdown();
    pipefitter.join().unwrap();
}

/// A pipeline whose node cannot hold one item's worth of a budget
/// does not start.
#[test]
fn start_is_refused_when_one_item_cannot_fit() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let total = builder.budget("total", 1_000);
    let buffers = builder.budget_within(&total, "buffers", 5_000);
    let input = builder.input();
    let output = builder.add_node(
        input,
        pass::<u64>("reduce", Duration::ZERO).requires(&buffers, 2_000),
    );
    match Pipefitter::start(config(), builder.finish(output)) {
        Err(PipefitterError::InvalidGraph { message }) => {
            assert!(message.contains("reduce") && message.contains("buffers"), "{message}");
        }
        other => panic!("expected a refusal, got {:?}", other.err()),
    }

    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let frames = builder.budget("frames", 1_000);
    let input = builder.input();
    let mid = builder.add_node(input, pass::<u64>("decode", Duration::ZERO));
    builder.weigh_link(mid, |_: &u64| 4_000);
    builder.charge_link(mid, &frames);
    builder.max_item_bytes(mid, 4_000);
    let output = builder.add_node(mid, pass::<u64>("sample", Duration::ZERO));
    match Pipefitter::start(config(), builder.finish(output)) {
        Err(PipefitterError::InvalidGraph { message }) => {
            assert!(message.contains("decode") && message.contains("frames"), "{message}");
        }
        other => panic!("expected a refusal, got {:?}", other.err()),
    }

    // A byte bound needs a weight to count.
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    builder.byte_bounded_link(input, 100);
    let output = builder.add_node(input, pass::<u64>("node", Duration::ZERO));
    assert!(matches!(
        Pipefitter::start(config(), builder.finish(output)),
        Err(PipefitterError::InvalidGraph { .. })
    ));
}

/// `a` holds frames and waits for candidates, `b` holds candidates and
/// waits for frames. The pipeline says so instead of hanging.
#[test]
fn budget_deadlock_is_reported_with_holders_and_waiters() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let frames = builder.budget("frames", 100);
    let candidates = builder.budget("candidates", 100);
    builder.budget_deadlock_timeout(Duration::from_millis(300));
    let input = builder.input();
    let a = {
        let frames = frames.clone();
        let candidates = candidates.clone();
        inline_node(
            "a",
            || -> Result<(), String> { Ok(()) },
            move |_state: &mut (), item: u64, ctx: &mut NodeContext<u64, String>| {
                let _frames = frames.reserve(60).map_err(|error| error.to_string())?;
                ctx.emit(item);
                thread::sleep(Duration::from_millis(50));
                let _candidates = candidates.reserve(60).map_err(|error| error.to_string())?;
                Ok(())
            },
        )
        .into_node_spec()
        .fixed_threads(1)
    };
    let mid = builder.add_node(input, a);
    let b = {
        let frames = frames.clone();
        let candidates = candidates.clone();
        inline_node(
            "b",
            || -> Result<(), String> { Ok(()) },
            move |_state: &mut (), item: u64, ctx: &mut NodeContext<u64, String>| {
                let _candidates = candidates.reserve(60).map_err(|error| error.to_string())?;
                thread::sleep(Duration::from_millis(50));
                let _frames = frames.reserve(60).map_err(|error| error.to_string())?;
                ctx.emit(item);
                Ok(())
            },
        )
        .into_node_spec()
        .fixed_threads(1)
    };
    let output = builder.add_node(mid, b);
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    pipefitter.sender().send(1).unwrap();
    let started = Instant::now();
    let error = pipefitter.join().expect_err("the deadlock is reported");
    assert!(started.elapsed() < Duration::from_secs(3), "{:?}", started.elapsed());
    let PipefitterError::BudgetDeadlock { report } = error else {
        panic!("expected a budget deadlock, got {error:?}");
    };
    for expected in [
        "node `a` wants 60 of `candidates`",
        "node `b` wants 60 of `frames`",
        "budget `frames`: 60 of 100 charged; node `a` holds 60",
        "budget `candidates`: 60 of 100 charged; node `b` holds 60",
    ] {
        assert!(report.contains(expected), "missing `{expected}` in:\n{report}");
    }
    assert_eq!(frames.charged(), 0);
    assert_eq!(candidates.charged(), 0);
}

/// A slow item is not a deadlock: one worker computing for longer than the
/// timeout while others wait for the budget it holds.
#[test]
fn long_item_holding_a_budget_is_not_a_deadlock() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let budget = builder.budget("buffers", 100);
    builder.budget_deadlock_timeout(Duration::from_millis(100));
    let input = builder.input();
    let work = {
        let budget = budget.clone();
        inline_node(
            "work",
            || -> Result<(), String> { Ok(()) },
            move |_state: &mut (), item: u64, ctx: &mut NodeContext<u64, String>| {
                let _held = budget.reserve(80).map_err(|error| error.to_string())?;
                let until = Instant::now() + Duration::from_millis(350);
                let mut acc = item;
                while Instant::now() < until {
                    acc = std::hint::black_box(acc.wrapping_mul(31) ^ 7);
                }
                ctx.emit(item);
                Ok(())
            },
        )
        .into_node_spec()
        .fixed_threads(3)
    };
    let output = builder.add_node(input, work);
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    for item in 0..3 {
        pipefitter.sender().send(item).unwrap();
    }
    for _ in 0..3 {
        pipefitter.receiver().recv().unwrap();
    }
    pipefitter.shutdown();
    pipefitter.join().unwrap();
}

/// Benchmark criterion 6: abort with 100 workers blocked on a budget returns
/// within 200 ms.
#[test]
fn abort_with_a_hundred_workers_blocked_returns_quickly() {
    let _alone = support::alone();
    support::load_sensitive("abort with a hundred workers blocked", || {
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        let budget = builder.budget("buffers", 100);
        let held = budget.reserve(100).unwrap();
        let input = builder.input();
        let work = {
            let budget = budget.clone();
            inline_node(
                "work",
                || -> Result<(), String> { Ok(()) },
                move |_state: &mut (), item: u64, ctx: &mut NodeContext<u64, String>| {
                    // Fails when the pipeline aborts; that is not this node's error.
                    if budget.reserve(50).is_ok() {
                        ctx.emit(item);
                    }
                    Ok(())
                },
            )
            .into_node_spec()
            .fixed_threads(100)
        };
        let output = builder.add_node(input, work);
        let pipefitter = Pipefitter::start(
            PipefitterConfig {
                global_worker_cap: Some(128),
                ..config()
            },
            builder.finish(output),
        )
        .unwrap();
        for item in 0..100 {
            pipefitter.sender().send(item).unwrap();
        }
        wait_until("all hundred workers to block", || budget.snapshot().waiters == 100);
        let started = Instant::now();
        pipefitter.abort();
        pipefitter.join().expect("an abort that was asked for is not a failure");
        let elapsed = started.elapsed();
        drop(held);
        assert_eq!(budget.charged(), 0);
        support::expect(elapsed < Duration::from_millis(200), || format!("abort took {elapsed:?}"))
    });
}

/// A node that is held up on a budget is reported as memory-bound and
/// is not given more workers, under either scaler.
#[test]
fn scalers_do_not_grow_a_memory_bound_node() {
    for flow in [false, true] {
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        if flow {
            builder.flow_scaling();
        }
        let frames = builder.budget("frames", 4_000);
        let input = builder.input();
        let decode = inline_node(
            "decode",
            || -> Result<(), String> { Ok(()) },
            |_state: &mut (), item: u64, ctx: &mut NodeContext<u64, String>| {
                let until = Instant::now() + Duration::from_micros(300);
                let mut acc = item;
                while Instant::now() < until {
                    acc = std::hint::black_box(acc.wrapping_mul(31) ^ 7);
                }
                ctx.emit(item);
                Ok(())
            },
        )
        .into_node_spec()
        .scalable_threads(1, 12);
        let mid = builder.add_node(input, pipefitter::anchor(decode));
        builder.weigh_link(mid, |_: &u64| 1_000);
        builder.charge_link(mid, &frames);
        let output = builder.add_node(
            mid,
            pass::<u64>("sample", Duration::from_millis(2)).fixed_threads(1),
        );
        let pipefitter = Pipefitter::start(
            PipefitterConfig {
                global_worker_cap: Some(16),
                ..config()
            },
            builder.finish(output),
        )
        .unwrap();
        let sender = pipefitter.sender();
        let receiver = pipefitter.receiver();
        const ITEMS: u64 = 600;
        for item in 0..ITEMS {
            sender.send(item).unwrap();
        }
        let mut peak_threads = 0;
        let mut seen_bound = false;
        for _ in 0..ITEMS {
            receiver.recv().unwrap();
            let snapshot = pipefitter.get_telemetry();
            peak_threads = peak_threads.max(snapshot.nodes[0].active_threads);
            seen_bound |= snapshot.nodes[0].scaling_state == pipefitter::NodeScalingState::MemoryBound;
        }
        assert!(frames.peak() <= 4_000);
        assert!(seen_bound, "flow={flow}: decode was never reported memory-bound");
        // 600 items queued at 300 us each would otherwise call for every
        // worker the node may have.
        assert!(peak_threads <= 4, "flow={flow}: decode grew to {peak_threads}");
        pipefitter.shutdown();
        pipefitter.join().unwrap();
    }
}

/// The new counters are in the CSV log, described by its manifest.
#[test]
fn csv_log_has_the_budget_columns() {
    let path = std::env::temp_dir().join(format!(
        "pipefitter-budget-log-{}-{:?}.csv",
        std::process::id(),
        thread::current().id()
    ));
    let _ = std::fs::remove_file(&path);
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let frames = builder.budget("frames", 3_000);
    let input = builder.input();
    let mid = builder.add_node(input, pass::<u64>("make", Duration::ZERO));
    builder.weigh_link(mid, |_: &u64| 1_000);
    builder.charge_link(mid, &frames);
    let output = builder.add_node(mid, pass::<u64>("slow", Duration::from_millis(1)));
    let pipefitter = Pipefitter::start(
        PipefitterConfig {
            csv_telemetry: Some(TelemetryLogConfig::new(&path).interval(Duration::from_millis(5))),
            ..config()
        },
        builder.finish(output),
    )
    .unwrap();
    let total = Arc::new(AtomicU64::new(0));
    for item in 0..40 {
        pipefitter.sender().send(item).unwrap();
    }
    for _ in 0..40 {
        total.fetch_add(pipefitter.receiver().recv().unwrap(), Ordering::Relaxed);
    }
    assert_eq!(total.load(Ordering::Relaxed), (0..40).sum::<u64>());
    pipefitter.shutdown();
    pipefitter.join().unwrap();
    let log = std::fs::read_to_string(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    let mut lines = log.lines();
    assert!(lines.next().unwrap().starts_with("# pipefitter-telemetry-log"));
    let manifest = lines.next().unwrap();
    assert!(manifest.contains("\"object_kind\":\"budget\""));
    assert!(manifest.contains("frames charged"));
    let header: Vec<&str> = lines.next().unwrap().split(',').collect();
    for column in [
        "budget0_capacity",
        "budget0_charged",
        "budget0_peak",
        "budget0_wait_ms",
        "link1_bytes",
        "node0_computing_ms",
        "node0_blocked_on_budget_ms",
        "node0_wait_budget0_ms",
        "charged_bytes",
        "process_rss_bytes",
    ] {
        assert!(header.contains(&column), "no column {column}");
    }
    let rows: Vec<Vec<&str>> = lines.map(|line| line.split(',').collect()).collect();
    assert!(!rows.is_empty());
    let column = |name: &str| header.iter().position(|known| *known == name).unwrap();
    assert!(rows.iter().all(|row| row.len() == header.len()));
    assert!(rows.iter().all(|row| row[column("budget0_capacity")] == "3000"));
    let last = rows.last().unwrap();
    assert_eq!(last[column("budget0_peak")], "3000");
    assert!(last[column("node0_wait_budget0_ms")].parse::<f64>().unwrap() > 1.0);
    let _ = Budget::new("unused", 1);
}

/// A budget outlives a pipeline: one that was aborted does not cancel the
/// waits of the next pipeline that uses the same budget.
#[test]
fn budget_is_usable_after_an_aborted_pipeline() {
    let budget = Budget::new("shared", 1_000);
    for round in 0..2 {
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        builder.track_budget(&budget);
        let input = builder.input();
        let mid = builder.add_node(input, pass::<u64>("make", Duration::ZERO));
        builder.weigh_link(mid, |_: &u64| 1_000);
        builder.charge_link(mid, &budget);
        let output = builder.add_node(mid, pass::<u64>("slow", Duration::from_millis(1)));
        let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
        for item in 0..20 {
            pipefitter.sender().send(item).unwrap();
        }
        if round == 0 {
            pipefitter.receiver().recv().unwrap();
            pipefitter.abort();
            pipefitter.join().unwrap();
        } else {
            // Every emit here waits for the budget; none may be cancelled.
            for _ in 0..20 {
                pipefitter.receiver().recv().unwrap();
            }
            pipefitter.shutdown();
            pipefitter.join().unwrap();
        }
        wait_until("charges to be released", || budget.charged() == 0);
    }
}
