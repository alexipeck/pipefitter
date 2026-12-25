//! Budgets where waiting could go wrong: growing a charge, one budget over
//! several links or pipelines, a budget cancelled under a running pipeline,
//! and what is and is not a deadlock.

use pipefitter::*;
use std::result::Result;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant};

const PATIENCE: Duration = Duration::from_secs(20);

fn config() -> PipefitterConfig {
    PipefitterConfig {
        sample_interval: Duration::from_millis(2),
        poll_interval: Duration::from_millis(1),
        ..PipefitterConfig::default()
    }
}

/// Runs `f` on its own thread; `None` if it has not returned in time.
fn within<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Option<T> {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(PATIENCE).ok()
}

fn pass(name: &str, sleep: Duration) -> NodeSpec<u64, u64, String> {
    inline_node(
        name,
        || -> Result<(), String> { Ok(()) },
        move |_: &mut (), item: u64, ctx: &mut NodeContext<u64, String>| {
            if !sleep.is_zero() {
                thread::sleep(sleep);
            }
            ctx.emit(item);
            Ok(())
        },
    )
    .into_node_spec()
}

fn count(receiver: &PipefitterReceiver<u64>) -> usize {
    let mut n = 0;
    while receiver.recv_timeout(PATIENCE).is_ok() {
        n += 1;
    }
    n
}

/// `makers` workers put `items` (their own weights) on a link charged to a
/// budget of `capacity`; one worker takes them off. Returns the outputs and
/// the budget's peak.
fn weigh_and_take(items: &[u64], makers: usize, capacity: u64) -> (usize, u64) {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let budget = builder.budget("b", capacity);
    builder.budget_deadlock_timeout(Duration::from_secs(1));
    let input = builder.input();
    let mid = builder.add_node(input, pass("make", Duration::from_millis(2)).fixed_threads(makers));
    builder.weigh_link(mid, |w: &u64| *w);
    builder.charge_link(mid, &budget);
    let output = builder.add_node(mid, pass("take", Duration::ZERO).fixed_threads(1));
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    let (sender, receiver) = (pipefitter.sender(), pipefitter.receiver());
    for &item in items {
        sender.send(item).unwrap();
    }
    pipefitter.shutdown();
    let got = count(&receiver);
    pipefitter.join().unwrap_or_else(|error| panic!("{got} of {} items, then {error}", items.len()));
    assert_eq!(budget.charged(), 0);
    (got, budget.peak())
}

/// Every item fits the budget alone, but the workers hold what they paid
/// ahead (the smallest weight seen) while they wait for the rest.
#[test]
fn workers_that_paid_ahead_do_not_wait_for_each_other() {
    let items = [12, 16, 12, 16, 12, 16];
    thread::scope(|scope| {
        for (makers, capacity) in [(2, 16), (2, 24), (3, 24), (4, 40)] {
            scope.spawn(move || {
                for _ in 0..15 {
                    let (got, peak) = weigh_and_take(&items, makers, capacity);
                    assert_eq!(got, items.len());
                    // What was not paid ahead (4) may go over, one item at a
                    // time.
                    assert!(peak <= capacity + 4, "{makers} makers, {capacity}: peak {peak}");
                }
            });
        }
    });
}

#[test]
fn an_item_larger_than_the_budget_follows_a_small_one() {
    assert_eq!(weigh_and_take(&[10, 200, 10, 300], 1, 100).0, 4);
    assert_eq!(weigh_and_take(&[10, 200, 10, 300, 10, 200], 2, 100).0, 6);
}

/// The input link's items can fill a budget that the output link shares.
#[test]
fn one_budget_over_the_links_around_a_stage_keeps_moving() {
    for (weight_in, weight_out, workers) in [
        (100, 100, 1),
        (100, 100, 3),
        (100, 700, 2),
        (500, 10, 2),
        // One input and one output do not fit together.
        (700, 700, 2),
        (1000, 1000, 3),
    ] {
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        let budget = builder.budget("both", 1000);
        builder.budget_deadlock_timeout(Duration::from_secs(1));
        let input = builder.input();
        let a = builder.add_node(input, pass("a", Duration::ZERO).fixed_threads(1));
        let b = builder.add_node(a, pass("b", Duration::from_millis(1)).fixed_threads(workers));
        let c = builder.add_node(b, pass("c", Duration::ZERO).fixed_threads(1));
        for (link, weight) in [(a, weight_in), (b, weight_out), (c, weight_out)] {
            builder.weigh_link(link, move |_: &u64| weight);
            builder.charge_link(link, &budget);
        }
        let pipefitter = Pipefitter::start(config(), builder.finish(c)).unwrap();
        let (sender, receiver) = (pipefitter.sender(), pipefitter.receiver());
        for item in 0..60 {
            sender.send(item).unwrap();
        }
        pipefitter.shutdown();
        let got = count(&receiver);
        let joined = pipefitter.join();
        assert!(
            got == 60 && joined.is_ok(),
            "{weight_in} in, {weight_out} out, {workers} workers: {got} of 60, {joined:?}"
        );
        // Over the limit by at most one output of each of the two nodes.
        let peak = budget.peak();
        assert!(peak <= 1000 + 2 * weight_out, "{weight_in}, {weight_out}: peak {peak}");
        assert_eq!(budget.charged(), 0);
    }
}

/// An item that is passed on with its charge and has grown.
#[test]
fn a_forwarded_charge_can_grow_in_a_full_budget() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let budget = builder.budget("items", 100);
    builder.budget_deadlock_timeout(Duration::from_secs(1));
    let input = builder.input();
    let a = builder.add_node(input, pass("a", Duration::ZERO).fixed_threads(1));
    let relay = inline_node(
        "relay",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), item: u64, ctx: &mut NodeContext<u64, String>| {
            thread::sleep(Duration::from_millis(1));
            forward_input_charge();
            ctx.emit(item);
            Ok(())
        },
    )
    .into_node_spec()
    .fixed_threads(2);
    let b = builder.add_node(a, relay);
    builder.weigh_link(a, |_: &u64| 25);
    builder.charge_link(a, &budget);
    builder.weigh_link(b, |_: &u64| 40);
    builder.charge_link(b, &budget);
    let pipefitter = Pipefitter::start(config(), builder.finish(b)).unwrap();
    let (sender, receiver) = (pipefitter.sender(), pipefitter.receiver());
    for item in 0..60 {
        sender.send(item).unwrap();
    }
    pipefitter.shutdown();
    let got = count(&receiver);
    let joined = pipefitter.join();
    assert!(got == 60 && joined.is_ok(), "{got} of 60, {joined:?}");
    assert_eq!(budget.charged(), 0);
}

/// Two pipelines charge one budget. One aborts and is kept (its owner deals
/// with the error later); the other must not notice.
#[test]
fn an_abort_does_not_touch_another_pipeline_on_the_same_budget_or_pool() {
    let budget = Budget::new("shared", 2);
    let pool: Pool<Vec<u8>> = Pool::new("buffers", PoolLimits::default().max_buffers(1), Vec::new);
    let build = |work: Duration| {
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        builder.track_budget(&budget);
        builder.track_pool(&pool);
        let input = builder.input();
        let mid = builder.add_node(input, pass("make", Duration::ZERO).fixed_threads(2));
        builder.weigh_link(mid, |_: &u64| 1);
        builder.charge_link(mid, &budget);
        let pool = pool.clone();
        let take = inline_node(
            "take",
            || -> Result<(), String> { Ok(()) },
            move |_: &mut (), item: u64, ctx: &mut NodeContext<u64, String>| {
                let _buffer = pool.acquire().map_err(|error| error.to_string())?;
                thread::sleep(work);
                ctx.emit(item);
                Ok(())
            },
        )
        .into_node_spec()
        .fixed_threads(2);
        let output = builder.add_node(mid, take);
        Pipefitter::start(config(), builder.finish(output)).unwrap()
    };
    let first = build(Duration::ZERO);
    let second = build(Duration::from_millis(1));
    first.abort();
    let (sender, receiver) = (second.sender(), second.receiver());
    for item in 0..200 {
        sender.send(item).unwrap();
    }
    second.shutdown();
    let got = count(&receiver);
    let joined = second.join();
    assert!(got == 200 && joined.is_ok(), "{got} of 200, {joined:?}");
    first.join().unwrap();
}

/// The other way round: the one that aborted ends, though the budget it
/// waits for is held by a pipeline that goes on.
#[test]
fn an_abort_ends_waits_on_what_another_pipeline_holds() {
    let budget = Budget::new("shared", 1);
    let held = budget.charge(1).unwrap();
    let idle = {
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        builder.track_budget(&budget);
        let input = builder.input();
        let output = builder.add_node(input, pass("idle", Duration::ZERO));
        Pipefitter::start(config(), builder.finish(output)).unwrap()
    };
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    let wait = {
        let budget = budget.clone();
        inline_node(
            "wait",
            || -> Result<(), String> { Ok(()) },
            move |_: &mut (), _: u64, _: &mut NodeContext<u64, String>| {
                // This pipeline was not told about the budget.
                let _ = budget.charge(1);
                Ok(())
            },
        )
        .into_node_spec()
        .fixed_threads(1)
    };
    let output = builder.add_node(input, wait);
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    pipefitter.sender().send(1).unwrap();
    while budget.snapshot().waiters == 0 {
        thread::sleep(Duration::from_millis(1));
    }
    pipefitter.abort();
    assert!(within(move || pipefitter.join()).is_some(), "join did not return after abort");
    drop(held);
    idle.join().unwrap();
}

/// A budget cancelled while items wait for it: some of them are lost, so the
/// run has failed.
#[test]
fn a_cancelled_budget_fails_the_run() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let budget = builder.budget("b", 2);
    let input = builder.input();
    let mid = builder.add_node(input, pass("make", Duration::ZERO).fixed_threads(2));
    builder.weigh_link(mid, |_: &u64| 1);
    builder.charge_link(mid, &budget);
    let output = builder.add_node(mid, pass("take", Duration::from_millis(5)).fixed_threads(1));
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    let sender = pipefitter.sender();
    for item in 0..100 {
        sender.send(item).unwrap();
    }
    while budget.snapshot().waiters == 0 {
        thread::sleep(Duration::from_millis(1));
    }
    budget.cancel();
    let joined = within(move || pipefitter.join()).expect("join returns");
    let error = joined.expect_err("items were lost").to_string();
    assert!(error.contains("budget `b` was cancelled"), "{error}");
}

/// Whoever reads the results may take longer over them than the deadlock
/// timeout.
#[test]
fn a_pause_of_the_consumer_is_not_a_deadlock() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let budget = builder.budget("out", 2);
    builder.budget_deadlock_timeout(Duration::from_millis(200));
    let input = builder.input();
    let output = builder.add_node(input, pass("make", Duration::ZERO).fixed_threads(1));
    builder.weigh_link(output, |_: &u64| 1);
    builder.charge_link(output, &budget);
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    let (sender, receiver) = (pipefitter.sender(), pipefitter.receiver());
    for item in 0..10 {
        sender.send(item).unwrap();
    }
    pipefitter.shutdown();
    let mut got = 0;
    while receiver.recv_timeout(PATIENCE).is_ok() {
        got += 1;
        if got == 3 {
            thread::sleep(Duration::from_secs(1));
        }
    }
    let joined = pipefitter.join();
    assert!(got == 10 && joined.is_ok(), "{got} of 10, {joined:?}");
}

/// Nobody has ever read a result, and the budget is full of them.
#[test]
fn results_that_nobody_reads_are_a_deadlock() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let budget = builder.budget("out", 2);
    builder.budget_deadlock_timeout(Duration::from_millis(200));
    let input = builder.input();
    let output = builder.add_node(input, pass("make", Duration::ZERO).fixed_threads(1));
    builder.weigh_link(output, |_: &u64| 1);
    builder.charge_link(output, &budget);
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    for item in 0..10 {
        pipefitter.sender().send(item).unwrap();
    }
    let joined = within(move || pipefitter.join()).expect("join returns");
    assert!(matches!(joined, Err(PipefitterError::BudgetDeadlock { .. })), "{joined:?}");
}

#[test]
fn a_closed_pool_hands_out_nothing() {
    let pool: Pool<Vec<u8>> = Pool::new("p", PoolLimits::default().max_buffers(2), Vec::new);
    drop(pool.acquire().unwrap());
    pool.close();
    assert!(matches!(pool.acquire(), Err(PoolError::Cancelled)));
    assert!(matches!(pool.try_acquire(), Err(PoolError::Cancelled)));
}

#[test]
fn a_wait_can_be_as_long_as_a_duration_can_say() {
    let budget = Budget::new("b", 1);
    let held = budget.charge_timeout(1, Duration::MAX).unwrap();
    let pool: Pool<Vec<u8>> = Pool::new("p", PoolLimits::default().max_buffers(1), Vec::new);
    let buffer = pool.acquire_timeout(Duration::MAX).unwrap();
    let started = Instant::now();
    thread::scope(|scope| {
        scope.spawn(|| budget.reserve_timeout(1, Duration::MAX).unwrap());
        scope.spawn(|| pool.acquire_timeout(Duration::MAX).unwrap());
        thread::sleep(Duration::from_millis(20));
        drop((held, buffer));
    });
    assert!(started.elapsed() < PATIENCE);
}

/// A pool the pipeline was never told of: the wait still ends with an abort.
#[test]
fn an_abort_ends_a_wait_on_an_untracked_pool() {
    let pool: Pool<Vec<u8>> = Pool::new(
        "frames",
        PoolLimits::default().max_buffers(1).buffer_bytes(16),
        || vec![0u8; 16],
    );
    let held = pool.acquire().unwrap();
    let waiting = Arc::new(AtomicUsize::new(0));
    let node = {
        let (pool, waiting) = (pool.clone(), Arc::clone(&waiting));
        inline_node(
            "take",
            || -> Result<(), String> { Ok(()) },
            move |_: &mut (), item: u64, ctx: &mut NodeContext<u64, String>| {
                waiting.fetch_add(1, Ordering::SeqCst);
                let _lease = pool.acquire().map_err(|error| error.to_string())?;
                ctx.emit(item);
                Ok(())
            },
        )
        .into_node_spec()
        .fixed_threads(1)
    };
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    let output = builder.add_node(input, node);
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    pipefitter.sender().send(1).unwrap();
    while waiting.load(Ordering::SeqCst) == 0 {
        thread::sleep(Duration::from_millis(1));
    }
    pipefitter.abort();
    let joined = within(move || pipefitter.join().map_err(|error| error.to_string()));
    assert!(joined.is_some(), "join waits for a buffer that never comes");
    drop(held);
}
