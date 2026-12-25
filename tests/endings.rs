//! A run comes to its end, and says how it ended: nothing waits for ever
//! after a shutdown, an abort or a mistake in the graph, nothing panics at an
//! extreme setting, and the error returned is the one that stopped the run.

use pipefitter::*;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant};

type Res<T> = std::result::Result<T, String>;

/// Long enough for a slow machine; only a failure takes this long.
const LIMIT: Duration = Duration::from_secs(20);

/// What `f` returns, or `None` if it takes longer than `LIMIT`.
fn within<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Option<T> {
    let (done, result) = mpsc::channel();
    thread::spawn(move || {
        let _ = done.send(f());
    });
    result.recv_timeout(LIMIT).ok()
}

fn pass(name: &str) -> NodeSpec<u64, u64, String> {
    inline_node(
        name,
        || -> Res<()> { Ok(()) },
        |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
            ctx.emit(x);
            Ok(())
        },
    )
    .into_node_spec()
}

fn log_path(name: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!("pipefitter-{name}-{}.csv", std::process::id()));
    let _ = std::fs::remove_file(&path);
    path
}

#[test]
fn an_external_node_on_the_input_sees_an_abort() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    let (output, token) = builder.add_external_node::<u64, u64>(input, "ext");
    let mut pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let node = pipefitter.take_external_node(token);
    let waiting = node.clone();
    let (echoed, seen) = mpsc::channel();
    let ends = [
        thread::spawn(move || {
            while let Ok(x) = node.recv() {
                echoed.send(x).unwrap();
            }
            node.try_recv().is_err_and(|error| matches!(error, TryRecvOutputError::Closed))
        }),
        // A long wait sees the abort when it comes, not when it runs out.
        thread::spawn(move || {
            loop {
                match waiting.recv_timeout(Duration::from_secs(3600)) {
                    Ok(_) => continue,
                    Err(error) => return matches!(error, RecvOutputError::Closed),
                }
            }
        }),
    ];
    // A sender kept alive is what keeps the input link open.
    let sender = pipefitter.sender();
    while seen.try_recv().is_err() {
        sender.send(1).unwrap();
        thread::sleep(Duration::from_millis(1));
    }
    pipefitter.abort();
    let joined = within(move || {
        let closed = ends.map(|end| end.join().unwrap());
        (closed, pipefitter.join().is_ok())
    });
    assert_eq!(joined, Some(([true, true], true)));
}

#[test]
fn run_all_refuses_an_external_node_without_a_loop() {
    let result = within(|| {
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        let input = builder.input();
        let output = builder.add_node(input, pass("cpu"));
        let _token = builder.add_external_node_to::<u64, u64>(input, "gpu", output);
        let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
        pipefitter.run_all(0..10u64)
    });
    let result = result.expect("run_all did not return");
    assert!(matches!(result, Err(PipefitterError::InvalidGraph { .. })), "{result:?}");
}

#[test]
fn a_limited_link_that_nothing_reads_is_refused() {
    type Limit = fn(&mut PipelineGraphBuilder<u64, String>, GraphLink<u64>);
    let limits: [(&str, Limit); 3] = [
        ("bounded", |builder, link| {
            builder.bounded_link(link, 1);
        }),
        ("bounded by bytes", |builder, link| {
            builder.weigh_link(link, |_| 8);
            builder.byte_bounded_link(link, 64);
        }),
        ("charged to a budget", |builder, link| {
            let budget = builder.budget("b", 64);
            builder.weigh_link(link, |_| 8);
            builder.charge_link(link, &budget);
        }),
    ];
    for (name, limit) in limits {
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        let input = builder.input();
        let output = builder.add_node(input, pass("read"));
        let unread = builder.add_node(input, pass("unread"));
        limit(&mut builder, unread);
        match Pipefitter::start(PipefitterConfig::default(), builder.finish(output)) {
            Err(PipefitterError::InvalidGraph { message }) => {
                assert!(message.contains("`unread`") && message.contains(name), "{message}")
            }
            Err(error) => panic!("{name}: {error}"),
            Ok(_) => panic!("{name}: the graph was accepted"),
        }
    }
}

/// A node written for its effects alone has an output link that nothing
/// reads. Without a limit on it, that is fine.
#[test]
fn an_unlimited_link_that_nothing_reads_is_allowed() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    let output = builder.add_node(input, pass("read"));
    let _unread = builder.add_node(input, pass("unread"));
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    pipefitter.shutdown();
    pipefitter.join().unwrap();
}

#[test]
fn telemetry_can_be_logged_for_a_graph_with_an_unused_link() {
    let path = log_path("unused-link");
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    let _unused = builder.link::<u64>();
    let output = builder.add_node(input, pass("a"));
    let _unread = builder.add_node(input, pass("b"));
    let config = PipefitterConfig::default().csv_telemetry(TelemetryLogConfig::new(&path));
    let pipefitter = Pipefitter::start(config, builder.finish(output)).unwrap();
    pipefitter.shutdown();
    pipefitter.join().unwrap();
    let log = std::fs::read_to_string(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(log.contains("input -> "), "{log}");
}

#[test]
fn join_does_not_wait_out_the_log_interval() {
    let path = log_path("interval");
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    let output = builder.add_node(input, pass("a"));
    let config = PipefitterConfig::default()
        .csv_telemetry(TelemetryLogConfig::new(&path).interval(Duration::from_secs(3600)));
    let pipefitter = Pipefitter::start(config, builder.finish(output)).unwrap();
    let joined = within(move || pipefitter.join().map_err(|error| error.to_string()));
    let log = std::fs::read_to_string(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    joined.expect("join waited for the interval").unwrap();
    // The version, the manifest, the header, and the row of the end.
    assert_eq!(log.lines().count(), 4, "{log}");
}

/// The first node fails while the second waits for a buffer that never comes
/// back. The abort ends that wait with an error of its own, which the node
/// returns; `join` still gives the first.
#[test]
fn join_returns_the_failure_that_stopped_the_run() {
    for _ in 0..20 {
        let pool: Pool<Vec<u8>> = Pool::new(
            "one",
            PoolLimits::default().max_buffers(1).buffer_bytes(16),
            || vec![0u8; 16],
        );
        let held = pool.acquire().unwrap();
        let waiting = Arc::new(AtomicBool::new(false));
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        builder.track_pool(&pool);
        let input = builder.input();
        let first = {
            let waiting = Arc::clone(&waiting);
            inline_node(
                "first",
                || -> Res<()> { Ok(()) },
                move |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                    if x == 1 {
                        ctx.emit(x);
                        return Ok(());
                    }
                    while !waiting.load(Ordering::SeqCst) {
                        thread::sleep(Duration::from_millis(1));
                    }
                    thread::sleep(Duration::from_millis(5));
                    Err("root".to_string())
                },
            )
            .into_node_spec()
            .fixed_threads(1)
        };
        let second = {
            let pool = pool.clone();
            inline_node(
                "second",
                || -> Res<()> { Ok(()) },
                move |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                    waiting.store(true, Ordering::SeqCst);
                    let _buffer = pool.acquire().map_err(|error| format!("consequence: {error}"))?;
                    ctx.emit(x);
                    Ok(())
                },
            )
            .into_node_spec()
            .fixed_threads(1)
        };
        let middle = builder.add_node(input, first);
        let output = builder.add_node(middle, second);
        let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
        let sender = pipefitter.sender();
        sender.send(1).unwrap();
        sender.send(2).unwrap();
        let error = pipefitter.join().unwrap_err();
        drop(held);
        assert_eq!(error.into_user_error().unwrap(), "root");
    }
}

#[test]
fn a_huge_in_flight_limit_or_epoch_window_is_no_limit() {
    let outputs = describe::<u64, String>()
        .map("f", |x: u64| Ok(x + 1))
        .in_flight(usize::MAX)
        .run(0..100u64)
        .unwrap();
    assert_eq!(outputs, (1..=100).collect::<Vec<_>>());

    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.enable_epochs();
    builder.epoch_window(usize::MAX);
    let input = builder.input();
    let output = builder.add_node(input, pass("a"));
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    sender.send(7).unwrap();
    sender.close_epoch(0).unwrap();
    let mut receiver = pipefitter.epoch_receiver();
    assert!(matches!(receiver.recv(), Ok(EpochEvent::Item { value: 7, .. })));
    drop(sender);
    pipefitter.shutdown();
    pipefitter.join().unwrap();
}

/// A run without an in-flight limit whose outputs are dropped goes on as a
/// sink, and does not keep what nobody will read.
#[test]
fn dropped_outputs_are_thrown_away_as_they_come() {
    struct Counted(Arc<AtomicUsize>);
    impl Drop for Counted {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }
    for batching in [Batching::Off, Batching::Auto { hold: Duration::from_micros(500) }] {
        let alive = Arc::new(AtomicUsize::new(0));
        let made = Arc::clone(&alive);
        let (mut feed, outputs, run) = describe::<u64, String>()
            .map("make", move |_| {
                made.fetch_add(1, Ordering::SeqCst);
                Ok(Counted(Arc::clone(&made)))
            })
            .batching(batching)
            .start()
            .unwrap();
        drop(outputs);
        for x in 0..20_000 {
            feed.send(x).unwrap();
        }
        feed.flush().unwrap();
        // The feed is still open: this is not the clearing up at the end.
        let since = Instant::now();
        while run.telemetry().nodes[0].processed_count == 0 || alive.load(Ordering::SeqCst) > 0 {
            assert!(since.elapsed() < LIMIT, "{} outputs are kept", alive.load(Ordering::SeqCst));
            thread::sleep(Duration::from_millis(5));
        }
        drop(feed);
        run.finish().unwrap();
    }
}

struct Generic<T>(std::marker::PhantomData<fn() -> T>);

impl<T: Send + 'static> Node for Generic<T> {
    type Input = u64;
    type Output = u64;
    type Error = String;
    type State = ();
    fn init(&self) -> Res<()> {
        Ok(())
    }
    fn process(&self, _: &mut (), x: u64, ctx: &mut NodeContext<u64, String>) -> Res<()> {
        ctx.emit(x);
        Ok(())
    }
}

#[test]
fn a_generic_node_is_named_after_its_type() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    let one = builder.add_node(input, Generic::<Vec<u8>>(Default::default()));
    let two = builder.add_node(one, Generic::<(String, [Option<u8>; 2])>(Default::default()));
    let output = builder.add_node(two, Generic::<u8>(Default::default()));
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let names: Vec<String> = pipefitter.get_telemetry().nodes.iter().map(|node| node.name.clone()).collect();
    pipefitter.join().unwrap();
    assert_eq!(names, ["Generic<Vec<u8>>", "Generic<(String, [Option<u8>; 2])>", "Generic<u8>"]);
}

/// Adds up its epoch, and gives the total at the end of it.
struct Total;

impl Node for Total {
    type Input = u64;
    type Output = u64;
    type Error = String;
    type State = u64;
    fn init(&self) -> Res<u64> {
        Ok(0)
    }
    fn process(&self, sum: &mut u64, x: u64, ctx: &mut NodeContext<u64, String>) -> Res<()> {
        *sum += x;
        ctx.emit(x);
        Ok(())
    }
    fn end_epoch(&self, sum: &mut u64, _: u64, ctx: &mut NodeContext<u64, String>) -> Res<()> {
        ctx.emit(1000 + std::mem::take(sum));
        Ok(())
    }
}

/// The totals of an epoch pass through nodes that make several outputs of
/// each item, and through a second node that totals, and stay in order.
#[test]
fn epoch_totals_pass_through_nodes_that_multiply() {
    let twice = |name: &str| {
        inline_node(
            name,
            || -> Res<()> { Ok(()) },
            |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                ctx.emit(x);
                ctx.emit(x);
                Ok(())
            },
        )
        .into_node_spec()
        .max_outputs_per_item(2)
    };
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.enable_epochs();
    let input = builder.input();
    let totals = builder.add_node(input, ordered_node("total", Total));
    let doubled = builder.add_node(totals, twice("twice"));
    let totals = builder.add_node(doubled, ordered_node("again", Total));
    let output = builder.add_node(totals, twice("twice more"));
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    for epoch in 0..3 {
        sender.send(1).unwrap();
        sender.send(2).unwrap();
        sender.close_epoch(epoch).unwrap();
    }
    drop(sender);
    let mut receiver = pipefitter.epoch_receiver();
    pipefitter.shutdown();
    let mut epochs = vec![Vec::new()];
    while let Ok(event) = receiver.recv() {
        match event {
            EpochEvent::Item { value, .. } => epochs.last_mut().unwrap().push(value),
            EpochEvent::EndOfEpoch { .. } => epochs.push(Vec::new()),
            EpochEvent::Untagged(value) => panic!("untagged {value}"),
        }
    }
    pipefitter.join().unwrap();
    // 1, 2 and their total 1003, each twice; the total of those is 2012.
    let each = vec![1, 1, 1, 1, 2, 2, 2, 2, 1003, 1003, 1003, 1003, 3012, 3012];
    assert_eq!(epochs, [each.clone(), each.clone(), each, Vec::new()]);
}

#[cfg(feature = "error-policy")]
mod errors {
    use super::*;

    #[test]
    fn the_error_receiver_ends_with_the_run() {
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        let input = builder.input();
        let node = inline_node(
            "odd",
            || -> Res<()> { Ok(()) },
            |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                if x.is_multiple_of(2) {
                    return Err(format!("even {x}"));
                }
                ctx.emit(x);
                Ok(())
            },
        )
        .into_node_spec()
        .on_error(OnError::Report);
        let output = builder.add_node(input, node);
        let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
        let errors = pipefitter.errors().unwrap();
        for x in 0..20 {
            pipefitter.sender().send(x).unwrap();
        }
        pipefitter.shutdown();
        // The pipeline's handle is still held: the end is that of the run.
        let read = within(move || std::iter::from_fn(|| errors.recv()).count());
        assert_eq!(read, Some(10), "reports read before the receiver ended");
        assert_eq!(pipefitter.error_counts()[0].skipped, 10);
        pipefitter.join().unwrap();
    }

    struct Keys(Arc<AtomicUsize>);

    impl KeyedNode for Keys {
        type Input = u64;
        type Output = u64;
        type Error = String;
        type Key = u64;
        type KeyState = ();
        fn key(&self, x: &u64) -> u64 {
            *x
        }
        fn start_key(&self, _: &u64) -> Res<()> {
            Ok(())
        }
        fn process(&self, _: &u64, _: &mut (), _: u64, _: &mut NodeContext<u64, String>) -> Res<KeyStep> {
            Ok(KeyStep::Continue)
        }
        fn end_key(&self, key: u64, _: (), ctx: &mut NodeContext<u64, String>) -> Res<()> {
            self.0.fetch_add(1, Ordering::SeqCst);
            if key == 1 {
                return Err("end".to_string());
            }
            ctx.emit(key);
            Ok(())
        }
    }

    #[test]
    fn a_policy_covers_keys_that_end_at_shutdown() {
        let ended = Arc::new(AtomicUsize::new(0));
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        let input = builder.input();
        let node = keyed_node("keys", Keys(Arc::clone(&ended))).fixed_threads(1).on_error(OnError::Skip);
        let output = builder.add_node(input, node);
        let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
        for x in 0..4 {
            pipefitter.sender().send(x).unwrap();
        }
        pipefitter.shutdown();
        let receiver = pipefitter.receiver();
        let mut outputs: Vec<u64> = std::iter::from_fn(|| receiver.recv().ok()).collect();
        outputs.sort_unstable();
        let counts = pipefitter.error_counts();
        pipefitter.join().unwrap();
        assert_eq!((ended.load(Ordering::SeqCst), outputs), (4, vec![0, 2, 3]));
        assert_eq!(counts[0].skipped, 1);
    }
}

#[cfg(feature = "flowline")]
#[test]
fn an_external_handle_can_be_cloned_after_its_flowline_link_ended() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    let middle = builder.add_node(input, pass("a").fixed_threads(1));
    builder.flowline_link(middle, FlowlineLinkConfig::default());
    let (output, token) = builder.add_external_node::<u64, u64>(middle, "ext");
    let mut pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let node = pipefitter.take_external_node(token);
    pipefitter.abort();
    // The link has ended once `recv` says so.
    let clone = within(move || {
        while node.recv().is_ok() {}
        node.clone().recv()
    });
    assert!(matches!(clone, Some(Err(RecvOutputError::Closed))), "{clone:?}");
    pipefitter.join().unwrap();
}
