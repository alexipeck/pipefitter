#![cfg(feature = "device")]
//! Device nodes against a fake device: no GPU, no device library.
//!
//! Every run ends by reading the output until it closes, so the drain at
//! shutdown is always exercised. The invariant for every failure test: if
//! `join` is `Ok`, every item came out exactly once; if it is `Err`, no
//! item came out twice and no output of a failed `collect` leaked.

mod support;

use pipefitter::device::{self, Device, DeviceConfig, DeviceStats, Emit, OnDeviceError, Units};
use pipefitter::{
    BufferLease, IntoNodeSpec, NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig, PipefitterError,
    RecvOutputError, SingleThreadWeightedBranchConfig, inline_node,
};
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const LEAKED: u64 = u64::MAX;

/// What a fake device does wrong, and when. Counts are per device.
#[derive(Clone, Default)]
struct Faults {
    fail_submit_at: Option<usize>,
    fail_collect_at: Option<usize>,
    panic_collect_at: Option<usize>,
    /// Fail every submit containing this item.
    poison: Option<u64>,
    /// Once `armed` is set, the next collect fails (or panics).
    armed: Option<Arc<AtomicBool>>,
    armed_panics: bool,
    /// Slots never finish.
    stuck: bool,
    /// Slots do not finish until `armed` is set.
    hold_until_armed: bool,
    /// A slot holding this unit never finishes.
    stuck_on: Option<u64>,
    /// This submit queues work in the slot, then fails without waiting.
    fail_after_queue_at: Option<usize>,
    /// A collect of a batch holding this unit fails.
    fail_collect_on: Option<u64>,
    /// This submission takes this long instead of `latency`.
    slow_at: Option<(usize, Duration)>,
    /// This submit queues work in the slot, then panics.
    panic_after_queue_at: Option<usize>,
    /// Every submit blocks this long, as a device doing its work inside
    /// `submit` would.
    submit_blocks: Option<Duration>,
    /// No slot finishes before this many submissions were made, so that
    /// they are all in flight together however slow the machine is.
    hold_until_submissions: usize,
}

/// One submission as the fake device saw it.
#[derive(Clone, Copy, Debug)]
struct Seen {
    units: usize,
    submitted: Instant,
    /// When `collect` was called for it.
    collected: Option<Instant>,
}

type Log = Arc<std::sync::Mutex<Vec<Seen>>>;

/// A device that "computes" `x * 3 + 1` and finishes `latency` after
/// submission.
struct Fake<I = u64> {
    slots: usize,
    capacity: usize,
    latency: Duration,
    faults: Faults,
    submissions: usize,
    collects: usize,
    live: Arc<AtomicUsize>,
    peak: Arc<AtomicUsize>,
    dropped_busy: Arc<AtomicUsize>,
    /// Submissions run one after another, as on one GPU queue.
    serial: bool,
    /// How long a submission of this many units takes, given the time since
    /// the device was made; replaces `latency`.
    cost: Option<Arc<dyn Fn(usize, Duration) -> Duration + Send + Sync>>,
    born: Instant,
    last_done: Instant,
    /// How long `slots` takes: a device that starts after the others (the
    /// node waits for every factory, not for `slots`).
    late: Duration,
    /// `slots` waits for this: a device that starts after something else has
    /// happened.
    opens: Option<Arc<AtomicBool>>,
    /// `wait` looks at the clock until the slot is done, as an interrupt
    /// would end it on time. Sleeping can take ten times what was asked.
    exact: bool,
    log: Log,
    _input: std::marker::PhantomData<fn(I)>,
}

/// An input the fake device unpacks into units.
trait Source: Send + 'static {
    fn into_units(self, units: &mut Units<'_, u64>);
}

impl Source for u64 {
    fn into_units(self, units: &mut Units<'_, u64>) {
        units.push(self);
    }
}

impl Source for Vec<u64> {
    fn into_units(self, units: &mut Units<'_, u64>) {
        units.extend(self);
    }
}

struct Slot {
    results: Vec<u64>,
    done_at: Option<Instant>,
    stuck: bool,
    /// Where its submission is in the log.
    seen: usize,
    dropped_busy: Arc<AtomicUsize>,
}

impl Drop for Slot {
    fn drop(&mut self) {
        let busy = self.stuck && self.done_at.is_some()
            || self.done_at.is_some_and(|at| Instant::now() < at);
        if busy {
            self.dropped_busy.fetch_add(1, Ordering::SeqCst);
        }
    }
}

impl<I> Fake<I> {
    fn new(slots: usize, capacity: usize, latency: Duration) -> Self {
        Self {
            slots,
            capacity,
            latency,
            faults: Faults::default(),
            submissions: 0,
            collects: 0,
            live: Arc::new(AtomicUsize::new(0)),
            peak: Arc::new(AtomicUsize::new(0)),
            dropped_busy: Arc::new(AtomicUsize::new(0)),
            serial: false,
            cost: None,
            born: Instant::now(),
            last_done: Instant::now(),
            late: Duration::ZERO,
            opens: None,
            exact: false,
            log: Log::default(),
            _input: std::marker::PhantomData,
        }
    }

    fn late(mut self, by: Duration) -> Self {
        self.late = by;
        self
    }

    fn opened_by(mut self, gate: &Arc<AtomicBool>) -> Self {
        self.opens = Some(Arc::clone(gate));
        self
    }

    fn exact(mut self) -> Self {
        self.exact = true;
        self
    }

    fn serial(mut self) -> Self {
        self.serial = true;
        self
    }

    fn costing(mut self, cost: impl Fn(usize, Duration) -> Duration + Send + Sync + 'static) -> Self {
        self.cost = Some(Arc::new(cost));
        self
    }

    fn with(mut self, faults: Faults) -> Self {
        self.faults = faults;
        self
    }

    fn released(&self) -> bool {
        self.submissions >= self.faults.hold_until_submissions
            && (!self.faults.hold_until_armed
                || self.faults.armed.as_ref().is_some_and(|a| a.load(Ordering::SeqCst)))
    }

    /// A slot with nothing in flight counts as finished, as the trait asks.
    fn finished(slot: &Slot) -> bool {
        slot.done_at.is_none_or(|at| !slot.stuck && Instant::now() >= at)
    }
}

impl<I: Source> Device for Fake<I> {
    type In = I;
    type Unit = u64;
    type Out = u64;
    type Slot = Slot;
    type Error = String;

    fn slots(&mut self) -> Result<Vec<Slot>, String> {
        std::thread::sleep(self.late);
        if let Some(gate) = &self.opens {
            wait_until("the device may start", || gate.load(Ordering::SeqCst));
        }
        Ok((0..self.slots)
            .map(|_| Slot {
                results: Vec::new(),
                done_at: None,
                stuck: false,
                seen: 0,
                dropped_busy: Arc::clone(&self.dropped_busy),
            })
            .collect())
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn unpack(item: I, units: &mut Units<'_, u64>) {
        item.into_units(units);
    }

    fn submit(&mut self, slot: &mut Slot, items: &[u64]) -> Result<(), String> {
        assert!(!items.is_empty() && items.len() <= self.capacity);
        assert!(slot.done_at.is_none(), "submitted into a busy slot");
        self.submissions += 1;
        if self.faults.fail_submit_at == Some(self.submissions) {
            return Err(format!("submit {} failed", self.submissions));
        }
        if let Some(bad) = self.faults.poison
            && items.contains(&bad)
        {
            return Err(format!("item {bad} is poison"));
        }
        if let Some(blocks) = self.faults.submit_blocks {
            std::thread::sleep(blocks);
        }
        slot.results.clear();
        slot.results.extend(items.iter().map(|x| x * 3 + 1));
        let start = if self.serial { self.last_done.max(Instant::now()) } else { Instant::now() };
        let latency = match (&self.cost, self.faults.slow_at) {
            (_, Some((at, slow))) if at == self.submissions => slow,
            (Some(cost), _) => cost(items.len(), self.born.elapsed()),
            _ => self.latency,
        };
        self.last_done = start + latency;
        slot.done_at = Some(self.last_done);
        slot.stuck = self.faults.stuck || self.faults.stuck_on.is_some_and(|u| items.contains(&u));
        if self.faults.fail_after_queue_at == Some(self.submissions) {
            return Err(format!("submit {} failed after queueing", self.submissions));
        }
        if self.faults.panic_after_queue_at == Some(self.submissions) {
            panic!("submit {} panicked after queueing", self.submissions);
        }
        let mut log = self.log.lock().unwrap();
        slot.seen = log.len();
        log.push(Seen { units: items.len(), submitted: Instant::now(), collected: None });
        drop(log);
        let live = self.live.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(live, Ordering::SeqCst);
        Ok(())
    }

    fn poll(&mut self, slot: &mut Slot) -> Result<bool, String> {
        Ok(Self::finished(slot) && (slot.done_at.is_none() || self.released()))
    }

    fn wait(&mut self, slot: &mut Slot, timeout: Duration) -> Result<bool, String> {
        let deadline = Instant::now() + timeout;
        while !(Self::finished(slot) && (slot.done_at.is_none() || self.released())) {
            if Instant::now() >= deadline {
                return Ok(false);
            }
            if self.exact {
                std::hint::spin_loop();
            } else {
                std::thread::sleep(Duration::from_micros(50));
            }
        }
        Ok(true)
    }

    fn collect(&mut self, slot: &mut Slot, items: &[u64], out: &mut Emit<'_, u64>) -> Result<(), String> {
        assert_eq!(items.len(), slot.results.len());
        self.collects += 1;
        self.log.lock().unwrap()[slot.seen].collected = Some(Instant::now());
        let armed = self.faults.armed.as_ref().is_some_and(|a| a.load(Ordering::SeqCst));
        let panics = self.faults.panic_collect_at == Some(self.collects) || (armed && self.faults.armed_panics);
        let fails = self.faults.fail_collect_at == Some(self.collects)
            || armed
            || self.faults.fail_collect_on.is_some_and(|u| items.contains(&u));
        if panics || fails {
            // Emitted before the failure: it must not reach the pipeline.
            out.push(LEAKED);
            if panics {
                panic!("collect {} panicked", self.collects);
            }
            return Err(format!("collect {} failed", self.collects));
        }
        for (item, result) in items.iter().zip(&slot.results) {
            assert_eq!(*result, item * 3 + 1);
            out.push(*result);
        }
        slot.done_at = None;
        self.live.fetch_sub(1, Ordering::SeqCst);
        Ok(())
    }
}

/// Waits for something another thread does, and fails the test if it does
/// not happen.
fn wait_until(what: &str, mut happened: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !happened() {
        assert!(Instant::now() < deadline, "waited 10 s and this did not happen: {what}");
        std::thread::sleep(Duration::from_micros(200));
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Shape {
    /// The device reads the pipeline's input and is the last stage.
    Alone,
    /// A relay node feeds the device; the device is the last stage.
    AfterNode,
    /// A relay node follows the device.
    BeforeNode,
}

const SHAPES: [Shape; 3] = [Shape::Alone, Shape::AfterNode, Shape::BeforeNode];

fn relay() -> impl IntoNodeSpec<String, Input = u64, Output = u64> {
    inline_node(
        "relay",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
            ctx.emit(x);
            Ok(())
        },
    )
    .into_node_spec()
    .scalable_threads(1, 2)
}

type Factory = Box<dyn FnOnce() -> Result<Fake, String> + Send>;

fn boxed(f: Fake) -> Factory {
    Box::new(move || Ok(f))
}

struct Run {
    pipefitter: Pipefitter<u64, u64, String>,
    handle: device::DeviceNodeHandle,
}

fn start(shape: Shape, factories: Vec<Factory>, config: DeviceConfig) -> Run {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    let device_in = match shape {
        Shape::AfterNode => builder.add_node(input, relay()),
        _ => input,
    };
    let (device_out, token) = builder.add_external_node::<u64, u64>(device_in, "fake-gpu");
    let output = match shape {
        Shape::BeforeNode => builder.add_node(device_out, relay()),
        _ => device_out,
    };
    let mut pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let node = pipefitter.take_external_node(token);
    let handle = device::spawn(node, factories, config);
    Run { pipefitter, handle }
}

struct Outcome {
    got: Vec<u64>,
    joined: Result<(), PipefitterError<String>>,
    stats: Vec<DeviceStats>,
}

/// Feeds `n` items, calls `shutdown` (then `after_shutdown`), reads the
/// output until it closes, then joins.
fn run(run: Run, n: u64, after_shutdown: impl FnOnce()) -> Outcome {
    let Run { pipefitter, handle } = run;
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    for x in 0..n {
        if sender.send(x).is_err() {
            break;
        }
    }
    drop(sender);
    pipefitter.shutdown();
    after_shutdown();
    let started = Instant::now();
    let mut got = Vec::new();
    loop {
        match receiver.recv_timeout(Duration::from_secs(20)) {
            Ok(x) => got.push(x),
            Err(RecvOutputError::Closed) => break,
            Err(e) => panic!("output did not close ({e}) after {} items", got.len()),
        }
    }
    assert!(started.elapsed() < Duration::from_secs(15), "drain took {:?}", started.elapsed());
    let joined = pipefitter.join();
    let stats = handle.join();
    Outcome { got, joined, stats }
}

fn check(outcome: &Outcome, n: u64) {
    assert!(!outcome.got.contains(&LEAKED), "output of a failed collect leaked");
    let mut seen = HashSet::new();
    for x in &outcome.got {
        assert!(seen.insert(*x), "item {x} came out twice");
    }
    if outcome.joined.is_ok() {
        assert_eq!(
            outcome.got.len() as u64,
            n,
            "join was Ok but {} of {n} items came out",
            outcome.got.len()
        );
        for x in 0..n {
            assert!(seen.contains(&(x * 3 + 1)));
        }
    }
}

fn retire() -> DeviceConfig {
    DeviceConfig {
        on_error: OnDeviceError::Retire,
        ..DeviceConfig::default()
    }
}

#[test]
fn every_item_once_across_three_devices_and_slots_never_overfilled() {
    for shape in SHAPES {
        let n = 20_000;
        let fakes: Vec<Fake> = (0..3).map(|_| Fake::new(4, 64, Duration::from_micros(300))).collect();
        let peaks: Vec<_> = fakes.iter().map(|f| Arc::clone(&f.peak)).collect();
        let outcome = run(start(shape, fakes.into_iter().map(boxed).collect(), DeviceConfig::default()), n, || {});
        assert!(outcome.joined.is_ok(), "{shape:?}: {:?}", outcome.joined);
        check(&outcome, n);
        for peak in peaks {
            assert!(peak.load(Ordering::SeqCst) <= 4, "more submissions in flight than slots");
        }
        let stats = &outcome.stats;
        assert_eq!(stats.iter().map(|s| s.submitted).sum::<u64>(), n);
        assert_eq!(stats.iter().map(|s| s.completed).sum::<u64>(), n);
        assert!(stats.iter().all(|s| s.in_flight == 0 && s.pending == 0 && !s.failed));
    }
}

#[test]
fn shutdown_drains_what_is_in_flight() {
    for shape in SHAPES {
        let fake = Fake::new(2, 100, Duration::from_millis(20));
        let busy = Arc::clone(&fake.dropped_busy);
        let outcome = run(start(shape, vec![boxed(fake)], DeviceConfig::default()), 2_000, || {});
        assert!(outcome.joined.is_ok(), "{shape:?}: {:?}", outcome.joined);
        check(&outcome, 2_000);
        assert!(outcome.stats[0].waits > 0);
        assert_eq!(busy.load(Ordering::SeqCst), 0);
    }
}

#[test]
fn linger_fills_batches_from_a_trickling_source() {
    // The linger is a number of the source's own steps: on a machine with
    // late timers a step is far longer than the 200 µs asked for.
    let step = Duration::from_micros(200);
    let source = support::Sleeper::default();
    (0..20).for_each(|_| source.sleep(step));
    let linger = Duration::from_secs_f64(25.0 * source.mean_secs()).max(Duration::from_millis(5));
    let mean_batch = |linger: Duration| {
        let Run { pipefitter, handle } = start(
            Shape::Alone,
            vec![boxed(Fake::new(2, 64, Duration::from_micros(100)))],
            DeviceConfig {
                linger,
                ..DeviceConfig::default()
            },
        );
        let sender = pipefitter.sender();
        let receiver = pipefitter.receiver();
        for x in 0..500u64 {
            sender.send(x).unwrap();
            source.sleep(step);
        }
        drop(sender);
        pipefitter.shutdown();
        let mut got = Vec::new();
        while let Ok(x) = receiver.recv() {
            got.push(x);
        }
        pipefitter.join().unwrap();
        let stats = handle.join();
        assert_eq!(got.len(), 500);
        stats[0].submitted as f64 / stats[0].submissions as f64
    };
    // Where threads wait for a processor the trickle comes in clumps.
    support::load_sensitive("linger fills batches", || {
        let (eager, lingering) = (mean_batch(Duration::ZERO), mean_batch(linger));
        support::expect(eager < 4.0, || format!("eager mean batch {eager}"))?;
        support::expect(lingering > 8.0, || format!("lingering mean batch {lingering}"))
    });
}

#[test]
fn a_panic_fails_the_run_in_every_shape() {
    for shape in SHAPES {
        // Mid-run.
        let fake = Fake::new(3, 16, Duration::from_micros(200)).with(Faults {
            panic_collect_at: Some(5),
            ..Faults::default()
        });
        let busy = Arc::clone(&fake.dropped_busy);
        let outcome = run(start(shape, vec![boxed(fake)], DeviceConfig::default()), 2_000, || {});
        check(&outcome, 2_000);
        match &outcome.joined {
            Err(PipefitterError::NodePanicked { node, message, .. }) => {
                assert_eq!(node, "fake-gpu");
                assert!(message.contains("collect 5 panicked"), "{message}");
            }
            other => panic!("{shape:?}: expected a panic error, got {other:?}"),
        }
        assert!(outcome.stats[0].failed);
        assert_eq!(busy.load(Ordering::SeqCst), 0, "{shape:?}: slot dropped while busy");

        // During the drain after shutdown.
        let armed = Arc::new(AtomicBool::new(false));
        let fake = Fake::new(3, 16, Duration::from_millis(5)).with(Faults {
            armed: Some(Arc::clone(&armed)),
            armed_panics: true,
            ..Faults::default()
        });
        let outcome = run(start(shape, vec![boxed(fake)], DeviceConfig::default()), 2_000, || {
            armed.store(true, Ordering::SeqCst)
        });
        check(&outcome, 2_000);
        assert!(
            matches!(outcome.joined, Err(PipefitterError::NodePanicked { .. })),
            "{shape:?}: {:?}",
            outcome.joined
        );
    }
}

#[test]
fn a_late_error_is_reported_in_every_shape() {
    for shape in SHAPES {
        let armed = Arc::new(AtomicBool::new(false));
        let fake = Fake::new(3, 8, Duration::from_millis(5)).with(Faults {
            armed: Some(Arc::clone(&armed)),
            ..Faults::default()
        });
        let busy = Arc::clone(&fake.dropped_busy);
        let outcome = run(start(shape, vec![boxed(fake)], DeviceConfig::default()), 500, || {
            armed.store(true, Ordering::SeqCst)
        });
        check(&outcome, 500);
        match &outcome.joined {
            Err(PipefitterError::ExternalNode { node, error }) => {
                assert_eq!(node, "fake-gpu");
                assert!(error.contains("failed"), "{error}");
            }
            other => panic!("{shape:?}: expected the device's error, got {other:?}"),
        }
        assert_eq!(busy.load(Ordering::SeqCst), 0, "{shape:?}: slot dropped while busy");
    }
}

#[test]
fn retire_hands_a_failed_devices_items_to_the_others() {
    let cases = [
        Faults { fail_submit_at: Some(5), ..Faults::default() },
        Faults { fail_collect_at: Some(5), ..Faults::default() },
        Faults { fail_submit_at: Some(1), ..Faults::default() },
    ];
    for shape in SHAPES {
        for faults in cases.clone() {
            let n = 10_000;
            let bad = Fake::new(4, 32, Duration::from_micros(200)).with(faults);
            let busy = Arc::clone(&bad.dropped_busy);
            let factories = vec![
                boxed(Fake::new(4, 32, Duration::from_micros(200))),
                boxed(bad),
                boxed(Fake::new(4, 32, Duration::from_micros(200))),
            ];
            let outcome = run(start(shape, factories, retire()), n, || {});
            assert!(outcome.joined.is_ok(), "{shape:?}: {:?}", outcome.joined);
            check(&outcome, n);
            let s = &outcome.stats;
            assert!(s[1].failed && s[1].error.is_some() && !s[0].failed && !s[2].failed);
            assert_eq!(busy.load(Ordering::SeqCst), 0);
        }
    }
}

#[test]
fn retire_covers_a_failure_during_the_final_drain() {
    // A fast device runs out of work first; the slow one fails its last
    // batches after shutdown. The fast one must still be there to take them.
    for shape in SHAPES {
        let armed = Arc::new(AtomicBool::new(false));
        // The slow device's slots finish only once armed, and then fail:
        // it always still holds items when the fast one runs dry.
        let slow = Fake::new(2, 4, Duration::from_millis(1)).with(Faults {
            armed: Some(Arc::clone(&armed)),
            hold_until_armed: true,
            ..Faults::default()
        });
        // The fast device starts late, so the slow one surely gets items.
        let fast: Factory = boxed(Fake::new(4, 64, Duration::from_micros(50)).late(Duration::from_millis(20)));
        let armer = Arc::clone(&armed);
        let outcome = run(start(shape, vec![fast, boxed(slow)], retire()), 2_000, move || {
            std::thread::sleep(Duration::from_millis(50));
            armer.store(true, Ordering::SeqCst);
        });
        assert!(outcome.joined.is_ok(), "{shape:?}: {:?}", outcome.joined);
        check(&outcome, 2_000);
        assert!(outcome.stats[1].failed, "{shape:?}: the slow device never failed");
        assert!(outcome.stats[1].handed_back > 0);
    }
}

#[test]
fn a_panic_fails_the_run_even_under_retire() {
    // A panic is a bug in device code, not a device fault: with two healthy
    // devices left, the run still fails, and nothing comes out twice.
    for shape in SHAPES {
        let a = Fake::new(4, 16, Duration::from_micros(200)).with(Faults {
            panic_collect_at: Some(3),
            ..Faults::default()
        });
        // The healthy devices start late, so the panicking one surely
        // reaches its third collect before they finish everything.
        let late = || -> Factory { boxed(Fake::new(4, 16, Duration::from_micros(200)).late(Duration::from_millis(20))) };
        let outcome = run(start(shape, vec![boxed(a), late(), late()], retire()), 5_000, || {});
        check(&outcome, 5_000);
        assert!(
            matches!(outcome.joined, Err(PipefitterError::NodePanicked { .. })),
            "{shape:?}: {:?}",
            outcome.joined
        );
        assert!(outcome.stats[0].failed);
        assert_eq!(outcome.stats[0].handed_back, 0);
    }
}

#[test]
fn retire_after_two_errors_loses_nothing() {
    // Two devices fail at different times: the third takes both loads. Whether
    // each of the two gets as far as its failure is up to a crowded machine;
    // that nothing is lost is not.
    let failing_at = |collect| {
        Fake::new(4, 16, Duration::from_millis(5)).with(Faults {
            fail_collect_at: Some(collect),
            ..Faults::default()
        })
    };
    for shape in SHAPES {
        support::load_sensitive("both devices get to fail", || {
            let devices = vec![
                boxed(failing_at(3)),
                boxed(failing_at(8)),
                boxed(Fake::new(4, 16, Duration::from_millis(5))),
            ];
            // A unit can be in both failing batches.
            let config = DeviceConfig { max_failures: 3, ..retire() };
            let outcome = run(start(shape, devices, config), 5_000, || {});
            check(&outcome, 5_000);
            assert!(outcome.joined.is_ok(), "{shape:?}: {:?}", outcome.joined);
            let failed: Vec<bool> = outcome.stats.iter().map(|stats| stats.failed).collect();
            assert!(!failed[2], "{shape:?}");
            support::expect(failed[0] && failed[1], || format!("{shape:?}: failed: {failed:?}"))
        });
    }
}

#[test]
fn retire_with_a_device_that_cannot_start() {
    // A factory error retires that device; a factory panic fails the run.
    let factories: Vec<Factory> = vec![
        Box::new(|| Err("no such device".to_string())),
        boxed(Fake::new(2, 16, Duration::from_micros(100))),
    ];
    let outcome = run(start(Shape::AfterNode, factories, retire()), 3_000, || {});
    assert!(outcome.joined.is_ok(), "{:?}", outcome.joined);
    check(&outcome, 3_000);
    assert_eq!(outcome.stats[0].error.as_deref(), Some("no such device"));

    let factories: Vec<Factory> = vec![
        Box::new(|| panic!("driver missing")),
        boxed(Fake::new(2, 16, Duration::from_micros(100))),
    ];
    let outcome = run(start(Shape::AfterNode, factories, retire()), 3_000, || {});
    check(&outcome, 3_000);
    match &outcome.joined {
        Err(PipefitterError::NodePanicked { message, .. }) => {
            assert!(message.contains("driver missing"), "{message}")
        }
        other => panic!("expected a panic failure, got {other:?}"),
    }
}

#[test]
fn one_bad_item_retires_at_most_one_device_then_fails_the_run() {
    for shape in SHAPES {
        let faults = Faults {
            poison: Some(777),
            ..Faults::default()
        };
        let factories = (0..4)
            .map(|_| boxed(Fake::new(4, 32, Duration::from_micros(200)).with(faults.clone())))
            .collect();
        let outcome = run(start(shape, factories, retire()), 2_000, || {});
        check(&outcome, 2_000);
        match &outcome.joined {
            Err(PipefitterError::ExternalNode { error, .. }) => assert!(error.contains("poison")),
            other => panic!("{shape:?}: expected the poison error, got {other:?}"),
        }
        let failed = outcome.stats.iter().filter(|s| s.failed).count();
        assert!(failed <= 2, "{shape:?}: {failed} devices failed on one bad item");
    }
}

#[test]
fn fail_is_the_default_and_spawn_with_names_the_device() {
    let bad = Fake::new(2, 16, Duration::from_micros(100)).with(Faults {
        fail_submit_at: Some(3),
        ..Faults::default()
    });
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    let (output, token) = builder.add_external_node::<u64, u64>(input, "fake-gpu");
    let mut pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let factories = vec![boxed(Fake::new(2, 16, Duration::from_micros(100))), boxed(bad)];
    let handle = device::spawn_with(
        pipefitter.take_external_node(token),
        factories,
        DeviceConfig::default(),
        |index, error| format!("gpu {index}: {error}"),
    );
    let outcome = run(Run { pipefitter, handle }, 5_000, || {});
    check(&outcome, 5_000);
    match outcome.joined {
        Err(PipefitterError::ExternalNode { node, error }) => {
            assert_eq!(node, "fake-gpu");
            assert_eq!(error, "gpu 1: submit 3 failed");
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn retire_fails_the_run_when_no_device_is_left() {
    let a = Fake::new(2, 16, Duration::from_micros(100)).with(Faults {
        fail_submit_at: Some(2),
        ..Faults::default()
    });
    // An error and not a panic: a panic fails the run while the other device
    // is still there.
    let b = Fake::new(2, 16, Duration::from_micros(100)).with(Faults {
        fail_collect_at: Some(4),
        ..Faults::default()
    });
    let outcome = run(start(Shape::AfterNode, vec![boxed(a), boxed(b)], retire()), 5_000, || {});
    check(&outcome, 5_000);
    assert!(outcome.joined.is_err(), "{:?}", outcome.joined);
    assert!(outcome.stats.iter().all(|s| s.failed));
}

#[test]
fn abort_with_a_stuck_device_ends_and_leaks_its_slots() {
    for shape in SHAPES {
        let fake = Fake::new(4, 8, Duration::from_millis(1)).with(Faults {
            stuck: true,
            ..Faults::default()
        });
        let busy = Arc::clone(&fake.dropped_busy);
        let Run { pipefitter, handle } = start(
            shape,
            vec![boxed(fake)],
            DeviceConfig {
                settle_timeout: Duration::from_millis(200),
                ..DeviceConfig::default()
            },
        );
        let sender = pipefitter.sender();
        for x in 0..1_000 {
            sender.send(x).unwrap();
        }
        std::thread::sleep(Duration::from_millis(50));
        let started = Instant::now();
        pipefitter.abort();
        let _ = pipefitter.join();
        let stats = handle.join();
        assert!(started.elapsed() < Duration::from_secs(2), "{shape:?}: abort took {:?}", started.elapsed());
        assert_eq!(stats[0].leaked_slots, 4, "{shape:?}");
        assert_eq!(busy.load(Ordering::SeqCst), 0, "{shape:?}: a busy slot was dropped");
    }
}

#[test]
fn a_fast_slot_is_refilled_while_a_slow_one_runs() {
    support::load_sensitive("a fast slot is refilled while a slow one runs", || {
        // The second submission takes 400 ms, the others 1 ms each.
        let fake = Fake::new(2, 4, Duration::from_millis(1)).with(Faults {
            slow_at: Some((1, Duration::from_millis(400))),
            ..Faults::default()
        });
        let Run { pipefitter, handle } = start(Shape::Alone, vec![boxed(fake)], DeviceConfig::default());
        let sender = pipefitter.sender();
        for x in 0..4_000 {
            sender.send(x).unwrap();
        }
        std::thread::sleep(Duration::from_millis(300));
        let submissions = handle.stats()[0].submissions;
        pipefitter.abort();
        let _ = pipefitter.join();
        handle.join();
        // A look every 20 ms makes about 15.
        support::expect(submissions > 60, || format!("{submissions} submissions in 300 ms"))
    });
}

#[test]
fn a_failed_device_may_be_given_for_ever_to_settle() {
    for shape in SHAPES {
        let fake = Fake::new(4, 8, Duration::from_millis(1)).with(Faults {
            fail_submit_at: Some(3),
            ..Faults::default()
        });
        let busy = Arc::clone(&fake.dropped_busy);
        let config = DeviceConfig {
            settle_timeout: Duration::MAX,
            ..DeviceConfig::default()
        };
        let outcome = run(start(shape, vec![boxed(fake)], config), 200, || {});
        assert!(matches!(outcome.joined, Err(PipefitterError::ExternalNode { .. })), "{shape:?}: {:?}", outcome.joined);
        assert_eq!(outcome.stats[0].leaked_slots, 0, "{shape:?}");
        assert_eq!(busy.load(Ordering::SeqCst), 0, "{shape:?}: a busy slot was dropped");
    }
}

/// A device whose outputs are reusable buffers from the stage's factory.
struct Batched;
impl Device for Batched {
    type In = u64;
    type Unit = u64;
    type Out = BufferLease<Vec<u64>>;
    type Slot = Vec<u64>;
    type Error = String;
    fn slots(&mut self) -> Result<Vec<Vec<u64>>, String> {
        Ok(vec![Vec::new(); 3])
    }
    fn capacity(&self) -> usize {
        50
    }
    fn unpack(item: u64, units: &mut Units<'_, u64>) {
        units.push(item);
    }
    fn submit(&mut self, slot: &mut Vec<u64>, items: &[u64]) -> Result<(), String> {
        slot.clear();
        slot.extend(items.iter().map(|x| x * 3 + 1));
        Ok(())
    }
    fn poll(&mut self, _slot: &mut Vec<u64>) -> Result<bool, String> {
        Ok(true)
    }
    fn collect(
        &mut self,
        slot: &mut Vec<u64>,
        _items: &[u64],
        out: &mut Emit<'_, Self::Out>,
    ) -> Result<(), String> {
        let mut lease = out.acquire();
        lease.extend_from_slice(slot);
        out.push(lease);
        Ok(())
    }
}

#[test]
fn reusable_outputs_through_emit_acquire() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    let (output, token) = builder
        .add_external_node_with_reusable_output::<u64, BufferLease<Vec<u64>>, _, _>(input, "batched", || {
            Vec::with_capacity(50)
        });
    let mut pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let handle = device::spawn(
        pipefitter.take_external_node(token),
        vec![|| Ok::<_, String>(Batched)],
        DeviceConfig::default(),
    );
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    for x in 0..5_000 {
        sender.send(x).unwrap();
    }
    drop(sender);
    pipefitter.shutdown();
    let mut got = Vec::new();
    while let Ok(lease) = receiver.recv() {
        assert!(!lease.is_empty() && lease.len() <= 50);
        got.extend_from_slice(&lease);
    }
    pipefitter.join().unwrap();
    handle.join();
    got.sort_unstable();
    assert_eq!(got, (0..5_000u64).map(|x| x * 3 + 1).collect::<Vec<_>>());
}

#[test]
fn beside_cpu_workers_on_a_weighted_branch() {
    let n = 20_000u64;
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    let branch = builder.add_single_thread_weighted_branch(
        input,
        "router",
        SingleThreadWeightedBranchConfig {
            target_queue_seconds: 0.05,
            ewma_half_life: Duration::from_millis(25),
        },
    );
    let merged = builder.link();
    let cpu = inline_node(
        "cpu",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
            let until = Instant::now() + Duration::from_micros(20);
            while Instant::now() < until {}
            ctx.emit(x * 3 + 1);
            Ok(())
        },
    )
    .into_node_spec()
    .scalable_threads(1, 2);
    builder.add_node_to(branch.left, cpu, merged);
    let token = builder.add_external_node_to::<u64, u64>(branch.right, "gpu", merged);
    let mut pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(merged)).unwrap();
    let handle = device::spawn(
        pipefitter.take_external_node(token),
        vec![boxed(Fake::new(4, 128, Duration::from_micros(300)))],
        DeviceConfig::default(),
    );
    let outcome = run(Run { pipefitter, handle }, n, || {});
    assert!(outcome.joined.is_ok(), "{:?}", outcome.joined);
    check(&outcome, n);
    let device = outcome.stats[0].completed;
    assert!(device > 0 && device < n, "device took {device} of {n}");
}

#[test]
fn an_error_waits_for_the_other_busy_slots_before_dropping_them() {
    for on_error in [OnDeviceError::Fail, OnDeviceError::Retire] {
        // Submissions 1 and 2 are still running (50 ms) when 3 fails.
        let bad = Fake::new(4, 8, Duration::from_millis(50)).with(Faults {
            fail_submit_at: Some(3),
            ..Faults::default()
        });
        let busy = Arc::clone(&bad.dropped_busy);
        let factories = vec![boxed(bad), boxed(Fake::new(4, 8, Duration::from_micros(100)))];
        let outcome = run(
            start(Shape::AfterNode, factories, DeviceConfig { on_error, ..DeviceConfig::default() }),
            1_000,
            || {},
        );
        check(&outcome, 1_000);
        assert_eq!(busy.load(Ordering::SeqCst), 0, "{on_error:?}: busy slot dropped");
        assert_eq!(outcome.stats[0].leaked_slots, 0);
    }
}

/// Which of the caller's own code panics, beside the calls that run the
/// device.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Rude {
    Capacity,
    /// The error's `Display`.
    Display,
    /// The function given to `spawn_with`.
    MapError,
    DropOfSlot,
    DropOfDevice,
}

struct RudeError(Rude, String);

impl std::fmt::Debug for RudeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.1)
    }
}

impl std::fmt::Display for RudeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        assert!(self.0 != Rude::Display, "rude Display");
        f.write_str(&self.1)
    }
}

struct RudeSlot(Rude, Slot);

impl Drop for RudeSlot {
    fn drop(&mut self) {
        assert!(self.0 != Rude::DropOfSlot, "rude DropOfSlot");
    }
}

struct RudeDevice(Rude, Fake);

impl Drop for RudeDevice {
    fn drop(&mut self) {
        assert!(self.0 != Rude::DropOfDevice, "rude DropOfDevice");
    }
}

impl Device for RudeDevice {
    type In = u64;
    type Unit = u64;
    type Out = u64;
    type Slot = RudeSlot;
    type Error = RudeError;

    fn slots(&mut self) -> Result<Vec<RudeSlot>, RudeError> {
        let slots = self.1.slots().unwrap();
        Ok(slots.into_iter().map(|slot| RudeSlot(self.0, slot)).collect())
    }
    fn capacity(&self) -> usize {
        assert!(self.0 != Rude::Capacity, "rude Capacity");
        self.1.capacity()
    }
    fn unpack(item: u64, units: &mut Units<'_, u64>) {
        units.push(item);
    }
    fn submit(&mut self, slot: &mut RudeSlot, items: &[u64]) -> Result<(), RudeError> {
        self.1.submit(&mut slot.1, items).map_err(|error| RudeError(self.0, error))
    }
    fn poll(&mut self, slot: &mut RudeSlot) -> Result<bool, RudeError> {
        self.1.poll(&mut slot.1).map_err(|error| RudeError(self.0, error))
    }
    fn wait(&mut self, slot: &mut RudeSlot, timeout: Duration) -> Result<bool, RudeError> {
        self.1.wait(&mut slot.1, timeout).map_err(|error| RudeError(self.0, error))
    }
    fn collect(&mut self, slot: &mut RudeSlot, items: &[u64], out: &mut Emit<'_, u64>) -> Result<(), RudeError> {
        self.1.collect(&mut slot.1, items, out).map_err(|error| RudeError(self.0, error))
    }
}

/// A panic in the caller's code outside the device's calls ends the run like
/// one in them: with its text, and not before the slots in flight are done.
#[test]
fn a_panic_anywhere_waits_for_the_busy_slots_and_says_what_it_was() {
    use Rude::*;
    for rude in [Capacity, Display, MapError, DropOfSlot, DropOfDevice] {
        for on_error in [OnDeviceError::Fail, OnDeviceError::Retire] {
            // Submissions 1 and 2 are still running (50 ms) when 3 fails,
            // where a failure is what brings the panic about.
            let fails = matches!(rude, Display | MapError);
            let fake = Fake::new(4, 8, Duration::from_millis(50)).with(Faults {
                fail_submit_at: fails.then_some(3),
                ..Faults::default()
            });
            let busy = Arc::clone(&fake.dropped_busy);
            let mut builder = PipelineGraphBuilder::<u64, String>::new();
            let input = builder.input();
            let (output, token) = builder.add_external_node::<u64, u64>(input, "fake-gpu");
            let mut pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
            let handle = device::spawn_with(
                pipefitter.take_external_node(token),
                vec![move || Ok(RudeDevice(rude, fake))],
                DeviceConfig { on_error, ..DeviceConfig::default() },
                move |_, error| {
                    assert!(rude != MapError, "rude MapError");
                    format!("{error:?}")
                },
            );
            let outcome = run(Run { pipefitter, handle }, 40, || {});
            let wanted = format!("rude {rude:?}");
            assert!(
                matches!(&outcome.joined, Err(PipefitterError::NodePanicked { message, .. }) if message.contains(&wanted)),
                "{rude:?} {on_error:?}: {:?}",
                outcome.joined
            );
            assert_eq!(busy.load(Ordering::SeqCst), 0, "{rude:?} {on_error:?}: busy slot dropped");
            let stats = &outcome.stats[0];
            assert!(stats.failed, "{rude:?} {on_error:?}: {stats:?}");
            assert!(stats.error.is_some(), "{rude:?} {on_error:?}: {stats:?}");
        }
    }
}

/// A unit whose drop panics once it is told to.
struct RudeUnit(Arc<AtomicBool>);

impl Drop for RudeUnit {
    fn drop(&mut self) {
        assert!(!self.0.load(Ordering::SeqCst), "rude unit");
    }
}

struct RudeUnitDevice(Arc<AtomicBool>);

impl Device for RudeUnitDevice {
    type In = Vec<RudeUnit>;
    type Unit = RudeUnit;
    type Out = u64;
    type Slot = ();
    type Error = String;

    fn slots(&mut self) -> Result<Vec<()>, String> {
        Ok(vec![()])
    }
    fn capacity(&self) -> usize {
        4
    }
    fn unpack(item: Vec<RudeUnit>, units: &mut Units<'_, RudeUnit>) {
        item.into_iter().for_each(|unit| units.push(unit));
    }
    fn submit(&mut self, _: &mut (), _: &[RudeUnit]) -> Result<(), String> {
        self.0.store(true, Ordering::SeqCst);
        Err("no device".into())
    }
    fn poll(&mut self, _: &mut ()) -> Result<bool, String> {
        Ok(true)
    }
    fn wait(&mut self, _: &mut (), _: Duration) -> Result<bool, String> {
        Ok(true)
    }
    fn collect(&mut self, _: &mut (), _: &[RudeUnit], _: &mut Emit<'_, u64>) -> Result<(), String> {
        Ok(())
    }
}

/// Four units are in the batch that fails and more wait in the queue, and the
/// drop of each panics. Dropped as a list, the second would end the process.
#[test]
fn units_that_all_panic_when_dropped_fail_the_run_and_not_the_process() {
    let rude = Arc::new(AtomicBool::new(false));
    let mut builder = PipelineGraphBuilder::<Vec<RudeUnit>, String>::new();
    let input = builder.input();
    let (output, token) = builder.add_external_node::<Vec<RudeUnit>, u64>(input, "fake-gpu");
    let mut pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let device = RudeUnitDevice(Arc::clone(&rude));
    let handle = device::spawn(
        pipefitter.take_external_node(token),
        vec![move || Ok(device)],
        DeviceConfig::default(),
    );
    let units = (0..32).map(|_| RudeUnit(Arc::clone(&rude))).collect();
    assert!(pipefitter.sender().send(units).is_ok());
    let joined = pipefitter.join();
    assert!(joined.is_err(), "{joined:?}");
    let stats = &handle.join()[0];
    assert!(stats.failed && stats.error.is_some(), "{stats:?}");
}

// ---------------------------------------------------------------------------
// Units: inputs that unpack into several units.

type LeaseFactory = Box<dyn FnOnce() -> Result<Fake<Vec<u64>>, String> + Send>;

fn lease_boxed(f: Fake<Vec<u64>>) -> LeaseFactory {
    Box::new(move || Ok(f))
}

/// The device reads leases (`Vec<u64>`) from the pipeline's input.
fn start_leases(
    factories: Vec<LeaseFactory>,
    config: DeviceConfig,
) -> (Pipefitter<Vec<u64>, u64, String>, device::DeviceNodeHandle) {
    let mut builder = PipelineGraphBuilder::<Vec<u64>, String>::new();
    let input = builder.input();
    let (output, token) = builder.add_external_node::<Vec<u64>, u64>(input, "fake-gpu");
    let mut pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let node = pipefitter.take_external_node(token);
    let handle = device::spawn(node, factories, config);
    (pipefitter, handle)
}

/// Sends `leases`, shuts down, reads until closed, joins.
fn run_leases(
    (pipefitter, handle): (Pipefitter<Vec<u64>, u64, String>, device::DeviceNodeHandle),
    leases: Vec<Vec<u64>>,
) -> Outcome {
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    for lease in leases {
        if sender.send(lease).is_err() {
            break;
        }
    }
    drop(sender);
    pipefitter.shutdown();
    let mut got = Vec::new();
    loop {
        match receiver.recv_timeout(Duration::from_secs(20)) {
            Ok(x) => got.push(x),
            Err(RecvOutputError::Closed) => break,
            Err(e) => panic!("output did not close ({e}) after {} units", got.len()),
        }
    }
    let joined = pipefitter.join();
    let stats = handle.join();
    Outcome { got, joined, stats }
}

/// Units 0..n in leases of `size`.
fn leases(n: u64, size: u64) -> Vec<Vec<u64>> {
    (0..n).step_by(size as usize).map(|s| (s..(s + size).min(n)).collect()).collect()
}

/// A device that starts after `delay`, so the input is queued up first.
fn late(f: Fake<Vec<u64>>, delay: Duration) -> LeaseFactory {
    Box::new(move || {
        std::thread::sleep(delay);
        Ok(f)
    })
}

#[test]
fn units_pack_across_inputs_to_capacity() {
    // Ten inputs of 300 units, capacity 512, everything queued before the
    // device starts: five full submissions and the remainder.
    let fake = Fake::new(1, 512, Duration::from_millis(2));
    let outcome = run_leases(
        start_leases(vec![late(fake, Duration::from_millis(50))], DeviceConfig::default()),
        leases(3_000, 300),
    );
    assert!(outcome.joined.is_ok(), "{:?}", outcome.joined);
    check(&outcome, 3_000);
    let s = &outcome.stats[0];
    assert_eq!(s.received, 10);
    assert_eq!(s.submissions, 6, "{s:?}");
    assert_eq!(s.fill[4], 5, "{s:?}");
}

#[test]
fn a_free_slot_is_not_held_to_fill() {
    // One small input with the default linger goes out at once, well before
    // shutdown.
    let (pipefitter, handle) = start_leases(
        vec![lease_boxed(Fake::new(2, 512, Duration::from_micros(100)))],
        DeviceConfig::default(),
    );
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    let started = Instant::now();
    sender.send((0..10).collect()).unwrap();
    for _ in 0..10 {
        receiver.recv_timeout(Duration::from_secs(1)).expect("output before shutdown");
    }
    assert!(started.elapsed() < Duration::from_millis(500));
    drop(sender);
    pipefitter.shutdown();
    while receiver.recv().is_ok() {}
    pipefitter.join().unwrap();
    let s = &handle.join()[0];
    assert_eq!((s.submissions, s.fill[0]), (1, 1));
}

#[test]
fn inputs_larger_than_a_slot_empty_inputs_and_capacity_one() {
    let mut input = leases(2_000, 2_000);
    input.push(Vec::new());
    input.push(Vec::new());
    let outcome = run_leases(
        start_leases(
            vec![late(Fake::new(1, 512, Duration::from_millis(1)), Duration::from_millis(30))],
            DeviceConfig::default(),
        ),
        input,
    );
    assert!(outcome.joined.is_ok(), "{:?}", outcome.joined);
    check(&outcome, 2_000);
    assert_eq!(outcome.stats[0].submissions, 4);
    assert_eq!(outcome.stats[0].received, 3);

    let outcome = run_leases(
        start_leases(
            vec![lease_boxed(Fake::new(3, 1, Duration::from_micros(50)))],
            DeviceConfig::default(),
        ),
        leases(500, 7),
    );
    assert!(outcome.joined.is_ok(), "{:?}", outcome.joined);
    check(&outcome, 500);
    assert_eq!(outcome.stats[0].submissions, 500);
}

#[test]
fn a_split_input_comes_out_exactly_once_under_retire() {
    // Inputs of 300 split across submissions of 512; the first device fails
    // a collect, its units go to the other.
    for _ in 0..5 {
        let bad = Fake::new(2, 512, Duration::from_millis(1)).with(Faults {
            fail_collect_at: Some(2),
            ..Faults::default()
        });
        let good = Fake::new(2, 512, Duration::from_millis(1));
        let outcome = run_leases(
            start_leases(vec![late(bad, Duration::from_millis(20)), late(good, Duration::from_millis(20))], retire()),
            leases(20_000, 300),
        );
        assert!(outcome.joined.is_ok(), "{:?}", outcome.joined);
        check(&outcome, 20_000);
        assert!(outcome.stats[0].failed && outcome.stats[0].handed_back > 0);
    }
}

#[test]
fn only_the_failing_batch_counts_against_max_failures() {
    // Everything is queued before the devices start. A takes units 0..16
    // in four batches and fails the one holding 0; the other three were
    // healthy. B starts next, takes those units back, and fails the batch
    // holding 15 (one of A's healthy batches). C, started last, is healthy,
    // so the run must succeed: no unit was in two failing batches. Each
    // device starts once the one before it has handed its units back, and
    // fails only with its four batches in flight.
    let gates: [Arc<AtomicBool>; 3] = std::array::from_fn(|_| Arc::new(AtomicBool::new(false)));
    for _ in 0..5 {
        gates.iter().for_each(|gate| gate.store(false, Ordering::SeqCst));
        let failing_on = |unit: u64, gate: &Arc<AtomicBool>| {
            Fake::new(4, 4, Duration::from_micros(100)).opened_by(gate).with(Faults {
                fail_collect_on: Some(unit),
                hold_until_submissions: 4,
                ..Faults::default()
            })
        };
        let a = failing_on(0, &gates[0]);
        let b = failing_on(15, &gates[1]);
        let c = Fake::new(4, 4, Duration::from_micros(100)).opened_by(&gates[2]);
        let Run { pipefitter, handle } = start(Shape::Alone, vec![boxed(a), boxed(b), boxed(c)], retire());
        let sender = pipefitter.sender();
        for x in 0..400 {
            sender.send(x).unwrap();
        }
        drop(sender);
        gates[0].store(true, Ordering::SeqCst);
        for failed in 0..2 {
            // A run that fails here has judged the units wrongly.
            wait_until("the device fails", || {
                let stats = &handle.stats()[failed];
                stats.failed && stats.handed_back > 0
            });
            gates[failed + 1].store(true, Ordering::SeqCst);
        }
        let outcome = run(Run { pipefitter, handle }, 0, || {});
        assert!(outcome.joined.is_ok(), "{:?}", outcome.joined);
        assert_eq!(outcome.got.len(), 400);
        assert!(outcome.stats[0].handed_back >= 16 && outcome.stats[1].handed_back > 0, "{:?}", outcome.stats);
        assert!(!outcome.stats[2].failed);
    }
}

#[test]
fn units_are_handed_on_before_a_stuck_slot_is_settled() {
    // A's first slot never finishes; its second submit fails. Under Retire
    // its units must reach B at once, not after settle_timeout.
    let a = Fake::new(2, 8, Duration::from_millis(1)).with(Faults {
        stuck_on: Some(0),
        fail_submit_at: Some(2),
        ..Faults::default()
    });
    let busy = Arc::clone(&a.dropped_busy);
    let b: Factory = boxed(Fake::new(2, 8, Duration::from_micros(100)).late(Duration::from_millis(30)));
    let config = DeviceConfig {
        settle_timeout: Duration::from_secs(2),
        ..retire()
    };
    let Run { pipefitter, handle } = start(Shape::Alone, vec![boxed(a), b], config);
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    let started = Instant::now();
    for x in 0..200 {
        sender.send(x).unwrap();
    }
    let mut got = Vec::new();
    while got.len() < 200 {
        got.push(receiver.recv_timeout(Duration::from_secs(5)).expect("all units arrive"));
    }
    assert!(started.elapsed() < Duration::from_secs(1), "took {:?}", started.elapsed());
    drop(sender);
    pipefitter.shutdown();
    pipefitter.join().unwrap();
    let stats = handle.join();
    assert_eq!(stats[0].leaked_slots, 1);
    assert!(stats[0].leaked_device);
    assert_eq!(busy.load(Ordering::SeqCst), 0);
}

#[test]
fn submit_deadline_ends_a_stuck_device_after_shutdown() {
    // Fail: the run fails with a message naming the deadline.
    let fake = Fake::new(2, 8, Duration::from_millis(1)).with(Faults {
        stuck: true,
        ..Faults::default()
    });
    let config = DeviceConfig {
        submit_deadline: Some(Duration::from_millis(100)),
        settle_timeout: Duration::from_millis(100),
        ..DeviceConfig::default()
    };
    let started = Instant::now();
    let outcome = run(start(Shape::Alone, vec![boxed(fake)], config.clone()), 100, || {});
    assert!(started.elapsed() < Duration::from_secs(2));
    match &outcome.joined {
        Err(PipefitterError::NodeStuck { node, message }) => {
            assert_eq!(node, "fake-gpu");
            assert!(message.contains("submit_deadline"), "{message}")
        }
        other => panic!("expected a deadline failure, got {other:?}"),
    }
    assert!(outcome.stats[0].leaked_device);

    // Retire with a healthy second device: everything arrives.
    let stuck = Fake::new(2, 8, Duration::from_millis(1)).with(Faults {
        stuck: true,
        ..Faults::default()
    });
    let good = Fake::new(2, 8, Duration::from_micros(100));
    let outcome = run(
        start(Shape::Alone, vec![boxed(stuck), boxed(good)], DeviceConfig { on_error: OnDeviceError::Retire, ..config }),
        1_000,
        || {},
    );
    assert!(outcome.joined.is_ok(), "{:?}", outcome.joined);
    check(&outcome, 1_000);
}

#[test]
fn submit_deadline_does_not_count_time_queued_behind_other_slots() {
    // Submissions run one after another for 40 ms each with three slots in
    // flight: the third finishes 120 ms after its submit, but is the oldest
    // for only 40 ms. A 70 ms deadline must not fire.
    let fake = Fake::new(3, 4, Duration::from_millis(40)).serial();
    let config = DeviceConfig {
        submit_deadline: Some(Duration::from_millis(70)),
        ..DeviceConfig::default()
    };
    let outcome = run(start(Shape::Alone, vec![boxed(fake)], config), 60, || {});
    assert!(outcome.joined.is_ok(), "{:?}", outcome.joined);
    check(&outcome, 60);
}

#[test]
fn a_unit_that_hangs_every_device_fails_the_run_after_max_failures() {
    let config = DeviceConfig {
        submit_deadline: Some(Duration::from_millis(50)),
        settle_timeout: Duration::from_millis(50),
        ..retire()
    };
    let factories = (0..3)
        .map(|_| {
            boxed(Fake::new(2, 8, Duration::from_micros(100)).with(Faults {
                stuck_on: Some(123),
                ..Faults::default()
            }))
        })
        .collect();
    let started = Instant::now();
    let outcome = run(start(Shape::Alone, factories, config), 1_000, || {});
    assert!(started.elapsed() < Duration::from_secs(3));
    check(&outcome, 1_000);
    assert!(matches!(outcome.joined, Err(PipefitterError::NodeStuck { .. })), "{:?}", outcome.joined);
    assert_eq!(outcome.stats.iter().filter(|s| s.failed).count(), 2);
}

#[test]
fn a_failed_submit_leaks_nothing() {
    // A submit that fails cleanly, and one that queued work and then failed:
    // either way the slot is settled, nothing is leaked or dropped busy.
    // The failed slot's work outlasts the others, so dropping it unsettled
    // would drop it busy.
    let slow = Some((3, Duration::from_millis(150)));
    for faults in [
        Faults { fail_submit_at: Some(3), ..Faults::default() },
        Faults { fail_after_queue_at: Some(3), slow_at: slow, ..Faults::default() },
        Faults { panic_after_queue_at: Some(3), slow_at: slow, ..Faults::default() },
    ] {
        let fake = Fake::new(3, 8, Duration::from_millis(5)).with(faults);
        let busy = Arc::clone(&fake.dropped_busy);
        let outcome = run(start(Shape::Alone, vec![boxed(fake)], DeviceConfig::default()), 500, || {});
        check(&outcome, 500);
        assert!(outcome.joined.is_err());
        assert_eq!(outcome.stats[0].leaked_slots, 0);
        assert!(!outcome.stats[0].leaked_device);
        assert_eq!(busy.load(Ordering::SeqCst), 0);
    }
}

/// An input that panics when unpacked if it holds this unit.
const BOMB: u64 = 4_242;

/// A lease that counts how many are alive, to see when it is recycled.
struct Counted {
    units: Vec<u64>,
    alive: Arc<AtomicUsize>,
}

impl Drop for Counted {
    fn drop(&mut self) {
        self.alive.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Source for Counted {
    fn into_units(mut self, units: &mut Units<'_, u64>) {
        assert!(!self.units.contains(&BOMB), "unpack hit the bomb");
        units.extend(self.units.drain(..));
    }
}

type CountedFactory = Box<dyn FnOnce() -> Result<Fake<Counted>, String> + Send>;

fn start_counted(
    factories: Vec<CountedFactory>,
    config: DeviceConfig,
) -> (Pipefitter<Counted, u64, String>, device::DeviceNodeHandle) {
    let mut builder = PipelineGraphBuilder::<Counted, String>::new();
    let input = builder.input();
    let (output, token) = builder.add_external_node::<Counted, u64>(input, "fake-gpu");
    let mut pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let node = pipefitter.take_external_node(token);
    let handle = device::spawn(node, factories, config);
    (pipefitter, handle)
}

#[test]
fn an_input_is_recycled_once_unpacked_while_its_units_are_in_flight() {
    let alive = Arc::new(AtomicUsize::new(0));
    let fake: Fake<Counted> = Fake::new(2, 64, Duration::from_millis(300));
    let (pipefitter, handle) = start_counted(vec![Box::new(move || Ok(fake))], DeviceConfig::default());
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    for lease in leases(100, 50) {
        alive.fetch_add(1, Ordering::SeqCst);
        sender.send(Counted { units: lease, alive: Arc::clone(&alive) }).unwrap();
    }
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(alive.load(Ordering::SeqCst), 0, "inputs held after unpack");
    assert!(handle.stats()[0].in_flight > 0, "units should still be in flight");
    drop(sender);
    pipefitter.shutdown();
    let mut got = 0;
    while receiver.recv().is_ok() {
        got += 1;
    }
    pipefitter.join().unwrap();
    handle.join();
    assert_eq!(got, 100);
}

#[test]
fn a_panic_in_unpack_fails_the_run_even_under_retire() {
    let alive = Arc::new(AtomicUsize::new(0));
    let factories: Vec<CountedFactory> = (0..2)
        .map(|_| {
            let fake: Fake<Counted> = Fake::new(2, 64, Duration::from_micros(100));
            Box::new(move || Ok(fake)) as CountedFactory
        })
        .collect();
    let (pipefitter, handle) = start_counted(factories, retire());
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    for lease in leases(10_000, 100) {
        alive.fetch_add(1, Ordering::SeqCst);
        if sender.send(Counted { units: lease, alive: Arc::clone(&alive) }).is_err() {
            break;
        }
    }
    drop(sender);
    pipefitter.shutdown();
    while receiver.recv().is_ok() {}
    match pipefitter.join() {
        Err(PipefitterError::NodePanicked { message, .. }) => assert!(message.contains("bomb"), "{message}"),
        other => panic!("expected the unpack panic, got {other:?}"),
    }
    let stats = handle.join();
    assert_eq!(stats.iter().filter(|s| s.failed).count(), 1, "unpack must not retire");
}

/// Measurement, not a check: run with `--ignored --nocapture`. Compares
/// `stage = 0` with `stage = capacity` behind a link two inputs deep, for
/// one to three slots, and a fast device beside a slow one.
#[test]
#[ignore]
fn measure_staging() {
    fn once(stage: usize, devices: Vec<(usize, Duration)>, depth: usize, producer_us: u64) -> (Duration, Vec<DeviceStats>) {
        let mut builder = PipelineGraphBuilder::<Vec<u64>, String>::new();
        let input = builder.input();
        let made = builder.add_node(
            input,
            inline_node(
                "produce",
                || -> Result<(), String> { Ok(()) },
                move |_: &mut (), lease: Vec<u64>, ctx: &mut NodeContext<Vec<u64>, String>| {
                    let until = Instant::now() + Duration::from_micros(producer_us);
                    while Instant::now() < until {}
                    ctx.emit(lease);
                    Ok(())
                },
            )
            .into_node_spec()
            .scalable_threads(2, 2),
        );
        builder.bounded_link(made, depth);
        let (output, token) = builder.add_external_node::<Vec<u64>, u64>(made, "fake-gpu");
        let mut pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
        let factories: Vec<LeaseFactory> = devices
            .into_iter()
            .map(|(slots, latency)| lease_boxed(Fake::new(slots, 256, latency).serial()))
            .collect();
        let handle = device::spawn(
            pipefitter.take_external_node(token),
            factories,
            DeviceConfig { stage: Some(stage), ..DeviceConfig::default() },
        );
        let started = Instant::now();
        let outcome = run_leases((pipefitter, handle), leases(200_000, 64));
        assert!(outcome.joined.is_ok());
        check(&outcome, 200_000);
        (started.elapsed(), outcome.stats)
    }
    let fmt = |s: &DeviceStats| {
        format!(
            "subs {:>5} fill {:?} idle {:>6} us waits {:>5}",
            s.submissions, s.fill, s.idle_micros, s.waits
        )
    };
    for (slots, depth) in [(1, 2), (2, 2), (3, 2), (2, 1_000)] {
        for stage in [0, 256] {
            let mut times = Vec::new();
            let mut last = None;
            for _ in 0..3 {
                let (t, stats) = once(stage, vec![(slots, Duration::from_micros(500))], depth, 40);
                times.push(t.as_millis());
                last = Some(stats);
            }
            println!("slots {slots} depth {depth:>4} stage {stage:>3}: ms {times:?} | {}", fmt(&last.unwrap()[0]));
        }
    }
    for stage in [0, 256] {
        let mut times = Vec::new();
        let mut last = None;
        for _ in 0..3 {
            let (t, stats) = once(
                stage,
                vec![(2, Duration::from_micros(300)), (2, Duration::from_millis(5))],
                2,
                20,
            );
            times.push(t.as_millis());
            last = Some(stats);
        }
        let stats = last.unwrap();
        println!(
            "fast+slow stage {stage:>3}: ms {times:?} | fast {} | slow {}",
            fmt(&stats[0]),
            fmt(&stats[1])
        );
    }
}

#[test]
fn staging_fills_batches_behind_a_shallow_link() {
    // The link in front holds one input of 64 units and the two producers one
    // each; a slot takes 256. With the default staging, batches are full; with
    // none, a free slot finds three inputs at most.
    let full_share = |stage: Option<usize>| {
        let mut builder = PipelineGraphBuilder::<Vec<u64>, String>::new();
        let input = builder.input();
        let made = builder.add_node(
            input,
            inline_node(
                "produce",
                || -> Result<(), String> { Ok(()) },
                |_: &mut (), lease: Vec<u64>, ctx: &mut NodeContext<Vec<u64>, String>| {
                    let until = Instant::now() + Duration::from_micros(40);
                    while Instant::now() < until {}
                    ctx.emit(lease);
                    Ok(())
                },
            )
            .into_node_spec()
            .scalable_threads(2, 2),
        );
        builder.bounded_link(made, 1);
        let (output, token) = builder.add_external_node::<Vec<u64>, u64>(made, "fake-gpu");
        let mut pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
        let handle = device::spawn(
            pipefitter.take_external_node(token),
            vec![lease_boxed(Fake::new(1, 256, Duration::from_millis(5)).serial())],
            DeviceConfig { stage, ..DeviceConfig::default() },
        );
        let outcome = run_leases((pipefitter, handle), leases(50_000, 64));
        assert!(outcome.joined.is_ok(), "{:?}", outcome.joined);
        check(&outcome, 50_000);
        let s = &outcome.stats[0];
        s.fill[4] as f64 / s.submissions as f64
    };
    // A busy machine can keep the producers from filling every batch, but
    // without staging none fills on any machine.
    let _alone = support::alone();
    support::load_sensitive("staging fills batches", || {
        let staged = full_share(None);
        let unstaged = full_share(Some(0));
        support::expect(staged > 0.25, || format!("full share with staging {staged}"))?;
        println!("full share: {staged} with staging, {unstaged} without");
        support::expect(unstaged < 0.1, || format!("full share without staging {unstaged}"))
    });
}

#[test]
fn linger_counts_from_when_units_were_staged() {
    // One slot, 300 ms per submission, 150 ms of linger. B is sent once A
    // holds the slot, and is staged; when the slot frees it has lingered
    // long enough, so it goes out at once. Timing linger from the free slot
    // instead would submit it 150 ms later.
    const LINGER: Duration = Duration::from_millis(150);
    let fake = Fake::new(1, 1_000, Duration::from_millis(300));
    let log = Arc::clone(&fake.log);
    let (pipefitter, handle) = start_leases(
        vec![lease_boxed(fake)],
        DeviceConfig { linger: LINGER, ..DeviceConfig::default() },
    );
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    sender.send(vec![0]).unwrap();
    wait_until("the first batch is submitted", || log.lock().unwrap().len() == 1);
    sender.send(vec![1]).unwrap();
    assert_eq!(receiver.recv_timeout(Duration::from_secs(5)).unwrap(), 1);
    assert_eq!(receiver.recv_timeout(Duration::from_secs(5)).unwrap(), 4);
    let [a, b] = log.lock().unwrap()[..] else { panic!("two submissions") };
    let waited = b.submitted.duration_since(a.collected.unwrap());
    assert!(waited < LINGER / 2, "B went out {waited:?} after the slot was free");
    drop(sender);
    pipefitter.shutdown();
    while receiver.recv().is_ok() {}
    pipefitter.join().unwrap();
    handle.join();
}

#[test]
fn the_deadline_is_judged_after_polling_with_a_backed_up_output() {
    // The first slot takes 100 ms, later ones 1 ms; each batch is 4 units,
    // and the output link holds one item and is read every 100 ms. The loop
    // spends long stretches blocked in `send` for a later slot's outputs;
    // the first slot finishes meanwhile and must not be judged stuck
    // against a 150 ms deadline. (This took about 2.5 s.)
    let fake = Fake::new(3, 4, Duration::from_millis(1)).with(Faults {
        slow_at: Some((1, Duration::from_millis(100))),
        ..Faults::default()
    });
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    let (output, token) = builder.add_external_node::<u64, u64>(input, "fake-gpu");
    builder.bounded_link(output, 1);
    let mut pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let handle = device::spawn(
        pipefitter.take_external_node(token),
        vec![boxed(fake)],
        DeviceConfig { submit_deadline: Some(Duration::from_millis(150)), ..DeviceConfig::default() },
    );
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    for x in 0..24 {
        sender.send(x).unwrap();
    }
    drop(sender);
    pipefitter.shutdown();
    let mut got = Vec::new();
    while let Ok(x) = receiver.recv_timeout(Duration::from_secs(5)) {
        got.push(x);
        std::thread::sleep(Duration::from_millis(100));
    }
    let joined = pipefitter.join();
    handle.join();
    assert!(joined.is_ok(), "{joined:?}");
    assert_eq!(got.len(), 24);
}

#[test]
fn split_inputs_with_a_node_after_the_device() {
    // Units of 300-unit inputs, packed 512 at a time across two devices,
    // with a relay after the device; one device fails under Retire.
    for _ in 0..3 {
        let mut builder = PipelineGraphBuilder::<Vec<u64>, String>::new();
        let input = builder.input();
        let (device_out, token) = builder.add_external_node::<Vec<u64>, u64>(input, "fake-gpu");
        let output = builder.add_node(device_out, relay());
        let mut pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
        let bad = Fake::new(2, 512, Duration::from_millis(1)).with(Faults {
            fail_collect_at: Some(3),
            ..Faults::default()
        });
        let handle = device::spawn(
            pipefitter.take_external_node(token),
            vec![lease_boxed(bad), lease_boxed(Fake::new(2, 512, Duration::from_millis(1)))],
            retire(),
        );
        let outcome = run_leases((pipefitter, handle), leases(30_000, 300));
        assert!(outcome.joined.is_ok(), "{:?}", outcome.joined);
        check(&outcome, 30_000);
    }
}

#[test]
fn a_long_kernel_behind_a_full_budget_is_not_a_deadlock() {
    // A node before the device fills a budget of two items; the device's one
    // slot takes 500 ms per item, longer than the 200 ms deadlock timeout.
    // Nothing moves while the kernel runs, but the device is computing, so
    // the deadlock watch must not fail the run. The same with the work done
    // inside a blocking `submit`.
    long_work_behind_a_full_budget(boxed(Fake::new(1, 1, Duration::from_millis(500))));
    long_work_behind_a_full_budget(boxed(Fake::new(1, 1, Duration::from_micros(10)).with(
        Faults { submit_blocks: Some(Duration::from_millis(500)), ..Faults::default() },
    )));
    // A device that takes 700 ms to make (a context, compiled kernels).
    long_work_behind_a_full_budget(Box::new(|| {
        std::thread::sleep(Duration::from_millis(700));
        Ok(Fake::new(1, 1, Duration::from_micros(10)))
    }));
}

fn long_work_behind_a_full_budget(factory: Factory) {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let budget = builder.budget("items", 2);
    builder.budget_deadlock_timeout(Duration::from_millis(200));
    let input = builder.input();
    let made = builder.add_node(input, relay());
    builder.weigh_link(made, |_: &u64| 1);
    builder.charge_link(made, &budget);
    let (output, token) = builder.add_external_node::<u64, u64>(made, "fake-gpu");
    let mut pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let handle = device::spawn(
        pipefitter.take_external_node(token),
        vec![factory],
        DeviceConfig::default(),
    );
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    for x in 0..6 {
        sender.send(x).unwrap();
    }
    drop(sender);
    pipefitter.shutdown();
    let mut got = Vec::new();
    while let Ok(x) = receiver.recv_timeout(Duration::from_secs(5)) {
        got.push(x);
    }
    let joined = pipefitter.join();
    handle.join();
    assert!(joined.is_ok(), "{joined:?}");
    assert_eq!(got.len(), 6);
}

#[test]
fn a_real_deadlock_behind_a_blocked_send_is_still_reported() {
    // The device's output charges a budget of 2 that nobody reads. Its loop
    // blocks in `send` with slots still in flight; the busy guard is dropped
    // there, so the watch must still report the deadlock.
    for slots in [1, 3] {
        let fake = Fake::new(slots, 1, Duration::from_millis(400));
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        let budget = builder.budget("out", 2);
        builder.budget_deadlock_timeout(Duration::from_millis(300));
        let input = builder.input();
        let (output, token) = builder.add_external_node::<u64, u64>(input, "fake-gpu");
        builder.weigh_link(output, |_: &u64| 1);
        builder.charge_link(output, &budget);
        let mut pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
        let handle = device::spawn(
            pipefitter.take_external_node(token),
            vec![boxed(fake)],
            DeviceConfig::default(),
        );
        let sender = pipefitter.sender();
        for x in 0..12 {
            if sender.send(x).is_err() {
                break;
            }
        }
        drop(sender);
        let started = Instant::now();
        let joined = pipefitter.join();
        handle.join();
        assert!(
            matches!(joined, Err(PipefitterError::BudgetDeadlock { .. })),
            "slots {slots}: {joined:?}"
        );
        assert!(started.elapsed() < Duration::from_secs(10));
    }
}

// ---- Unit weights ----

/// Values at or above this carry their weight in the low bits:
/// `ENCODED + w` weighs `w`. Others weigh `x % 5 + 1`.
const ENCODED: u64 = 1 << 40;

fn weight_of(unit: &u64) -> usize {
    if *unit >= ENCODED { (*unit - ENCODED) as usize } else { (*unit % 5 + 1) as usize }
}

/// A fake whose units have weights; it asserts that no batch goes over its
/// capacity or `max_units`, and records the fullest batch it saw.
struct Weighted {
    inner: Fake,
    max_units: Option<usize>,
    /// Heaviest batch, most units in a batch.
    seen: Arc<std::sync::Mutex<(usize, usize)>>,
}

impl Device for Weighted {
    type In = Vec<u64>;
    type Unit = u64;
    type Out = u64;
    type Slot = Slot;
    type Error = String;

    fn slots(&mut self) -> Result<Vec<Slot>, String> {
        self.inner.slots()
    }
    fn capacity(&self) -> usize {
        self.inner.capacity
    }
    fn weight(unit: &u64) -> usize {
        weight_of(unit)
    }
    fn max_units(&self) -> Option<usize> {
        self.max_units
    }
    fn unpack(item: Vec<u64>, units: &mut Units<'_, u64>) {
        units.extend(item);
    }
    fn submit(&mut self, slot: &mut Slot, units: &[u64]) -> Result<(), String> {
        let weight: usize = units.iter().map(weight_of).sum();
        assert!(units.len() == 1 || weight <= self.inner.capacity, "batch weight {weight}");
        assert!(self.max_units.is_none_or(|m| units.len() <= m), "batch of {} units", units.len());
        let mut seen = self.seen.lock().unwrap();
        seen.0 = seen.0.max(weight);
        seen.1 = seen.1.max(units.len());
        drop(seen);
        self.inner.submit(slot, units)
    }
    fn poll(&mut self, slot: &mut Slot) -> Result<bool, String> {
        self.inner.poll(slot)
    }
    fn wait(&mut self, slot: &mut Slot, timeout: Duration) -> Result<bool, String> {
        self.inner.wait(slot, timeout)
    }
    fn collect(&mut self, slot: &mut Slot, units: &[u64], out: &mut Emit<'_, u64>) -> Result<(), String> {
        self.inner.collect(slot, units, out)
    }
}

type WeightedFactory = Box<dyn FnOnce() -> Result<Weighted, String> + Send>;

fn weighted(inner: Fake, max_units: Option<usize>) -> (WeightedFactory, Arc<std::sync::Mutex<(usize, usize)>>) {
    let seen = Arc::new(std::sync::Mutex::new((0, 0)));
    let device = Weighted { inner, max_units, seen: Arc::clone(&seen) };
    (Box::new(move || Ok(device)), seen)
}

/// Runs weighted devices on `units`, sent in inputs of 1 to 7 units;
/// returns what came out, the join result and the stats.
fn run_weighted(
    factories: Vec<WeightedFactory>,
    config: DeviceConfig,
    units: impl IntoIterator<Item = u64>,
) -> Outcome {
    let units: Vec<u64> = units.into_iter().collect();
    let mut inputs = Vec::new();
    let mut at = 0;
    while at < units.len() {
        let size = (at * 7 + 3) % 7 + 1;
        inputs.push(units[at..(at + size).min(units.len())].to_vec());
        at += size;
    }
    let mut builder = PipelineGraphBuilder::<Vec<u64>, String>::new();
    let input = builder.input();
    let (output, token) = builder.add_external_node::<Vec<u64>, u64>(input, "fake-gpu");
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let mut pipefitter = pipefitter;
    let handle = device::spawn(pipefitter.take_external_node(token), factories, config);
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    for x in inputs {
        if sender.send(x).is_err() {
            break;
        }
    }
    drop(sender);
    pipefitter.shutdown();
    let mut got = Vec::new();
    while let Ok(x) = receiver.recv_timeout(Duration::from_secs(10)) {
        got.push(x);
    }
    let joined = pipefitter.join();
    let stats = handle.join();
    Outcome { got, joined, stats }
}

#[test]
fn weighted_units_never_overfill_and_come_out_once() {
    // Weights 1 to 5, capacity 40, and at most 6 units or none: batches
    // close on whichever limit comes first. One device fails under Retire.
    for max_units in [None, Some(6)] {
        let (a, seen_a) = weighted(Fake::new(3, 40, Duration::from_micros(200)), max_units);
        let (b, seen_b) = weighted(
            Fake::new(3, 40, Duration::from_micros(200)).with(Faults {
                fail_collect_at: Some(20),
                ..Faults::default()
            }),
            max_units,
        );
        let n = 5_000;
        let outcome = run_weighted(vec![a, b], retire(), 0..n);
        assert!(outcome.joined.is_ok(), "{:?}", outcome.joined);
        check(&outcome, n);
        for seen in [seen_a, seen_b] {
            let (weight, units) = *seen.lock().unwrap();
            match max_units {
                // Weights 1 to 5: a full batch is within 4 of capacity.
                None => assert!((36..=40).contains(&weight), "heaviest batch {weight}"),
                // About 13 units would fit by weight; the count binds.
                Some(m) => assert_eq!(units, m),
            }
        }
        let total: u64 = (0..n).map(|x| weight_of(&x) as u64).sum();
        let submitted: u64 = outcome.stats.iter().map(|s| s.submitted_weight).sum();
        // A retried unit counts on each device it went to.
        assert!(submitted >= total, "{submitted} < {total}");
    }
}

#[test]
fn a_unit_as_heavy_as_capacity_goes_alone() {
    let (factory, seen) = weighted(Fake::new(2, 40, Duration::from_micros(100)), None);
    let inputs = (0..200).chain([ENCODED + 40]).chain(200..400);
    let outcome = run_weighted(vec![factory], DeviceConfig::default(), inputs);
    assert!(outcome.joined.is_ok(), "{:?}", outcome.joined);
    assert_eq!(outcome.got.len(), 401);
    assert_eq!(seen.lock().unwrap().0, 40);
}

#[test]
fn a_unit_that_cannot_fit_fails_the_run() {
    // Heavier than capacity; weight 0 (even with max_units); and heavier
    // than the smaller of two devices, even under Retire and whichever
    // starts first.
    type Devices = Vec<(usize, Option<usize>)>;
    let cases: Vec<(Devices, u64)> = vec![
        (vec![(40, None)], ENCODED + 41),
        (vec![(40, Some(8))], ENCODED),
        (vec![(40, Some(8)), (20, Some(8))], ENCODED + 30),
    ];
    for (devices, bad) in cases {
        let factories = devices
            .into_iter()
            .map(|(capacity, max_units)| weighted(Fake::new(2, capacity, Duration::from_micros(100)), max_units).0)
            .collect();
        let inputs = (0..50).chain([bad]).chain(50..100);
        let outcome = run_weighted(factories, retire(), inputs);
        match &outcome.joined {
            Err(PipefitterError::NodePanicked { message, .. }) => {
                assert!(message.contains("weight"), "{message}")
            }
            other => panic!("bad unit {bad}: expected a failure, got {other:?}"),
        }
    }
}

#[test]
fn a_unit_too_heavy_for_a_slow_starting_device_always_fails() {
    // The small device's factory takes 50 ms; the large one would have
    // taken the heavy first unit long before. The node waits for every
    // factory, so the run fails every time, not by start order.
    for _ in 0..10 {
        let (large, _) = weighted(Fake::new(2, 40, Duration::from_micros(100)), None);
        let (small, _) = weighted(Fake::new(2, 20, Duration::from_micros(100)), None);
        let small: WeightedFactory = Box::new(move || {
            std::thread::sleep(Duration::from_millis(50));
            small()
        });
        let outcome = run_weighted(vec![large, small], retire(), [ENCODED + 30].into_iter().chain(0..50));
        assert!(
            matches!(&outcome.joined, Err(PipefitterError::NodePanicked { message, .. }) if message.contains("weight 30")),
            "{:?}",
            outcome.joined
        );
    }
}

// ---- Run-time tuning, end to end. Short windows and dwells so a test takes
// a few seconds; the protocol itself is tested in `src/device/tune.rs`.

fn quick_tune(spread: bool) -> DeviceConfig {
    DeviceConfig {
        sizing: device::Sizing::Tune(device::TuneConfig {
            window: Duration::from_millis(40),
            window_completions: 8,
            dwell: 2,
            max_dwell: 8,
            spread,
            spread_window_completions: 6,
            ..device::TuneConfig::default()
        }),
        ..DeviceConfig::default()
    }
}

/// Where a tuner last decided to be: mid-probe, `setting` is the probe's B.
fn settled(stats: &device::TuneStats) -> usize {
    match stats.state {
        device::TuneState::Probing => stats.recent.last().map_or(stats.setting, |d| d.to),
        _ => stats.setting,
    }
}

fn micros_cost(fixed: u64, per_unit: f64) -> impl Fn(usize, Duration) -> Duration + Send + Sync {
    move |w, _| Duration::from_micros(fixed + (per_unit * w as f64) as u64)
}

/// How many times longer than on a machine with good timers the times in a
/// test have to be for a device loop that sleeps too long to be a small part
/// of them: 1 where a sleep of 200 µs takes about that, up to 4.
fn late_timers() -> u32 {
    let sleeper = support::Sleeper::default();
    (0..20).for_each(|_| sleeper.sleep(Duration::from_micros(200)));
    let late_millis = (sleeper.mean_secs() - 200e-6) * 1e3;
    (late_millis.ceil() as u32).clamp(1, 4)
}

/// Sends `bursts` bursts of `burst` units (each burst one input) every
/// `every`, then shuts down and reads everything.
fn run_bursts(
    run: (Pipefitter<Vec<u64>, u64, String>, device::DeviceNodeHandle),
    bursts: u64,
    burst: u64,
    every: Duration,
) -> Outcome {
    let (pipefitter, handle) = run;
    let sender = pipefitter.sender();
    let receiver = pipefitter.receiver();
    let reader = std::thread::spawn(move || {
        let mut got = Vec::new();
        loop {
            match receiver.recv_timeout(Duration::from_secs(20)) {
                Ok(x) => got.push(x),
                Err(RecvOutputError::Closed) => break,
                Err(e) => panic!("output did not close ({e})"),
            }
        }
        got
    });
    // A steady trickle has to be steady: between bursts two milliseconds or
    // less apart the source looks at the clock, since a sleep that takes ten
    // times what was asked makes one burst of many. Bursts further apart are
    // at least `every` apart: a late one does not bring the next one nearer.
    let spin = every <= Duration::from_millis(2);
    let mut last = Instant::now();
    for b in 0..bursts {
        for lease in leases(burst, burst) {
            let base = b * burst;
            sender.send(lease.into_iter().map(|x| x + base).collect()).unwrap();
        }
        if spin {
            last += every;
            while Instant::now() < last {
                std::hint::spin_loop();
            }
        } else {
            std::thread::sleep(every.saturating_sub(last.elapsed()));
            last = Instant::now();
        }
    }
    drop(sender);
    pipefitter.shutdown();
    let got = reader.join().unwrap();
    let joined = pipefitter.join();
    let stats = handle.join();
    Outcome { got, joined, stats }
}

#[test]
fn tuning_holds_full_batches_when_they_are_best() {
    support::load_sensitive("tuning holds full batches when they are best", || {
        // One GPU queue; each submission costs 1 ms plus 8 µs a unit, so full
        // batches are best. Saturated: the tuner probes and stays at capacity.
        let fake = Fake::<Vec<u64>>::new(3, 256, Duration::ZERO).serial().costing(micros_cost(1_000, 8.0));
        let n = 250_000;
        let outcome = run_leases(start_leases(vec![lease_boxed(fake)], quick_tune(false)), leases(n, 64));
        assert!(outcome.joined.is_ok(), "{:?}", outcome.joined);
        check(&outcome, n);
        let s = &outcome.stats[0];
        let tuning = s.tuning.as_ref().unwrap();
        support::expect(tuning.probes >= 1, || format!("never probed: {tuning:?}"))?;
        support::expect(settled(tuning) == 256, || format!("{tuning:?}"))?;
        Ok(())
    });
}

#[test]
fn tuning_finds_a_cliff() {
    support::load_sensitive("tuning finds a cliff", || {
        // Each unit beyond 91 costs five times as much: the best target is 91
        // (64 and 128 are within 25 %).
        let cost = |w: usize, _| {
            let beyond = w.saturating_sub(91) as f64;
            Duration::from_micros(1_000 + (8.0 * (w as f64 - beyond) + 40.0 * beyond) as u64)
        };
        let fake = Fake::<Vec<u64>>::new(3, 256, Duration::ZERO).serial().exact().costing(cost);
        let n = 200_000;
        let outcome = run_leases(start_leases(vec![lease_boxed(fake)], quick_tune(false)), leases(n, 64));
        assert!(outcome.joined.is_ok(), "{:?}", outcome.joined);
        check(&outcome, n);
        let s = &outcome.stats[0];
        let target = settled(s.tuning.as_ref().unwrap());
        support::expect((64..=128).contains(&target), || format!("target {target} {:?}", s.tuning))?;
        Ok(())
    });
}

/// Submissions that take long beside the window given: a window lasts for
/// its completions then, many times the window's length. A probe has to be
/// given the time that eight of those take.
#[test]
fn tuning_probes_with_submissions_that_take_long() {
    support::load_sensitive("tuning probes with long submissions", || {
        // Windows of 32 submissions of 3 ms, where 5 ms were asked for.
        let config = DeviceConfig {
            sizing: device::Sizing::Tune(device::TuneConfig {
                window: Duration::from_millis(5),
                window_completions: 32,
                dwell: 3,
                ..device::TuneConfig::default()
            }),
            ..DeviceConfig::default()
        };
        let fake = Fake::<Vec<u64>>::new(3, 16, Duration::ZERO).serial().exact().costing(micros_cost(3_000, 0.0));
        let n = 20_000;
        let outcome = run_leases(start_leases(vec![lease_boxed(fake)], config), leases(n, 16));
        assert!(outcome.joined.is_ok(), "{:?}", outcome.joined);
        check(&outcome, n);
        let tuning = outcome.stats[0].tuning.as_ref().unwrap();
        support::expect(!tuning.recent.is_empty(), || format!("no probe was finished: {tuning:?}"))
    });
}

#[test]
fn tuning_with_weights_sends_a_unit_heavier_than_the_target_alone() {
    // Weights 1 to 5, and every 499th unit weighs 200. Each unit beyond 24
    // in a batch costs more than the one before, so the target falls far
    // below 200, each step of the way a clear gain; a heavy unit must then
    // still go out, alone, and everything exactly once.
    // Whether the tuner finds the lower target in the units given depends
    // on timing (on a busy machine it has settled at 256), so that part is
    // tried again; the counts and the capacity never are.
    support::load_sensitive("a unit heavier than the target goes out alone", || {
        let cost = |n: usize, _| {
            let beyond = n.saturating_sub(24) as f64;
            Duration::from_micros(500 + (20.0 * n as f64 + 2.0 * beyond * beyond) as u64)
        };
        let (factory, seen) = weighted(Fake::new(3, 256, Duration::ZERO).serial().exact().costing(cost), None);
        let units: Vec<u64> = (0..60_000u64).map(|x| if x % 499 == 0 { ENCODED + 200 } else { x }).collect();
        let n = units.len();
        let outcome = run_weighted(vec![factory], quick_tune(false), units);
        assert!(outcome.joined.is_ok(), "{:?}", outcome.joined);
        assert_eq!(outcome.got.len(), n);
        assert!(seen.lock().unwrap().0 <= 256);
        let s = &outcome.stats[0];
        let target = settled(s.tuning.as_ref().unwrap());
        support::expect(target < 200, || {
            format!("the target never fell below a heavy unit, so the test proves nothing: {:?}", s.tuning)
        })
    });
}

#[test]
fn tuning_never_probes_when_supply_is_the_limit() {
    // 64 units every 2 ms against a device that can take 256 per 3 ms.
    let _alone = support::alone();
    let fake = Fake::<Vec<u64>>::new(3, 256, Duration::ZERO).serial().exact().costing(micros_cost(1_000, 8.0));
    let outcome = run_bursts(start_leases(vec![lease_boxed(fake)], quick_tune(false)), 500, 64, Duration::from_millis(2));
    assert!(outcome.joined.is_ok(), "{:?}", outcome.joined);
    check(&outcome, 500 * 64);
    let s = &outcome.stats[0];
    assert_eq!(s.tuning.as_ref().unwrap().probes, 0, "{:?}", s.tuning);
    assert_eq!(s.target, 256);
}

#[test]
fn tuning_never_probes_under_a_steady_trickle() {
    // 32 units every 600 µs (53,000 a second, about 60 % of what the device
    // can do): a freed slot takes whatever has arrived, so on one queue
    // every slot is busy all the time, but no batch is full.
    // The trickle is steady only if the sending thread is: a stalled sender
    // delivers a burst, batches fill, and a probe is then right.
    let _alone = support::alone();
    for slots in [1, 3] {
        support::load_sensitive("no probe under a steady trickle", || {
            let fake = Fake::<Vec<u64>>::new(slots, 256, Duration::ZERO)
                .serial()
                .exact()
                .costing(micros_cost(1_000, 8.0));
            let outcome = run_bursts(start_leases(vec![lease_boxed(fake)], quick_tune(false)), 2_500, 32, Duration::from_micros(600));
            assert!(outcome.joined.is_ok(), "{:?}", outcome.joined);
            check(&outcome, 2_500 * 32);
            let s = &outcome.stats[0];
            support::expect(s.busy_micros as f64 > 0.9 * 1.5e6, || {
                format!("slots {slots}: not saturated, so the test proves nothing: {s:?}")
            })?;
            let probes = s.tuning.as_ref().unwrap().probes;
            let (full, all) = (s.fill[4], s.fill.iter().sum::<u64>());
            if probes > 0 && full * 4 > all {
                // No trickle, then: the machine held the sender up, over and
                // over, and what it sent came in bursts. That windows of
                // batches that are not full do not count has an exact test
                // beside the tuner (`a_busy_device_whose_batches_are_not_full_never_probes`).
                support::say(&format!("no steady trickle on this machine now, nothing shown: {full} of {all} batches full"));
                return Ok(());
            }
            support::expect(probes == 0, || format!("slots {slots}: fill {:?} {:?}", s.fill, s.tuning))
        });
    }
}

#[test]
fn spreading_is_kept_where_slots_run_in_parallel() {
    support::load_sensitive("spreading is kept where slots run in parallel", || {
        // Slots run at the same time; 600 units arrive every 30 ms. Spread
        // over three slots they finish in 8 ms; as 512 + 88, most take 14 ms.
        let fake = Fake::<Vec<u64>>::new(3, 512, Duration::ZERO).costing(micros_cost(4_000, 20.0));
        let outcome = run_bursts(start_leases(vec![lease_boxed(fake)], quick_tune(true)), 100, 600, Duration::from_millis(30));
        assert!(outcome.joined.is_ok(), "{:?}", outcome.joined);
        check(&outcome, 100 * 600);
        let spreading = outcome.stats[0].spreading.as_ref().unwrap();
        support::expect(settled(spreading) == 1, || format!("{spreading:?}"))?;
        Ok(())
    });
}

#[test]
fn spreading_is_dropped_on_one_queue_with_a_large_overhead() {
    support::load_sensitive("spreading is dropped on one queue with a large overhead", || {
        // One queue, 10 ms a submission: three submissions finish later than
        // two, so spreading must stay off.
        let fake = Fake::<Vec<u64>>::new(3, 512, Duration::ZERO).serial().costing(micros_cost(10_000, 1.0));
        let outcome = run_bursts(start_leases(vec![lease_boxed(fake)], quick_tune(true)), 60, 600, Duration::from_millis(60));
        assert!(outcome.joined.is_ok(), "{:?}", outcome.joined);
        check(&outcome, 60 * 600);
        let spreading = outcome.stats[0].spreading.as_ref().unwrap();
        support::expect(spreading.probes >= 1, || format!("never tried: {spreading:?}"))?;
        support::expect(settled(spreading) == 0, || format!("{spreading:?}"))?;
        Ok(())
    });
}

#[test]
fn spreading_measures_every_batch_a_burst_makes() {
    support::load_sensitive("spreading measures every batch a burst makes", || {
        // Spreading held off: each burst of 600 goes out as 512 (14 ms) and
        // 88 (6 ms), both counted, so the metric is one over the weighted
        // mean turnaround of both. Counting only the batches that start from
        // an empty queue measured the 88s alone, about twice that. What the
        // batches really took is read from the device: the loop sees a slot
        // done late where timers are late, and all of it takes longer there.
        let longer = late_timers();
        let fake = Fake::<Vec<u64>>::new(3, 512, Duration::ZERO)
            .costing(micros_cost(4_000 * u64::from(longer), 20.0 * f64::from(longer)));
        let log = Arc::clone(&fake.log);
        let mut config = quick_tune(true);
        if let device::Sizing::Tune(t) = &mut config.sizing {
            t.dwell = 1_000;
            t.max_dwell = 1_000;
        }
        let outcome = run_bursts(start_leases(vec![lease_boxed(fake)], config), 24, 600, Duration::from_millis(50) * longer);
        assert!(outcome.joined.is_ok(), "{:?}", outcome.joined);
        let s = &outcome.stats[0];
        support::expect(s.fill == [24, 0, 0, 0, 24], || format!("{:?}", s.fill))?;
        // The metric over batches as the device saw them.
        let metric = |batches: &[&Seen]| {
            let secs = |b: &Seen| b.collected.unwrap().duration_since(b.submitted).as_secs_f64();
            let units: f64 = batches.iter().map(|b| b.units as f64).sum();
            units / batches.iter().map(|b| b.units as f64 * secs(b)).sum::<f64>()
        };
        // Six batches make a window; which six the last one had is not known.
        let mut seen = log.lock().unwrap().clone();
        seen.sort_by_key(|b| b.collected);
        let all: Vec<&Seen> = seen.iter().collect();
        let windows = || all.windows(6).map(metric);
        let (low, high) = (windows().fold(f64::MAX, f64::min) * 0.9, windows().fold(0.0, f64::max) * 1.1);
        let small: Vec<&Seen> = seen.iter().filter(|b| b.units < 512).collect();
        support::expect(small.windows(6).map(metric).all(|m| m > high), || {
            format!("the small batches were not told from the rest: up to {high}")
        })?;
        let metric = s.spreading.as_ref().unwrap().last_metric;
        support::expect((low..high).contains(&metric), || format!("metric {metric}, not in {low}..{high}"))?;
        Ok(())
    });
}

#[test]
fn spreading_stays_off_on_one_queue_where_it_is_slower() {
    support::load_sensitive("spreading stays off on one queue where it is slower", || {
        // One queue, 3 ms plus 10 µs a unit, bursts of 600, three slots.
        // As 512 + 88 the units finish at 8.1 and 12 ms (mean 8.7); spread
        // 200 × 3 they finish at 5, 10 and 15 ms (mean 10). Counting only the
        // first two shares would make spreading look 14 % faster.
        // All of it longer where the device loop wakes late.
        let longer = late_timers();
        let bursts = if longer == 1 { 100 } else { 60 };
        let fake = Fake::<Vec<u64>>::new(3, 512, Duration::ZERO)
            .serial()
            .costing(micros_cost(3_000 * u64::from(longer), 10.0 * f64::from(longer)));
        let every = Duration::from_millis(25) * longer;
        let outcome = run_bursts(start_leases(vec![lease_boxed(fake)], quick_tune(true)), bursts, 600, every);
        assert!(outcome.joined.is_ok(), "{:?}", outcome.joined);
        check(&outcome, bursts * 600);
        let spreading = outcome.stats[0].spreading.as_ref().unwrap();
        support::expect(spreading.probes >= 1, || format!("never tried: {spreading:?}"))?;
        support::expect(settled(spreading) == 0, || format!("{spreading:?}"))?;
        Ok(())
    });
}

#[test]
fn a_device_retired_mid_probe_frees_the_probe_for_the_others() {
    // Device 0 starts first, probes first, and fails while probing; device
    // 1 starts 450 ms later and must still get to probe. Whether device 0
    // has started a probe by its 90th collect depends on timing, so that
    // part is tried again; the exactly-once check never is.
    support::load_sensitive("a device retired mid-probe frees the probe", || {
        let first = Fake::<Vec<u64>>::new(3, 256, Duration::ZERO)
            .serial()
            .costing(micros_cost(1_000, 8.0))
            .with(Faults { fail_collect_at: Some(90), ..Faults::default() });
        let second = Fake::<Vec<u64>>::new(3, 256, Duration::ZERO)
            .serial()
            .costing(micros_cost(1_000, 8.0))
            .late(Duration::from_millis(450));
        let mut config = quick_tune(false);
        config.on_error = OnDeviceError::Retire;
        let n = 150_000;
        let outcome = run_leases(start_leases(vec![lease_boxed(first), lease_boxed(second)], config), leases(n, 64));
        assert!(outcome.joined.is_ok(), "{:?}", outcome.joined);
        check(&outcome, n);
        let first = outcome.stats[0].tuning.as_ref().unwrap();
        let second = outcome.stats[1].tuning.as_ref().unwrap();
        assert!(outcome.stats[0].failed);
        support::expect(first.probes >= 1, || {
            format!("device 0 never probed, so the test proves nothing: {first:?}")
        })?;
        support::expect(second.probes >= 1, || format!("device 1 never probed: {second:?}"))
    });
}

#[test]
fn an_output_limited_device_never_probes() {
    // The stage after the device reads one output every 50 µs, a quarter of
    // what the device makes: sending is the limit, not the device.
    for slots in [1, 3] {
        let fake = Fake::<Vec<u64>>::new(slots, 256, Duration::ZERO).serial().costing(micros_cost(1_000, 8.0));
        let mut builder = PipelineGraphBuilder::<Vec<u64>, String>::new();
        let input = builder.input();
        let (output, token) = builder.add_external_node::<Vec<u64>, u64>(input, "fake-gpu");
        builder.bounded_link(output, 4);
        let mut pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
        let handle = device::spawn(pipefitter.take_external_node(token), vec![lease_boxed(fake)], quick_tune(false));
        let sender = pipefitter.sender();
        let receiver = pipefitter.receiver();
        let n = 30_000;
        let feeder = std::thread::spawn(move || {
            for lease in leases(n, 64) {
                if sender.send(lease).is_err() {
                    break;
                }
            }
        });
        let mut got = 0;
        while receiver.recv_timeout(Duration::from_secs(10)).is_ok() {
            got += 1;
            let until = Instant::now() + Duration::from_micros(50);
            while Instant::now() < until {}
            if got == n {
                break;
            }
        }
        feeder.join().unwrap();
        pipefitter.shutdown();
        while receiver.recv_timeout(Duration::from_secs(1)).is_ok() {}
        let joined = pipefitter.join();
        let stats = handle.join();
        assert!(joined.is_ok(), "{joined:?}");
        assert_eq!(got, n);
        let tuning = stats[0].tuning.as_ref().unwrap();
        assert_eq!(tuning.probes, 0, "slots {slots}: {tuning:?}");
    }
}
