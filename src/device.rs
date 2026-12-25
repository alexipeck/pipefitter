//! Device nodes: run an asynchronous device (a GPU, an accelerator, a
//! remote service with submit/poll semantics) as one stage of a pipeline.
//!
//! The device code stays yours: you implement [`Device`] (allocate slots,
//! unpack an input into units, submit units into a slot, say whether a slot
//! has finished, collect its results). [`spawn`] runs the loop around it on
//! one thread per device.
//!
//! # Units and the fill rule
//!
//! What the link carries (`In`, for example a lease of 512 tasks) and what a
//! slot holds (`Unit`, one task) may differ. [`Device::unpack`] turns each
//! input into units as it arrives, and the input is dropped (a pooled input
//! goes back to its pool) as soon as `unpack` returns. Submissions are packed
//! with units from any number of inputs, up to [`Device::capacity`].
//!
//! The fill rule: **whenever a slot is free and units are waiting, submit up
//! to `capacity` of them at once.** A free slot is never held idle to fill a
//! batch unless [`DeviceConfig::linger`] says so. Under load batches fill to
//! capacity; under light load they are small, and the device would otherwise
//! be idle. Batch size follows the load at run time.
//!
//! Units may carry a weight ([`Device::weight`], default 1), and then
//! `capacity` is in weight; [`Device::max_units`] adds a count limit. With
//! [`Sizing::Tune`] each device searches at run time for a target below
//! `capacity` that runs faster, and optionally whether to spread waiting
//! work across free slots at moderate load. Slots stay allocated at
//! `capacity` either way.
//!
//! Units waiting for a slot sit in one queue shared by every device of a
//! [`spawn`], so a free device can always take them. Each slot keeps its
//! units until it is collected, so with one input split across two
//! submissions the results of that input can come out in two outputs, from
//! two devices, in any order. Key results by unit.
//!
//! # Failures
//!
//! When a device fails, its units (waiting or submitted) go back to the
//! shared queue: with [`OnDeviceError::Retire`] no unit is lost while any
//! device is still running. A unit is emitted only after `collect` succeeded
//! for its slot, so a retried unit is never emitted twice. Only the units of
//! the call that failed count as failed; a unit in a batch that failed on
//! [`DeviceConfig::max_failures`] devices fails the run, so one bad unit
//! cannot retire every device.
//!
//! Before a slot is dropped, the loop waits for the device to finish with
//! it, on every way out (end of input, abort, error, panic). A slot that is
//! still busy after [`DeviceConfig::settle_timeout`] is leaked rather than
//! freed, and so is its device, so the device never writes into freed
//! memory. So is a slot for which [`Device::wait`] returns an error then: the
//! loop cannot know that its memory is safe to free (see there for a lost
//! device).
//!
//! # Wiring
//!
//! Built on [`ExternalNode`] only: add the stage with
//! `builder.add_external_node(input, name)`, start the pipeline, then hand
//! `pipefitter.take_external_node(token)` to [`spawn`]. `pipefitter.join()` waits for the device threads and returns
//! their errors and panics.
//!
//! # Example
//!
//! A complete device that takes leases of tasks, packs up to 512 tasks per
//! submission across leases, and emits one result per task. The "device"
//! here computes on the CPU in `submit` and finishes at once; a GPU device
//! would copy the units into a pinned buffer, queue an upload, a kernel and
//! a download in `submit`, and query an event in `poll`.
//!
//! ```
//! use pipefitter::device::{self, Device, DeviceConfig, Emit, Units};
//! use pipefitter::{PipelineGraphBuilder, Pipefitter, PipefitterConfig};
//!
//! /// What the link carries: a batch of tasks from an earlier stage.
//! struct Lease {
//!     tasks: Vec<Task>,
//! }
//!
//! /// One unit of device work. It owns everything `submit` needs and means
//! /// the same on every device.
//! #[derive(Clone, Copy)]
//! struct Task {
//!     id: u64,
//!     value: f32,
//! }
//!
//! /// One submission's buffers, allocated once at full capacity.
//! struct Slot {
//!     input: Vec<f32>,
//!     output: Vec<f32>,
//!     busy: bool,
//! }
//!
//! struct CpuDevice;
//!
//! impl Device for CpuDevice {
//!     type In = Lease;
//!     type Unit = Task;
//!     type Out = (u64, f32);
//!     type Slot = Slot;
//!     type Error = String;
//!
//!     fn slots(&mut self) -> Result<Vec<Slot>, String> {
//!         // Three in flight: one uploading, one computing, one downloading.
//!         Ok((0..3)
//!             .map(|_| Slot {
//!                 input: Vec::with_capacity(512),
//!                 output: Vec::with_capacity(512),
//!                 busy: false,
//!             })
//!             .collect())
//!     }
//!
//!     fn capacity(&self) -> usize {
//!         512
//!     }
//!
//!     fn unpack(lease: Lease, units: &mut Units<'_, Task>) {
//!         // The lease is dropped (recycled) when this returns.
//!         units.extend(lease.tasks);
//!     }
//!
//!     fn submit(&mut self, slot: &mut Slot, units: &[Task]) -> Result<(), String> {
//!         // Copy the units in: keep no pointer into `units`.
//!         slot.input.clear();
//!         slot.input.extend(units.iter().map(|t| t.value));
//!         slot.output.clear();
//!         slot.output.extend(slot.input.iter().map(|v| v * 2.0));
//!         slot.busy = true;
//!         Ok(())
//!     }
//!
//!     fn poll(&mut self, _slot: &mut Slot) -> Result<bool, String> {
//!         // True when finished, and for a slot with nothing in flight.
//!         Ok(true)
//!     }
//!
//!     fn collect(
//!         &mut self,
//!         slot: &mut Slot,
//!         units: &[Task],
//!         out: &mut Emit<'_, (u64, f32)>,
//!     ) -> Result<(), String> {
//!         // Results are keyed by unit: one lease's tasks may come out of
//!         // several submissions.
//!         for (task, result) in units.iter().zip(&slot.output) {
//!             out.push((task.id, *result));
//!         }
//!         slot.busy = false;
//!         Ok(())
//!     }
//! }
//!
//! let mut builder = PipelineGraphBuilder::<Lease, String>::new();
//! let input = builder.input();
//! let (output, token) = builder.add_external_node::<Lease, (u64, f32)>(input, "device");
//! let mut pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
//! let devices = device::spawn(
//!     pipefitter.take_external_node(token),
//!     vec![|| Ok::<_, String>(CpuDevice)],
//!     DeviceConfig::default(),
//! );
//!
//! let sender = pipefitter.sender();
//! let receiver = pipefitter.receiver();
//! for start in (0..3_000u64).step_by(300) {
//!     let tasks = (start..start + 300).map(|id| Task { id, value: id as f32 }).collect();
//!     sender.send(Lease { tasks }).unwrap();
//! }
//! drop(sender);
//! pipefitter.shutdown();
//! let mut results = 0;
//! while let Ok((id, value)) = receiver.recv() {
//!     assert_eq!(value, id as f32 * 2.0);
//!     results += 1;
//! }
//! pipefitter.join().unwrap();
//! let stats = devices.join();
//! assert_eq!(results, 3_000);
//! assert_eq!(stats[0].completed, 3_000);
//! ```

mod tune;

pub use tune::{TuneDecision, TuneState, TuneStats};

use crate::{BusyGuard, ExternalNode, RecvOutputError, TryRecvOutputError};
use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::fmt::{Debug, Display};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// An asynchronous device driven by a device node. One value per device,
/// made on the device's own thread by the factory given to [`spawn`], and
/// used and dropped only there: neither it nor its slots need to be `Send`.
pub trait Device: 'static {
    /// What the stage's input link carries.
    type In: Send + 'static;
    /// What a slot holds: one piece of work. A unit must stand alone (own
    /// everything `submit` needs and mean the same on every device), because
    /// a unit unpacked by one device may be submitted by another. For a
    /// device whose input is its unit, write `type Unit = Self::In;`.
    type Unit: Send + 'static;
    /// What the stage's output link carries: the outputs `collect` pushes.
    /// The outputs of one slot are sent on in the order they were pushed,
    /// after `collect` has returned `Ok`. There need not be one output per
    /// unit or per input.
    type Out: Send + 'static;
    /// Buffers, events, whatever one submission needs. Slots are made once
    /// and reused. A slot is dropped only after `wait` said it finished; one
    /// that never finishes is leaked.
    type Slot;
    /// What the device's factory and its `slots`, `submit`, `poll`, `wait`
    /// and `collect` return when they fail. When the failure stops the
    /// pipeline, [`spawn`] turns it into the pipeline's error through
    /// `From` and [`spawn_with`] through its function. Its `Display` text
    /// is what [`DeviceStats::error`] shows. It need not be `Send`: it is
    /// converted on the device's own thread.
    type Error: Debug + Display + 'static;

    /// Makes the slots. Their number is how many submissions this device
    /// keeps in flight. Must return at least one.
    fn slots(&mut self) -> Result<Vec<Self::Slot>, Self::Error>;

    /// The most weight one submission takes (with the default weight of 1,
    /// the most units). Read at start, and taken to stay the same. Devices of one node may
    /// differ: every unit must fit the smallest capacity among them (no
    /// device unpacks until every factory of the node has returned, so the
    /// smallest is known).
    fn capacity(&self) -> usize;
    /// How much of a slot one unit takes, in the measure of `capacity`
    /// (bytes, tasks, rays). It has no `self`, like `unpack`, and should be
    /// cheap and pure: it may be called more than once per unit. The
    /// default, 1, makes capacity a count of units. A unit heavier than the
    /// smallest `capacity` of the node, or of weight 0, fails the run when
    /// it is unpacked (a unit that takes nothing would let one batch, and
    /// the shared queue, grow without bound: give it weight 1 and raise
    /// `capacity` instead).
    fn weight(_unit: &Self::Unit) -> usize {
        1
    }
    /// A second limit, for a slot with a fixed number of unit entries as
    /// well as a weight limit (a task array beside a byte buffer). `None`
    /// (the default) means weight alone limits a batch.
    fn max_units(&self) -> Option<usize> {
        None
    }

    /// Turns one input into units. It has no `self`: it may run on any
    /// device's thread, and the units it makes may go to any device. Put
    /// any context it needs in the input. The input is dropped when this
    /// returns. A panic here fails the run (the input is gone, so its units
    /// cannot be retried). For a device whose input is its unit:
    /// `units.push(item)`.
    fn unpack(item: Self::In, units: &mut Units<'_, Self::Unit>);

    /// Starts work on `units` in `slot`. Should not wait for it to finish,
    /// and must not keep pointers into `units` after it returns (copy them
    /// into the slot; the loop may move them). If it returns `Err`, it must
    /// first wait for anything it already queued in the slot.
    fn submit(&mut self, slot: &mut Self::Slot, units: &[Self::Unit]) -> Result<(), Self::Error>;

    /// True when the work in `slot` has finished. Must not block. Must be
    /// true for a slot with nothing in flight.
    fn poll(&mut self, slot: &mut Self::Slot) -> Result<bool, Self::Error>;

    /// Blocks until the work in `slot` has finished or `timeout` has
    /// passed; returns whether it finished. The loop calls it on the oldest
    /// slot when every slot is busy, instead of spinning, and before
    /// dropping slots. The default polls every 100 µs. Override it only
    /// with a wait of the device's own that takes a timeout and sleeps
    /// (a fence or sync wait). Do not override it with one sleep until the
    /// work is expected to finish: that wakes late with every slot finished
    /// and waiting, and it is slower than the default. A wait with no
    /// timeout, or one that spins a core, is worse than the default too.
    ///
    /// It must return `Ok(true)` at once for a slot with nothing in flight,
    /// such as one whose `submit` failed: a fence that was never submitted
    /// is never signalled.
    ///
    /// On the way out it decides whether a slot can be freed. `Ok(true)` says
    /// the device will not touch the slot's memory again. After any other
    /// answer the slot and the device are leaked, an error included. So once
    /// the API reports the device as lost, and its work as ended with it, let
    /// `poll` and `wait` return the error once and `Ok(true)` from then on:
    /// the slots and the device are then dropped as usual.
    fn wait(&mut self, slot: &mut Self::Slot, timeout: Duration) -> Result<bool, Self::Error> {
        let deadline = crate::wait_end(timeout);
        loop {
            if self.poll(slot)? {
                return Ok(true);
            }
            if Instant::now() >= deadline {
                return Ok(false);
            }
            std::thread::sleep(Duration::from_micros(100));
        }
    }

    /// Reads the finished results of `slot` for `units` (the units given to
    /// `submit`, in the same order) and pushes outputs into `out`. Outputs
    /// are sent on only if this returns `Ok`.
    fn collect(
        &mut self,
        slot: &mut Self::Slot,
        units: &[Self::Unit],
        out: &mut Emit<'_, Self::Out>,
    ) -> Result<(), Self::Error>;
}

/// Where [`Device::unpack`] puts the units of one input.
pub struct Units<'a, U> {
    buffer: &'a mut Vec<U>,
}

impl<U> Units<'_, U> {
    /// Adds one unit of the input being unpacked. The units of one input
    /// keep the order they are pushed in when they go into a batch or the
    /// shared queue. A unit's weight is checked when `unpack` returns, not
    /// here: one that is 0 or heavier than the smallest capacity of the
    /// node then fails the run.
    pub fn push(&mut self, unit: U) {
        self.buffer.push(unit);
    }

    /// Makes room for at least `additional` more units, to save
    /// reallocations when the number is known before pushing. Optional.
    pub fn reserve(&mut self, additional: usize) {
        self.buffer.reserve(additional);
    }

    /// Units added so far for the input being unpacked. It starts at 0 for
    /// every input: units of earlier inputs are not seen here.
    pub fn len(&self) -> usize {
        self.buffer.len()
    }

    /// Whether no unit has been added yet for the input being unpacked. An
    /// input may be left with no units.
    pub fn is_empty(&self) -> bool {
        self.buffer.is_empty()
    }
}

impl<U> Extend<U> for Units<'_, U> {
    fn extend<I: IntoIterator<Item = U>>(&mut self, iter: I) {
        self.buffer.extend(iter);
    }
}

/// Where `collect` puts its outputs.
pub struct Emit<'a, Out: Send + 'static> {
    buffer: &'a mut Vec<Out>,
    acquire: &'a dyn Fn() -> Out,
}

impl<Out: Send + 'static> Emit<'_, Out> {
    /// Queues one output; sent when `collect` returns `Ok`.
    pub fn push(&mut self, output: Out) {
        self.buffer.push(output);
    }

    /// A reusable output buffer, for a stage added with
    /// `add_external_node_with_reusable_output`. Panics otherwise, as
    /// [`ExternalNode::acquire_output`] does (the panic fails the run).
    pub fn acquire(&self) -> Out {
        (self.acquire)()
    }
}

/// What a device node does when one device fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum OnDeviceError {
    /// Fail the pipeline with the device's error (the default).
    #[default]
    Fail,
    /// Stop this device and hand its units to the others; fail the
    /// pipeline only when no device is left, or when a unit has been in a
    /// failing batch `max_failures` times. Covers errors and
    /// `submit_deadline`; a panic in device code always fails the run.
    Retire,
}

/// Settings for [`spawn`].
#[derive(Clone, Debug)]
pub struct DeviceConfig {
    /// After the first unit of a batch, how long to wait for more before
    /// submitting a batch smaller than `capacity`. Zero (the default)
    /// submits whatever is waiting as soon as a slot is free. Raise it only
    /// when a fuller batch is worth the latency and input trickles in.
    pub linger: Duration,
    /// Weight to unpack ahead into the shared queue while every slot is
    /// busy (units, with the default weight of 1), so a slot that frees is refilled at once and to capacity, even
    /// when the link in front holds less than a batch. `None` (the default)
    /// stages what a batch fills to: `capacity`, or the tuner's target. Units staged here are hidden from routing
    /// upstream (a weighted branch cannot see them); `Some(0)` stages
    /// nothing and hides the least, at the cost of smaller batches when the
    /// link is shallow.
    pub stage: Option<usize>,
    /// How long to block on the input when there is nothing to do; bounds
    /// how quickly an abort is noticed. At least 1 ms is used.
    pub idle_wait: Duration,
    /// How long one `wait` on a busy slot may block before the loop checks
    /// for abort and polls the other slots. At least 1 ms is used, and at
    /// most 200 µs on a device that has lately finished a later slot before
    /// an older one.
    pub wait_slice: Duration,
    /// On the way out, how long to wait in all for busy slots to finish
    /// before leaking them.
    pub settle_timeout: Duration,
    /// A slot that has been the oldest in flight for longer than this counts
    /// as a device failure (then `on_error` applies; the slot and the device
    /// are leaked if the slot is still busy after `settle_timeout`). The clock
    /// starts when the slot becomes the oldest, so slots queued behind it do
    /// not count. `None` (the default) waits for ever,
    /// and then only `abort()` ends a stuck device. When it fails the run,
    /// `join` returns [`crate::PipefitterError::NodeStuck`].
    pub submit_deadline: Option<Duration>,
    /// What to do when one device fails: an error from its factory or from
    /// `slots`, `submit`, `poll`, `wait` or `collect`, or a slot past
    /// `submit_deadline`. `Fail` (the default) stops the pipeline with that
    /// error; `Retire` stops only that device and hands its units to the
    /// others. A panic in device code stops the pipeline under either.
    pub on_error: OnDeviceError,
    /// With `Retire`: a unit that was in a failing batch this many times
    /// fails the run with the last device's error. The default 2 lets a
    /// unit move once; a bad unit retires at most one device.
    pub max_failures: u32,
    /// How each device chooses how much to submit at once. `Fixed` (the
    /// default) fills to `capacity`; `Tune` searches at run time.
    pub sizing: Sizing,
}

/// How a device node sizes its submissions. See the
/// [guide to device nodes](https://github.com/alexipeck/pipefitter/blob/master/docs/device-nodes.md).
#[derive(Clone, Debug, Default)]
pub enum Sizing {
    /// Submit up to `capacity` of whatever is waiting (the fill rule).
    #[default]
    Fixed,
    /// Search at run time for the target size (between a floor and
    /// `capacity`) that gives the device the highest rate while it is the
    /// limit, and, with `spread`, whether to share waiting work across free
    /// slots at moderate load. Each device tunes itself; one probe runs at a
    /// time per node. Slots stay allocated at `capacity`.
    Tune(TuneConfig),
}

/// Settings for [`Sizing::Tune`]. The defaults suit kernels from about
/// 1 ms to 100 ms.
#[derive(Clone, Debug)]
pub struct TuneConfig {
    /// The smallest target, in weight. `None`: `capacity / 16`, at least 1.
    pub floor: Option<usize>,
    /// A measuring window lasts at least this long and this many
    /// completions, and ends on a completion.
    pub window: Duration,
    /// The fewest finished submissions in one window of the sizing tuner
    /// (default 32). A window ends at the first completion after both this
    /// count and `window` are reached; during a probe, a window that is
    /// clearly worse is ended sooner. The spreading tuner counts with
    /// `spread_window_completions` instead.
    pub window_completions: u32,
    /// A setting must beat the current one by this share (plus the measured
    /// noise) in both pairs of a probe to be taken (default 0.05). 0 takes
    /// any gain that is clear of the noise. A negative value counts as 0,
    /// NaN as the default.
    pub dead_band: f64,
    /// Windows to hold before probing (default 8); doubled when a probe
    /// changes nothing or has to be given up, up to `max_dwell`. The noise a
    /// gain has to be clear of is measured from them, for which it takes
    /// three: a smaller value is raised to 3.
    pub dwell: u32,
    /// The most windows to hold between probes, however often `dwell` has
    /// doubled (default 64). Also how many windows a tuner stays frozen
    /// after too many reversals. A value below `dwell` is raised to `dwell`.
    pub max_dwell: u32,
    /// Also tune spreading: at moderate load, when the waiting work would
    /// not fill every free slot, share it across them instead of filling
    /// one. Kept only if it shortens the time from submit to done.
    pub spread: bool,
    /// The smallest share when spreading. `None`: the floor.
    pub min_spread: Option<usize>,
    /// Spreading windows count submissions made when spreading could apply.
    pub spread_window_completions: u32,
}

impl Default for TuneConfig {
    fn default() -> Self {
        Self {
            floor: None,
            window: Duration::from_millis(500),
            window_completions: 32,
            dead_band: 0.05,
            dwell: 8,
            max_dwell: 64,
            spread: false,
            min_spread: None,
            spread_window_completions: 16,
        }
    }
}

impl Default for DeviceConfig {
    fn default() -> Self {
        Self {
            linger: Duration::ZERO,
            stage: None,
            idle_wait: Duration::from_millis(5),
            wait_slice: Duration::from_millis(20),
            settle_timeout: Duration::from_secs(5),
            submit_deadline: None,
            on_error: OnDeviceError::Fail,
            max_failures: 2,
            sizing: Sizing::Fixed,
        }
    }
}

/// Live counters for one device, read with [`DeviceNodeHandle::stats`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DeviceStats {
    /// Inputs this device received and unpacked.
    pub received: u64,
    /// Submissions started.
    pub submissions: u64,
    /// Units submitted (a retried unit counts on each device it went to).
    pub submitted: u64,
    /// Their weight ([`Device::weight`]); equal to `submitted` by default.
    pub submitted_weight: u64,
    /// Units whose results were emitted.
    pub completed: u64,
    /// Units in flight now.
    pub in_flight: usize,
    /// Units gathered by this device for its next submission now.
    pub pending: usize,
    /// Units in the queue shared by all devices of the node now.
    pub queued: usize,
    /// Their weight.
    pub queued_weight: usize,
    /// Submissions by how much weight they took against the target (the
    /// capacity unless a tuner lowered it): under 25%, under 50%, under
    /// 75%, under 100%, full. Mostly full under load means the target is
    /// the limit; mostly small means supply is.
    pub fill: [u64; 5],
    /// Times the loop blocked in `wait` with every slot busy (and, while
    /// staging is wanted, it waits on the input instead, uncounted here).
    pub waits: u64,
    /// Time spent blocked in `wait`, in microseconds.
    pub wait_micros: u64,
    /// Time with every slot busy, in microseconds, however the loop waited.
    /// A slot counts as busy from the moment it is taken for a submission
    /// until its results have been collected, so work that has finished
    /// but not yet been collected still counts. By itself a large value
    /// does not mean the device is the limit: small batches keep every
    /// slot busy too, and so does a loop that is slow to collect. Read it
    /// with `fill` (mostly full) and the device's own utilisation.
    pub busy_micros: u64,
    /// Time with nothing in flight while the input was open, after the
    /// first input arrived, in microseconds: the device was starved.
    pub idle_micros: u64,
    /// Time spent sending outputs, in microseconds. Large means the stage
    /// after the device is the limit.
    pub send_micros: u64,
    /// Units this device handed to the others when it failed.
    pub handed_back: u64,
    /// Slots still busy after `settle_timeout`, or whose `wait` failed then,
    /// leaked instead of dropped.
    pub leaked_slots: u64,
    /// Whether the device itself was leaked (because a slot was).
    pub leaked_device: bool,
    /// Whether this device stopped after an error or a panic.
    pub failed: bool,
    /// The error or panic message it stopped with.
    pub error: Option<String>,
    /// The weight submissions fill towards now: `capacity`, or the tuner's
    /// target.
    pub target: usize,
    /// With `Sizing::Tune`: the sizing tuner's state and decisions.
    pub tuning: Option<TuneStats>,
    /// With `Tune { spread: true }`: the spreading tuner (setting 1 is on).
    pub spreading: Option<TuneStats>,
}

#[derive(Default)]
struct Counters {
    received: AtomicU64,
    submissions: AtomicU64,
    submitted: AtomicU64,
    submitted_weight: AtomicU64,
    completed: AtomicU64,
    in_flight: AtomicUsize,
    pending: AtomicUsize,
    fill: [AtomicU64; 5],
    waits: AtomicU64,
    wait_micros: AtomicU64,
    idle_micros: AtomicU64,
    busy_micros: AtomicU64,
    send_micros: AtomicU64,
    handed_back: AtomicU64,
    leaked_slots: AtomicU64,
    leaked_device: AtomicBool,
    failed: AtomicBool,
    error: Mutex<Option<String>>,
    target: AtomicUsize,
    tuning: Mutex<Option<TuneStats>>,
    spreading: Mutex<Option<TuneStats>>,
}

impl Counters {
    fn snapshot(&self, (queued, queued_weight): (usize, usize)) -> DeviceStats {
        DeviceStats {
            received: self.received.load(Ordering::Relaxed),
            submissions: self.submissions.load(Ordering::Relaxed),
            submitted: self.submitted.load(Ordering::Relaxed),
            submitted_weight: self.submitted_weight.load(Ordering::Relaxed),
            completed: self.completed.load(Ordering::Relaxed),
            in_flight: self.in_flight.load(Ordering::Relaxed),
            pending: self.pending.load(Ordering::Relaxed),
            queued,
            queued_weight,
            fill: std::array::from_fn(|i| self.fill[i].load(Ordering::Relaxed)),
            waits: self.waits.load(Ordering::Relaxed),
            wait_micros: self.wait_micros.load(Ordering::Relaxed),
            idle_micros: self.idle_micros.load(Ordering::Relaxed),
            busy_micros: self.busy_micros.load(Ordering::Relaxed),
            send_micros: self.send_micros.load(Ordering::Relaxed),
            handed_back: self.handed_back.load(Ordering::Relaxed),
            leaked_slots: self.leaked_slots.load(Ordering::Relaxed),
            leaked_device: self.leaked_device.load(Ordering::Relaxed),
            failed: self.failed.load(Ordering::Relaxed),
            error: self.error.lock().clone(),
            target: self.target.load(Ordering::Relaxed),
            tuning: self.tuning.lock().clone(),
            spreading: self.spreading.lock().clone(),
        }
    }
}

fn micros(since: Instant) -> u64 {
    since.elapsed().as_micros() as u64
}

/// A unit and how many failing batches it has been in.
struct Held<U> {
    unit: U,
    failures: u32,
}

/// What the devices of one `spawn` share: units waiting for a slot (staged,
/// left over from an input bigger than a batch, or handed back by a failed
/// device), and how many devices still run and how many of those are idle at
/// the end of input (a device may leave only when every other is too).
struct Shared<U> {
    state: Mutex<SharedState<U>>,
    changed: Condvar,
    /// Units in `state.queue`, and their weight; read without the lock.
    queued: AtomicUsize,
    queued_weight: AtomicUsize,
    weight: fn(&U) -> usize,
    /// The smallest capacity of the devices started so far: every unit must
    /// fit it.
    min_capacity: AtomicUsize,
    /// How many devices have settled their limits (or failed to start), of
    /// `devices`: nothing is unpacked before all have, so `min_capacity` is
    /// final.
    ready: AtomicUsize,
    devices: usize,
    /// One tuner probe at a time per node.
    tune_lock: tune::Lock,
}

struct SharedState<U> {
    queue: VecDeque<Held<U>>,
    /// When the queue last became non-empty: the linger clock of the units
    /// in it.
    since: Option<Instant>,
    alive: usize,
    idle: usize,
}

impl<U> Shared<U> {
    fn push_back(&self, units: impl ExactSizeIterator<Item = Held<U>>) {
        let n = units.len();
        if n == 0 {
            return;
        }
        let weight = self.weight;
        let mut total = 0;
        let mut state = self.state.lock();
        if state.queue.is_empty() {
            state.since = Some(Instant::now());
        }
        state.queue.extend(units.inspect(|held| total += weight(&held.unit)));
        self.queued_weight.fetch_add(total, Ordering::Release);
        self.queued.fetch_add(n, Ordering::Release);
        self.changed.notify_all();
    }
}

/// The running device threads of one device node.
pub struct DeviceNodeHandle {
    threads: Vec<JoinHandle<()>>,
    counters: Vec<Arc<Counters>>,
    queued: Arc<dyn QueuedCount>,
}

impl DeviceNodeHandle {
    /// Counters per device, in the order the factories were given.
    pub fn stats(&self) -> Vec<DeviceStats> {
        let queued = self.queued.queued();
        self.counters.iter().map(|c| c.snapshot(queued)).collect()
    }

    /// Waits for every device thread and returns the final counters.
    /// Errors and panics go to the pipeline (`pipefitter.join()` returns them,
    /// and waits for these threads), and also show in each device's
    /// `error`.
    pub fn join(self) -> Vec<DeviceStats> {
        for thread in self.threads {
            let _ = thread.join();
        }
        let queued = self.queued.queued();
        self.counters.iter().map(|c| c.snapshot(queued)).collect()
    }
}

/// Starts one loop thread per factory, all serving `node`. Each factory
/// runs on its own thread and makes that thread's device. A device error
/// becomes the pipeline's error through `From`; use [`spawn_with`] to map
/// it yourself (for example to say which device failed).
pub fn spawn<D, F, E>(
    node: ExternalNode<D::In, D::Out, E>,
    factories: Vec<F>,
    config: DeviceConfig,
) -> DeviceNodeHandle
where
    D: Device,
    F: FnOnce() -> Result<D, D::Error> + Send + 'static,
    E: Debug + Display + Send + 'static + From<D::Error>,
{
    spawn_with(node, factories, config, |_device, error| E::from(error))
}

/// [`spawn`] with a function that turns a device's error into the
/// pipeline's error, given the device's index in `factories`.
pub fn spawn_with<D, F, E, M>(
    node: ExternalNode<D::In, D::Out, E>,
    factories: Vec<F>,
    config: DeviceConfig,
    map_err: M,
) -> DeviceNodeHandle
where
    D: Device,
    F: FnOnce() -> Result<D, D::Error> + Send + 'static,
    E: Debug + Display + Send + 'static,
    M: Fn(usize, D::Error) -> E + Send + Sync + 'static,
{
    assert!(!factories.is_empty(), "a device node needs at least one device");
    let shared = Arc::new(Shared {
        state: Mutex::new(SharedState {
            queue: VecDeque::new(),
            since: None,
            alive: factories.len(),
            idle: 0,
        }),
        changed: Condvar::new(),
        queued: AtomicUsize::new(0),
        queued_weight: AtomicUsize::new(0),
        weight: D::weight,
        min_capacity: AtomicUsize::new(usize::MAX),
        ready: AtomicUsize::new(0),
        devices: factories.len(),
        tune_lock: tune::Lock::default(),
    });
    let map_err = Arc::new(map_err);
    let mut threads = Vec::with_capacity(factories.len());
    let mut counters = Vec::with_capacity(factories.len());
    for (index, factory) in factories.into_iter().enumerate() {
        let node = node.clone();
        let shared = Arc::clone(&shared);
        let config = config.clone();
        let map_err = Arc::clone(&map_err);
        let counter = Arc::new(Counters::default());
        counters.push(Arc::clone(&counter));
        let thread = std::thread::Builder::new()
            .name(format!("pipe-device-{index}"))
            .spawn(move || {
                run_device(index, node, factory, config, shared, counter, &*map_err)
            })
            .expect("failed to spawn a device thread");
        threads.push(thread);
    }
    drop(node);
    DeviceNodeHandle {
        threads,
        counters,
        queued: shared,
    }
}

/// The shared queue's length, readable without knowing the unit type.
trait QueuedCount: Send + Sync {
    fn queued(&self) -> (usize, usize);
}

impl<U: Send> QueuedCount for Shared<U> {
    fn queued(&self) -> (usize, usize) {
        (self.queued.load(Ordering::Relaxed), self.queued_weight.load(Ordering::Relaxed))
    }
}

struct InFlight<S, U> {
    id: u64,
    slot: S,
    units: Vec<U>,
    failures: Vec<u32>,
    weight: usize,
    submitted_at: Instant,
    /// The tuning settings it was submitted under, and whether spreading
    /// could have applied to it.
    generation: u64,
    eligible: bool,
    /// Whether the batch was full against the target (it closed because the
    /// next unit would not fit), rather than sent with what had arrived.
    full: bool,
}

/// Which call a failure came from, so only its units are charged.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Blame {
    /// Outside any per-batch call (factory, `slots`): nothing is charged.
    None,
    /// `submit` of the batch being gathered.
    Batch,
    /// `poll`, `wait` or `collect` of the in-flight slot with this id, or
    /// its deadline.
    Flight(u64),
    /// `unpack`: always fails the run.
    Unpack,
}

/// Everything one device holds. It lives outside the code that can panic,
/// so units and slots survive a panic and are handed back or settled.
struct Work<D: Device> {
    free: Vec<D::Slot>,
    in_flight: VecDeque<InFlight<D::Slot, D::Unit>>,
    /// Slots whose `submit` failed; settled before they are dropped.
    unsettled: Vec<D::Slot>,
    batch: Vec<D::Unit>,
    batch_failures: Vec<u32>,
    /// The batch's weight, and whether a unit was refused for not fitting
    /// (then the batch is as full as it will get).
    batch_weight: usize,
    batch_closed: bool,
    /// `unpack` output, reused.
    scratch: Vec<D::Unit>,
    /// Emptied unit lists of collected slots, reused for the next batch.
    spare: Vec<(Vec<D::Unit>, Vec<u32>)>,
    blame: Blame,
    next_id: u64,
    /// When the current oldest in-flight slot became the oldest.
    front_since: Instant,
}

impl<D: Device> Work<D> {
    fn new() -> Self {
        Self {
            free: Vec::new(),
            in_flight: VecDeque::new(),
            unsettled: Vec::new(),
            batch: Vec::new(),
            batch_failures: Vec::new(),
            batch_weight: 0,
            batch_closed: false,
            scratch: Vec::new(),
            spare: Vec::new(),
            blame: Blame::None,
            next_id: 0,
            front_since: Instant::now(),
        }
    }

    /// Takes every unit out, charging those of the blamed call; slots stay.
    fn take_units(&mut self, blame: Blame) -> Vec<Held<D::Unit>> {
        let mut held = Vec::new();
        let charge = u32::from(blame == Blame::Batch);
        self.batch_weight = 0;
        self.batch_closed = false;
        for (unit, failures) in self.batch.drain(..).zip(self.batch_failures.drain(..)) {
            held.push(Held {
                unit,
                failures: failures + charge,
            });
        }
        for flight in self.in_flight.iter_mut() {
            let charge = u32::from(blame == Blame::Flight(flight.id));
            for (unit, failures) in flight.units.drain(..).zip(flight.failures.drain(..)) {
                held.push(Held {
                    unit,
                    failures: failures + charge,
                });
            }
        }
        held
    }
}

enum Failure<Err> {
    Error(Err),
    Panic(String),
    Stuck(Duration),
}

enum Exit<Err> {
    /// Input closed, everything emitted, and this device has already left
    /// the shared count.
    Done,
    /// The pipeline is aborting.
    Aborted,
    /// The pipeline's output is gone (it failed elsewhere).
    OutputClosed,
    Failed(Failure<Err>),
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(text) = payload.downcast_ref::<&str>() {
        (*text).to_string()
    } else if let Some(text) = payload.downcast_ref::<String>() {
        text.clone()
    } else {
        "device panicked".to_string()
    }
}

/// Calls user code whose panic is to be reported like any other of the
/// device's, as text.
fn guarded<T>(user_code: impl FnOnce() -> T) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(user_code)).map_err(panic_message)
}

fn run_device<D, F, E, M>(
    index: usize,
    node: ExternalNode<D::In, D::Out, E>,
    factory: F,
    config: DeviceConfig,
    shared: Arc<Shared<D::Unit>>,
    counters: Arc<Counters>,
    map_err: &M,
) where
    D: Device,
    F: FnOnce() -> Result<D, D::Error>,
    E: Debug + Display + Send + 'static,
    M: Fn(usize, D::Error) -> E,
{
    let mut work: Work<D> = Work::new();
    let mut device: Option<D> = None;
    // Making a device (a context, compiled kernels) can take seconds: count
    // it as computing until its slots exist.
    let starting = node.busy();
    let mut ready = Ready { shared: &shared, marked: false };
    let made = guarded(|| {
        factory().map(|made| {
            let capacity = made.capacity().max(1);
            (made, capacity)
        })
    });
    if let Ok(Ok((_, capacity))) = made {
        shared.min_capacity.fetch_min(capacity, Ordering::AcqRel);
    }
    ready.mark();
    let exit = match made {
        Ok(Ok((made, capacity))) => {
            let device = device.insert(made);
            match guarded(|| {
                drive(index, device, capacity, &mut work, &node, &config, &shared, &counters, starting)
            }) {
                Ok(exit) => exit,
                Err(message) => Exit::Failed(Failure::Panic(message)),
            }
        }
        Ok(Err(error)) => {
            drop(starting);
            Exit::Failed(Failure::Error(error))
        }
        Err(message) => {
            drop(starting);
            Exit::Failed(Failure::Panic(message))
        }
    };
    // A probe this device had running must not hold the node's lock after
    // it stops (retired, failed or done).
    shared.tune_lock.release(2 * index);
    shared.tune_lock.release(2 * index + 1);
    let blame = work.blame;
    let mut held = work.take_units(blame);
    counters.pending.store(0, Ordering::Relaxed);

    // Hand units on (or decide to fail) before waiting for the slots, so a
    // stuck slot does not hold up the other devices.
    let failure = match exit {
        Exit::Done => None,
        Exit::Aborted | Exit::OutputClosed => {
            let mut state = shared.state.lock();
            state.alive -= 1;
            shared.changed.notify_all();
            None
        }
        Exit::Failed(mut failure) => {
            counters.failed.store(true, Ordering::Relaxed);
            // The rest of this function runs with work in flight, so no
            // panic of the caller's code may pass through it: the slots
            // would be dropped without waiting for them. It ends the run as
            // a panic of the device does.
            let described = match &failure {
                Failure::Error(error) => guarded(|| error.to_string()),
                Failure::Panic(message) => Ok(format!("panicked: {message}")),
                Failure::Stuck(busy) => Ok(stuck_message(*busy)),
            };
            let message = described.unwrap_or_else(|panic| {
                let message = format!("panicked: {panic}");
                failure = Failure::Panic(panic);
                message
            });
            *counters.error.lock() = Some(message);
            let weight = match guarded(|| held.iter().map(|held| D::weight(&held.unit)).sum::<usize>()) {
                Ok(weight) => weight,
                Err(panic) => {
                    failure = Failure::Panic(panic);
                    0
                }
            };

            let mut state = shared.state.lock();
            state.alive -= 1;
            let failures_exceeded = held
                .iter()
                .any(|held| held.failures >= config.max_failures.max(1));
            // A panic is a bug in device code, not a device fault: it fails
            // the run even under Retire.
            let retire = config.on_error == OnDeviceError::Retire
                && !matches!(failure, Failure::Panic(_))
                && blame != Blame::Unpack
                && state.alive > 0
                && !failures_exceeded
                && !node.is_aborting();
            if retire {
                let n = held.len();
                if state.queue.is_empty() && n > 0 {
                    state.since = Some(Instant::now());
                }
                // Handed-back units go first: they are the oldest.
                for held in std::mem::take(&mut held).into_iter().rev() {
                    state.queue.push_front(held);
                }
                shared.queued_weight.fetch_add(weight, Ordering::Release);
                shared.queued.fetch_add(n, Ordering::Release);
                counters.handed_back.fetch_add(n as u64, Ordering::Relaxed);
                shared.changed.notify_all();
                None
            } else {
                shared.changed.notify_all();
                drop(state);
                Some(failure)
            }
        }
    };
    if let Some(failure) = failure {
        match failure {
            Failure::Error(error) => match guarded(|| map_err(index, error)) {
                Ok(error) => node.fail(error),
                Err(panic) => node.fail_panicked(format!("device {index}: {panic}")),
            },
            Failure::Panic(message) => node.fail_panicked(format!("device {index}: {message}")),
            Failure::Stuck(busy) => {
                node.fail_stuck(format!("device {index}: {}", stuck_message(busy)))
            }
        }
    }

    let mut leaked = false;
    if let Some(device) = device.as_mut() {
        leaked = settle(device, &mut work, &config, &counters);
    }
    counters.in_flight.store(0, Ordering::Relaxed);
    // Slots before the device, whatever their own drops do. One at a time, and
    // so the units: a second panic while a list of them is dropped would end
    // the process.
    let mut dropped = drop_each(held);
    dropped = dropped.and(drop_each(work.scratch.drain(..)));
    let abandoned = {
        let mut state = shared.state.lock();
        if state.alive == 0 { std::mem::take(&mut state.queue) } else { VecDeque::new() }
    };
    dropped = dropped.and(drop_each(abandoned));
    dropped = dropped.and(drop_each(work.free.drain(..)));
    dropped = dropped.and(guarded(|| drop(work)));
    if leaked {
        // The device's context may own the work still running in a leaked
        // slot; dropping it could free what that work writes into.
        counters.leaked_device.store(true, Ordering::Relaxed);
        std::mem::forget(device);
        report_drop(&node, &counters, index, dropped);
    } else {
        report_drop(&node, &counters, index, dropped.and(guarded(|| drop(device))));
    }
}

/// Drops the items one by one, all of them, whatever their drops do. Returns
/// the first panic.
fn drop_each<T>(items: impl IntoIterator<Item = T>) -> Result<(), String> {
    let mut dropped = Ok(());
    for item in items {
        let one = guarded(|| drop(item));
        dropped = dropped.and(one);
    }
    dropped
}

/// Fails the run for a panic in a drop at the end, as for any other panic of
/// a device.
fn report_drop<I, O, E>(node: &ExternalNode<I, O, E>, counters: &Counters, index: usize, dropped: Result<(), String>)
where
    I: Send + 'static,
    O: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    if let Err(panic) = dropped {
        counters.failed.store(true, Ordering::Relaxed);
        counters.error.lock().get_or_insert_with(|| format!("panicked: {panic}"));
        node.fail_panicked(format!("device {index}: {panic}"));
    }
}

/// Completions in order after which a device that finished a later slot
/// first counts as working in order again.
const OUT_OF_ORDER_KEPT: u32 = 64;

fn stuck_message(busy: Duration) -> String {
    format!("a slot was busy for {busy:?}, past submit_deadline")
}

/// Waits (up to `settle_timeout` in all) for every in-flight slot and every
/// slot whose `submit` failed, before the slots are dropped; leaks those
/// still busy. Returns whether any was leaked.
fn settle<D: Device>(
    device: &mut D,
    work: &mut Work<D>,
    config: &DeviceConfig,
    counters: &Counters,
) -> bool {
    let deadline = crate::wait_end(config.settle_timeout);
    let mut leaked = false;
    let slots: Vec<D::Slot> = work
        .in_flight
        .drain(..)
        .map(|flight| flight.slot)
        .chain(work.unsettled.drain(..))
        .collect();
    for mut slot in slots {
        let remaining = deadline.saturating_duration_since(Instant::now());
        let finished = matches!(
            catch_unwind(AssertUnwindSafe(|| device.wait(&mut slot, remaining))),
            Ok(Ok(true))
        );
        if finished {
            work.free.push(slot);
        } else {
            counters.leaked_slots.fetch_add(1, Ordering::Relaxed);
            leaked = true;
            std::mem::forget(slot);
        }
    }
    leaked
}

/// How big one batch may get.
#[derive(Clone, Copy)]
struct Limits {
    /// The device's capacity, in weight.
    capacity: usize,
    /// What a batch fills towards now (at most `capacity`).
    target: usize,
    /// The most units one batch takes.
    max_units: usize,
}

impl Limits {
    /// Whether `weight` more fits a batch holding `units` of `batch_weight`.
    /// An empty batch always takes its first unit: `unpack` refused any unit
    /// that could not fit a slot.
    fn fits(&self, units: usize, batch_weight: usize, weight: usize) -> bool {
        units == 0 || (units < self.max_units && batch_weight.saturating_add(weight) <= self.target)
    }

    fn full(&self, units: usize, batch_weight: usize, closed: bool) -> bool {
        closed || units >= self.max_units || batch_weight >= self.target
    }
}

/// A measuring window of the sizing tuner: weight completed over elapsed
/// time, and the share of that time with every slot busy.
struct SizeWindow {
    start: Instant,
    busy_at_start: u64,
    weight: u64,
    completions: u32,
    /// Completions whose batch was full against the target.
    full: u32,
    clean: bool,
}

/// A measuring window of the spreading tuner: the weighted mean time from
/// submit to done of submissions made when spreading could apply.
struct SpreadWindow {
    start: Instant,
    weight: f64,
    weighted_secs: f64,
    completions: u32,
    clean: bool,
}

/// The run-time tuners of one device (`Sizing::Tune`).
struct Tuning {
    config: TuneConfig,
    sizer: Option<tune::Climber>,
    spreader: Option<tune::Climber>,
    /// Bumped whenever a setting changes; work submitted under an older
    /// generation makes a window unclean.
    generation: u64,
    size: SizeWindow,
    spread: SpreadWindow,
    min_spread: usize,
    /// How long each tuner's windows have lately taken (seconds, smoothed),
    /// and since when it has been probing: a probe whose windows stop
    /// coming (the load changed) is abandoned after `PROBE_WINDOWS` of them.
    size_window_secs: f64,
    spread_window_secs: f64,
    size_probe_since: Option<Instant>,
    spread_probe_since: Option<Instant>,
}

/// A probe that has not finished within this many typical windows of its
/// tuner is abandoned (it needs eight: two of A and two of B, and after
/// each change of setting one with old work in it and one to settle).
const PROBE_WINDOWS: f64 = 30.0;

/// Every slot busy for at least this share of a window: the device was the
/// limit, so its rate says something about the target.
const BUSY_GATE: f64 = 0.95;

/// And at least this share of its batches full against the target: with
/// the fill rule a freed slot takes whatever has arrived, so a device on
/// one queue is busy at any steady load; full batches say that the target,
/// not the supply, bounded them.
const FULL_GATE: f64 = 0.75;

impl Tuning {
    fn new(index: usize, capacity: usize, config: &TuneConfig, busy: u64) -> Self {
        let floor = config.floor.unwrap_or(capacity / 16).max(1).min(capacity);
        let default = tune::Params::default();
        let params = tune::Params {
            dead_band: if config.dead_band.is_nan() { default.dead_band } else { config.dead_band.max(0.0) },
            dwell: config.dwell.max(tune::DWELL_LEAST),
            max_dwell: config.max_dwell.max(config.dwell).max(tune::DWELL_LEAST),
        };
        let sizer = tune::ladder(capacity, floor).map(|ladder| {
            let top = ladder.len() - 1;
            tune::Climber::new(2 * index, ladder, top, params)
        });
        let spreader = config
            .spread
            .then(|| tune::Climber::new(2 * index + 1, vec![0, 1], 0, params));
        let now = Instant::now();
        Self {
            config: config.clone(),
            sizer,
            spreader,
            generation: 0,
            size: SizeWindow { start: now, busy_at_start: busy, weight: 0, completions: 0, full: 0, clean: true },
            spread: SpreadWindow { start: now, weight: 0.0, weighted_secs: 0.0, completions: 0, clean: true },
            min_spread: config.min_spread.unwrap_or(floor).max(1),
            size_window_secs: config.window.as_secs_f64(),
            spread_window_secs: config.window.as_secs_f64(),
            size_probe_since: None,
            spread_probe_since: None,
        }
    }

    /// How long windows take, `secs` being the last. One window that spanned
    /// a lull counts for a few at most, so that it cannot stretch the limit
    /// on a probe to minutes; where submissions take so long that all
    /// windows are long, the figure gets there within a hold or two.
    fn window_secs(&self, before: f64, secs: f64) -> f64 {
        let most = 4.0 * before.max(self.config.window.as_secs_f64());
        0.8 * before + 0.2 * secs.min(most)
    }

    /// Called every pass of the loop: abandons a probe whose windows have
    /// stopped coming, so it cannot hold the node's lock. Returns whether a
    /// setting changed.
    fn tick(&mut self, lock: &tune::Lock, counters: &Counters) -> bool {
        let now = Instant::now();
        let mut changed = false;
        for (climber, since, secs, stats) in [
            (&mut self.sizer, &mut self.size_probe_since, self.size_window_secs, &counters.tuning),
            (&mut self.spreader, &mut self.spread_probe_since, self.spread_window_secs, &counters.spreading),
        ] {
            let Some(climber) = climber.as_mut() else { continue };
            if !climber.is_probing() {
                *since = None;
                continue;
            }
            let started = *since.get_or_insert(now);
            if now.duration_since(started).as_secs_f64() > PROBE_WINDOWS * secs {
                changed |= climber.abandon(lock);
                *since = None;
                *stats.lock() = Some(climber.stats().clone());
            }
        }
        if changed {
            self.generation += 1;
        }
        changed
    }

    fn target(&self, capacity: usize) -> usize {
        self.sizer.as_ref().map_or(capacity, tune::Climber::setting)
    }

    fn spreading(&self) -> bool {
        self.spreader.as_ref().is_some_and(|s| s.setting() == 1)
    }

    /// One submission finished. `busy` is the device's every-slot-busy time
    /// so far, in microseconds. Returns whether a setting changed.
    #[allow(clippy::too_many_arguments)]
    fn completed(
        &mut self,
        flight_generation: u64,
        weight: usize,
        submitted_at: Instant,
        eligible: bool,
        full: bool,
        busy: u64,
        lock: &tune::Lock,
        counters: &Counters,
    ) -> bool {
        let now = Instant::now();
        let mut changed = false;
        let clean = flight_generation == self.generation;
        if let Some(sizer) = self.sizer.as_mut() {
            let w = &mut self.size;
            w.weight += weight as u64;
            w.completions += 1;
            w.full += u32::from(full);
            w.clean &= clean;
            let secs = now.duration_since(w.start).as_secs_f64();
            let metric = if secs > 0.0 { w.weight as f64 / secs } else { 0.0 };
            let cut = sizer.should_cut(metric, w.completions);
            if cut
                || (w.completions >= self.config.window_completions
                    && now.duration_since(w.start) >= self.config.window)
            {
                let busy_share = if secs > 0.0 {
                    busy.saturating_sub(w.busy_at_start) as f64 / 1e6 / secs
                } else {
                    0.0
                };
                let full_share = f64::from(w.full) / f64::from(w.completions.max(1));
                let window = tune::Window {
                    metric,
                    counts: busy_share >= BUSY_GATE && full_share >= FULL_GATE,
                    clean: w.clean,
                    cut,
                };
                changed |= sizer.window(window, lock);
                // A window that counts means the device is saturated, so
                // spreading cannot apply: a spreading probe would get no
                // more windows and only hold the node's lock.
                if window.counts
                    && let Some(spreader) = self.spreader.as_mut()
                    && spreader.abandon(lock)
                {
                    changed = true;
                    *counters.spreading.lock() = Some(spreader.stats().clone());
                }
                *counters.tuning.lock() = Some(sizer.stats().clone());
                self.size_window_secs = self.window_secs(self.size_window_secs, secs);
                let w = &mut self.size;
                *w = SizeWindow { start: now, busy_at_start: busy, weight: 0, completions: 0, full: 0, clean: true };
            }
        }
        if let Some(spreader) = self.spreader.as_mut()
            && eligible
        {
            let w = &mut self.spread;
            let secs = now.duration_since(submitted_at).as_secs_f64();
            w.weight += weight as f64;
            w.weighted_secs += weight as f64 * secs;
            w.completions += 1;
            w.clean &= clean;
            if w.completions >= self.config.spread_window_completions
                && now.duration_since(w.start) >= self.config.window
            {
                let metric = if w.weighted_secs > 0.0 { w.weight / w.weighted_secs } else { 0.0 };
                let window = tune::Window { metric, counts: true, clean: w.clean, cut: false };
                changed |= spreader.window(window, lock);
                *counters.spreading.lock() = Some(spreader.stats().clone());
                let secs = now.duration_since(w.start).as_secs_f64();
                self.spread_window_secs = self.window_secs(self.spread_window_secs, secs);
                let w = &mut self.spread;
                *w = SpreadWindow { start: now, weight: 0.0, weighted_secs: 0.0, completions: 0, clean: true };
            }
        }
        if changed {
            self.generation += 1;
        }
        changed
    }
}

/// Says this device's limits are settled (registered, or it will never
/// start). Marks on drop too, so a factory that panics cannot hold the
/// others back.
struct Ready<'a, U> {
    shared: &'a Shared<U>,
    marked: bool,
}

impl<U> Ready<'_, U> {
    fn mark(&mut self) {
        if !std::mem::replace(&mut self.marked, true) {
            let _state = self.shared.state.lock();
            self.shared.ready.fetch_add(1, Ordering::AcqRel);
            self.shared.changed.notify_all();
        }
    }
}

impl<U> Drop for Ready<'_, U> {
    fn drop(&mut self) {
        self.mark();
    }
}

/// Waits until every device of the node has settled its limits, so a unit
/// is checked against the true smallest capacity whatever the start order.
/// Returns false if the pipeline aborts first.
fn wait_ready<U, I, O, E>(shared: &Shared<U>, node: &ExternalNode<I, O, E>, slice: Duration) -> bool
where
    I: Send + 'static,
    O: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    let mut state = shared.state.lock();
    while shared.ready.load(Ordering::Acquire) < shared.devices {
        if node.is_aborting() {
            return false;
        }
        shared.changed.wait_for(&mut state, slice);
    }
    true
}

/// The device loop. On failure, the units are still in `work` and
/// `work.blame` says which call failed.
#[allow(clippy::too_many_arguments)]
fn drive<D, E>(
    index: usize,
    device: &mut D,
    capacity: usize,
    work: &mut Work<D>,
    node: &ExternalNode<D::In, D::Out, E>,
    config: &DeviceConfig,
    shared: &Shared<D::Unit>,
    counters: &Counters,
    starting: BusyGuard,
) -> Exit<D::Error>
where
    D: Device,
    E: Debug + Display + Send + 'static,
{
    let max_units = device.max_units();
    let mut limits = Limits {
        capacity,
        target: capacity,
        max_units: max_units.unwrap_or(usize::MAX).max(1),
    };
    let mut tuning = match &config.sizing {
        Sizing::Fixed => None,
        Sizing::Tune(tune) => Some(Tuning::new(index, capacity, tune, 0)),
    };
    if let Some(tuning) = tuning.as_ref() {
        limits.target = tuning.target(capacity);
        *counters.tuning.lock() = tuning.sizer.as_ref().map(|s| s.stats().clone());
        *counters.spreading.lock() = tuning.spreader.as_ref().map(|s| s.stats().clone());
    }
    counters.target.store(limits.target, Ordering::Relaxed);
    // Unit lists are reused; this only sizes the first ones.
    let list_hint = limits.max_units.min(capacity).min(4096);
    // The batch being gathered: what it fills towards (the target, or a
    // share of the waiting work when spreading), and whether spreading
    // could apply to it.
    let mut batch_target = limits.target;
    let mut batch_eligible = false;
    // A spreading plan: the weight that was waiting when it began, still to
    // be submitted, and each batch's share. Every batch of a plan counts
    // for the spreading tuner, with the rule on or off, so both are
    // measured on the same work (the last share goes out with one slot
    // free, and would otherwise be left out of "on" only).
    let mut plan_left = 0usize;
    let mut plan_share = 0usize;
    let idle_wait = config.idle_wait.max(Duration::from_millis(1));
    let wait_slice = config.wait_slice.max(Duration::from_millis(1));
    match device.slots() {
        Ok(slots) if !slots.is_empty() => work.free = slots,
        Ok(_) => panic!("Device::slots returned no slots"),
        Err(error) => return Exit::Failed(Failure::Error(error)),
    }
    if !wait_ready(shared, node, wait_slice) {
        return Exit::Aborted;
    }
    drop(starting);
    let mut outputs: Vec<D::Out> = Vec::new();
    let acquire = || node.acquire_output();
    let mut input_open = true;
    let mut first_unit_at: Option<Instant> = None;
    let mut idle_since: Option<Instant> = None;
    let mut busy_since: Option<Instant> = None;
    // Held while a slot is in flight and the loop is not blocked sending, so
    // the budget deadlock watch counts a long kernel as computing.
    let mut computing: Option<BusyGuard> = None;
    // Above zero while slots are seen to finish before older ones: a wait on
    // the oldest is then kept short, or the others would stand finished.
    let mut out_of_order = 0u32;

    macro_rules! fail {
        ($error:expr) => {
            return Exit::Failed(Failure::Error($error))
        };
    }

    loop {
        if node.is_aborting() {
            return Exit::Aborted;
        }
        if let Some(tuning) = tuning.as_mut()
            && tuning.tick(&shared.tune_lock, counters)
        {
            limits.target = tuning.target(capacity);
            counters.target.store(limits.target, Ordering::Relaxed);
        }
        let stage = config.stage.unwrap_or(limits.target);

        // 1. Emit every finished slot. The oldest slot, polled and still
        //    busy past the deadline, fails the device.
        let mut index = 0;
        while index < work.in_flight.len() {
            work.blame = Blame::Flight(work.in_flight[index].id);
            let ready = match device.poll(&mut work.in_flight[index].slot) {
                Ok(ready) => ready,
                Err(error) => fail!(error),
            };
            if !ready {
                if index == 0
                    && let Some(limit) = config.submit_deadline
                    && work.front_since.elapsed() > limit
                {
                    return Exit::Failed(Failure::Stuck(work.front_since.elapsed()));
                }
                index += 1;
                continue;
            }
            let flight = &mut work.in_flight[index];
            let mut emit = Emit {
                buffer: &mut outputs,
                acquire: &acquire,
            };
            if let Err(error) = device.collect(&mut flight.slot, &flight.units, &mut emit) {
                outputs.clear();
                fail!(error);
            }
            work.blame = Blame::None;
            let mut flight = work.in_flight.remove(index).expect("index in range");
            if index == 0 {
                work.front_since = Instant::now();
                out_of_order = out_of_order.saturating_sub(1);
            } else {
                out_of_order = OUT_OF_ORDER_KEPT;
            }
            // The slot is done once collected: time sending its outputs is
            // not device time (for `busy_micros` and the tuner's gate).
            if let Some(since) = busy_since.take() {
                counters.busy_micros.fetch_add(micros(since), Ordering::Relaxed);
            }
            let sending = Instant::now();
            // Blocked on a full output is not computing: a deadlock there
            // must still be reported.
            computing = None;
            for output in outputs.drain(..) {
                if node.send(output).is_err() {
                    // The pipeline is failing elsewhere; this slot's units
                    // are gone with it.
                    work.free.push(flight.slot);
                    return Exit::OutputClosed;
                }
            }
            counters.send_micros.fetch_add(micros(sending), Ordering::Relaxed);
            let n = flight.units.len();
            counters.completed.fetch_add(n as u64, Ordering::Relaxed);
            counters.in_flight.fetch_sub(n, Ordering::Relaxed);
            flight.units.clear();
            flight.failures.clear();
            work.spare.push((flight.units, flight.failures));
            work.free.push(flight.slot);
            if !work.in_flight.is_empty() {
                computing.get_or_insert_with(|| node.busy());
            }
            if let Some(tuning) = tuning.as_mut()
                && tuning.completed(
                    flight.generation,
                    flight.weight,
                    flight.submitted_at,
                    flight.eligible,
                    flight.full,
                    counters.busy_micros.load(Ordering::Relaxed),
                    &shared.tune_lock,
                    counters,
                )
            {
                limits.target = tuning.target(capacity);
                counters.target.store(limits.target, Ordering::Relaxed);
            }
            if work.in_flight.is_empty() && input_open && idle_since.is_none() {
                idle_since = Some(Instant::now());
            }
        }
        work.blame = Blame::None;

        // 2. Fill. With a free slot: from the shared queue, then from the
        //    input, up to capacity. With every slot busy: stage ahead into
        //    the shared queue, up to `stage`.
        if !work.free.is_empty() {
            if work.batch.is_empty() {
                batch_target = limits.target;
                batch_eligible = false;
                if let Some(tuning) = tuning.as_ref().filter(|t| t.spreader.is_some()) {
                    // Spreading decides on what is waiting, so first move the
                    // input's waiting items into the shared queue (with the
                    // rule on and off alike, so both are measured the same).
                    let free = work.free.len();
                    let enough = free.saturating_mul(limits.target);
                    while input_open && shared.queued_weight.load(Ordering::Acquire) < enough {
                        match node.try_recv() {
                            Ok(item) => stage_item::<D, E>(work, node, shared, counters, &limits, item),
                            Err(TryRecvOutputError::Empty) => break,
                            Err(TryRecvOutputError::Closed) => input_open = false,
                            Err(TryRecvOutputError::TypeMismatch) => {
                                panic!("device node input type does not match its link")
                            }
                        }
                    }
                    let waiting = shared.queued_weight.load(Ordering::Acquire);
                    // Other devices may have taken part of the plan.
                    plan_left = plan_left.min(waiting);
                    if plan_left == 0 && free >= 2 && waiting > 0 && waiting < enough {
                        plan_left = waiting;
                        plan_share = waiting.div_ceil(free).max(tuning.min_spread).min(limits.target);
                    }
                    batch_eligible = plan_left > 0;
                    if batch_eligible && tuning.spreading() {
                        batch_target = plan_share;
                    }
                }
            }
            let limits = Limits { target: batch_target, ..limits };
            if let Some(since) = take_queued(work, shared, &limits) {
                first_unit_at = Some(first_unit_at.map_or(since, |at| at.min(since)));
            }
            while input_open
                && !limits.full(work.batch.len(), work.batch_weight, work.batch_closed)
            {
                match node.try_recv() {
                    Ok(item) => {
                        if idle_since.is_none() && work.in_flight.is_empty() {
                            idle_since = Some(Instant::now());
                        }
                        unpack_into_batch::<D>(work, shared, counters, &limits, item);
                    }
                    Err(TryRecvOutputError::Empty) => break,
                    Err(TryRecvOutputError::Closed) => input_open = false,
                    Err(TryRecvOutputError::TypeMismatch) => {
                        panic!("device node input type does not match its link")
                    }
                }
            }
            if !work.batch.is_empty() && first_unit_at.is_none() {
                first_unit_at = Some(Instant::now());
            }
            counters.pending.store(work.batch.len(), Ordering::Relaxed);
        } else if input_open && stage > 0 {
            while shared.queued_weight.load(Ordering::Acquire) < stage {
                match node.try_recv() {
                    Ok(item) => stage_item::<D, E>(work, node, shared, counters, &limits, item),
                    Err(TryRecvOutputError::Empty) => break,
                    Err(TryRecvOutputError::Closed) => {
                        input_open = false;
                        break;
                    }
                    Err(TryRecvOutputError::TypeMismatch) => {
                        panic!("device node input type does not match its link")
                    }
                }
            }
        }

        // 3. Submit when a slot is free and the batch is full, the input is
        //    closed, or it has lingered (at once with the default linger).
        let lingered = first_unit_at.is_some_and(|at| at.elapsed() >= config.linger);
        let batch_limits = Limits { target: batch_target, ..limits };
        let ready_to_submit = !work.batch.is_empty()
            && (batch_limits.full(work.batch.len(), work.batch_weight, work.batch_closed)
                || !input_open
                || lingered);
        if ready_to_submit && let Some(slot) = work.free.pop() {
            if work.free.is_empty() {
                // Every slot busy from here, `submit` included.
                busy_since = Some(Instant::now());
            }
            let submitted_at = Instant::now();
            // The slot sits in `unsettled` while `submit` runs, so an error
            // or a panic leaves it to be waited for before it is dropped.
            work.unsettled.push(slot);
            work.blame = Blame::Batch;
            let submitting = work.unsettled.last_mut().expect("just pushed");
            // A device may do its work inside `submit`: count it as
            // computing from here.
            computing.get_or_insert_with(|| node.busy());
            if let Err(error) = device.submit(submitting, &work.batch) {
                fail!(error);
            }
            work.blame = Blame::None;
            let slot = work.unsettled.pop().expect("just pushed");
            let (units, failures) = work
                .spare
                .pop()
                .unwrap_or_else(|| (Vec::with_capacity(list_hint), Vec::with_capacity(list_hint)));
            let units = std::mem::replace(&mut work.batch, units);
            let failures = std::mem::replace(&mut work.batch_failures, failures);
            let weight = std::mem::take(&mut work.batch_weight);
            let full = !batch_eligible && limits.full(units.len(), weight, work.batch_closed);
            work.batch_closed = false;
            first_unit_at = None;
            let n = units.len();
            counters.submissions.fetch_add(1, Ordering::Relaxed);
            counters.submitted.fetch_add(n as u64, Ordering::Relaxed);
            counters.submitted_weight.fetch_add(weight as u64, Ordering::Relaxed);
            counters.in_flight.fetch_add(n, Ordering::Relaxed);
            counters.pending.store(0, Ordering::Relaxed);
            let bucket = if weight >= limits.target {
                4
            } else {
                ((weight as u128 * 4) / limits.target as u128).min(3) as usize
            };
            counters.fill[bucket].fetch_add(1, Ordering::Relaxed);
            if let Some(since) = idle_since.take() {
                counters.idle_micros.fetch_add(micros(since), Ordering::Relaxed);
            }
            if work.in_flight.is_empty() {
                work.front_since = Instant::now();
            }
            work.in_flight.push_back(InFlight {
                id: work.next_id,
                slot,
                units,
                failures,
                weight,
                submitted_at,
                generation: tuning.as_ref().map_or(0, |t| t.generation),
                eligible: batch_eligible,
                full,
            });
            work.next_id += 1;
            if batch_eligible {
                plan_left = plan_left.saturating_sub(weight.max(1));
            }
            batch_target = limits.target;
            batch_eligible = false;
            continue;
        }

        // 4. Nothing more to do now: decide how to wait.
        if !input_open && work.batch.is_empty() && work.in_flight.is_empty() {
            idle_since = None;
            // Leave only when every other device is idle too or gone, so a
            // device failing during the final drain still has someone to
            // hand its units to. Decided under the lock a failing device
            // takes to hand units back.
            let mut state = shared.state.lock();
            loop {
                if !state.queue.is_empty() {
                    break;
                }
                if state.idle + 1 >= state.alive {
                    state.alive -= 1;
                    shared.changed.notify_all();
                    return Exit::Done;
                }
                if node.is_aborting() {
                    drop(state);
                    return Exit::Aborted;
                }
                state.idle += 1;
                shared.changed.wait_for(&mut state, idle_wait);
                state.idle -= 1;
            }
            continue;
        }
        if work.free.is_empty()
            && input_open
            && stage > 0
            && shared.queued_weight.load(Ordering::Acquire) < stage
        {
            // Every slot busy and staging wanted: wait on the input rather
            // than the device, so the next batch is unpacked while the
            // current ones run. Slots are polled again within 200 µs.
            match node.recv_timeout(wait_slice.min(Duration::from_micros(200))) {
                Ok(item) => stage_item::<D, E>(work, node, shared, counters, &limits, item),
                Err(RecvOutputError::Timeout) => {}
                Err(RecvOutputError::Closed) => input_open = false,
                Err(RecvOutputError::TypeMismatch) => {
                    panic!("device node input type does not match its link")
                }
            }
            continue;
        }
        if work.free.is_empty() || (!input_open && work.batch.is_empty()) {
            // Every slot busy (or only in-flight work left): block on the
            // oldest submission for a slice, then poll them all again.
            let mut slice = wait_slice;
            if out_of_order > 0 && work.in_flight.len() > 1 {
                slice = slice.min(Duration::from_micros(200));
            }
            if let Some(limit) = config.submit_deadline {
                slice = slice.min(
                    limit
                        .saturating_sub(work.front_since.elapsed())
                        .max(Duration::from_millis(1)),
                );
            }
            let started = Instant::now();
            let flight = work.in_flight.front_mut().expect("busy slots are in flight");
            work.blame = Blame::Flight(flight.id);
            if let Err(error) = device.wait(&mut flight.slot, slice) {
                fail!(error);
            }
            work.blame = Blame::None;
            counters.waits.fetch_add(1, Ordering::Relaxed);
            counters.wait_micros.fetch_add(micros(started), Ordering::Relaxed);
            continue;
        }
        if input_open {
            // A slot is free. Wait for input, but not past the linger
            // deadline, and poll in-flight work at least every 200 µs.
            let mut timeout = idle_wait;
            if let Some(at) = first_unit_at {
                timeout = timeout.min(config.linger.saturating_sub(at.elapsed()));
            }
            if !work.in_flight.is_empty() {
                timeout = timeout.min(Duration::from_micros(200));
            }
            if shared.queued.load(Ordering::Acquire) > 0 || timeout.is_zero() {
                continue;
            }
            match node.recv_timeout(timeout) {
                Ok(item) => {
                    if idle_since.is_none() && work.in_flight.is_empty() {
                        idle_since = Some(Instant::now());
                    }
                    if work.batch.is_empty() && tuning.as_ref().is_some_and(|t| t.spreader.is_some()) {
                        // Spreading decides on everything waiting when a
                        // batch starts: queue it, and decide on the next pass.
                        stage_item::<D, E>(work, node, shared, counters, &limits, item);
                        continue;
                    }
                    unpack_into_batch::<D>(work, shared, counters, &limits, item);
                    if !work.batch.is_empty() && first_unit_at.is_none() {
                        first_unit_at = Some(Instant::now());
                    }
                }
                Err(RecvOutputError::Timeout) => {}
                Err(RecvOutputError::Closed) => input_open = false,
                Err(RecvOutputError::TypeMismatch) => {
                    panic!("device node input type does not match its link")
                }
            }
        }
    }
}

/// Moves queued units into the batch while they fit. Returns when the queue
/// became non-empty, if it took any: units that waited there have been
/// lingering since then.
fn take_queued<D: Device>(
    work: &mut Work<D>,
    shared: &Shared<D::Unit>,
    limits: &Limits,
) -> Option<Instant> {
    if limits.full(work.batch.len(), work.batch_weight, work.batch_closed)
        || shared.queued.load(Ordering::Acquire) == 0
    {
        return None;
    }
    let mut state = shared.state.lock();
    let since = state.since;
    let before = work.batch.len();
    let mut taken = 0;
    while let Some(front) = state.queue.front() {
        let weight = D::weight(&front.unit);
        if weight > limits.capacity {
            // Unpacked before this smaller device registered its capacity.
            drop(state);
            work.blame = Blame::Unpack;
            panic!(
                "a unit of weight {weight} cannot fit this device's capacity {}: \
                 every unit must fit the smallest device of a node",
                limits.capacity
            );
        }
        if !limits.fits(work.batch.len(), work.batch_weight, weight) {
            work.batch_closed = true;
            break;
        }
        let held = state.queue.pop_front().expect("front exists");
        work.batch.push(held.unit);
        work.batch_failures.push(held.failures);
        work.batch_weight += weight;
        taken += weight;
        shared.queued.fetch_sub(1, Ordering::Release);
        if limits.full(work.batch.len(), work.batch_weight, false) {
            break;
        }
    }
    shared.queued_weight.fetch_sub(taken, Ordering::Release);
    if state.queue.is_empty() {
        state.since = None;
    }
    if work.batch.len() > before { since } else { None }
}

/// Unpacks one input outside any lock, and checks every unit fits a slot.
/// A panic (in `unpack` or from a unit that cannot fit) leaves `blame` at
/// `Unpack`, which fails the run.
fn unpack<D: Device>(
    work: &mut Work<D>,
    shared: &Shared<D::Unit>,
    counters: &Counters,
    limits: &Limits,
    item: D::In,
) {
    work.blame = Blame::Unpack;
    work.scratch.clear();
    D::unpack(item, &mut Units {
        buffer: &mut work.scratch,
    });
    let capacity = shared.min_capacity.load(Ordering::Acquire).min(limits.capacity);
    for unit in &work.scratch {
        let weight = D::weight(unit);
        if weight > capacity {
            panic!("a unit of weight {weight} cannot fit a slot of capacity {capacity}");
        }
        if weight == 0 {
            panic!("a unit of weight 0 would let a batch grow without bound: give it weight 1");
        }
    }
    work.blame = Blame::None;
    counters.received.fetch_add(1, Ordering::Relaxed);
}

/// Unpacks one input into the batch while its units fit; the rest go to the
/// shared queue, where any device can take them.
fn unpack_into_batch<D: Device>(
    work: &mut Work<D>,
    shared: &Shared<D::Unit>,
    counters: &Counters,
    limits: &Limits,
    item: D::In,
) {
    unpack::<D>(work, shared, counters, limits, item);
    let mut units = work.batch.len();
    let mut weight = work.batch_weight;
    let mut take = 0;
    if !work.batch_closed {
        for unit in &work.scratch {
            let w = D::weight(unit);
            if !limits.fits(units, weight, w) {
                work.batch_closed = true;
                break;
            }
            units += 1;
            weight += w;
            take += 1;
        }
    }
    work.batch.extend(work.scratch.drain(..take));
    work.batch_failures.resize(work.batch.len(), 0);
    work.batch_weight = weight;
    shared.push_back(work.scratch.drain(..).map(|unit| Held { unit, failures: 0 }));
}

/// Unpacks one input straight into the shared queue (staging).
fn stage_item<D: Device, E: Debug + Display + Send + 'static>(
    work: &mut Work<D>,
    node: &ExternalNode<D::In, D::Out, E>,
    shared: &Shared<D::Unit>,
    counters: &Counters,
    limits: &Limits,
    item: D::In,
) {
    // A slow `unpack` with nothing in flight is still computing.
    let _computing = node.busy();
    unpack::<D>(work, shared, counters, limits, item);
    shared.push_back(work.scratch.drain(..).map(|unit| Held { unit, failures: 0 }));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_window_with_work_from_an_earlier_setting_does_not_count() {
        // Saturated, full batches, but submitted under generation 0 while the
        // tuner is at 1: the window is unclean and must not be held.
        let config = TuneConfig { window: Duration::ZERO, window_completions: 4, ..TuneConfig::default() };
        let counters = Counters::default();
        let lock = tune::Lock::default();
        let mut tuning = Tuning::new(0, 256, &config, 0);
        tuning.generation = 1;
        let start = Instant::now();
        std::thread::sleep(Duration::from_millis(2));
        let busy = start.elapsed().as_micros() as u64 + 1_000;
        for _ in 0..4 {
            tuning.completed(0, 256, start, false, true, busy, &lock, &counters);
        }
        assert_eq!(tuning.sizer.as_ref().unwrap().stats().last_metric, 0.0, "an unclean window was held");
        // The same window, clean, is held.
        let start = Instant::now();
        std::thread::sleep(Duration::from_millis(2));
        let busy = busy + start.elapsed().as_micros() as u64 + 1_000;
        for _ in 0..4 {
            tuning.completed(1, 256, start, false, true, busy, &lock, &counters);
        }
        assert!(tuning.sizer.as_ref().unwrap().stats().last_metric > 0.0, "a clean window was not held");
    }

    #[test]
    fn a_busy_device_whose_batches_are_not_full_never_probes() {
        // Every slot busy all the time, as under a steady trickle on one
        // queue. While supply bounds the batches the windows do not count;
        // once the target does, they do.
        let config = TuneConfig { window: Duration::ZERO, window_completions: 8, dwell: 1, ..TuneConfig::default() };
        let probes_with = |full_of_eight: usize, windows: usize| {
            let counters = Counters::default();
            let lock = tune::Lock::default();
            let mut tuning = Tuning::new(0, 256, &config, 0);
            let mut busy = 0;
            for _ in 0..windows {
                if tuning.sizer.as_ref().unwrap().stats().probes > 0 {
                    break;
                }
                // Windows of one length: slept ones differ on a crowded
                // machine, which reads as noise.
                tuning.size.start = Instant::now() - Duration::from_millis(100);
                // Never less than the window's length.
                busy += 3_600_000_000;
                for n in 0..8 {
                    let full = n < full_of_eight;
                    let weight = if full { 256 } else { 200 };
                    let generation = tuning.generation;
                    tuning.completed(generation, weight, Instant::now(), false, full, busy, &lock, &counters);
                }
            }
            tuning.sizer.as_ref().unwrap().stats().probes
        };
        assert_eq!(probes_with(0, 40), 0);
        assert_eq!(probes_with(5, 40), 0, "five of eight full");
        assert!(probes_with(6, 5_000) >= 1, "six of eight full");
    }

    #[test]
    fn a_spreading_probe_ends_when_the_device_saturates() {
        // A spreading probe, then full batches with every slot busy: the
        // size window counts, so spreading cannot apply and the probe ends
        // at once, freeing the lock for the sizers.
        let config = TuneConfig {
            spread: true,
            dwell: 1,
            window: Duration::ZERO,
            window_completions: 4,
            ..TuneConfig::default()
        };
        let counters = Counters::default();
        let lock = tune::Lock::default();
        let mut tuning = Tuning::new(0, 256, &config, 0);
        let steady = tune::Window { metric: 1.0, counts: true, clean: true, cut: false };
        (0..tune::DWELL_LEAST).for_each(|_| {
            tuning.spreader.as_mut().unwrap().window(steady, &lock);
        });
        assert!(tuning.spreader.as_ref().unwrap().is_probing());
        let generation = tuning.generation;
        let start = Instant::now();
        std::thread::sleep(Duration::from_millis(2));
        let busy = start.elapsed().as_micros() as u64 + 1_000;
        for _ in 0..4 {
            tuning.completed(generation, 256, start, false, true, busy, &lock, &counters);
        }
        assert!(!tuning.spreader.as_ref().unwrap().is_probing());
        assert!(!lock.held_by_other(99), "the lock was freed");
    }

    #[test]
    fn a_probe_whose_windows_stop_coming_is_abandoned() {
        // A spreading probe, then the load saturates: no eligible window
        // closes again. `tick` must end the probe and free the lock.
        let config = TuneConfig {
            spread: true,
            dwell: 1,
            ..TuneConfig::default()
        };
        let counters = Counters::default();
        let lock = tune::Lock::default();
        let mut tuning = Tuning::new(0, 256, &config, 0);
        let spreader = tuning.spreader.as_mut().unwrap();
        let steady = tune::Window { metric: 1.0, counts: true, clean: true, cut: false };
        (0..tune::DWELL_LEAST).for_each(|_| {
            spreader.window(steady, &lock);
        });
        assert!(spreader.is_probing());
        tuning.spread_window_secs = 0.001;
        assert!(!tuning.tick(&lock, &counters));
        std::thread::sleep(Duration::from_millis(50));
        tuning.tick(&lock, &counters);
        assert!(!tuning.spreader.as_ref().unwrap().is_probing());
        assert!(lock.take(99), "the lock was freed");
    }

    #[test]
    fn tuner_settings_that_would_switch_it_off_are_raised() {
        let params = |change: fn(&mut TuneConfig)| {
            let mut config = TuneConfig::default();
            change(&mut config);
            let tuning = Tuning::new(0, 256, &config, 0);
            tuning.sizer.unwrap().params()
        };
        assert_eq!(params(|c| c.dwell = 1).dwell, 3);
        assert_eq!(params(|c| (c.dwell, c.max_dwell) = (0, 0)).max_dwell, 3);
        assert_eq!(params(|c| (c.dwell, c.max_dwell) = (20, 5)).max_dwell, 20);
        assert_eq!(params(|c| c.dead_band = f64::NAN).dead_band, 0.05);
        assert_eq!(params(|c| c.dead_band = -1.0).dead_band, 0.0);
    }

    #[test]
    fn a_window_that_spanned_a_lull_does_not_stretch_the_limit_on_probes() {
        let mut tuning = Tuning::new(0, 256, &TuneConfig::default(), 0);
        let before = tuning.size_window_secs;
        assert_eq!(before, 0.5);
        assert!(tuning.window_secs(before, 3_600.0) <= 2.0 * before);
        // Where every window takes ten seconds, that is what they take.
        for _ in 0..16 {
            tuning.size_window_secs = tuning.window_secs(tuning.size_window_secs, 10.0);
        }
        assert!(tuning.size_window_secs > 7.0, "{}", tuning.size_window_secs);
    }
}
