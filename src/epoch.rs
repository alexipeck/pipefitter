//! Epoch tags, stoppers and ordered release.
//!
//! An epoch is a group of items that travel through the graph together (one
//! simulation tick, for example). Items carry a [`Tag`] `{ epoch, seq }`. The
//! source closes an epoch with [`EpochSender::close_epoch`], the "stopper".
//!
//! Stoppers are counters, not messages: links are MPMC and a fork is one link
//! shared by several nodes, so an in-band stopper would only reach one worker
//! of one branch. Every link keeps, per epoch, one signed counter
//!
//! ```text
//! counter = (items sent and not yet finished by a consumer) - (producer closes)
//! ```
//!
//! A producer adds one before it sends an item; a consumer subtracts one after
//! `process` returns (after its own outputs were counted on the next link); a
//! producer subtracts one when it closes the epoch. The epoch is complete on the
//! link when the counter reaches `-producers`. The thread that makes that step
//! closes the epoch on the consuming nodes' output links, so the stopper moves
//! downstream only after every worker finished every item of the epoch,
//! whatever the worker count or scaling. Only the pipeline output receives an
//! in-band end-of-epoch marker, placed behind the epoch's last item.

use super::*;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::AtomicI64;

/// The identity of an item in epoch mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Tag {
    /// The epoch the item belongs to. An [`EpochSender`] starts at epoch 0
    /// and moves to the next each time it closes one; a node's outputs keep
    /// the epoch of the input they were made from.
    pub epoch: u64,
    /// The item's place within its epoch. An [`EpochSender`] numbers what it
    /// sends 0, 1, 2, ... in each epoch (or uses the number given to
    /// `send_with_seq`). A node's outputs get numbers worked out from their
    /// input's, which keep the inputs' order but need not be consecutive, so
    /// a `seq` at the output is not in general the one the source gave.
    /// With several epoch senders, items with equal `seq` are ordered by
    /// sender, in the order the senders were taken with
    /// `Pipefitter::epoch_sender()`.
    pub seq: u64,
}

/// A tagged payload. The tag lives in the same allocation as the value, so a
/// tagged item costs no allocation beyond an untagged one.
pub(crate) struct Tagged<T> {
    pub(crate) tag: Tag,
    /// Rank of the producer on the link the item travels on.
    pub(crate) src: u32,
    pub(crate) value: T,
}

/// End-of-epoch marker, sent only on the pipeline output link.
pub(crate) struct EpochMarker {
    pub(crate) epoch: u64,
    /// The epoch's data, handed to the receiver with its end.
    #[cfg(feature = "epoch-data")]
    pub(crate) data: Option<crate::epoch_data::EpochValue>,
}

pub(crate) type ItemMeta = Option<(Tag, u32)>;

/// Splits a link message into its value and its tag (if any).
#[inline]
pub(crate) fn unpack<T: 'static>(message: Message) -> std::result::Result<(T, ItemMeta), Message> {
    match message.downcast::<T>() {
        Ok(value) => Ok((value, None)),
        Err(message) => message
            .downcast::<Tagged<T>>()
            .map(|tagged| (tagged.value, Some((tagged.tag, tagged.src)))),
    }
}

/// The value of a link message, tagged or not.
#[inline]
pub(crate) fn peek<T: 'static>(message: &Message) -> Option<&T> {
    message
        .downcast_ref::<T>()
        .or_else(|| message.downcast_ref::<Tagged<T>>().map(|tagged| &tagged.value))
}

#[inline]
pub(crate) fn is_marker(message: &Message) -> bool {
    message.is::<EpochMarker>()
}

fn read_meta<T: Send + 'static>(message: &Message) -> ItemMeta {
    message
        .downcast_ref::<Tagged<T>>()
        .map(|tagged| (tagged.tag, tagged.src))
}

fn write_meta<T: Send + 'static>(message: &mut Message, tag: Tag, src: u32) {
    if let Some(tagged) = message.downcast_mut::<Tagged<T>>() {
        tagged.tag = tag;
        tagged.src = src;
    }
}

/// Typed access to the tag of a type-erased message (for nodes such as the
/// weighted branch that forward messages without knowing their type).
#[derive(Clone, Copy)]
pub(crate) struct TagAccess {
    pub(crate) read: fn(&Message) -> ItemMeta,
    pub(crate) write: fn(&mut Message, Tag, u32),
}

impl TagAccess {
    pub(crate) fn of<T: Send + 'static>() -> Self {
        Self {
            read: read_meta::<T>,
            write: write_meta::<T>,
        }
    }
}

/// Deterministic sequence number for the `k`-th output of an input with
/// sequence `seq` that arrived from producer `src` on a link with
/// `in_producers` producers. Order-preserving: outputs sort by
/// `(input seq, k, src)`. `None` on overflow.
#[inline]
pub(crate) fn derive_seq(seq: u64, k: u64, fanout: u64, in_producers: u64, src: u32) -> Option<u64> {
    let base = if fanout <= 1 {
        seq
    } else {
        seq.checked_mul(fanout)?.checked_add(k)?
    };
    if in_producers <= 1 {
        Some(base)
    } else {
        base.checked_mul(in_producers)?.checked_add(src as u64)
    }
}

#[repr(align(128))]
struct Slot(AtomicI64);

/// The largest epoch window. Every link keeps a counter for each epoch of it.
pub(crate) const WINDOW_MOST: usize = 1 << 20;

/// Per-link, per-epoch counters (a ring of `window` slots).
pub(crate) struct LinkLedger {
    slots: Box<[Slot]>,
    mask: usize,
    producers: i64,
    count_items: bool,
}

impl LinkLedger {
    fn new(window: usize, producers: usize, count_items: bool) -> Self {
        Self {
            slots: (0..window).map(|_| Slot(AtomicI64::new(0))).collect(),
            mask: window - 1,
            producers: producers as i64,
            count_items,
        }
    }

    #[inline]
    fn slot(&self, epoch: u64) -> &AtomicI64 {
        &self.slots[(epoch as usize) & self.mask].0
    }

    /// Called by a producer before it sends an item of `epoch`.
    #[inline]
    pub(crate) fn add_item(&self, epoch: u64) {
        if self.count_items {
            self.slot(epoch).fetch_add(1, Ordering::Relaxed);
        }
    }

    /// One item finished or one producer closed. Returns true when this step
    /// completed the epoch on the link.
    #[inline]
    fn sub(&self, epoch: u64) -> bool {
        let slot = self.slot(epoch);
        let now = slot.fetch_sub(1, Ordering::AcqRel) - 1;
        if now == -self.producers {
            slot.store(0, Ordering::Relaxed);
            true
        } else {
            false
        }
    }
}

/// Work a buffering node (ordered state, epoch join, zip) does when an epoch
/// is complete on its input link.
pub(crate) trait EpochHook: Send + Sync {
    fn release(&self, epoch: u64, rt: &EpochRuntime);
    /// Drops the hook's output senders (shutdown).
    fn unbind(&self);
    /// Gives a node that holds items back a meter for their bytes.
    fn set_hold_meter(&self, _meter: Arc<HoldMeter>) {}
}

/// How many released epochs the size estimate looks back over.
const HOLD_HISTORY: usize = 8;

/// Bytes a buffering node or the epoch receiver holds back to put in order,
/// weighed with the weight function of the link they came in on. These items
/// have left their link, so its budget no longer counts them; the meter lets
/// the source count them before it opens another epoch.
/// Bytes held back across the whole pipeline.
#[derive(Default)]
pub(crate) struct HoldTotal {
    held: AtomicU64,
    peak: AtomicU64,
}

pub(crate) struct HoldMeter {
    weigh: crate::weight::WeighFn,
    total: Arc<HoldTotal>,
    budget: Option<Budget>,
    held: AtomicU64,
    /// The largest epoch released in the last `HOLD_HISTORY`, in bytes.
    estimate: AtomicU64,
    /// Whether an epoch was released yet (until then the estimate is unknown).
    measured: AtomicBool,
    /// Whether anything holds items back through this meter yet. The output
    /// meter becomes active when an epoch receiver is made; until then the
    /// output is read some other way and nothing is held there.
    active: AtomicBool,
    state: Mutex<HoldState>,
}

struct HoldState {
    per_epoch: BTreeMap<u64, u64>,
    recent: [u64; HOLD_HISTORY],
    next: usize,
}

impl HoldMeter {
    pub(crate) fn new(weigh: crate::weight::WeighFn, budget: Option<Budget>, total: Arc<HoldTotal>) -> Self {
        Self {
            weigh,
            total,
            budget,
            held: AtomicU64::new(0),
            estimate: AtomicU64::new(0),
            measured: AtomicBool::new(false),
            active: AtomicBool::new(true),
            state: Mutex::new(HoldState {
                per_epoch: BTreeMap::new(),
                recent: [0; HOLD_HISTORY],
                next: 0,
            }),
        }
    }

    pub(crate) fn set_active(&self, active: bool) {
        self.active.store(active, Ordering::Release);
    }

    pub(crate) fn weigh(&self, message: &Message) -> u64 {
        (self.weigh)(message)
    }

    /// An item of `epoch` weighing `bytes` is held back.
    pub(crate) fn hold(&self, epoch: u64, bytes: u64) {
        *self.state.lock().per_epoch.entry(epoch).or_default() += bytes;
        self.held.fetch_add(bytes, Ordering::AcqRel);
        let total = self.total.held.fetch_add(bytes, Ordering::AcqRel) + bytes;
        self.total.peak.fetch_max(total, Ordering::AcqRel);
    }

    /// `epoch` is released in order: records its size for the estimate and
    /// returns it. With `unhold`, its bytes stop counting now; otherwise the
    /// caller calls `unhold` when it hands them on.
    pub(crate) fn release_epoch(&self, epoch: u64, unhold: bool) -> u64 {
        let bytes = {
            let mut state = self.state.lock();
            let bytes = state.per_epoch.remove(&epoch).unwrap_or(0);
            let next = state.next;
            state.recent[next] = bytes;
            state.next = (next + 1) % HOLD_HISTORY;
            let estimate = state.recent.iter().copied().max().unwrap_or(0);
            self.estimate.store(estimate, Ordering::Release);
            bytes
        };
        self.measured.store(true, Ordering::Release);
        if unhold {
            self.unhold(bytes);
        }
        bytes
    }

    /// Forgets everything held: the holder is gone.
    pub(crate) fn release_all(&self) {
        let bytes: u64 = std::mem::take(&mut self.state.lock().per_epoch).values().sum();
        self.unhold(bytes);
    }

    pub(crate) fn unhold(&self, bytes: u64) {
        self.held.fetch_sub(bytes, Ordering::AcqRel);
        self.total.held.fetch_sub(bytes, Ordering::AcqRel);
    }

    pub(crate) fn held(&self) -> u64 {
        self.held.load(Ordering::Acquire)
    }

}

/// The meters whose items came in on links charged to one budget.
struct HoldGroup {
    budget: Budget,
    meters: Vec<Arc<HoldMeter>>,
}

impl HoldGroup {
    /// Whether one more epoch fits: what the budget holds now, plus what is
    /// held back, plus one more epoch of the size seen lately, and the epochs
    /// already open plus this one at that size. Unknown until a first epoch
    /// has been released.
    fn has_room_for_epoch(&self, open: usize) -> bool {
        let mut held = 0u64;
        let mut estimate = 0u64;
        for meter in &self.meters {
            if !meter.active.load(Ordering::Acquire) {
                continue;
            }
            if !meter.measured.load(Ordering::Acquire) {
                return false;
            }
            held = held.saturating_add(meter.held());
            estimate = estimate.saturating_add(meter.estimate.load(Ordering::Acquire));
        }
        let capacity = self.budget.capacity();
        self.budget
            .charged()
            .saturating_add(held)
            .saturating_add(estimate)
            <= capacity
            && estimate.saturating_mul(open as u64 + 1) <= capacity
    }
}

pub(crate) struct LinkEpoch {
    pub(crate) ledger: LinkLedger,
    consumers: Vec<usize>,
}

pub(crate) struct NodeEpoch {
    outputs: Vec<usize>,
    hook: Option<Arc<dyn EpochHook>>,
}

/// Graph-wide epoch state, shared by the source, the workers and the hooks.
pub(crate) struct EpochRuntime {
    pub(crate) links: Vec<LinkEpoch>,
    nodes: Vec<NodeEpoch>,
    pub(crate) input_link: usize,
    output_link: usize,
    marker: Mutex<Option<LinkSender>>,
    window: Box<[AtomicU64]>,
    window_mask: usize,
    /// At most this many epochs open at once (`epoch_window`).
    window_limit: usize,
    open: AtomicUsize,
    /// Held-back bytes per budget, checked before a new epoch opens.
    hold_groups: Vec<HoldGroup>,
    hold_total: Arc<HoldTotal>,
    pub(crate) output_meter: Option<Arc<HoldMeter>>,
    abort: Arc<AtomicBool>,
    shutdown: Arc<AtomicBool>,
    /// Epoch senders handed out, and how many there may be.
    senders_taken: AtomicUsize,
    sources: usize,
    progress: Mutex<SourceProgress>,
    /// Set once the epochs left open by the sources have been closed. Held
    /// while that is done.
    input_finished: Mutex<bool>,
    #[cfg(feature = "epoch-data")]
    pub(crate) data: crate::epoch_data::DataRing,
}

/// How far each epoch source has got.
struct SourceProgress {
    /// By source: the epoch it closes next.
    at: Vec<u64>,
    /// By source: whether its sender was dropped.
    gone: Vec<bool>,
    /// Epochs below this one have been opened.
    opened: u64,
    /// Epochs that ended without every source having closed them.
    cut_short: BTreeSet<u64>,
}

pub(crate) struct EpochLinkSpec {
    pub(crate) producers: usize,
    pub(crate) consumers: Vec<usize>,
}

impl EpochRuntime {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        window: usize,
        links: Vec<EpochLinkSpec>,
        node_outputs: Vec<Vec<usize>>,
        hooks: Vec<Option<Arc<dyn EpochHook>>>,
        input_link: usize,
        output_link: usize,
        marker: LinkSender,
        abort: Arc<AtomicBool>,
        shutdown: Arc<AtomicBool>,
        meters: Vec<Arc<HoldMeter>>,
        output_meter: Option<Arc<HoldMeter>>,
        hold_total: Arc<HoldTotal>,
    ) -> Self {
        let window_limit = window.clamp(1, WINDOW_MOST);
        // The ring of epoch slots is a power of two at least the window.
        let window = window_limit.max(2).next_power_of_two();
        let mut hold_groups: Vec<HoldGroup> = Vec::new();
        for meter in &meters {
            let Some(budget) = &meter.budget else { continue };
            match hold_groups.iter_mut().find(|group| group.budget.same_as(budget)) {
                Some(group) => group.meters.push(Arc::clone(meter)),
                None => hold_groups.push(HoldGroup {
                    budget: budget.clone(),
                    meters: vec![Arc::clone(meter)],
                }),
            }
        }
        // Nothing in the graph writes to the input link: its producers are
        // the epoch senders.
        let sources = links.get(input_link).map_or(1, |spec| spec.producers.max(1));
        Self {
            links: links
                .into_iter()
                .enumerate()
                .map(|(index, spec)| LinkEpoch {
                    ledger: LinkLedger::new(window, spec.producers, index != output_link),
                    consumers: spec.consumers,
                })
                .collect(),
            nodes: node_outputs
                .into_iter()
                .zip(hooks)
                .map(|(outputs, hook)| NodeEpoch { outputs, hook })
                .collect(),
            input_link,
            output_link,
            marker: Mutex::new(Some(marker)),
            window: (0..window).map(|_| AtomicU64::new(0)).collect(),
            window_mask: window - 1,
            window_limit,
            open: AtomicUsize::new(0),
            hold_groups,
            hold_total,
            output_meter,
            abort,
            shutdown,
            senders_taken: AtomicUsize::new(0),
            sources,
            progress: Mutex::new(SourceProgress {
                at: vec![0; sources],
                gone: vec![false; sources],
                opened: 0,
                cut_short: BTreeSet::new(),
            }),
            input_finished: Mutex::new(false),
            #[cfg(feature = "epoch-data")]
            data: crate::epoch_data::DataRing::new(window),
        }
    }

    #[inline]
    pub(crate) fn add_item(&self, link: usize, epoch: u64) {
        self.links[link].ledger.add_item(epoch);
    }

    /// A consumer finished an item of `epoch` taken from `link`.
    #[inline]
    pub(crate) fn finish(&self, link: usize, epoch: u64) {
        if self.links[link].ledger.sub(epoch) {
            self.link_done(link, epoch);
        }
    }

    /// A producer closed `epoch` on `link`.
    #[inline]
    pub(crate) fn close(&self, link: usize, epoch: u64) {
        self.finish(link, epoch);
    }

    fn link_done(&self, link: usize, epoch: u64) {
        if link == self.output_link {
            if let Some(sender) = self.marker.lock().as_ref() {
                let _ = sender.send(Message::new(EpochMarker {
                    epoch,
                    #[cfg(feature = "epoch-data")]
                    data: self.data.take(epoch),
                }));
            }
            self.window[(epoch as usize) & self.window_mask].store(0, Ordering::Release);
            self.open.fetch_sub(1, Ordering::AcqRel);
        }
        for &consumer in &self.links[link].consumers {
            self.node_input_done(consumer, epoch);
        }
    }

    fn node_input_done(&self, node: usize, epoch: u64) {
        match &self.nodes[node].hook {
            Some(hook) => hook.release(epoch, self),
            None => self.close_outputs(node, epoch),
        }
    }

    /// Closes `epoch` on every output link of `node`.
    pub(crate) fn close_outputs(&self, node: usize, epoch: u64) {
        for &link in &self.nodes[node].outputs {
            self.close(link, epoch);
        }
    }

    /// Reserves the ring slot of `epoch` for the source. Waits while
    /// `epoch_window` epochs are open, or while the items held back to be put
    /// in order would not leave room in their budget for one more epoch (the
    /// oldest epoch always opens). Fails on abort or shutdown.
    fn acquire(&self, epoch: u64) -> std::result::Result<(), ()> {
        let slot = &self.window[(epoch as usize) & self.window_mask];
        let owner = epoch.wrapping_add(1);
        let mut spins = 0u32;
        loop {
            match slot.load(Ordering::Acquire) {
                current if current == owner => return Ok(()),
                0 if self.may_open() => {
                    match slot.compare_exchange(0, owner, Ordering::AcqRel, Ordering::Acquire) {
                        Ok(_) => {
                            self.open.fetch_add(1, Ordering::AcqRel);
                            self.opened(epoch);
                            return Ok(());
                        }
                        Err(current) if current == owner => return Ok(()),
                        Err(_) => {}
                    }
                }
                _ => {}
            }
            if self.abort.load(Ordering::Acquire) || self.shutdown.load(Ordering::Acquire) {
                return Err(());
            }
            spins = spins.saturating_add(1);
            if spins < 64 {
                std::hint::spin_loop();
            } else if spins < 128 {
                thread::yield_now();
            } else {
                thread::sleep(Duration::from_micros(50));
            }
        }
    }

    /// `epoch` was opened: closes it for the sources that have left.
    fn opened(&self, epoch: u64) {
        let gone = {
            let mut progress = self.progress.lock();
            progress.opened = progress.opened.max(epoch + 1);
            let SourceProgress { at, gone, .. } = &mut *progress;
            let mut count = 0;
            for (at, _) in at.iter_mut().zip(gone.iter()).filter(|(_, gone)| **gone) {
                *at = epoch + 1;
                count += 1;
            }
            count
        };
        for _ in 0..gone {
            self.close(self.input_link, epoch);
        }
    }

    /// Source `src` closed `epoch`.
    fn close_source(&self, src: u32, epoch: u64) {
        self.progress.lock().at[src as usize] = epoch + 1;
        self.close(self.input_link, epoch);
    }

    /// The sender of source `src` was dropped: the epochs that are open need
    /// not wait for it, nor do those opened later. `unfinished`: it had sent
    /// items of its open epoch.
    fn source_left(&self, src: u32, unfinished: bool) {
        let open = {
            let mut progress = self.progress.lock();
            let at = progress.at[src as usize];
            let opened = progress.opened.max(at);
            progress.gone[src as usize] = true;
            progress.at[src as usize] = opened;
            if unfinished {
                progress.cut_short.insert(at);
            }
            at..opened
        };
        for epoch in open {
            self.close(self.input_link, epoch);
        }
    }

    /// The pipeline was shut down and nothing more can be sent into it:
    /// closes the epochs that are still open, so that what was sent in them
    /// is delivered. Returns once that is done, whichever thread does it.
    pub(crate) fn finish_input(&self) {
        let mut finished = self.input_finished.lock();
        if std::mem::replace(&mut *finished, true) {
            return;
        }
        let mut open = Vec::new();
        {
            let mut progress = self.progress.lock();
            let SourceProgress { at, opened, cut_short, .. } = &mut *progress;
            for at in at.iter_mut() {
                open.extend(*at..*opened);
                *at = (*at).max(*opened);
            }
            open.sort_unstable();
            cut_short.extend(open.iter().copied());
        }
        for epoch in open {
            self.close(self.input_link, epoch);
        }
    }

    pub(crate) fn was_cut_short(&self, epoch: u64) -> bool {
        self.progress.lock().cut_short.contains(&epoch)
    }

    /// Whether the pipeline is aborting: what is still held back is dropped.
    fn aborted(&self) -> bool {
        self.abort.load(Ordering::Acquire)
    }

    fn may_open(&self) -> bool {
        let open = self.open.load(Ordering::Acquire);
        if open == 0 {
            return true;
        }
        open < self.window_limit && self.hold_groups.iter().all(|group| group.has_room_for_epoch(open))
    }

    /// Bytes held back to be put in order now, and the most held at once.
    pub(crate) fn held_bytes(&self) -> (u64, u64) {
        (
            self.hold_total.held.load(Ordering::Acquire),
            self.hold_total.peak.load(Ordering::Acquire),
        )
    }

    pub(crate) fn open_epochs(&self) -> usize {
        self.open.load(Ordering::Acquire)
    }

    /// The rank of the next epoch sender, if one is left.
    pub(crate) fn take_sender_slot(&self) -> Option<u32> {
        let rank = self.senders_taken.fetch_add(1, Ordering::AcqRel);
        (rank < self.sources).then_some(rank as u32)
    }

    pub(crate) fn has_hook(&self, node: usize) -> bool {
        self.nodes[node].hook.is_some()
    }

    pub(crate) fn release_node(&self, node: usize) {
        if let Some(hook) = &self.nodes[node].hook {
            hook.unbind();
        }
    }

    pub(crate) fn release_marker(&self) {
        self.marker.lock().take();
    }

    pub(crate) fn release_all(&self) {
        for node in 0..self.nodes.len() {
            self.release_node(node);
        }
        self.release_marker();
    }
}

/// Per-node epoch data a worker context needs to tag its outputs.
#[derive(Clone)]
pub(crate) struct EpochPort {
    pub(crate) rt: Arc<EpochRuntime>,
    pub(crate) out_link: usize,
    pub(crate) out_src: u32,
    pub(crate) in_producers: u64,
    pub(crate) fanout: u64,
}

/// Releases epochs in increasing order.
struct EpochGate {
    next: u64,
    ready: BTreeSet<u64>,
}

impl EpochGate {
    fn new() -> Self {
        Self {
            next: 0,
            ready: BTreeSet::new(),
        }
    }

    fn mark(&mut self, epoch: u64) {
        self.ready.insert(epoch);
    }

    fn pop(&mut self) -> Option<u64> {
        if self.ready.remove(&self.next) {
            let epoch = self.next;
            self.next += 1;
            Some(epoch)
        } else {
            None
        }
    }
}

/// Failure reporting for code that runs outside the worker loop.
#[derive(Clone)]
struct HookReporter {
    node: String,
    internal_failure: channel::Sender<InternalFailure>,
    abort: Arc<AtomicBool>,
}

impl HookReporter {
    fn report<E>(&self, failure: NodeFailure<E>)
    where
        E: Debug + Display + Send + 'static,
    {
        let _ = self.internal_failure.send(InternalFailure::Node {
            node: self.node.clone(),
            failure: Box::new(failure),
        });
        self.abort.store(true, Ordering::Release);
    }
}

fn reporter_from(name: &str, ctx: &RuntimeNodeContext) -> HookReporter {
    HookReporter {
        node: name.to_string(),
        internal_failure: ctx.internal_failure.clone(),
        abort: Arc::clone(&ctx.abort),
    }
}

/// Runs a user `process` call, turning a panic into a `NodeFailure`.
fn run_process<S: Node>(
    stage: &S,
    state: &mut S::State,
    input: S::Input,
    ctx: &mut NodeContext<S::Output, S::Error>,
    epoch: Option<u64>,
) -> std::result::Result<(), NodeFailure<S::Error>> {
    match catch_unwind(AssertUnwindSafe(|| stage.process(state, input, ctx))) {
        Ok(Ok(())) => {}
        Ok(Err(error)) => return Err(NodeFailure::Process(error, epoch)),
        Err(payload) => {
            return Err(NodeFailure::Panic {
                message: panic_payload_to_string(payload),
                epoch,
            });
        }
    }
    match ctx.failure.take() {
        Some(message) => Err(NodeFailure::Epoch { epoch, message }),
        None => Ok(()),
    }
}

// ---------------------------------------------------------------------------
// Ordered stateful node
// ---------------------------------------------------------------------------

/// Per-worker placeholder state of an ordered node (the real state is shared).
struct OrderedWorkerState;

type OrderedItem<In> = (u64, u32, Tag, In);

struct OrderedInner<S: Node> {
    state: Option<S::State>,
    ctx: Option<NodeContext<S::Output, S::Error>>,
    gate: EpochGate,
    /// The highest seq given out for items of the next epoch that were
    /// applied as they came (a commutative node).
    applied_early: Option<u64>,
}

pub(crate) struct OrderedNode<S: Node> {
    stage: S,
    name: String,
    commutative: AtomicBool,
    node_index: AtomicUsize,
    pending: Mutex<BTreeMap<u64, Vec<OrderedItem<S::Input>>>>,
    inner: Mutex<OrderedInner<S>>,
    reporter: Mutex<Option<HookReporter>>,
    meter: std::sync::OnceLock<Arc<HoldMeter>>,
}

impl<S: Node> OrderedNode<S> {
    pub(crate) fn new(name: String, stage: S) -> Self {
        Self {
            stage,
            name,
            commutative: AtomicBool::new(false),
            node_index: AtomicUsize::new(usize::MAX),
            pending: Mutex::new(BTreeMap::new()),
            inner: Mutex::new(OrderedInner {
                state: None,
                ctx: None,
                gate: EpochGate::new(),
                applied_early: None,
            }),
            reporter: Mutex::new(None),
            meter: std::sync::OnceLock::new(),
        }
    }

    fn report(&self, failure: NodeFailure<S::Error>) {
        if let Some(reporter) = self.reporter.lock().as_ref() {
            reporter.report(failure);
        }
    }
}

pub(crate) struct OrderedAdapter<S: Node> {
    pub(crate) core: Arc<OrderedNode<S>>,
}

impl<S: Node> EpochHook for OrderedNode<S> {
    fn release(&self, epoch: u64, rt: &EpochRuntime) {
        let node_index = self.node_index.load(Ordering::Acquire);
        let mut inner = self.inner.lock();
        inner.gate.mark(epoch);
        while let Some(epoch) = inner.gate.pop() {
            let mut items = self.pending.lock().remove(&epoch).unwrap_or_default();
            let held = self.meter.get().map(|meter| (meter, meter.release_epoch(epoch, false)));
            items.sort_unstable_by_key(|item| (item.0, item.1));
            let OrderedInner { state, ctx, applied_early, .. } = &mut *inner;
            if let (Some(state), Some(ctx)) = (state.as_mut(), ctx.as_mut()) {
                let mut last = applied_early.take();
                for (_, src, tag, input) in items {
                    if rt.aborted() {
                        return;
                    }
                    ctx.begin_item(Some((tag, src)));
                    last = last.max(ctx.last_seq_of_item());
                    if let Err(failure) = run_process(&self.stage, state, input, ctx, Some(epoch)) {
                        drop(inner);
                        self.report(failure);
                        return;
                    }
                }
                ctx.begin_end_epoch(epoch, last);
                let ended = match catch_unwind(AssertUnwindSafe(|| {
                    self.stage.end_epoch(state, epoch, ctx)
                })) {
                    Ok(Ok(())) => ctx
                        .failure
                        .take()
                        .map_or(Ok(()), |message| Err(NodeFailure::Epoch { epoch: Some(epoch), message })),
                    Ok(Err(error)) => Err(NodeFailure::Process(error, Some(epoch))),
                    Err(payload) => Err(NodeFailure::Panic {
                        message: panic_payload_to_string(payload),
                        epoch: Some(epoch),
                    }),
                };
                ctx.begin_item(None);
                if let Err(failure) = ended {
                    drop(inner);
                    self.report(failure);
                    return;
                }
            }
            if let Some((meter, bytes)) = held {
                meter.unhold(bytes);
            }
            rt.close_outputs(node_index, epoch);
        }
    }

    fn unbind(&self) {
        self.inner.lock().ctx = None;
    }

    fn set_hold_meter(&self, meter: Arc<HoldMeter>) {
        let _ = self.meter.set(meter);
    }
}

impl<S: Node> DynNode<S::Error> for OrderedAdapter<S> {
    fn init_box(&self) -> std::result::Result<Box<dyn Any + Send>, NodeFailure<S::Error>> {
        Ok(Box::new(OrderedWorkerState))
    }

    fn make_context(
        &self,
        ctx: RuntimeNodeContext,
    ) -> std::result::Result<Box<dyn Any + Send>, NodeFailure<S::Error>> {
        Ok(Box::new(build_context::<S::Output, S::Error>(ctx)?))
    }

    fn process_box(
        &self,
        state: &mut dyn Any,
        input: Message,
        ctx: &mut dyn Any,
    ) -> std::result::Result<Option<u64>, NodeFailure<S::Error>> {
        if !state.is::<OrderedWorkerState>() {
            return Err(NodeFailure::Internal("node state type mismatch".to_string()));
        }
        let ctx = ctx
            .downcast_mut::<NodeContext<S::Output, S::Error>>()
            .ok_or_else(|| NodeFailure::Internal("node context type mismatch".to_string()))?;
        let core = &self.core;
        let weight = core.meter.get().map(|meter| meter.weigh(&input));
        let (input, meta) = unpack::<S::Input>(input)
            .map_err(|_| NodeFailure::Internal("node input type mismatch".to_string()))?;
        match meta {
            None => {
                let mut inner = core.inner.lock();
                let state = inner.state.as_mut().ok_or_else(|| {
                    NodeFailure::Internal("ordered node state is unavailable".to_string())
                })?;
                ctx.begin_item(None);
                run_process(&core.stage, state, input, ctx, None)?;
                Ok(None)
            }
            Some((tag, src)) => {
                let epoch = tag.epoch;
                if core.commutative.load(Ordering::Relaxed) {
                    let mut inner = core.inner.lock();
                    if inner.gate.next == epoch {
                        let state = inner.state.as_mut().ok_or_else(|| {
                            NodeFailure::Internal("ordered node state is unavailable".to_string())
                        })?;
                        ctx.begin_item(Some((tag, src)));
                        run_process(&core.stage, state, input, ctx, Some(epoch))?;
                        inner.applied_early = inner.applied_early.max(ctx.last_seq_of_item());
                        return Ok(Some(epoch));
                    }
                }
                if let (Some(meter), Some(weight)) = (core.meter.get(), weight) {
                    meter.hold(epoch, weight);
                }
                core.pending
                    .lock()
                    .entry(epoch)
                    .or_default()
                    .push((tag.seq, src, tag, input));
                Ok(Some(epoch))
            }
        }
    }

    fn cleanup_box(
        &self,
        state: Box<dyn Any + Send>,
    ) -> std::result::Result<(), NodeFailure<S::Error>> {
        if state.is::<OrderedWorkerState>() {
            return Ok(());
        }
        let state = state
            .downcast::<S::State>()
            .map(|state| *state)
            .map_err(|_| NodeFailure::Internal("node cleanup state type mismatch".to_string()))?;
        guard_user(None, || self.core.stage.cleanup(state)).and_then(|r| r.map_err(NodeFailure::Cleanup))
    }

    fn epoch_hook(&self) -> Option<Arc<dyn EpochHook>> {
        Some(Arc::clone(&self.core) as Arc<dyn EpochHook>)
    }

    fn bind_epoch(
        &self,
        ctx: RuntimeNodeContext,
        node_index: usize,
        commutative: bool,
    ) -> std::result::Result<(), NodeFailure<S::Error>> {
        let core = &self.core;
        *core.reporter.lock() = Some(reporter_from(&core.name, &ctx));
        core.node_index.store(node_index, Ordering::Release);
        core.commutative.store(commutative, Ordering::Release);
        let state = guard_user(None, || core.stage.init())?.map_err(NodeFailure::Init)?;
        let ctx = build_context::<S::Output, S::Error>(ctx)?;
        let mut inner = core.inner.lock();
        inner.state = Some(state);
        inner.ctx = Some(ctx);
        Ok(())
    }

    fn has_shared_state(&self) -> bool {
        true
    }

    fn take_shared_state(&self) -> Option<Box<dyn Any + Send>> {
        self.core
            .inner
            .lock()
            .state
            .take()
            .map(|state| Box::new(state) as Box<dyn Any + Send>)
    }
}

/// Runs user code outside `process`, turning a panic into a `NodeFailure`.
pub(crate) fn guard_user<T, E>(
    epoch: Option<u64>,
    f: impl FnOnce() -> T,
) -> std::result::Result<T, NodeFailure<E>> {
    catch_unwind(AssertUnwindSafe(f)).map_err(|payload| NodeFailure::Panic {
        message: panic_payload_to_string(payload),
        epoch,
    })
}

// ---------------------------------------------------------------------------
// Epoch join (same type, several producers into one link)
// ---------------------------------------------------------------------------

struct JoinInner<T: Send + 'static, E: Debug + Display + Send + 'static> {
    ctx: Option<NodeContext<T, E>>,
    gate: EpochGate,
}

pub(crate) struct EpochJoinNode<T: Send + 'static, E: Debug + Display + Send + 'static> {
    #[allow(dead_code)]
    name: String,
    by_input: bool,
    node_index: AtomicUsize,
    pending: Mutex<BTreeMap<u64, Vec<(u64, u32, T)>>>,
    inner: Mutex<JoinInner<T, E>>,
    meter: std::sync::OnceLock<Arc<HoldMeter>>,
}

pub(crate) struct EpochJoinAdapter<T: Send + 'static, E: Debug + Display + Send + 'static> {
    pub(crate) core: Arc<EpochJoinNode<T, E>>,
}

impl<T: Send + 'static, E: Debug + Display + Send + 'static> EpochJoinNode<T, E> {
    pub(crate) fn new(name: String, by_input: bool) -> Self {
        Self {
            name,
            by_input,
            node_index: AtomicUsize::new(usize::MAX),
            pending: Mutex::new(BTreeMap::new()),
            inner: Mutex::new(JoinInner {
                ctx: None,
                gate: EpochGate::new(),
            }),
            meter: std::sync::OnceLock::new(),
        }
    }
}

impl<T: Send + 'static, E: Debug + Display + Send + 'static> EpochHook for EpochJoinNode<T, E> {
    fn release(&self, epoch: u64, rt: &EpochRuntime) {
        let node_index = self.node_index.load(Ordering::Acquire);
        let mut inner = self.inner.lock();
        inner.gate.mark(epoch);
        while let Some(epoch) = inner.gate.pop() {
            let mut items = self.pending.lock().remove(&epoch).unwrap_or_default();
            if let Some(meter) = self.meter.get() {
                // Emitting moves the items onto the next link, whose own
                // budget and bound count them from there.
                meter.release_epoch(epoch, true);
            }
            if self.by_input {
                items.sort_unstable_by_key(|item| (item.1, item.0));
            } else {
                items.sort_unstable_by_key(|item| (item.0, item.1));
            }
            if let Some(ctx) = inner.ctx.as_mut() {
                for (index, (_, _, value)) in items.into_iter().enumerate() {
                    if rt.aborted() {
                        return;
                    }
                    ctx.emit_tagged(
                        value,
                        Tag {
                            epoch,
                            seq: index as u64,
                        },
                    );
                }
            }
            rt.close_outputs(node_index, epoch);
        }
    }

    fn unbind(&self) {
        self.inner.lock().ctx = None;
    }

    fn set_hold_meter(&self, meter: Arc<HoldMeter>) {
        let _ = self.meter.set(meter);
    }
}

impl<T: Send + 'static, E: Debug + Display + Send + 'static> DynNode<E> for EpochJoinAdapter<T, E> {
    fn init_box(&self) -> std::result::Result<Box<dyn Any + Send>, NodeFailure<E>> {
        Ok(Box::new(()))
    }

    fn make_context(
        &self,
        ctx: RuntimeNodeContext,
    ) -> std::result::Result<Box<dyn Any + Send>, NodeFailure<E>> {
        Ok(Box::new(build_context::<T, E>(ctx)?))
    }

    fn process_box(
        &self,
        _state: &mut dyn Any,
        input: Message,
        ctx: &mut dyn Any,
    ) -> std::result::Result<Option<u64>, NodeFailure<E>> {
        let weight = self.core.meter.get().map(|meter| meter.weigh(&input));
        let (value, meta) = unpack::<T>(input)
            .map_err(|_| NodeFailure::Internal("node input type mismatch".to_string()))?;
        match meta {
            None => {
                let ctx = ctx
                    .downcast_mut::<NodeContext<T, E>>()
                    .ok_or_else(|| NodeFailure::Internal("node context type mismatch".to_string()))?;
                ctx.begin_item(None);
                ctx.emit(value);
                Ok(None)
            }
            Some((tag, src)) => {
                if let (Some(meter), Some(weight)) = (self.core.meter.get(), weight) {
                    meter.hold(tag.epoch, weight);
                }
                self.core
                    .pending
                    .lock()
                    .entry(tag.epoch)
                    .or_default()
                    .push((tag.seq, src, value));
                Ok(Some(tag.epoch))
            }
        }
    }

    fn cleanup_box(&self, _state: Box<dyn Any + Send>) -> std::result::Result<(), NodeFailure<E>> {
        Ok(())
    }

    fn epoch_hook(&self) -> Option<Arc<dyn EpochHook>> {
        Some(Arc::clone(&self.core) as Arc<dyn EpochHook>)
    }

    fn bind_epoch(
        &self,
        ctx: RuntimeNodeContext,
        node_index: usize,
        _commutative: bool,
    ) -> std::result::Result<(), NodeFailure<E>> {
        self.core.node_index.store(node_index, Ordering::Release);
        self.core.inner.lock().ctx = Some(build_context::<T, E>(ctx)?);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Zip by epoch (one item from each of 2 or 3 heterogeneous inputs)
// ---------------------------------------------------------------------------

struct ZipSlot {
    parts: Vec<Option<Message>>,
    counts: Vec<u32>,
}

struct ZipInner<Out: Send + 'static, E: Debug + Display + Send + 'static> {
    ctx: Option<NodeContext<Out, E>>,
    gate: EpochGate,
}

pub(crate) struct EpochZipNode<Out: Send + 'static, E: Debug + Display + Send + 'static> {
    name: String,
    sides: usize,
    read: fn(&Message) -> ItemMeta,
    assemble: fn(Vec<Message>) -> Option<Out>,
    node_index: AtomicUsize,
    pending: Mutex<BTreeMap<u64, ZipSlot>>,
    inner: Mutex<ZipInner<Out, E>>,
    reporter: Mutex<Option<HookReporter>>,
}

pub(crate) struct EpochZipAdapter<Out: Send + 'static, E: Debug + Display + Send + 'static> {
    pub(crate) core: Arc<EpochZipNode<Out, E>>,
}

impl<Out: Send + 'static, E: Debug + Display + Send + 'static> EpochZipNode<Out, E> {
    pub(crate) fn new(
        name: String,
        sides: usize,
        read: fn(&Message) -> ItemMeta,
        assemble: fn(Vec<Message>) -> Option<Out>,
    ) -> Self {
        Self {
            name,
            sides,
            read,
            assemble,
            node_index: AtomicUsize::new(usize::MAX),
            pending: Mutex::new(BTreeMap::new()),
            inner: Mutex::new(ZipInner {
                ctx: None,
                gate: EpochGate::new(),
            }),
            reporter: Mutex::new(None),
        }
    }

    fn report(&self, failure: NodeFailure<E>) {
        if let Some(reporter) = self.reporter.lock().as_ref() {
            reporter.report(failure);
        }
    }
}

impl<Out: Send + 'static, E: Debug + Display + Send + 'static> EpochHook for EpochZipNode<Out, E> {
    fn release(&self, epoch: u64, rt: &EpochRuntime) {
        let node_index = self.node_index.load(Ordering::Acquire);
        let mut inner = self.inner.lock();
        inner.gate.mark(epoch);
        while let Some(epoch) = inner.gate.pop() {
            let slot = self.pending.lock().remove(&epoch);
            let counts = slot
                .as_ref()
                .map(|slot| slot.counts.clone())
                .unwrap_or_else(|| vec![0; self.sides]);
            if counts.iter().any(|&count| count != 1) && rt.was_cut_short(epoch) {
                // The source did not get to send all of it: there is nothing
                // to put together, and that is not the graph's mistake.
                rt.close_outputs(node_index, epoch);
                continue;
            }
            if counts.iter().any(|&count| count != 1) {
                drop(inner);
                self.report(NodeFailure::Epoch {
                    epoch: Some(epoch),
                    message: format!(
                        "epoch zip needs exactly one item from each input per epoch, got {counts:?}"
                    ),
                });
                return;
            }
            let parts: Vec<Message> = slot
                .expect("zip slot exists")
                .parts
                .into_iter()
                .map(|part| part.expect("zip part counted"))
                .collect();
            let Some(value) = (self.assemble)(parts) else {
                drop(inner);
                self.report(NodeFailure::Epoch {
                    epoch: Some(epoch),
                    message: "epoch zip input type mismatch".to_string(),
                });
                return;
            };
            if let Some(ctx) = inner.ctx.as_mut() {
                ctx.emit_tagged(value, Tag { epoch, seq: 0 });
            }
            rt.close_outputs(node_index, epoch);
        }
    }

    fn unbind(&self) {
        self.inner.lock().ctx = None;
    }
}

impl<Out: Send + 'static, E: Debug + Display + Send + 'static> DynNode<E> for EpochZipAdapter<Out, E> {
    fn init_box(&self) -> std::result::Result<Box<dyn Any + Send>, NodeFailure<E>> {
        Ok(Box::new(()))
    }

    fn make_context(
        &self,
        ctx: RuntimeNodeContext,
    ) -> std::result::Result<Box<dyn Any + Send>, NodeFailure<E>> {
        Ok(Box::new(build_context::<Out, E>(ctx)?))
    }

    fn process_box(
        &self,
        _state: &mut dyn Any,
        input: Message,
        _ctx: &mut dyn Any,
    ) -> std::result::Result<Option<u64>, NodeFailure<E>> {
        let core = &self.core;
        let Some((tag, src)) = (core.read)(&input) else {
            return Err(NodeFailure::Epoch {
                epoch: None,
                message: "epoch zip received an untagged item".to_string(),
            });
        };
        let side = src as usize;
        if side >= core.sides {
            return Err(NodeFailure::Internal("epoch zip input index out of range".to_string()));
        }
        let mut pending = core.pending.lock();
        let slot = pending.entry(tag.epoch).or_insert_with(|| ZipSlot {
            parts: (0..core.sides).map(|_| None).collect(),
            counts: vec![0; core.sides],
        });
        slot.counts[side] += 1;
        if slot.parts[side].is_none() {
            slot.parts[side] = Some(input);
        }
        Ok(Some(tag.epoch))
    }

    fn cleanup_box(&self, _state: Box<dyn Any + Send>) -> std::result::Result<(), NodeFailure<E>> {
        Ok(())
    }

    fn epoch_hook(&self) -> Option<Arc<dyn EpochHook>> {
        Some(Arc::clone(&self.core) as Arc<dyn EpochHook>)
    }

    fn bind_epoch(
        &self,
        ctx: RuntimeNodeContext,
        node_index: usize,
        _commutative: bool,
    ) -> std::result::Result<(), NodeFailure<E>> {
        *self.core.reporter.lock() = Some(reporter_from(&self.core.name, &ctx));
        self.core.node_index.store(node_index, Ordering::Release);
        self.core.inner.lock().ctx = Some(build_context::<Out, E>(ctx)?);
        Ok(())
    }
}

fn take_tagged<T: Send + 'static>(message: Message) -> Option<T> {
    message
        .downcast::<Tagged<T>>()
        .ok()
        .map(|tagged| tagged.value)
}

pub(crate) fn read2<A: Send + 'static, B: Send + 'static>(message: &Message) -> ItemMeta {
    read_meta::<A>(message).or_else(|| read_meta::<B>(message))
}

pub(crate) fn read3<A: Send + 'static, B: Send + 'static, C: Send + 'static>(
    message: &Message,
) -> ItemMeta {
    read_meta::<A>(message)
        .or_else(|| read_meta::<B>(message))
        .or_else(|| read_meta::<C>(message))
}

pub(crate) fn assemble2<A: Send + 'static, B: Send + 'static>(parts: Vec<Message>) -> Option<(A, B)> {
    let mut parts = parts.into_iter();
    let a = take_tagged::<A>(parts.next()?)?;
    let b = take_tagged::<B>(parts.next()?)?;
    Some((a, b))
}

pub(crate) fn assemble3<A: Send + 'static, B: Send + 'static, C: Send + 'static>(
    parts: Vec<Message>,
) -> Option<(A, B, C)> {
    let mut parts = parts.into_iter();
    let a = take_tagged::<A>(parts.next()?)?;
    let b = take_tagged::<B>(parts.next()?)?;
    let c = take_tagged::<C>(parts.next()?)?;
    Some((a, b, c))
}

// ---------------------------------------------------------------------------
// Source and ordered output
// ---------------------------------------------------------------------------

/// Why an [`EpochSender`] could not send an item or close an epoch.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum EpochSendError {
    /// The pipeline no longer takes input: it is shutting down, it aborted
    /// while the sender waited for room to open its epoch, or its input link
    /// is closed. The item given to `send` is dropped.
    #[error("Pipefitter input channel is closed")]
    Closed,
    /// `close_epoch` was called for an epoch other than the open one.
    /// `expected` is the sender's open epoch (what `current_epoch` returns)
    /// and `got` is the epoch that was passed. Nothing was closed; the
    /// sender can go on.
    #[error("epoch {got} closed out of order; the open epoch is {expected}")]
    OutOfOrder {
        /// The epoch this sender must close next.
        expected: u64,
        /// The epoch `close_epoch` was called with.
        got: u64,
    },
}

/// Sends tagged items into a pipeline and closes epochs.
///
/// Epochs start at 0 and are closed in order. `send` tags items of the open
/// epoch with `seq = 0, 1, 2, ...`; `close_epoch(k)` is the stopper for `k`
/// and opens `k + 1`. At most `epoch_window` epochs can be open at once; a
/// send into a newer epoch waits for the oldest to reach the output.
///
/// An epoch that is still open when the pipeline is shut down ends there:
/// what was sent in it is processed and delivered like any other, `end_epoch`
/// is called, and [`EpochReceiver::was_cut_short`] tells that the source had
/// not closed it. Dropping a sender ends its part in the same way: the epoch
/// it had open, and with several sources every later one, no longer wait for
/// it.
pub struct EpochSender<In> {
    pub(crate) rt: Arc<EpochRuntime>,
    pub(crate) inner: LinkSender,
    pub(crate) stats: LinkCounters,
    pub(crate) shutdown: Arc<AtomicBool>,
    /// This sender's rank among the pipeline's epoch senders.
    pub(crate) src: u32,
    pub(crate) epoch: u64,
    pub(crate) seq: u64,
    pub(crate) acquired: bool,
    /// Whether an item of the open epoch was sent.
    pub(crate) begun: bool,
    pub(crate) _marker: PhantomData<fn(In)>,
}

impl<In> Drop for EpochSender<In> {
    fn drop(&mut self) {
        // After a shutdown the input's readers close what is open.
        if let Some(_sending) = self.stats.begin_send(&self.shutdown) {
            self.rt.source_left(self.src, self.begun);
        }
    }
}

impl<In> EpochSender<In>
where
    In: Send + 'static,
{
    /// The epoch new items are tagged with.
    pub fn current_epoch(&self) -> u64 {
        self.epoch
    }

    /// Opens the epoch if it is not open yet, without sending anything.
    #[cfg(feature = "epoch-data")]
    pub(crate) fn ensure_open(&mut self) -> std::result::Result<(), EpochSendError> {
        let _sending = self
            .stats
            .begin_send(&self.shutdown)
            .ok_or(EpochSendError::Closed)?;
        Self::open(&self.rt, self.epoch, &mut self.acquired)
    }

    #[inline]
    fn open(
        rt: &EpochRuntime,
        epoch: u64,
        acquired: &mut bool,
    ) -> std::result::Result<(), EpochSendError> {
        if !*acquired {
            rt.acquire(epoch).map_err(|_| EpochSendError::Closed)?;
            *acquired = true;
        }
        Ok(())
    }

    /// Sends `input` tagged with the open epoch and the next sequence number.
    pub fn send(&mut self, input: In) -> std::result::Result<Tag, EpochSendError> {
        let seq = self.seq;
        let tag = self.send_with_seq(seq, input)?;
        self.seq = seq + 1;
        Ok(tag)
    }

    /// Sends `input` in the open epoch with a caller-chosen sequence number.
    /// Sequence numbers must be unique within the epoch.
    pub fn send_with_seq(&mut self, seq: u64, input: In) -> std::result::Result<Tag, EpochSendError> {
        let sending = self
            .stats
            .begin_send(&self.shutdown)
            .ok_or(EpochSendError::Closed)?;
        Self::open(&self.rt, self.epoch, &mut self.acquired)?;
        let tag = Tag {
            epoch: self.epoch,
            seq,
        };
        let input_link = self.rt.input_link;
        self.rt.add_item(input_link, tag.epoch);
        let sent = self.inner.send(Message::new(Tagged {
            tag,
            src: self.src,
            value: input,
        }));
        if sent.is_err() {
            // Counted before it was sent, so that the epoch could not end
            // without it.
            self.rt.finish(input_link, tag.epoch);
            return Err(EpochSendError::Closed);
        }
        self.begun = true;
        sending.sent();
        Ok(tag)
    }

    /// The stopper: closes `epoch` (which must be the open epoch) after its
    /// last item, and opens `epoch + 1`.
    pub fn close_epoch(&mut self, epoch: u64) -> std::result::Result<(), EpochSendError> {
        if epoch != self.epoch {
            return Err(EpochSendError::OutOfOrder {
                expected: self.epoch,
                got: epoch,
            });
        }
        let _sending = self
            .stats
            .begin_send(&self.shutdown)
            .ok_or(EpochSendError::Closed)?;
        Self::open(&self.rt, self.epoch, &mut self.acquired)?;
        self.rt.close_source(self.src, epoch);
        self.epoch += 1;
        self.seq = 0;
        self.acquired = false;
        self.begun = false;
        Ok(())
    }
}

/// An event from an [`EpochReceiver`].
#[derive(Debug, PartialEq)]
pub enum EpochEvent<T> {
    /// An item of the epoch being released, in `(seq, input)` order.
    /// `value` is the output and `tag` its epoch and `seq` as it reached the
    /// output (see [`Tag::seq`]: not in general the `seq` the source gave).
    Item {
        /// The item's epoch and its place in that epoch.
        tag: Tag,
        /// The output itself.
        value: T,
    },
    /// Every item of `epoch` has been yielded.
    EndOfEpoch {
        /// The epoch that ended.
        epoch: u64,
    },
    /// An untagged item (sent with the plain `PipefitterSender`).
    Untagged(T),
}

/// Ordered output: yields epoch k's items sorted by `seq` (ties by producer
/// index), then `EndOfEpoch { epoch: k }`, epochs in increasing order.
pub struct EpochReceiver<Out> {
    pub(crate) inner: LinkReceiver,
    pub(crate) stats: LinkCounters,
    pub(crate) pending: BTreeMap<u64, Vec<(u64, u32, Out)>>,
    pub(crate) gate: EpochGateHandle,
    pub(crate) rt: Option<Arc<EpochRuntime>>,
    pub(crate) ready: VecDeque<EpochEvent<Out>>,
    /// Weighs held-back outputs when the output link is weighted.
    pub(crate) meter: Option<Arc<HoldMeter>>,
    /// Held bytes of the epochs whose `EndOfEpoch` waits in `ready`.
    pub(crate) ready_bytes: VecDeque<u64>,
    /// Data of the epochs whose `EndOfEpoch` waits in `ready`, in order.
    #[cfg(feature = "epoch-data")]
    pub(crate) ended_data: VecDeque<Option<crate::epoch_data::EpochValue>>,
    #[cfg(feature = "epoch-data")]
    pub(crate) last_data: Option<crate::epoch_data::EpochValue>,
    /// Data from markers whose epoch is not released yet.
    #[cfg(feature = "epoch-data")]
    pub(crate) marker_data: BTreeMap<u64, crate::epoch_data::EpochValue>,
}

impl<Out> Drop for EpochReceiver<Out> {
    fn drop(&mut self) {
        // What this receiver held no longer counts, and nothing is held at
        // the output until another epoch receiver is made.
        if let Some(meter) = &self.meter {
            meter.unhold(self.ready_bytes.drain(..).sum());
            meter.release_all();
            meter.set_active(false);
        }
    }
}

pub(crate) struct EpochGateHandle(EpochGate);

impl EpochGateHandle {
    pub(crate) fn new() -> Self {
        Self(EpochGate::new())
    }
}

impl<Out> EpochReceiver<Out>
where
    Out: Send + 'static,
{
    fn absorb(&mut self, message: Message) -> std::result::Result<(), RecvOutputError> {
        if message.is::<EpochMarker>() {
            let Ok(marker) = message.downcast::<EpochMarker>() else {
                unreachable!("checked to be a marker");
            };
            self.gate.0.mark(marker.epoch);
            #[cfg(feature = "epoch-data")]
            if let Some(data) = marker.data {
                self.marker_data.insert(marker.epoch, data);
            }
            while let Some(epoch) = self.gate.0.pop() {
                let mut items = self.pending.remove(&epoch).unwrap_or_default();
                items.sort_unstable_by_key(|item| (item.0, item.1));
                for (seq, _, value) in items {
                    self.ready.push_back(EpochEvent::Item {
                        tag: Tag { epoch, seq },
                        value,
                    });
                }
                self.ready.push_back(EpochEvent::EndOfEpoch { epoch });
                if let Some(meter) = &self.meter {
                    self.ready_bytes.push_back(meter.release_epoch(epoch, false));
                }
                #[cfg(feature = "epoch-data")]
                self.ended_data.push_back(self.marker_data.remove(&epoch));
            }
            return Ok(());
        }
        self.stats.drain();
        let weight = self.meter.as_ref().map(|meter| meter.weigh(&message));
        match unpack::<Out>(message) {
            Ok((value, None)) => self.ready.push_back(EpochEvent::Untagged(value)),
            Ok((value, Some((tag, src)))) => {
                if let (Some(meter), Some(weight)) = (&self.meter, weight) {
                    meter.hold(tag.epoch, weight);
                }
                self.pending
                    .entry(tag.epoch)
                    .or_default()
                    .push((tag.seq, src, value))
            }
            Err(_) => return Err(RecvOutputError::TypeMismatch),
        }
        Ok(())
    }

    /// The `EndOfEpoch` of the oldest released epoch is being returned.
    fn epoch_handed_on(&mut self) {
        #[cfg(feature = "epoch-data")]
        {
            self.last_data = self.ended_data.pop_front().flatten();
        }
        if let (Some(meter), Some(bytes)) = (&self.meter, self.ready_bytes.pop_front()) {
            meter.unhold(bytes);
        }
    }

    /// Blocks until the next event.
    pub fn recv(&mut self) -> std::result::Result<EpochEvent<Out>, RecvOutputError> {
        loop {
            if let Some(event) = self.ready.pop_front() {
                if matches!(event, EpochEvent::EndOfEpoch { .. }) {
                    self.epoch_handed_on();
                }
                return Ok(event);
            }
            let message = self.inner.recv().map_err(|_| RecvOutputError::Closed)?;
            self.absorb(message)?;
        }
    }

    /// Waits at most `duration` for the next event.
    pub fn recv_timeout(
        &mut self,
        duration: Duration,
    ) -> std::result::Result<EpochEvent<Out>, RecvOutputError> {
        let deadline = wait_end(duration);
        loop {
            if let Some(event) = self.ready.pop_front() {
                if matches!(event, EpochEvent::EndOfEpoch { .. }) {
                    self.epoch_handed_on();
                }
                return Ok(event);
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            let message = self
                .inner
                .recv_timeout(remaining)
                .map_err(|error| match error {
                    LinkRecvError::Timeout => RecvOutputError::Timeout,
                    LinkRecvError::Closed => RecvOutputError::Closed,
                })?;
            self.absorb(message)?;
        }
    }

    /// Whether `epoch` ended without its source having closed it: the
    /// pipeline was shut down, or the [`EpochSender`] dropped, in the middle
    /// of it. Every item that was sent in it is there, but the source may
    /// have meant to send more, and what a node made of the whole epoch (a
    /// sum, say) covers only those items. Ask once its `EndOfEpoch` has come.
    pub fn was_cut_short(&self, epoch: u64) -> bool {
        self.rt.as_ref().is_some_and(|rt| rt.was_cut_short(epoch))
    }

    /// Blocks until a whole epoch is released and returns it in seq order.
    /// Untagged items met on the way are dropped.
    pub fn recv_epoch(&mut self) -> std::result::Result<(u64, Vec<Out>), RecvOutputError> {
        let mut items = Vec::new();
        loop {
            match self.recv()? {
                EpochEvent::Item { value, .. } => items.push(value),
                EpochEvent::EndOfEpoch { epoch } => return Ok((epoch, items)),
                EpochEvent::Untagged(_) => {}
            }
        }
    }
}
