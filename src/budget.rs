//! Named budgets: bounded amounts of a resource (memory first) that items,
//! pools, caches and reservations are charged against.
//!
//! A budget has a capacity and may sit inside another budget; a charge counts
//! against the budget it names and every budget that contains it. All the
//! budgets of one tree share one accountant (a lock and a queue of waiters),
//! but a charge that fits while nobody is waiting takes no lock: it is one
//! compare-and-swap per level.
//!
//! Waiting is fair. A request never takes room from a budget that an earlier
//! waiter is held up on, so a large request is not starved by a stream of
//! small ones. A request larger than a whole budget is admitted when that
//! budget is empty, so it can neither be refused nor deadlock.
//!
//! The exception is an `emit` by a worker that already holds room in the
//! same tree: the charge of the item it is processing, or what it paid ahead
//! for the one it emits. It gives that up only when the `emit` has returned,
//! so others may be waiting for it. It does not queue behind them; it waits
//! only while something its node has sent earlier is still charged, and is
//! otherwise let in past the limit. A budget can therefore be exceeded by up
//! to one output of each node that emits into it.
//!
//! A wait ends when the pipeline it is made for aborts, not when another
//! pipeline on the same budget does. A thread that works for no pipeline
//! waits until every pipeline that uses the budget has aborted.

use parking_lot::{Condvar, Mutex};
use std::cell::{Cell, RefCell};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

/// Owners are node indices; everything else (threads outside the pipeline,
/// nodes past the table) shares the last slot.
pub(crate) const OWNER_SLOTS: usize = 129;
pub(crate) const OWNER_OUTSIDE: u16 = (OWNER_SLOTS - 1) as u16;

/// How often a waiter looks at the cancel flags.
const WAIT_POLL: Duration = Duration::from_millis(2);

thread_local! {
    static OWNER: Cell<u16> = const { Cell::new(OWNER_OUTSIDE) };
    static BLOCKED_NANOS: Cell<u64> = const { Cell::new(0) };
    static BLOCK_FLAG: RefCell<Option<Arc<AtomicU32>>> = const { RefCell::new(None) };
    static INPUT_CHARGE: RefCell<Option<Charge>> = const { RefCell::new(None) };
    static FORWARD_CHARGE: RefCell<Option<Charge>> = const { RefCell::new(None) };
    static PIPELINE: RefCell<Weak<AtomicBool>> = const { RefCell::new(Weak::new()) };
}

/// Makes the current thread a worker of the pipeline with this abort flag
/// until the returned guard is dropped: its waits on budgets and pools end
/// when that pipeline aborts, and not when another that shares them does.
pub(crate) fn enter_pipeline(abort: &Arc<AtomicBool>) -> PipelineGuard {
    PIPELINE.with(|cell| *cell.borrow_mut() = Arc::downgrade(abort));
    PipelineGuard
}

pub(crate) struct PipelineGuard;

impl Drop for PipelineGuard {
    fn drop(&mut self) {
        PIPELINE.with(|cell| *cell.borrow_mut() = Weak::new());
    }
}

/// `enter_pipeline` for a thread Pipefitter does not run: one that receives from
/// an external node works for that node's pipeline from then on.
#[inline]
pub(crate) fn adopt_pipeline(abort: &Arc<AtomicBool>) {
    PIPELINE.with(|cell| {
        let mut current = cell.borrow_mut();
        if !std::ptr::eq(current.as_ptr(), Arc::as_ptr(abort)) {
            *current = Arc::downgrade(abort);
        }
    });
}

/// Whether a wait of the current thread must give up because its pipeline
/// aborted. `attached` are the flags of the pipelines that were told about
/// the resource. A thread that works for no pipeline Pipefitter knows of cannot
/// say whose abort concerns it, so it gives up once every pipeline that is
/// still there has aborted.
pub(crate) fn pipeline_aborted(attached: &[Weak<AtomicBool>]) -> bool {
    if let Some(own) = PIPELINE.with(|cell| cell.borrow().upgrade()) {
        return own.load(Ordering::Acquire);
    }
    let mut any = false;
    for flag in attached.iter().filter_map(Weak::upgrade) {
        if !flag.load(Ordering::Acquire) {
            return false;
        }
        any = true;
    }
    any
}

/// The moment a wait of `timeout` ends; `None` if it is too far off to ever
/// come (`Duration::MAX`).
pub(crate) fn deadline_after(timeout: Duration) -> Option<Instant> {
    Instant::now().checked_add(timeout)
}

/// Marks the current thread as working for node `owner` until the returned
/// guard is dropped. `flag` counts the resource waits the thread is in.
pub(crate) fn enter_owner(owner: usize, flag: Arc<AtomicU32>) -> OwnerGuard {
    let slot = if owner < OWNER_OUTSIDE as usize {
        owner as u16
    } else {
        OWNER_OUTSIDE
    };
    OWNER.with(|cell| cell.set(slot));
    BLOCKED_NANOS.with(|cell| cell.set(0));
    BLOCK_FLAG.with(|cell| *cell.borrow_mut() = Some(flag));
    OwnerGuard
}

/// Only lets `flag` count the waits the current thread is in, for a worker
/// that has nothing to account for but can be held up by a full link.
pub(crate) fn watch_waits(flag: Arc<AtomicU32>) -> OwnerGuard {
    BLOCK_FLAG.with(|cell| *cell.borrow_mut() = Some(flag));
    OwnerGuard
}

pub(crate) struct OwnerGuard;

impl Drop for OwnerGuard {
    fn drop(&mut self) {
        OWNER.with(|cell| cell.set(OWNER_OUTSIDE));
        BLOCK_FLAG.with(|cell| *cell.borrow_mut() = None);
        clear_input_charge();
        FORWARD_CHARGE.with(|cell| cell.borrow_mut().take());
    }
}

pub(crate) fn current_owner() -> u16 {
    OWNER.with(Cell::get)
}

/// Time the current thread spent waiting for budgets and pools since the
/// last call.
pub(crate) fn take_blocked_nanos() -> u64 {
    BLOCKED_NANOS.with(|cell| cell.replace(0))
}

/// Measures one wait for a resource and marks the thread as blocked while it
/// lasts.
pub(crate) struct WaitScope {
    started: Instant,
    owner: u16,
}

impl WaitScope {
    pub(crate) fn start() -> Self {
        BLOCK_FLAG.with(|cell| {
            if let Some(flag) = cell.borrow().as_ref() {
                flag.fetch_add(1, Ordering::Relaxed);
            }
        });
        Self {
            started: Instant::now(),
            owner: current_owner(),
        }
    }

    pub(crate) fn owner(&self) -> u16 {
        self.owner
    }

    pub(crate) fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    /// Ends the wait and returns how long it took, in nanoseconds.
    pub(crate) fn finish(self) -> u64 {
        u64::try_from(self.started.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }
}

impl Drop for WaitScope {
    fn drop(&mut self) {
        let nanos = u64::try_from(self.started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        BLOCKED_NANOS.with(|cell| cell.set(cell.get().saturating_add(nanos)));
        BLOCK_FLAG.with(|cell| {
            if let Some(flag) = cell.borrow().as_ref() {
                flag.fetch_sub(1, Ordering::Relaxed);
            }
        });
    }
}

/// Marks the current thread as held up (on a full link, say) while it lives,
/// without timing anything.
pub(crate) struct BlockMark;

impl BlockMark {
    pub(crate) fn start() -> Self {
        BLOCK_FLAG.with(|cell| {
            if let Some(flag) = cell.borrow().as_ref() {
                flag.fetch_add(1, Ordering::Relaxed);
            }
        });
        Self
    }
}

impl Drop for BlockMark {
    fn drop(&mut self) {
        BLOCK_FLAG.with(|cell| {
            if let Some(flag) = cell.borrow().as_ref() {
                flag.fetch_sub(1, Ordering::Relaxed);
            }
        });
    }
}

/// A per-owner table of counters.
pub(crate) struct OwnerTable(Box<[AtomicU64]>);

impl OwnerTable {
    pub(crate) fn new() -> Self {
        Self((0..OWNER_SLOTS).map(|_| AtomicU64::new(0)).collect())
    }

    pub(crate) fn add(&self, owner: u16, value: u64) {
        self.0[owner as usize].fetch_add(value, Ordering::Relaxed);
    }

    pub(crate) fn sub(&self, owner: u16, value: u64) {
        self.0[owner as usize].fetch_sub(value, Ordering::Relaxed);
    }

    pub(crate) fn get(&self, owner: usize) -> u64 {
        self.0
            .get(owner.min(OWNER_OUTSIDE as usize))
            .map(|cell| cell.load(Ordering::Relaxed))
            .unwrap_or(0)
    }

    pub(crate) fn nonzero(&self) -> Vec<(usize, u64)> {
        self.0
            .iter()
            .enumerate()
            .filter_map(|(owner, cell)| {
                let value = cell.load(Ordering::Relaxed);
                (value > 0).then_some((owner, value))
            })
            .collect()
    }
}

/// The size of a value in a budget. `resident_bytes` must not change while
/// the value is queued on a link.
pub trait Weighted {
    /// The bytes this value keeps in memory: its weight on a link set up
    /// with `PipelineGraphBuilder::weighted_link`, where it is read as the item
    /// is sent, and again by a node that holds items back in epoch mode. The implementations for `Vec<T>`,
    /// `Box<[T]>` and `String` count the buffer itself (the capacity, not
    /// the length, for `Vec` and `String`) and nothing the elements own on
    /// the heap.
    fn resident_bytes(&self) -> u64;
}

impl<T> Weighted for Vec<T> {
    fn resident_bytes(&self) -> u64 {
        (self.capacity() * std::mem::size_of::<T>()) as u64
    }
}

impl<T> Weighted for Box<[T]> {
    fn resident_bytes(&self) -> u64 {
        std::mem::size_of_val::<[T]>(self) as u64
    }
}

impl Weighted for String {
    fn resident_bytes(&self) -> u64 {
        self.capacity() as u64
    }
}

/// Why a wait for room in a [`Budget`] ended without a charge. Returned by
/// the calls that wait: [`Budget::charge`], [`Budget::reserve`], their
/// `_timeout` forms, [`Budget::hold`], [`Charge::resize`] and
/// `Cache::insert` (the cache's `get_or_*` calls convert it into their own
/// error).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetError {
    /// The budget was cancelled or its pipeline aborted while waiting.
    Cancelled,
    /// The wait ran out of time.
    Timeout,
}

impl fmt::Display for BudgetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BudgetError::Cancelled => write!(f, "budget wait was cancelled"),
            BudgetError::Timeout => write!(f, "budget wait timed out"),
        }
    }
}

impl std::error::Error for BudgetError {}

/// Something that can give budget back when asked (a cache).
pub(crate) trait Reclaim: Send + Sync {
    /// Frees up to `bytes` and returns how much was freed.
    fn reclaim(&self, bytes: u64) -> u64;

    /// How much could be freed if asked now.
    fn reclaimable(&self) -> u64;
}

struct Waiter {
    id: u64,
    node: Arc<Node>,
    amount: u64,
    owner: u16,
    since: Instant,
}

#[derive(Default)]
struct Accountant {
    waiters: Vec<Waiter>,
    next_id: u64,
    /// Abort flags of the pipelines using this tree; a pipeline that is gone
    /// no longer counts.
    aborts: Vec<Weak<AtomicBool>>,
}

struct Root {
    accountant: Mutex<Accountant>,
    changed: Condvar,
    waiting: AtomicUsize,
    cancelled: AtomicBool,
}

struct Node {
    name: Arc<str>,
    capacity: AtomicU64,
    charged: AtomicU64,
    reserved: AtomicU64,
    peak: AtomicU64,
    /// Everything ever charged; changes whenever a charge succeeds.
    acquired: AtomicU64,
    wait_nanos: AtomicU64,
    waits: AtomicU64,
    parent: Option<Arc<Node>>,
    root: Arc<Root>,
    held: OwnerTable,
    /// What each node has put on links charged to this budget and nobody has
    /// released yet (this budget only, not those above it).
    sent: OwnerTable,
    wait_by_owner: OwnerTable,
    reclaimers: Mutex<Vec<Weak<dyn Reclaim>>>,
    has_reclaimers: AtomicBool,
}

impl Node {
    fn chain(self: &Arc<Self>) -> impl Iterator<Item = &Arc<Node>> {
        std::iter::successors(Some(self), |node| node.parent.as_ref())
    }

    fn fits(&self, amount: u64) -> bool {
        let charged = self.charged.load(Ordering::Relaxed);
        charged == 0 || charged.saturating_add(amount) <= self.capacity.load(Ordering::Relaxed)
    }

    /// Adds `amount` if it fits, or if the budget holds nothing but `own`
    /// (the charge that is growing). Returns the amount charged afterwards.
    fn try_add(&self, amount: u64, own: u64) -> Option<u64> {
        let capacity = self.capacity.load(Ordering::Relaxed);
        let mut charged = self.charged.load(Ordering::Relaxed);
        loop {
            let next = charged.saturating_add(amount);
            if charged > own && next > capacity {
                return None;
            }
            match self.charged.compare_exchange_weak(
                charged,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(next),
                Err(actual) => charged = actual,
            }
        }
    }
}

/// Charges every level from `node` up, or none. `own`: as in `try_add`.
/// Returns the level that had no room.
fn try_chain(node: &Arc<Node>, amount: u64, own: u64) -> Result<(), Arc<Node>> {
    // Peaks are recorded once every level has agreed, so an attempt that is
    // taken back at an outer level leaves no trace.
    const DEPTH: usize = 8;
    let mut reached = [0u64; DEPTH];
    for (depth, level) in node.chain().enumerate() {
        match level.try_add(amount, own) {
            Some(next) => {
                if depth < DEPTH {
                    reached[depth] = next;
                }
            }
            None => {
                for done in node.chain().take(depth) {
                    done.charged.fetch_sub(amount, Ordering::AcqRel);
                }
                return Err(Arc::clone(level));
            }
        }
    }
    note_peaks(node, |depth, level| {
        if depth < DEPTH {
            reached[depth]
        } else {
            level.charged.load(Ordering::Relaxed)
        }
    });
    Ok(())
}

fn note_peaks(node: &Arc<Node>, reached: impl Fn(usize, &Node) -> u64) {
    for (depth, level) in node.chain().enumerate() {
        level.peak.fetch_max(reached(depth, level), Ordering::Relaxed);
    }
}

/// Charges every level whatever room there is.
fn force_chain(node: &Arc<Node>, amount: u64) {
    for level in node.chain() {
        level.charged.fetch_add(amount, Ordering::AcqRel);
    }
    note_peaks(node, |_, level| level.charged.load(Ordering::Relaxed));
}

fn record_charge(node: &Arc<Node>, amount: u64, owner: u16, reserved: bool) {
    for level in node.chain() {
        level.acquired.fetch_add(amount.max(1), Ordering::Relaxed);
        level.held.add(owner, amount);
        if reserved {
            level.reserved.fetch_add(amount, Ordering::Relaxed);
        }
    }
}

fn release(node: &Arc<Node>, amount: u64, owner: u16, reserved: bool, sender: Option<u16>) {
    if amount == 0 {
        return;
    }
    if let Some(sender) = sender {
        node.sent.sub(sender, amount);
    }
    for level in node.chain() {
        level.charged.fetch_sub(amount, Ordering::AcqRel);
        level.held.sub(owner, amount);
        if reserved {
            level.reserved.fetch_sub(amount, Ordering::Relaxed);
        }
    }
    wake(&node.root);
}

fn wake(root: &Root) {
    if root.waiting.load(Ordering::Acquire) > 0 {
        let _guard = root.accountant.lock();
        root.changed.notify_all();
    }
}

/// Asks the caches charged under the levels that lack room to give it back.
fn reclaim(node: &Arc<Node>, amount: u64) -> bool {
    let mut freed_any = false;
    for level in node.chain() {
        if !level.has_reclaimers.load(Ordering::Relaxed) {
            continue;
        }
        let charged = level.charged.load(Ordering::Relaxed);
        let capacity = level.capacity.load(Ordering::Relaxed);
        let short = charged.saturating_add(amount).saturating_sub(capacity);
        if short == 0 {
            continue;
        }
        let reclaimers: Vec<Arc<dyn Reclaim>> = {
            let mut list = level.reclaimers.lock();
            list.retain(|weak| weak.strong_count() > 0);
            list.iter().filter_map(Weak::upgrade).collect()
        };
        let mut remaining = short;
        for reclaimer in reclaimers {
            let freed = reclaimer.reclaim(remaining);
            freed_any |= freed > 0;
            remaining = remaining.saturating_sub(freed);
            if remaining == 0 {
                break;
            }
        }
    }
    freed_any
}

/// A request for room.
#[derive(Default)]
pub(crate) struct Request<'a> {
    amount: u64,
    reserved: bool,
    deadline: Option<Instant>,
    /// What the charge that is growing holds already: a budget that holds
    /// nothing else counts as empty.
    own: u64,
    /// An `emit` by a worker that holds room in the same tree already: the
    /// charge of the item it is processing, or what it paid ahead. It gives
    /// that up only once the `emit` has returned, so waiting for others that
    /// hold on to their room in the same way could last for ever. The room
    /// that is sure to come back is that of what this node has sent: when
    /// none of it is left, the request is let in past the limit.
    holding: bool,
    /// The amount goes onto a link: it counts as sent by the current node.
    sent: bool,
    /// The flags that end the wait, where the caller knows them; otherwise
    /// see `pipeline_aborted`.
    stop: Option<&'a [&'a AtomicBool]>,
}

impl Request<'_> {
    /// Whoever holds room and asks for more does not queue behind requests
    /// that may be waiting for the room it holds.
    fn queues(&self) -> bool {
        self.own == 0 && !self.holding
    }

    fn is_cancelled(&self, root: &Root, accountant: &Accountant) -> bool {
        root.cancelled.load(Ordering::Acquire)
            || match self.stop {
                Some(flags) => flags.iter().any(|flag| flag.load(Ordering::Acquire)),
                None => pipeline_aborted(&accountant.aborts),
            }
    }
}

/// Whether the waiter at `position` may take room now.
///
/// An earlier waiter holds this request back only when every budget the
/// earlier one is short of is one this request would also draw from: the
/// room it waits for is then room this request would take, and it goes
/// first. An earlier waiter that is also short of a budget this request does
/// not touch cannot go yet, whatever this request does. Holding this request
/// back would not help it, and could stop the very work that frees that
/// budget (a large reservation waiting on one child must not freeze every
/// sibling's charges at the parent).
fn may_proceed(accountant: &Accountant, position: usize) -> bool {
    let me = &accountant.waiters[position];
    accountant.waiters[..position].iter().all(|earlier| {
        let mut short = earlier
            .node
            .chain()
            .filter(|level| !level.fits(earlier.amount))
            .peekable();
        if short.peek().is_none() {
            return true;
        }
        !short.all(|level| me.node.chain().any(|mine| Arc::ptr_eq(mine, level)))
    })
}

fn charge_blocking(node: &Arc<Node>, request: Request<'_>) -> Result<(), BudgetError> {
    let Request {
        amount,
        reserved,
        deadline,
        own,
        holding,
        sent,
        ..
    } = request;
    let root = &node.root;
    let try_now = || {
        (amount == 0 || !request.queues() || root.waiting.load(Ordering::Acquire) == 0)
            && try_chain(node, amount, own).is_ok()
    };
    // Caches give room back before anyone is made to wait.
    if try_now() || (reclaim(node, amount) && try_now()) {
        let owner = current_owner();
        if sent {
            node.sent.add(owner, amount);
        }
        record_charge(node, amount, owner, reserved);
        return Ok(());
    }
    if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
        return Err(BudgetError::Timeout);
    }

    let scope = WaitScope::start();
    let owner = scope.owner();
    let id = {
        let mut accountant = root.accountant.lock();
        let id = accountant.next_id;
        accountant.next_id += 1;
        accountant.waiters.push(Waiter {
            id,
            node: Arc::clone(node),
            amount,
            owner,
            since: Instant::now(),
        });
        root.waiting.fetch_add(1, Ordering::AcqRel);
        id
    };
    let result = loop {
        {
            let mut accountant = root.accountant.lock();
            let position = accountant
                .waiters
                .iter()
                .position(|waiter| waiter.id == id)
                .expect("waiter is queued");
            let mut granted = (!request.queues() || may_proceed(&accountant, position))
                && try_chain(node, amount, own).is_ok();
            if !granted && holding && node.sent.get(owner as usize) == 0 {
                force_chain(node, amount);
                granted = true;
            }
            if granted {
                // Counted before the lock is dropped, so that the next worker
                // of this node does not find nothing sent as well.
                if sent {
                    node.sent.add(owner, amount);
                }
                break Ok(());
            }
            if request.is_cancelled(root, &accountant) {
                break Err(BudgetError::Cancelled);
            }
            if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                break Err(BudgetError::Timeout);
            }
            root.changed.wait_for(&mut accountant, WAIT_POLL);
        }
        // Outside the lock: a cache dropping entries releases charges, and a
        // release takes the lock to wake waiters.
        reclaim(node, amount);
    };
    {
        let mut accountant = root.accountant.lock();
        accountant.waiters.retain(|waiter| waiter.id != id);
        root.waiting.fetch_sub(1, Ordering::AcqRel);
        // Whoever was queued behind this request may be able to go now.
        root.changed.notify_all();
    }
    let nanos = scope.finish();
    node.wait_nanos.fetch_add(nanos, Ordering::Relaxed);
    node.waits.fetch_add(1, Ordering::Relaxed);
    node.wait_by_owner.add(owner, nanos);
    if result.is_ok() {
        record_charge(node, amount, owner, reserved);
    }
    result
}

/// A named, bounded amount of a resource. Cloning gives another handle to the
/// same budget.
#[derive(Clone)]
pub struct Budget {
    node: Arc<Node>,
}

impl fmt::Debug for Budget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Budget")
            .field("name", &self.node.name)
            .field("capacity", &self.capacity())
            .field("charged", &self.charged())
            .finish()
    }
}

impl Budget {
    /// A budget of its own, with nothing above it.
    pub fn new(name: impl Into<String>, capacity: u64) -> Self {
        Self::build(name.into(), capacity, None)
    }

    /// A budget inside this one: a charge to it also counts here.
    pub fn child(&self, name: impl Into<String>, capacity: u64) -> Self {
        Self::build(name.into(), capacity, Some(Arc::clone(&self.node)))
    }

    fn build(name: String, capacity: u64, parent: Option<Arc<Node>>) -> Self {
        let root = match &parent {
            Some(parent) => Arc::clone(&parent.root),
            None => Arc::new(Root {
                accountant: Mutex::new(Accountant::default()),
                changed: Condvar::new(),
                waiting: AtomicUsize::new(0),
                cancelled: AtomicBool::new(false),
            }),
        };
        Self {
            node: Arc::new(Node {
                name: name.into(),
                capacity: AtomicU64::new(capacity),
                charged: AtomicU64::new(0),
                reserved: AtomicU64::new(0),
                peak: AtomicU64::new(0),
                acquired: AtomicU64::new(0),
                wait_nanos: AtomicU64::new(0),
                waits: AtomicU64::new(0),
                parent,
                root,
                held: OwnerTable::new(),
                sent: OwnerTable::new(),
                wait_by_owner: OwnerTable::new(),
                reclaimers: Mutex::new(Vec::new()),
                has_reclaimers: AtomicBool::new(false),
            }),
        }
    }

    /// The name given to [`Budget::new`] or [`Budget::child`]. It labels the
    /// budget in snapshots and deadlock reports.
    pub fn name(&self) -> &str {
        &self.node.name
    }

    /// The capacity now, in the budget's unit (bytes, for memory). It is not
    /// a hard ceiling: a request larger than the whole capacity is admitted
    /// when the budget is empty, a worker that holds room in the budget
    /// already may be let in past it to `emit` its item, and charges held when
    /// [`set_capacity`](Self::set_capacity) lowers it stay. So
    /// [`charged`](Self::charged) and [`peak`](Self::peak) can exceed it.
    pub fn capacity(&self) -> u64 {
        self.node.capacity.load(Ordering::Relaxed)
    }

    /// Changes the capacity. Charges already held stay; a smaller capacity
    /// only holds back new ones until enough has been released.
    pub fn set_capacity(&self, capacity: u64) {
        self.node.capacity.store(capacity, Ordering::Relaxed);
        wake(&self.node.root);
    }

    /// The amount charged now: every charge and reservation held on this
    /// budget and on the budgets inside it.
    pub fn charged(&self) -> u64 {
        self.node.charged.load(Ordering::Relaxed)
    }

    /// A budget sized from the memory available now: `fraction` of what the
    /// operating system reports as available, and at least `floor`. Where
    /// available memory cannot be read, the budget is `floor`.
    pub fn from_available_memory(name: impl Into<String>, fraction: f64, floor: u64) -> Self {
        let available = crate::resources::available_memory_bytes().unwrap_or(0);
        Self::new(name, ((available as f64 * fraction) as u64).max(floor))
    }

    /// Keeps this budget's capacity in step with the machine: every
    /// `interval`, it becomes `fraction` of the memory this budget could
    /// have (what is available now, plus what this budget already holds),
    /// clamped to `floor..=ceiling`. When another process takes memory, the
    /// budget shrinks (charges already held stay; new ones wait); when it
    /// frees memory, the budget grows back. What this budget holds is added
    /// back before the fraction is taken, so its own use neither shrinks it
    /// nor, once allocated, lets it creep up.
    ///
    /// The budget is only as good as the machine's count of available
    /// memory. On Apple systems that count is free plus inactive pages, and
    /// on a machine busy with other work it has stayed level while this
    /// process took 768 MiB: the budget then has nothing to follow down, and
    /// rises by `fraction` of what it holds.
    ///
    /// Runs on a background thread that ends once every handle to the
    /// budget (and every charge on it) is gone. Does nothing where available
    /// memory cannot be read.
    pub fn follow_available_memory(&self, fraction: f64, floor: u64, ceiling: u64, interval: Duration) {
        if crate::resources::available_memory_bytes().is_none() {
            return;
        }
        let node = Arc::downgrade(&self.node);
        let name = format!("pipe-budget-{}", self.node.name);
        let _ = std::thread::Builder::new().name(name).spawn(move || {
            loop {
                let Some(node) = node.upgrade() else { return };
                if let Some(available) = crate::resources::available_memory_bytes() {
                    let charged = node.charged.load(Ordering::Relaxed);
                    let capacity = (available.saturating_add(charged) as f64 * fraction) as u64;
                    let capacity = capacity.clamp(floor, ceiling.max(floor));
                    Budget { node }.set_capacity(capacity);
                } else {
                    drop(node);
                }
                std::thread::sleep(interval);
            }
        });
    }

    /// The most that was ever charged at once: the highest value
    /// [`charged`](Self::charged) has reached. It is never reset. It can
    /// exceed the capacity, for the reasons given at
    /// [`capacity`](Self::capacity).
    pub fn peak(&self) -> u64 {
        self.node.peak.load(Ordering::Relaxed)
    }

    /// Room left here and in every budget above, whichever is least.
    pub fn headroom(&self) -> u64 {
        self.node
            .chain()
            .map(|level| {
                level
                    .capacity
                    .load(Ordering::Relaxed)
                    .saturating_sub(level.charged.load(Ordering::Relaxed))
            })
            .min()
            .unwrap_or(0)
    }

    /// Like `headroom`, counting what caches would give up on request as
    /// room.
    pub(crate) fn headroom_with_reclaim(&self) -> u64 {
        self.node
            .chain()
            .map(|level| {
                let reclaimable: u64 = if level.has_reclaimers.load(Ordering::Relaxed) {
                    let list: Vec<Arc<dyn Reclaim>> = level
                        .reclaimers
                        .lock()
                        .iter()
                        .filter_map(Weak::upgrade)
                        .collect();
                    list.iter().map(|reclaimer| reclaimer.reclaimable()).sum()
                } else {
                    0
                };
                level
                    .capacity
                    .load(Ordering::Relaxed)
                    .saturating_add(reclaimable)
                    .saturating_sub(level.charged.load(Ordering::Relaxed))
            })
            .min()
            .unwrap_or(0)
    }

    /// The smallest capacity of this budget and those above it.
    pub fn tightest_capacity(&self) -> u64 {
        self.node
            .chain()
            .map(|level| level.capacity.load(Ordering::Relaxed))
            .min()
            .unwrap_or(0)
    }

    /// Charges `amount`, waiting for room. Fails only when cancelled.
    pub fn charge(&self, amount: u64) -> Result<Charge, BudgetError> {
        self.charge_until(amount, None)
    }

    /// Like [`charge`](Self::charge), but waits at most `timeout`. Fails with
    /// [`BudgetError::Timeout`] if there is still no room then, and with
    /// [`BudgetError::Cancelled`] if the budget is cancelled or its pipeline
    /// aborts first. A zero timeout makes one attempt, which succeeds only
    /// if there is room and nobody is waiting, as with
    /// [`try_charge`](Self::try_charge). An `amount` larger than the whole
    /// budget is granted once the budget is empty, as with `charge`.
    pub fn charge_timeout(&self, amount: u64, timeout: Duration) -> Result<Charge, BudgetError> {
        self.charge_until(amount, deadline_after(timeout))
    }

    fn charge_until(&self, amount: u64, deadline: Option<Instant>) -> Result<Charge, BudgetError> {
        let request = Request { amount, deadline, ..Default::default() };
        charge_blocking(&self.node, request)?;
        Ok(self.granted(amount, false))
    }

    /// Charges what a worker is about to make, before it makes it. `stop`:
    /// the flags that end the wait.
    pub(crate) fn charge_ahead(
        &self,
        amount: u64,
        stop: &[&AtomicBool],
    ) -> Result<Charge, BudgetError> {
        let request = Request { amount, stop: Some(stop), ..Default::default() };
        charge_blocking(&self.node, request)?;
        Ok(self.granted(amount, false))
    }

    /// The charge for an item of `weight` going onto a link: `paid` (what
    /// was charged ahead, or the charge of an input that is passed on)
    /// brought to that weight, or a new one.
    pub(crate) fn charge_sent(
        &self,
        weight: u64,
        paid: Option<Charge>,
        stop: &[&AtomicBool],
        deadline: Option<Instant>,
    ) -> Result<Charge, BudgetError> {
        let mut request = Request {
            amount: weight,
            deadline,
            sent: true,
            stop: Some(stop),
            ..Default::default()
        };
        let Some(mut charge) = paid.filter(|charge| charge.is_in(self)) else {
            request.holding = input_charge_in_tree_of(self);
            charge_blocking(&self.node, request)?;
            let mut charge = self.granted(weight, false);
            charge.sender = Some(charge.owner);
            return Ok(charge);
        };
        let sender = current_owner();
        if weight > charge.amount {
            request.amount = weight - charge.amount;
            request.own = charge.amount;
            request.holding = true;
            charge_blocking(&self.node, request)?;
            charge.rehome(weight - charge.amount);
        } else {
            charge.shrink(charge.amount - weight);
            charge.amount = weight;
        }
        // What it held before counts as sent by this node too, now.
        let before = charge.amount.min(weight);
        if let Some(earlier) = charge.sender.replace(sender) {
            self.node.sent.sub(earlier, before);
        }
        self.node.sent.add(sender, before);
        charge.amount = weight;
        Ok(charge)
    }

    /// Charges `amount` if there is room now and nobody is waiting.
    pub fn try_charge(&self, amount: u64) -> Option<Charge> {
        let node = &self.node;
        if node.root.waiting.load(Ordering::Acquire) != 0 {
            return None;
        }
        if try_chain(node, amount, 0).is_err()
            && (!reclaim(node, amount) || try_chain(node, amount, 0).is_err()) {
                return None;
            }
        record_charge(node, amount, current_owner(), false);
        Some(self.granted(amount, false))
    }

    /// Reserves `amount` for work whose size is known before it starts. All
    /// of it is granted or none; nothing is held while waiting.
    pub fn reserve(&self, amount: u64) -> Result<Charge, BudgetError> {
        self.reserve_until(amount, None)
    }

    /// Like [`reserve`](Self::reserve), but waits at most `timeout`. The wait
    /// ends as it does for [`charge_timeout`](Self::charge_timeout): with
    /// [`BudgetError::Timeout`], or with [`BudgetError::Cancelled`] if the
    /// budget is cancelled or its pipeline aborts first.
    pub fn reserve_timeout(&self, amount: u64, timeout: Duration) -> Result<Charge, BudgetError> {
        self.reserve_until(amount, deadline_after(timeout))
    }

    fn reserve_until(&self, amount: u64, deadline: Option<Instant>) -> Result<Charge, BudgetError> {
        let request = Request { amount, deadline, reserved: true, ..Default::default() };
        charge_blocking(&self.node, request)?;
        Ok(self.granted(amount, true))
    }

    /// Charges `bytes` and ties the charge to `value`: it is released when the
    /// value is dropped. Share the result in an `Arc` to count shared data
    /// once however many references there are.
    pub fn hold<T>(&self, value: T, bytes: u64) -> Result<Charged<T>, BudgetError> {
        Ok(Charged {
            value,
            charge: self.charge(bytes)?,
        })
    }

    fn granted(&self, amount: u64, reserved: bool) -> Charge {
        Charge {
            node: Arc::clone(&self.node),
            amount,
            owner: current_owner(),
            reserved,
            sender: None,
        }
    }

    /// Whether the budget was cancelled (`cancel`), as opposed to a pipeline
    /// that uses it having aborted.
    pub(crate) fn is_cancelled(&self) -> bool {
        self.node.root.cancelled.load(Ordering::Acquire)
    }

    /// Wakes every waiter with `BudgetError::Cancelled`, on this budget and
    /// all others of its tree. Later waits fail the same way.
    ///
    /// Do this once the pipelines that use the budget are done. An item that
    /// waits for it in a running pipeline is lost, so that run fails.
    pub fn cancel(&self) {
        self.node.root.cancelled.store(true, Ordering::Release);
        let _guard = self.node.root.accountant.lock();
        self.node.root.changed.notify_all();
    }

    pub(crate) fn attach_abort(&self, abort: &Arc<AtomicBool>) {
        let mut accountant = self.node.root.accountant.lock();
        accountant.aborts.retain(|flag| flag.strong_count() > 0);
        if !accountant
            .aborts
            .iter()
            .any(|flag| flag.upgrade().is_some_and(|flag| Arc::ptr_eq(&flag, abort)))
        {
            accountant.aborts.push(Arc::downgrade(abort));
        }
    }

    pub(crate) fn add_reclaimer(&self, reclaimer: Weak<dyn Reclaim>) {
        for level in self.node.chain() {
            level.reclaimers.lock().push(reclaimer.clone());
            level.has_reclaimers.store(true, Ordering::Relaxed);
        }
    }

    pub(crate) fn same_as(&self, other: &Budget) -> bool {
        Arc::ptr_eq(&self.node, &other.node)
    }

    pub(crate) fn same_tree(&self, other: &Budget) -> bool {
        Arc::ptr_eq(&self.node.root, &other.node.root)
    }

    pub(crate) fn held_by(&self, owner: usize) -> u64 {
        self.node.held.get(owner)
    }

    pub(crate) fn wait_nanos_of(&self, owner: usize) -> u64 {
        self.node.wait_by_owner.get(owner)
    }

    pub(crate) fn acquired(&self) -> u64 {
        self.node.acquired.load(Ordering::Relaxed)
    }

    pub(crate) fn waiting(&self) -> usize {
        self.node.root.waiting.load(Ordering::Acquire)
    }

    #[allow(dead_code)]
    /// How long the longest-waiting request of this tree has waited.
    pub(crate) fn oldest_wait(&self) -> Option<Duration> {
        let accountant = self.node.root.accountant.lock();
        accountant
            .waiters
            .iter()
            .map(|waiter| waiter.since.elapsed())
            .max()
    }

    /// The budget's counters at this moment, for telemetry. Takes the lock
    /// shared by the budget's tree for a moment, to count the waiters.
    pub fn snapshot(&self) -> BudgetSnapshot {
        let node = &self.node;
        let waiters = {
            let accountant = node.root.accountant.lock();
            accountant
                .waiters
                .iter()
                .filter(|waiter| Arc::ptr_eq(&waiter.node, node))
                .count()
        };
        BudgetSnapshot {
            name: node.name.to_string(),
            parent: node.parent.as_ref().map(|parent| parent.name.to_string()),
            capacity: node.capacity.load(Ordering::Relaxed),
            charged: node.charged.load(Ordering::Relaxed),
            reserved: node.reserved.load(Ordering::Relaxed),
            peak: node.peak.load(Ordering::Relaxed),
            wait: Duration::from_nanos(node.wait_nanos.load(Ordering::Relaxed)),
            waits: node.waits.load(Ordering::Relaxed),
            waiters,
        }
    }

    /// Describes who waits on this budget's tree and who holds what, for a
    /// deadlock report. `owner_name` turns an owner slot into a name.
    pub(crate) fn contention(&self, owner_name: &dyn Fn(usize) -> String) -> Vec<String> {
        let accountant = self.node.root.accountant.lock();
        let mut lines = Vec::new();
        let mut seen: Vec<Arc<Node>> = Vec::new();
        for waiter in &accountant.waiters {
            let blocked_on: Vec<&Arc<Node>> = waiter
                .node
                .chain()
                .filter(|level| !level.fits(waiter.amount))
                .collect();
            let on = if blocked_on.is_empty() {
                format!("`{}` (queued behind an earlier request)", waiter.node.name)
            } else {
                blocked_on
                    .iter()
                    .map(|level| format!("`{}`", level.name))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            lines.push(format!(
                "waiter: {} wants {} of `{}`, held up on {} for {:.1} s",
                owner_name(waiter.owner as usize),
                waiter.amount,
                waiter.node.name,
                on,
                waiter.since.elapsed().as_secs_f64()
            ));
            for level in waiter.node.chain() {
                if !seen.iter().any(|known| Arc::ptr_eq(known, level)) {
                    seen.push(Arc::clone(level));
                }
            }
        }
        for level in seen {
            let holders = level
                .held
                .nonzero()
                .into_iter()
                .map(|(owner, amount)| format!("{} holds {}", owner_name(owner), amount))
                .collect::<Vec<_>>()
                .join("; ");
            lines.push(format!(
                "budget `{}`: {} of {} charged; {}",
                level.name,
                level.charged.load(Ordering::Relaxed),
                level.capacity.load(Ordering::Relaxed),
                if holders.is_empty() {
                    "no holders recorded".to_string()
                } else {
                    holders
                }
            ));
        }
        lines
    }
}

/// A [`Budget`]'s counters at one moment, from [`Budget::snapshot`] or
/// [`PipefitterSnapshot::budgets`](crate::PipefitterSnapshot::budgets). Amounts are in
/// the budget's unit (bytes, for memory).
#[derive(Clone, Debug)]
pub struct BudgetSnapshot {
    /// The budget's name.
    pub name: String,
    /// The name of the budget this one sits inside. `None` for a budget with
    /// nothing above it.
    pub parent: Option<String>,
    /// The capacity when the snapshot was taken. Not a hard ceiling: see
    /// [`Budget::capacity`].
    pub capacity: u64,
    /// The amount charged then, counting charges to the budgets inside this
    /// one.
    pub charged: u64,
    /// The part of `charged` that is reservations.
    pub reserved: u64,
    /// The most ever charged at once. It can exceed `capacity`: a request
    /// larger than the whole budget is admitted when the budget is empty.
    pub peak: u64,
    /// Total time requests waited for this budget.
    pub wait: Duration,
    /// Requests that had to wait and have stopped waiting, whether they
    /// were granted, cancelled or timed out. Like `wait` and `waiters`, a
    /// request is counted on the budget it named, also when the budget that
    /// lacked room was one above it.
    pub waits: u64,
    /// Requests waiting now.
    pub waiters: usize,
}

/// An amount held in a budget. Dropping it gives the amount back.
pub struct Charge {
    node: Arc<Node>,
    amount: u64,
    owner: u16,
    reserved: bool,
    /// The node that put the item it is for on a link.
    sender: Option<u16>,
}

impl fmt::Debug for Charge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Charge")
            .field("budget", &self.node.name)
            .field("amount", &self.amount)
            .finish()
    }
}

impl Charge {
    /// The amount this charge holds now. [`split`](Self::split),
    /// [`merge`](Self::merge), [`resize`](Self::resize) and
    /// [`try_resize`](Self::try_resize) change it.
    pub fn amount(&self) -> u64 {
        self.amount
    }

    /// The name of the budget the charge was made on. The charge also
    /// counts in every budget above that one.
    pub fn budget_name(&self) -> &str {
        &self.node.name
    }

    pub(crate) fn is_in(&self, budget: &Budget) -> bool {
        Arc::ptr_eq(&self.node, &budget.node)
    }

    fn in_tree_of(&self, budget: &Budget) -> bool {
        Arc::ptr_eq(&self.node.root, &budget.node.root)
    }

    /// Takes `amount` out of this charge as a charge of its own (for an item
    /// that was split). Takes everything if `amount` is larger.
    pub fn split(&mut self, amount: u64) -> Charge {
        let amount = amount.min(self.amount);
        self.amount -= amount;
        Charge {
            node: Arc::clone(&self.node),
            amount,
            owner: self.owner,
            reserved: self.reserved,
            sender: self.sender,
        }
    }

    /// Adds `other` to this charge (for items that were merged). Gives
    /// `other` back if it is in a different budget.
    pub fn merge(&mut self, mut other: Charge) -> Result<(), Charge> {
        if !Arc::ptr_eq(&self.node, &other.node) || self.reserved != other.reserved {
            return Err(other);
        }
        if other.owner != self.owner {
            for level in self.node.chain() {
                level.held.sub(other.owner, other.amount);
                level.held.add(self.owner, other.amount);
            }
        }
        if other.sender != self.sender {
            if let Some(sender) = other.sender {
                self.node.sent.sub(sender, other.amount);
            }
            if let Some(sender) = self.sender {
                self.node.sent.add(sender, other.amount);
            }
        }
        self.amount += other.amount;
        other.amount = 0;
        Ok(())
    }

    /// Grows or shrinks the charge to `amount`. Growing waits for room and
    /// keeps what is already held while it waits. It does not queue behind
    /// requests that came earlier, since they may be waiting for the room
    /// this charge holds, and a budget that holds nothing but this charge
    /// counts as empty. Two charges that each hold a part of the budget and
    /// both wait to grow can still wait for each other.
    pub fn resize(&mut self, amount: u64) -> Result<(), BudgetError> {
        if amount > self.amount {
            let extra = amount - self.amount;
            let request = Request {
                amount: extra,
                own: self.amount,
                reserved: self.reserved,
                ..Default::default()
            };
            charge_blocking(&self.node, request)?;
            self.rehome(extra);
            if let Some(sender) = self.sender {
                self.node.sent.add(sender, extra);
            }
        } else {
            self.shrink(self.amount - amount);
        }
        self.amount = amount;
        Ok(())
    }

    /// Like `resize`, but never waits: fails if growing does not fit now.
    pub fn try_resize(&mut self, amount: u64) -> bool {
        if amount > self.amount {
            let extra = amount - self.amount;
            if self.node.root.waiting.load(Ordering::Acquire) != 0
                || try_chain(&self.node, extra, 0).is_err()
            {
                return false;
            }
            record_charge(&self.node, extra, self.owner, self.reserved);
            if let Some(sender) = self.sender {
                self.node.sent.add(sender, extra);
            }
        } else {
            self.shrink(self.amount - amount);
        }
        self.amount = amount;
        true
    }

    /// `charge_blocking` recorded `extra` under the calling thread's owner;
    /// move it to this charge's owner if they differ.
    fn rehome(&self, extra: u64) {
        let current = current_owner();
        if current != self.owner {
            for level in self.node.chain() {
                level.held.sub(current, extra);
                level.held.add(self.owner, extra);
            }
        }
    }

    fn shrink(&self, less: u64) {
        release(&self.node, less, self.owner, self.reserved, self.sender);
    }
}

impl Drop for Charge {
    fn drop(&mut self) {
        release(&self.node, self.amount, self.owner, self.reserved, self.sender);
    }
}

/// A value together with the charge for it.
pub struct Charged<T> {
    value: T,
    charge: Charge,
}

impl<T> Charged<T> {
    /// The charge held for the value.
    pub fn charge(&self) -> &Charge {
        &self.charge
    }

    /// The charge held for the value, to change it: [`Charge::resize`] when
    /// the value grows or shrinks, [`Charge::split`] when part of it is
    /// handed on.
    pub fn charge_mut(&mut self) -> &mut Charge {
        &mut self.charge
    }

    /// Separates the value from its charge. The two are no longer tied: the
    /// amount is given back when the returned [`Charge`] is dropped, whether
    /// or not the value is still alive.
    pub fn into_parts(self) -> (T, Charge) {
        (self.value, self.charge)
    }
}

impl<T> std::ops::Deref for Charged<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.value
    }
}

impl<T> std::ops::DerefMut for Charged<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.value
    }
}

pub(crate) fn set_input_charge(charge: Option<Charge>) {
    INPUT_CHARGE.with(|cell| *cell.borrow_mut() = charge);
}

pub(crate) fn clear_input_charge() {
    // Taken out before it is dropped: the drop may wake waiters.
    let charge = INPUT_CHARGE.with(|cell| cell.borrow_mut().take());
    drop(charge);
}

/// Inside a node's `process`: takes over the charge of the item being
/// processed, for a node that keeps the item (or what it holds) in its state.
/// Without this the charge is released when `process` returns. `None` if the
/// input link charges no budget, or the charge was already taken.
pub fn take_input_charge() -> Option<Charge> {
    INPUT_CHARGE.with(|cell| cell.borrow_mut().take())
}

/// Inside a node's `process`: the next `emit` passes the input item's charge
/// on instead of charging again, for a node that re-emits the item it was
/// given. It applies when the output link charges the same budget; the charge
/// is resized to the output's weight.
pub fn forward_input_charge() {
    let charge = take_input_charge();
    FORWARD_CHARGE.with(|cell| *cell.borrow_mut() = charge);
}

/// Whether the item being processed holds a charge in `budget`'s tree.
pub(crate) fn input_charge_in_tree_of(budget: &Budget) -> bool {
    INPUT_CHARGE.with(|cell| cell.borrow().as_ref().is_some_and(|charge| charge.in_tree_of(budget)))
}

pub(crate) fn set_forward_charge(charge: Option<Charge>) {
    let old = FORWARD_CHARGE.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), charge));
    drop(old);
}

/// Releases a charge set aside for an `emit` that did not come.
pub(crate) fn clear_forward_charge() {
    // Taken out before it is dropped: the drop may wake waiters.
    let charge = FORWARD_CHARGE.with(|cell| cell.borrow_mut().take());
    drop(charge);
}

pub(crate) fn take_forward_charge() -> Option<Charge> {
    FORWARD_CHARGE.with(|cell| cell.borrow_mut().take())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn nested_charge_counts_in_both_and_either_can_block() {
        let total = Budget::new("total", 100);
        let frames = total.child("frames", 60);
        let candidates = total.child("candidates", 60);

        let a = frames.charge(50).unwrap();
        assert_eq!(frames.charged(), 50);
        assert_eq!(total.charged(), 50);
        // The inner budget is full.
        assert!(frames.try_charge(20).is_none());
        // The outer budget is what stops this one.
        assert!(candidates.try_charge(55).is_none());
        let b = candidates.charge(50).unwrap();
        assert_eq!(total.charged(), 100);
        assert_eq!(total.snapshot().peak, 100);
        drop(a);
        drop(b);
        assert_eq!(total.charged(), 0);
        assert_eq!(frames.charged(), 0);
    }

    #[test]
    fn oversized_request_is_admitted_when_empty() {
        let budget = Budget::new("small", 10);
        let big = budget.charge(1000).unwrap();
        assert!(budget.try_charge(1).is_none());
        drop(big);
        assert!(budget.try_charge(1).is_some());
    }

    #[test]
    fn large_request_is_not_starved_by_small_ones() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let budget = Budget::new("b", 12 * GIB);
        let stop = Arc::new(AtomicBool::new(false));
        let small_done = Arc::new(AtomicU64::new(0));
        let mut small = Vec::new();
        // A stream of 1 MiB requests that keeps about 4 GiB charged at all
        // times: left to itself it never leaves room for 10 GiB.
        for _ in 0..8 {
            let budget = budget.clone();
            let stop = Arc::clone(&stop);
            let small_done = Arc::clone(&small_done);
            small.push(thread::spawn(move || {
                let mut held = std::collections::VecDeque::new();
                while !stop.load(Ordering::Relaxed) {
                    match budget.try_charge(MIB) {
                        Some(charge) => {
                            held.push_back(charge);
                            small_done.fetch_add(1, Ordering::Relaxed);
                            if held.len() > 512 {
                                held.pop_front();
                            }
                        }
                        // Somebody is waiting, or the budget is full.
                        None => {
                            held.pop_front();
                            thread::yield_now();
                        }
                    }
                }
            }));
        }
        while budget.charged() < 3 * GIB {
            thread::yield_now();
        }
        for _ in 0..5 {
            assert!(budget.charged() > 2 * GIB, "the stream alone leaves no room");
            let charge = budget
                .reserve_timeout(10 * GIB, Duration::from_secs(5))
                .expect("the large request is granted");
            assert_eq!(charge.amount(), 10 * GIB);
            assert!(budget.charged() <= budget.capacity());
            drop(charge);
            let before = small_done.load(Ordering::Relaxed);
            while small_done.load(Ordering::Relaxed) < before + 4096
                || budget.charged() < 3 * GIB
            {
                thread::yield_now();
            }
        }
        stop.store(true, Ordering::Relaxed);
        for handle in small {
            handle.join().unwrap();
        }
        assert_eq!(budget.charged(), 0);
    }

    #[test]
    fn cancel_releases_waiters() {
        let budget = Budget::new("b", 10);
        let _held = budget.charge(10).unwrap();
        let waiters: Vec<_> = (0..16)
            .map(|_| {
                let budget = budget.clone();
                thread::spawn(move || budget.charge(5).map(|_| ()))
            })
            .collect();
        thread::sleep(Duration::from_millis(30));
        let started = Instant::now();
        budget.cancel();
        for waiter in waiters {
            assert_eq!(waiter.join().unwrap(), Err(BudgetError::Cancelled));
        }
        assert!(started.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn split_merge_and_resize_keep_the_total() {
        let budget = Budget::new("b", 100);
        let mut charge = budget.charge(60).unwrap();
        let part = charge.split(20);
        assert_eq!((charge.amount(), part.amount()), (40, 20));
        assert_eq!(budget.charged(), 60);
        charge.merge(part).unwrap();
        assert_eq!(charge.amount(), 60);
        charge.resize(90).unwrap();
        assert_eq!(budget.charged(), 90);
        assert!(!charge.try_resize(200));
        charge.resize(10).unwrap();
        assert_eq!(budget.charged(), 10);
        drop(charge);
        assert_eq!(budget.charged(), 0);
    }

    #[test]
    fn shared_value_is_charged_once() {
        let budget = Budget::new("b", 100);
        let shared = Arc::new(budget.hold(vec![0u8; 40], 40).unwrap());
        let clones: Vec<_> = (0..5).map(|_| Arc::clone(&shared)).collect();
        assert_eq!(budget.charged(), 40);
        drop(shared);
        assert_eq!(budget.charged(), 40);
        drop(clones);
        assert_eq!(budget.charged(), 0);
    }

    #[test]
    fn lowering_capacity_holds_back_new_charges_only() {
        let budget = Budget::new("b", 100);
        let held = budget.charge(80).unwrap();
        budget.set_capacity(50);
        assert_eq!(budget.charged(), 80);
        assert!(budget.try_charge(10).is_none());
        drop(held);
        assert!(budget.try_charge(50).is_some());
    }
}
