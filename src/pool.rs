//! Bounded pools of reusable buffers.
//!
//! A pool hands out buffers and takes them back when the lease is dropped.
//! Unlike `with_reusable_output`, which makes a new buffer whenever none is
//! waiting, a bounded pool has a ceiling: `acquire` waits when every buffer is
//! out. A pool charged to a budget holds the charge for as long as a buffer
//! exists, leased or not.

use crate::budget::{Budget, BudgetError, Charge, OwnerTable, WaitScope};
use parking_lot::{Condvar, Mutex};
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const WAIT_POLL: Duration = Duration::from_millis(2);

/// Why a [`Pool`] handed out no buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolError {
    /// Every buffer is out and no more may be made (`try_acquire`).
    Exhausted,
    /// `acquire_timeout` waited its whole `timeout` and still no buffer had
    /// come back, nor was there room (under the pool's ceiling and in its
    /// budget) to make one.
    Timeout,
    /// The pool was closed or its pipeline aborted while waiting.
    Cancelled,
}

impl fmt::Display for PoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PoolError::Exhausted => write!(f, "pool is exhausted"),
            PoolError::Timeout => write!(f, "pool wait timed out"),
            PoolError::Cancelled => write!(f, "pool wait was cancelled"),
        }
    }
}

impl std::error::Error for PoolError {}

/// How a pool is bounded and charged.
#[derive(Clone, Debug, Default)]
pub struct PoolLimits {
    max_buffers: Option<usize>,
    max_bytes: Option<u64>,
    buffer_bytes: u64,
    budget: Option<Budget>,
}

impl PoolLimits {
    /// No ceiling: a buffer is made whenever none is waiting (the behaviour
    /// of `with_reusable_output`).
    pub fn opportunistic() -> Self {
        Self::default()
    }

    /// At most `count` buffers exist at once.
    pub fn max_buffers(mut self, count: usize) -> Self {
        self.max_buffers = Some(count);
        self
    }

    /// The size of one buffer, used for `max_bytes` and for the budget.
    /// It defaults to 0. With 0, `max_bytes` sets no ceiling and a pool
    /// [`charged_to`](Self::charged_to) a budget charges nothing. The pool
    /// does not measure its buffers: this number is taken as given.
    pub fn buffer_bytes(mut self, bytes: u64) -> Self {
        self.buffer_bytes = bytes;
        self
    }

    /// At most this many bytes of buffers exist at once (needs
    /// `buffer_bytes`).
    pub fn max_bytes(mut self, bytes: u64) -> Self {
        self.max_bytes = Some(bytes);
        self
    }

    /// Each buffer is charged `buffer_bytes` to `budget` while it exists.
    /// Set [`buffer_bytes`](Self::buffer_bytes) as well: it defaults to 0,
    /// and then nothing is charged.
    ///
    /// A buffer stays charged while it sits idle in the pool, until
    /// [`Pool::trim`] or [`PoolLease::into_inner`] takes it out. Idle
    /// buffers are not counted as room the scalers could get back (only
    /// caches are), so a warm pool can leave its budget with no headroom
    /// and hold a scaling node at its current worker count.
    pub fn charged_to(mut self, budget: &Budget) -> Self {
        self.budget = Some(budget.clone());
        self
    }

    fn ceiling(&self) -> usize {
        let by_bytes = match self.max_bytes {
            Some(bytes) if self.buffer_bytes > 0 => {
                usize::try_from(bytes / self.buffer_bytes).unwrap_or(usize::MAX)
            }
            _ => usize::MAX,
        };
        self.max_buffers.unwrap_or(usize::MAX).min(by_bytes)
    }
}

struct PoolState<T> {
    free: Vec<T>,
    /// Buffers that exist or are being made.
    existing: usize,
    charge: Option<Charge>,
    aborts: Vec<std::sync::Weak<AtomicBool>>,
}

pub(crate) struct PoolShared {
    pub(crate) name: String,
    pub(crate) buffer_bytes: u64,
    pub(crate) ceiling: usize,
    pub(crate) existing: AtomicUsize,
    pub(crate) leased: AtomicUsize,
    pub(crate) peak_existing: AtomicUsize,
    pub(crate) waits: AtomicU64,
    pub(crate) wait_nanos: AtomicU64,
    pub(crate) waiting: AtomicUsize,
    pub(crate) wait_by_owner: OwnerTable,
    /// Counts leases handed out; changes whenever the pool makes progress.
    pub(crate) acquired: AtomicU64,
    closed: AtomicBool,
}

struct PoolInner<T> {
    shared: Arc<PoolShared>,
    limits: PoolLimits,
    factory: Box<dyn Fn() -> T + Send + Sync>,
    reset: Box<dyn Fn(&mut T) + Send + Sync>,
    state: Mutex<PoolState<T>>,
    returned: Condvar,
}

/// A pool of reusable buffers. Cloning gives another handle to the same pool.
pub struct Pool<T: Send + 'static> {
    inner: Arc<PoolInner<T>>,
}

impl<T: Send + 'static> Clone for Pool<T> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

/// A [`Pool`]'s counters at one moment, from [`Pool::snapshot`] or
/// [`PiperSnapshot::pools`](crate::PiperSnapshot::pools).
#[derive(Clone, Debug)]
pub struct PoolSnapshot {
    /// The pool's name.
    pub name: String,
    /// Buffers that exist, leased or waiting.
    pub buffers: usize,
    /// Buffers out on lease now. The other `buffers - leased` sit idle in
    /// the pool.
    pub leased: usize,
    /// The most buffers that existed at once since the pool was made.
    pub peak_buffers: usize,
    /// The most buffers the pool may hold at once: the smaller of
    /// `PoolLimits::max_buffers` and `max_bytes / buffer_bytes`. `None` for
    /// a pool with no ceiling.
    pub max_buffers: Option<usize>,
    /// `buffers` times `PoolLimits::buffer_bytes`: the size of every buffer
    /// that exists, leased or idle, and what the pool holds of its budget
    /// if it is charged to one. It is 0 when `buffer_bytes` was not set,
    /// whatever the buffers really hold.
    pub bytes: u64,
    /// Total time `acquire` calls spent waiting, for a buffer to come back
    /// or for room in the budget to make one. A wait is added when it ends.
    pub wait: Duration,
    /// Acquires that had to wait and have stopped waiting, whether they got
    /// a buffer or failed.
    pub waits: u64,
    /// Acquires waiting now.
    pub waiters: usize,
}

impl PoolShared {
    pub(crate) fn snapshot(&self) -> PoolSnapshot {
        let buffers = self.existing.load(Ordering::Relaxed);
        PoolSnapshot {
            name: self.name.clone(),
            buffers,
            leased: self.leased.load(Ordering::Relaxed),
            peak_buffers: self.peak_existing.load(Ordering::Relaxed),
            max_buffers: (self.ceiling != usize::MAX).then_some(self.ceiling),
            bytes: buffers as u64 * self.buffer_bytes,
            wait: Duration::from_nanos(self.wait_nanos.load(Ordering::Relaxed)),
            waits: self.waits.load(Ordering::Relaxed),
            waiters: self.waiting.load(Ordering::Relaxed),
        }
    }
}

impl<T: Send + 'static> Pool<T> {
    /// A pool called `name`, bounded and charged as `limits` says. No buffer
    /// is made up front: `factory` makes one when a buffer is asked for,
    /// none is idle and the limits allow another. It runs on the thread
    /// that asked, outside the pool's lock. A buffer that comes back is
    /// handed out again as it was left; use [`Pool::with_reset`] to clear
    /// it on the way back.
    ///
    /// A pool with [`PoolLimits::charged_to`] also needs
    /// [`PoolLimits::buffer_bytes`]: that defaults to 0, and then the pool
    /// charges nothing to its budget.
    pub fn new(
        name: impl Into<String>,
        limits: PoolLimits,
        factory: impl Fn() -> T + Send + Sync + 'static,
    ) -> Self {
        Self::with_reset(name, limits, factory, |_| {})
    }

    /// Like `new`; `reset` is run on each buffer as it comes back.
    pub fn with_reset(
        name: impl Into<String>,
        limits: PoolLimits,
        factory: impl Fn() -> T + Send + Sync + 'static,
        reset: impl Fn(&mut T) + Send + Sync + 'static,
    ) -> Self {
        let shared = Arc::new(PoolShared {
            name: name.into(),
            buffer_bytes: limits.buffer_bytes,
            ceiling: limits.ceiling(),
            existing: AtomicUsize::new(0),
            leased: AtomicUsize::new(0),
            peak_existing: AtomicUsize::new(0),
            waits: AtomicU64::new(0),
            wait_nanos: AtomicU64::new(0),
            waiting: AtomicUsize::new(0),
            wait_by_owner: OwnerTable::new(),
            acquired: AtomicU64::new(0),
            closed: AtomicBool::new(false),
        });
        Self {
            inner: Arc::new(PoolInner {
                shared,
                limits,
                factory: Box::new(factory),
                reset: Box::new(reset),
                state: Mutex::new(PoolState {
                    free: Vec::new(),
                    existing: 0,
                    charge: None,
                    aborts: Vec::new(),
                }),
                returned: Condvar::new(),
            }),
        }
    }

    /// The name given when the pool was made. It labels the pool in
    /// snapshots and deadlock reports.
    pub fn name(&self) -> &str {
        &self.inner.shared.name
    }

    /// Takes a buffer, waiting while every buffer is out (or while the budget
    /// has no room for another). Fails only when cancelled.
    pub fn acquire(&self) -> Result<PoolLease<T>, PoolError> {
        self.acquire_until(None, false)
    }

    /// Like [`acquire`](Self::acquire), but waits at most `timeout`, then
    /// fails with [`PoolError::Timeout`]. Fails with
    /// [`PoolError::Cancelled`] if the pool is closed or its pipeline
    /// aborts while it waits. The deadline is checked about every 2 ms, so
    /// the call can return that much late.
    pub fn acquire_timeout(&self, timeout: Duration) -> Result<PoolLease<T>, PoolError> {
        self.acquire_until(Some(Instant::now() + timeout), false)
    }

    /// Takes a buffer if one is waiting or may be made now.
    pub fn try_acquire(&self) -> Result<PoolLease<T>, PoolError> {
        self.acquire_until(None, true)
    }

    fn acquire_until(
        &self,
        deadline: Option<Instant>,
        no_wait: bool,
    ) -> Result<PoolLease<T>, PoolError> {
        let inner = &self.inner;
        let shared = &inner.shared;
        let mut scope: Option<WaitScope> = None;
        let result = loop {
            let may_make = {
                let mut state = inner.state.lock();
                if let Some(value) = state.free.pop() {
                    break Ok(value);
                }
                if shared.closed.load(Ordering::Acquire)
                    || state
                        .aborts
                        .iter()
                        .any(|flag| flag.upgrade().is_some_and(|flag| flag.load(Ordering::Acquire)))
                {
                    break Err(PoolError::Cancelled);
                }
                if state.existing < shared.ceiling {
                    // The place is taken before the lock is dropped, so the
                    // ceiling holds while the buffer is being made.
                    state.existing += 1;
                    true
                } else {
                    if no_wait {
                        break Err(PoolError::Exhausted);
                    }
                    if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                        break Err(PoolError::Timeout);
                    }
                    if scope.is_none() {
                        scope = Some(WaitScope::start());
                        shared.waiting.fetch_add(1, Ordering::Relaxed);
                    }
                    inner.returned.wait_for(&mut state, WAIT_POLL);
                    false
                }
            };
            if !may_make {
                continue;
            }
            // Outside the pool's lock: charging may make a cache drop entries
            // that hold leases of this pool.
            let charge = match &inner.limits.budget {
                None => Ok(None),
                Some(budget) if no_wait => budget
                    .try_charge(shared.buffer_bytes)
                    .map(Some)
                    .ok_or(PoolError::Exhausted),
                Some(budget) => {
                    match budget.try_charge(shared.buffer_bytes) {
                        Some(charge) => Ok(Some(charge)),
                        None => {
                            if scope.is_none() {
                                scope = Some(WaitScope::start());
                                shared.waiting.fetch_add(1, Ordering::Relaxed);
                            }
                            // A short wait in the budget's queue, then back
                            // to see whether a buffer was returned meanwhile.
                            match budget.charge_timeout(shared.buffer_bytes, WAIT_POLL) {
                                Ok(charge) => Ok(Some(charge)),
                                Err(BudgetError::Cancelled) => Err(PoolError::Cancelled),
                                Err(BudgetError::Timeout) => Err(PoolError::Timeout),
                            }
                        }
                    }
                }
            };
            match charge {
                Ok(charge) => {
                    let value = (inner.factory)();
                    let mut state = inner.state.lock();
                    if let Some(charge) = charge {
                        match state.charge.as_mut() {
                            Some(total) => {
                                let _ = total.merge(charge);
                            }
                            None => state.charge = Some(charge),
                        }
                    }
                    let existing = state.existing;
                    shared.existing.store(existing, Ordering::Relaxed);
                    shared.peak_existing.fetch_max(existing, Ordering::Relaxed);
                    break Ok(value);
                }
                Err(error) => {
                    inner.state.lock().existing -= 1;
                    inner.returned.notify_one();
                    match error {
                        PoolError::Timeout if !no_wait => {
                            if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                                break Err(PoolError::Timeout);
                            }
                        }
                        other => break Err(other),
                    }
                }
            }
        };
        if let Some(scope) = scope {
            let owner = scope.owner();
            let nanos = scope.finish();
            shared.waiting.fetch_sub(1, Ordering::Relaxed);
            shared.waits.fetch_add(1, Ordering::Relaxed);
            shared.wait_nanos.fetch_add(nanos, Ordering::Relaxed);
            shared.wait_by_owner.add(owner, nanos);
        }
        result.map(|value| {
            shared.leased.fetch_add(1, Ordering::Relaxed);
            shared.acquired.fetch_add(1, Ordering::Relaxed);
            PoolLease {
                value: Some(value),
                pool: Arc::clone(inner),
            }
        })
    }

    /// Drops the buffers that are waiting and gives their budget back.
    pub fn trim(&self) {
        let dropped = {
            let mut state = self.inner.state.lock();
            let dropped = std::mem::take(&mut state.free);
            self.inner.forget(&mut state, dropped.len());
            dropped
        };
        drop(dropped);
        self.inner.returned.notify_all();
    }

    /// Makes every waiting and later `acquire` fail with `Cancelled`.
    pub fn close(&self) {
        self.inner.shared.closed.store(true, Ordering::Release);
        let _state = self.inner.state.lock();
        self.inner.returned.notify_all();
    }

    /// The pool's counters at this moment, for telemetry.
    pub fn snapshot(&self) -> PoolSnapshot {
        self.inner.shared.snapshot()
    }

    pub(crate) fn shared(&self) -> Arc<PoolShared> {
        Arc::clone(&self.inner.shared)
    }

    pub(crate) fn attach_abort(&self, abort: &Arc<AtomicBool>) {
        {
            let mut state = self.inner.state.lock();
            state.aborts.retain(|flag| flag.strong_count() > 0);
            state.aborts.push(Arc::downgrade(abort));
        }
        if let Some(budget) = &self.inner.limits.budget {
            budget.attach_abort(abort);
        }
    }

    pub(crate) fn budget(&self) -> Option<&Budget> {
        self.inner.limits.budget.as_ref()
    }
}

impl<T: Send + 'static> PoolInner<T> {
    /// `count` buffers left the pool for good.
    fn forget(&self, state: &mut PoolState<T>, count: usize) {
        state.existing -= count;
        self.shared.existing.store(state.existing, Ordering::Relaxed);
        let bytes = count as u64 * self.shared.buffer_bytes;
        let released = state.charge.as_mut().map(|charge| charge.split(bytes));
        drop(released);
    }
}

/// A buffer on loan from a pool. Dropping it returns the buffer.
pub struct PoolLease<T: Send + 'static> {
    value: Option<T>,
    pool: Arc<PoolInner<T>>,
}

impl<T: Send + 'static> PoolLease<T> {
    /// Takes the buffer out of the pool for good.
    pub fn into_inner(mut self) -> T {
        let value = self.value.take().expect("lease holds a buffer");
        self.pool.shared.leased.fetch_sub(1, Ordering::Relaxed);
        {
            let mut state = self.pool.state.lock();
            self.pool.forget(&mut state, 1);
        }
        self.pool.returned.notify_one();
        value
    }
}

impl<T: Send + 'static> std::ops::Deref for PoolLease<T> {
    type Target = T;

    fn deref(&self) -> &T {
        self.value.as_ref().expect("lease holds a buffer")
    }
}

impl<T: Send + 'static> std::ops::DerefMut for PoolLease<T> {
    fn deref_mut(&mut self) -> &mut T {
        self.value.as_mut().expect("lease holds a buffer")
    }
}

impl<T: Send + 'static> Drop for PoolLease<T> {
    fn drop(&mut self) {
        let Some(mut value) = self.value.take() else {
            return;
        };
        (self.pool.reset)(&mut value);
        self.pool.shared.leased.fetch_sub(1, Ordering::Relaxed);
        self.pool.state.lock().free.push(value);
        self.pool.returned.notify_one();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn capped_pool_never_exceeds_its_cap() {
        let made = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&made);
        let pool = Pool::new("frames", PoolLimits::default().max_buffers(4), move || {
            counter.fetch_add(1, Ordering::Relaxed);
            vec![0u8; 1024]
        });
        let out = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let workers: Vec<_> = (0..12)
            .map(|_| {
                let pool = pool.clone();
                let out = Arc::clone(&out);
                let peak = Arc::clone(&peak);
                thread::spawn(move || {
                    for _ in 0..200 {
                        let lease = pool.acquire().unwrap();
                        let now = out.fetch_add(1, Ordering::SeqCst) + 1;
                        peak.fetch_max(now, Ordering::SeqCst);
                        assert_eq!(lease.len(), 1024);
                        out.fetch_sub(1, Ordering::SeqCst);
                    }
                })
            })
            .collect();
        for worker in workers {
            worker.join().unwrap();
        }
        assert!(peak.load(Ordering::SeqCst) <= 4);
        assert!(made.load(Ordering::Relaxed) <= 4);
        assert_eq!(pool.snapshot().peak_buffers, made.load(Ordering::Relaxed));
        assert!(matches!(
            {
                let _held: Vec<_> = (0..4).map(|_| pool.acquire().unwrap()).collect();
                pool.try_acquire().map(|_| ())
            },
            Err(PoolError::Exhausted)
        ));
        assert_eq!(
            {
                let _held: Vec<_> = (0..4).map(|_| pool.acquire().unwrap()).collect();
                pool.acquire_timeout(Duration::from_millis(10)).map(|_| ())
            },
            Err(PoolError::Timeout)
        );
    }

    #[test]
    fn abort_releases_every_waiter_quickly() {
        let pool = Pool::new("frames", PoolLimits::default().max_buffers(1), || 0u64);
        let abort = Arc::new(AtomicBool::new(false));
        pool.attach_abort(&abort);
        let _held = pool.acquire().unwrap();
        let waiters: Vec<_> = (0..32)
            .map(|_| {
                let pool = pool.clone();
                thread::spawn(move || pool.acquire().map(|_| ()))
            })
            .collect();
        thread::sleep(Duration::from_millis(30));
        let started = Instant::now();
        abort.store(true, Ordering::Release);
        for waiter in waiters {
            assert_eq!(waiter.join().unwrap(), Err(PoolError::Cancelled));
        }
        assert!(started.elapsed() < Duration::from_millis(100));
    }

    #[test]
    fn buffers_stay_charged_while_they_exist() {
        let budget = Budget::new("frames", 100);
        let pool = Pool::new(
            "frames",
            PoolLimits::default().buffer_bytes(40).charged_to(&budget),
            || 0u64,
        );
        let a = pool.acquire().unwrap();
        let b = pool.acquire().unwrap();
        assert_eq!(budget.charged(), 80);
        // The budget, not a count, is the ceiling here.
        assert!(matches!(pool.try_acquire(), Err(PoolError::Exhausted)));
        drop(a);
        drop(b);
        // Returned, not freed: still charged.
        assert_eq!(budget.charged(), 80);
        assert_eq!(pool.snapshot().buffers, 2);
        pool.trim();
        assert_eq!(budget.charged(), 0);
        let taken = pool.acquire().unwrap().into_inner();
        assert_eq!(taken, 0);
        assert_eq!(budget.charged(), 0);
    }

    #[test]
    fn opportunistic_pool_makes_a_buffer_when_none_waits() {
        let pool = Pool::new("any", PoolLimits::opportunistic(), || 0u8);
        let held: Vec<_> = (0..50).map(|_| pool.acquire().unwrap()).collect();
        assert_eq!(pool.snapshot().buffers, 50);
        drop(held);
        let _again = pool.acquire().unwrap();
        assert_eq!(pool.snapshot().buffers, 50);
    }
}
