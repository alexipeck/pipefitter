//! A keyed cache that is charged to a budget and gives room back under
//! pressure.
//!
//! Entries are evicted, least recently used first, when a request on the
//! cache's budget (or a budget above it) would otherwise have to wait. An
//! entry somebody still holds a reference to is pinned and stays. A floor
//! keeps the cache from being shrunk below a set size.

use crate::budget::{Budget, BudgetError, Charge, Reclaim};
use parking_lot::{Condvar, Mutex};
use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

struct Entry<V> {
    value: Arc<V>,
    charge: Charge,
    last_used: u64,
}

struct CacheState<K, V> {
    entries: HashMap<K, Entry<V>>,
    /// Keys some caller of `get_or_insert_with` is making right now.
    making: HashSet<K>,
    clock: u64,
    bytes: u64,
}

pub(crate) struct CacheShared {
    pub(crate) name: String,
    pub(crate) bytes: AtomicU64,
    pub(crate) entries: AtomicU64,
    pub(crate) hits: AtomicU64,
    pub(crate) misses: AtomicU64,
    pub(crate) evictions: AtomicU64,
}

/// A [`Cache`]'s counters at one moment, from [`Cache::snapshot`] or
/// [`PipefitterSnapshot::caches`](crate::PipefitterSnapshot::caches). The three
/// counts of events run from when the cache was made and are never reset.
#[derive(Clone, Debug)]
pub struct CacheSnapshot {
    /// The cache's name.
    pub name: String,
    /// Bytes charged to the budget for the entries stored now: the sum of
    /// the sizes given when they were stored.
    pub bytes: u64,
    /// Entries stored now.
    pub entries: u64,
    /// Lookups that found their entry, by `get`, `get_or_insert_with` or
    /// `get_or_make`. A caller that waited for a value another caller was
    /// making counts as a hit.
    pub hits: u64,
    /// Lookups that did not find their entry: a `get` that returned `None`,
    /// or a `get_or_insert_with` or `get_or_make` that went on to make the
    /// value. `insert` and `remove` count as neither a hit nor a miss.
    pub misses: u64,
    /// Entries dropped to make room: for a request on the budget that would
    /// otherwise wait, or to keep the cache under its `max_bytes`. Entries
    /// taken out with `remove` are not counted.
    pub evictions: u64,
}

impl CacheShared {
    pub(crate) fn snapshot(&self) -> CacheSnapshot {
        CacheSnapshot {
            name: self.name.clone(),
            bytes: self.bytes.load(Ordering::Relaxed),
            entries: self.entries.load(Ordering::Relaxed),
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
        }
    }
}

struct CacheInner<K, V> {
    shared: Arc<CacheShared>,
    budget: Budget,
    floor: u64,
    max_bytes: u64,
    state: Mutex<CacheState<K, V>>,
    made: Condvar,
}

/// A cache of `V` by `K`, charged to a budget. Cloning gives another handle
/// to the same cache.
pub struct Cache<K, V>
where
    K: Hash + Eq + Clone + Send + 'static,
    V: Send + Sync + 'static,
{
    inner: Arc<CacheInner<K, V>>,
}

impl<K, V> Clone for Cache<K, V>
where
    K: Hash + Eq + Clone + Send + 'static,
    V: Send + Sync + 'static,
{
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<K, V> Cache<K, V>
where
    K: Hash + Eq + Clone + Send + 'static,
    V: Send + Sync + 'static,
{
    /// A cache whose entries are charged to `budget`.
    pub fn new(name: impl Into<String>, budget: &Budget) -> Self {
        Self::with_limits(name, budget, 0, u64::MAX)
    }

    /// `floor`: the cache is not shrunk below this many bytes to make room
    /// for others. `max_bytes`: the cache evicts its own entries to stay
    /// under this.
    pub fn with_limits(
        name: impl Into<String>,
        budget: &Budget,
        floor: u64,
        max_bytes: u64,
    ) -> Self {
        let inner = Arc::new(CacheInner {
            shared: Arc::new(CacheShared {
                name: name.into(),
                bytes: AtomicU64::new(0),
                entries: AtomicU64::new(0),
                hits: AtomicU64::new(0),
                misses: AtomicU64::new(0),
                evictions: AtomicU64::new(0),
            }),
            budget: budget.clone(),
            floor,
            max_bytes,
            state: Mutex::new(CacheState {
                entries: HashMap::new(),
                making: HashSet::new(),
                clock: 0,
                bytes: 0,
            }),
            made: Condvar::new(),
        });
        let reclaimer: Arc<dyn Reclaim> = inner.clone();
        let weak: Weak<dyn Reclaim> = Arc::downgrade(&reclaimer);
        budget.add_reclaimer(weak);
        Self { inner }
    }

    /// The name given when the cache was made. It labels the cache in
    /// snapshots.
    pub fn name(&self) -> &str {
        &self.inner.shared.name
    }

    /// Looks `key` up. The entry cannot be evicted while the returned
    /// reference (or a clone of it) is alive.
    pub fn get(&self, key: &K) -> Option<Arc<V>> {
        let mut state = self.inner.state.lock();
        state.clock += 1;
        let clock = state.clock;
        match state.entries.get_mut(key) {
            Some(entry) => {
                entry.last_used = clock;
                self.inner.shared.hits.fetch_add(1, Ordering::Relaxed);
                Some(Arc::clone(&entry.value))
            }
            None => {
                self.inner.shared.misses.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    /// Stores `value` as `bytes` of the budget, waiting for room if the
    /// budget is full of things that cannot be evicted. If the key is already
    /// present the stored value is returned and `value` is dropped.
    pub fn insert(&self, key: K, value: V, bytes: u64) -> Result<Arc<V>, BudgetError> {
        let inner = &self.inner;
        self.make_room_under_ceiling(bytes);
        // Not under the cache's lock: the charge may evict from this cache.
        let charge = inner.budget.charge(bytes)?;
        Ok(self.insert_charged(key, value, charge))
    }

    fn make_room_under_ceiling(&self, bytes: u64) {
        let inner = &self.inner;
        if inner.max_bytes != u64::MAX {
            let over = inner
                .shared
                .bytes
                .load(Ordering::Relaxed)
                .saturating_add(bytes)
                .saturating_sub(inner.max_bytes);
            if over > 0 {
                inner.evict(over, 0);
            }
        }
    }

    fn insert_charged(&self, key: K, value: V, charge: Charge) -> Arc<V> {
        let inner = &self.inner;
        let bytes = charge.amount();
        let mut state = inner.state.lock();
        state.clock += 1;
        let clock = state.clock;
        if let Some(entry) = state.entries.get_mut(&key) {
            entry.last_used = clock;
            let existing = Arc::clone(&entry.value);
            drop(state);
            drop(charge);
            return existing;
        }
        let value = Arc::new(value);
        state.entries.insert(
            key,
            Entry {
                value: Arc::clone(&value),
                charge,
                last_used: clock,
            },
        );
        state.bytes += bytes;
        inner.shared.bytes.store(state.bytes, Ordering::Relaxed);
        inner
            .shared
            .entries
            .store(state.entries.len() as u64, Ordering::Relaxed);
        value
    }

    /// Like [`Self::get_or_insert_with`] for a value whose size is known
    /// before it is made: the `bytes` are charged first, so the memory `make`
    /// allocates is already counted while it works.
    pub fn get_or_make<E>(
        &self,
        key: &K,
        bytes: u64,
        make: impl FnOnce() -> Result<V, E>,
    ) -> Result<Arc<V>, E>
    where
        E: From<BudgetError>,
    {
        self.get_or_fill(key, |cache| {
            cache.make_room_under_ceiling(bytes);
            let charge = cache.inner.budget.charge(bytes)?;
            let value = make()?;
            Ok(cache.insert_charged(key.clone(), value, charge))
        })
    }

    /// Returns the cached value, or makes it with `make` (which returns the
    /// value and its size) and stores it. Callers that miss a key somebody
    /// else is already making wait for that result instead of making it
    /// again; it counts as a hit for them.
    pub fn get_or_insert_with<E>(
        &self,
        key: &K,
        make: impl FnOnce() -> Result<(V, u64), E>,
    ) -> Result<Arc<V>, E>
    where
        E: From<BudgetError>,
    {
        self.get_or_fill(key, |cache| {
            let (value, bytes) = make()?;
            Ok(cache.insert(key.clone(), value, bytes)?)
        })
    }

    fn get_or_fill<E>(
        &self,
        key: &K,
        fill: impl FnOnce(&Self) -> Result<Arc<V>, E>,
    ) -> Result<Arc<V>, E> {
        let inner = &self.inner;
        {
            let mut state = inner.state.lock();
            loop {
                state.clock += 1;
                let clock = state.clock;
                if let Some(entry) = state.entries.get_mut(key) {
                    entry.last_used = clock;
                    inner.shared.hits.fetch_add(1, Ordering::Relaxed);
                    return Ok(Arc::clone(&entry.value));
                }
                if !state.making.contains(key) {
                    state.making.insert(key.clone());
                    inner.shared.misses.fetch_add(1, Ordering::Relaxed);
                    break;
                }
                inner
                    .made
                    .wait_for(&mut state, std::time::Duration::from_millis(5));
            }
        }
        // Whatever happens, the key stops being "in the making".
        struct Making<'a, K: Hash + Eq + Clone + Send + 'static, V: Send + Sync + 'static> {
            inner: &'a CacheInner<K, V>,
            key: &'a K,
        }
        impl<K: Hash + Eq + Clone + Send + 'static, V: Send + Sync + 'static> Drop for Making<'_, K, V> {
            fn drop(&mut self) {
                self.inner.state.lock().making.remove(self.key);
                self.inner.made.notify_all();
            }
        }
        let _making = Making { inner, key };
        fill(self)
    }

    /// Takes `key` out of the cache and returns its value, or `None` if the
    /// key is not stored. An entry is removed even while references to it
    /// are held. Its bytes are given back to the budget at once, although
    /// the returned reference (and any other) keeps the value alive: from
    /// then on that memory is not counted anywhere. Counts as neither a
    /// hit, a miss nor an eviction.
    pub fn remove(&self, key: &K) -> Option<Arc<V>> {
        let entry = {
            let mut state = self.inner.state.lock();
            let entry = state.entries.remove(key)?;
            state.bytes -= entry.charge.amount();
            self.inner.shared.bytes.store(state.bytes, Ordering::Relaxed);
            self.inner
                .shared
                .entries
                .store(state.entries.len() as u64, Ordering::Relaxed);
            entry
        };
        Some(entry.value)
    }

    /// Bytes charged to the budget for the entries stored now: the sum of
    /// the sizes given when they were stored.
    pub fn bytes(&self) -> u64 {
        self.inner.shared.bytes.load(Ordering::Relaxed)
    }

    /// The cache's counters at this moment, for telemetry.
    pub fn snapshot(&self) -> CacheSnapshot {
        self.inner.shared.snapshot()
    }

    pub(crate) fn shared(&self) -> Arc<CacheShared> {
        Arc::clone(&self.inner.shared)
    }

    pub(crate) fn budget(&self) -> &Budget {
        &self.inner.budget
    }
}

impl<K, V> CacheInner<K, V>
where
    K: Hash + Eq + Clone + Send + 'static,
    V: Send + Sync + 'static,
{
    /// Evicts unpinned entries, least recently used first, until `bytes` are
    /// freed or the cache would go below `floor`.
    fn evict(&self, bytes: u64, floor: u64) -> u64 {
        let mut evicted = Vec::new();
        let mut freed = 0;
        {
            let mut state = self.state.lock();
            let mut candidates: Vec<(u64, K, u64)> = state
                .entries
                .iter()
                .filter(|(_, entry)| Arc::strong_count(&entry.value) == 1)
                .map(|(key, entry)| (entry.last_used, key.clone(), entry.charge.amount()))
                .collect();
            candidates.sort_unstable_by_key(|(last_used, _, _)| *last_used);
            for (_, key, size) in candidates {
                if freed >= bytes {
                    break;
                }
                if state.bytes.saturating_sub(size) < floor {
                    continue;
                }
                if let Some(entry) = state.entries.remove(&key) {
                    state.bytes -= size;
                    freed += size;
                    evicted.push(entry);
                }
            }
            self.shared.bytes.store(state.bytes, Ordering::Relaxed);
            self.shared
                .entries
                .store(state.entries.len() as u64, Ordering::Relaxed);
        }
        self.shared
            .evictions
            .fetch_add(evicted.len() as u64, Ordering::Relaxed);
        // Dropped outside the lock: a value's drop may come back here.
        drop(evicted);
        freed
    }
}

impl<K, V> Reclaim for CacheInner<K, V>
where
    K: Hash + Eq + Clone + Send + 'static,
    V: Send + Sync + 'static,
{
    fn reclaim(&self, bytes: u64) -> u64 {
        self.evict(bytes, self.floor)
    }

    fn reclaimable(&self) -> u64 {
        let state = self.state.lock();
        let unpinned: u64 = state
            .entries
            .values()
            .filter(|entry| Arc::strong_count(&entry.value) == 1)
            .map(|entry| entry.charge.amount())
            .sum();
        unpinned.min(state.bytes.saturating_sub(self.floor))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_gives_up_space_to_a_burst_and_counts_hits() {
        let total = Budget::new("total", 1000);
        let frames = total.child("frames", 1000);
        let candidates = total.child("candidates", 1000);
        let cache: Cache<u32, Vec<u8>> = Cache::new("frames", &frames);
        for key in 0..7 {
            cache.insert(key, vec![0; 100], 100).unwrap();
        }
        // The cache holds 70% of the budget.
        assert_eq!(total.charged(), 700);
        for key in 0..7 {
            assert!(cache.get(&key).is_some());
        }
        assert!(cache.get(&99).is_none());
        let pinned = cache.get(&0).unwrap();

        // A burst of candidate buffers needs 800: the cache has to give 500.
        let burst: Vec<_> = (0..8).map(|_| candidates.charge(100).unwrap()).collect();
        assert_eq!(total.charged(), 1000);
        let snapshot = cache.snapshot();
        assert_eq!(snapshot.bytes, 200);
        assert_eq!(snapshot.evictions, 5);
        assert_eq!(snapshot.hits, 8);
        assert_eq!(snapshot.misses, 1);
        // The pinned entry, and the most recently used one, are still there.
        assert_eq!(pinned.len(), 100);
        assert!(cache.get(&0).is_some());
        assert!(cache.get(&6).is_some());
        assert!(cache.get(&1).is_none());
        drop(burst);
    }

    #[test]
    fn pinned_entries_and_the_floor_are_kept() {
        let budget = Budget::new("b", 400);
        let cache: Cache<u32, u64> = Cache::with_limits("c", &budget, 200, u64::MAX);
        for key in 0..4 {
            cache.insert(key, key as u64, 100).unwrap();
        }
        // Only 200 can be taken: the floor keeps the rest.
        assert!(budget.try_charge(300).is_none());
        assert_eq!(cache.bytes(), 200);
        let _room = budget.try_charge(200).unwrap();
        assert_eq!(cache.snapshot().evictions, 2);
    }

    #[test]
    fn own_ceiling_evicts_the_least_recently_used() {
        let budget = Budget::new("b", 10_000);
        let cache: Cache<u32, u64> = Cache::with_limits("c", &budget, 0, 300);
        for key in 0..3 {
            cache.insert(key, 0, 100).unwrap();
        }
        cache.get(&0);
        cache.insert(3, 0, 100).unwrap();
        assert!(cache.get(&1).is_none());
        assert!(cache.get(&0).is_some());
        assert_eq!(cache.bytes(), 300);
    }
}

#[cfg(test)]
mod single_flight {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn concurrent_misses_make_the_value_once() {
        let budget = Budget::new("b", 1_000);
        let cache: Cache<u32, u64> = Cache::new("c", &budget);
        let made = Arc::new(AtomicUsize::new(0));
        let callers: Vec<_> = (0..8)
            .map(|_| {
                let cache = cache.clone();
                let made = Arc::clone(&made);
                thread::spawn(move || {
                    *cache
                        .get_or_insert_with(&7, || -> Result<(u64, u64), BudgetError> {
                            made.fetch_add(1, Ordering::SeqCst);
                            thread::sleep(Duration::from_millis(20));
                            Ok((42, 100))
                        })
                        .unwrap()
                })
            })
            .collect();
        for caller in callers {
            assert_eq!(caller.join().unwrap(), 42);
        }
        assert_eq!(made.load(Ordering::SeqCst), 1);
        let snapshot = cache.snapshot();
        assert_eq!((snapshot.hits, snapshot.misses), (7, 1));
        assert_eq!(budget.headroom(), 900);
        assert_eq!(budget.headroom_with_reclaim(), 1_000);
    }
}
