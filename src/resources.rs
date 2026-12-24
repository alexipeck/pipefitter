//! The budgets, pools and caches a pipeline was told about, and what the
//! supervisor does with them: telemetry, the deadlock report, and keeping the
//! scalers within the budgets.

use crate::budget::{Budget, BudgetSnapshot};
use crate::cache::{CacheShared, CacheSnapshot};
use crate::pool::{PoolShared, PoolSnapshot};
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

type AttachAbort = Arc<dyn Fn(&Arc<AtomicBool>) + Send + Sync>;

#[derive(Clone, Default)]
pub(crate) struct ResourceSet {
    pub(crate) budgets: Vec<Budget>,
    pub(crate) pools: Vec<Arc<PoolShared>>,
    pub(crate) caches: Vec<Arc<CacheShared>>,
    attach: Vec<AttachAbort>,
}

impl fmt::Debug for ResourceSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResourceSet")
            .field("budgets", &self.budgets.len())
            .field("pools", &self.pools.len())
            .field("caches", &self.caches.len())
            .finish()
    }
}

impl ResourceSet {
    pub(crate) fn is_empty(&self) -> bool {
        self.budgets.is_empty() && self.pools.is_empty() && self.caches.is_empty()
    }

    pub(crate) fn add_budget(&mut self, budget: &Budget) {
        if !self.budgets.iter().any(|known| known.same_as(budget)) {
            self.budgets.push(budget.clone());
        }
    }

    pub(crate) fn add_pool(&mut self, shared: Arc<PoolShared>, attach: AttachAbort) {
        if !self.pools.iter().any(|known| Arc::ptr_eq(known, &shared)) {
            self.pools.push(shared);
            self.attach.push(attach);
        }
    }

    pub(crate) fn add_cache(&mut self, shared: Arc<CacheShared>) {
        if !self.caches.iter().any(|known| Arc::ptr_eq(known, &shared)) {
            self.caches.push(shared);
        }
    }

    /// Makes every wait on these resources give up when `abort` is set.
    pub(crate) fn attach_abort(&self, abort: &Arc<AtomicBool>) {
        for budget in &self.budgets {
            budget.attach_abort(abort);
        }
        for attach in &self.attach {
            attach(abort);
        }
    }

    pub(crate) fn budget_snapshots(&self) -> Vec<BudgetSnapshot> {
        self.budgets.iter().map(Budget::snapshot).collect()
    }

    pub(crate) fn pool_snapshots(&self) -> Vec<PoolSnapshot> {
        self.pools.iter().map(|pool| pool.snapshot()).collect()
    }

    pub(crate) fn cache_snapshots(&self) -> Vec<CacheSnapshot> {
        self.caches.iter().map(|cache| cache.snapshot()).collect()
    }

    /// Bytes charged across the budgets that have none above them.
    pub(crate) fn charged_total(&self) -> u64 {
        self.budget_snapshots()
            .iter()
            .filter(|budget| budget.parent.is_none())
            .map(|budget| budget.charged)
            .sum()
    }

    /// Requests waiting for a budget or a pool right now.
    pub(crate) fn waiters(&self) -> usize {
        let mut trees: Vec<&Budget> = Vec::new();
        for budget in &self.budgets {
            if !trees.iter().any(|known| known.same_tree(budget)) {
                trees.push(budget);
            }
        }
        trees.iter().map(|budget| budget.waiting()).sum::<usize>()
            + self
                .pools
                .iter()
                .map(|pool| pool.waiting.load(Ordering::Relaxed))
                .sum::<usize>()
    }

    /// Changes whenever a charge or a pool lease is granted.
    pub(crate) fn progress(&self) -> u64 {
        self.budgets
            .iter()
            .map(Budget::acquired)
            .chain(self.pools.iter().map(|pool| pool.acquired.load(Ordering::Relaxed)))
            .fold(0u64, u64::wrapping_add)
    }

    pub(crate) fn budget_wait_nanos(&self, owner: usize) -> Vec<u64> {
        self.budgets
            .iter()
            .map(|budget| budget.wait_nanos_of(owner))
            .collect()
    }

    pub(crate) fn pool_wait_nanos(&self, owner: usize) -> Vec<u64> {
        self.pools
            .iter()
            .map(|pool| pool.wait_by_owner.get(owner))
            .collect()
    }

    pub(crate) fn deadlock_report(&self, owner_name: &dyn Fn(usize) -> String) -> String {
        let mut lines = Vec::new();
        let mut trees: Vec<&Budget> = Vec::new();
        for budget in &self.budgets {
            if !trees.iter().any(|known| known.same_tree(budget)) {
                trees.push(budget);
                lines.extend(budget.contention(owner_name));
            }
        }
        for pool in &self.pools {
            let waiting = pool.waiting.load(Ordering::Relaxed);
            if waiting > 0 {
                lines.push(format!(
                    "pool `{}`: {} of {} buffers out, {} waiting",
                    pool.name,
                    pool.leased.load(Ordering::Relaxed),
                    pool.existing.load(Ordering::Relaxed),
                    waiting
                ));
            }
        }
        lines.join("\n")
    }
}

/// Notices when nothing in the pipeline can move because of budgets.
pub(crate) struct DeadlockWatch {
    timeout: Duration,
    stalled_since: Option<Instant>,
    last_progress: u64,
}

impl DeadlockWatch {
    pub(crate) fn new(timeout: Duration) -> Self {
        Self {
            timeout,
            stalled_since: None,
            last_progress: 0,
        }
    }

    /// `any_computing`: some worker is processing an item and is not waiting
    /// for a resource. `progress`: a number that changes whenever anything
    /// moves. Returns true once everything has been stuck for the timeout
    /// with at least one request waiting for a budget or pool.
    pub(crate) fn check(&mut self, waiters: usize, any_computing: bool, progress: u64) -> bool {
        let moved = progress != self.last_progress;
        self.last_progress = progress;
        if waiters == 0 || any_computing || moved {
            self.stalled_since = None;
            return false;
        }
        let since = *self.stalled_since.get_or_insert_with(Instant::now);
        since.elapsed() >= self.timeout
    }
}

const HELD_SAMPLES: usize = 16;

/// What the scalers need to know about one node and the budgets: whether it
/// is held up on one now, and how many more workers the budgets have room
/// for.
pub(crate) struct MemoryGate {
    /// Per node: total wait on budgets and pools at the last sample.
    last_wait: Vec<u64>,
    /// Per node, per budget: recent samples of what one worker holds.
    held: Vec<Vec<[u64; HELD_SAMPLES]>>,
    cursor: usize,
    pub(crate) bound: Vec<bool>,
    pub(crate) room: Vec<usize>,
    /// Per node: the share of its workers' time spent held up, smoothed.
    held_up: Vec<f64>,
    /// Per node, while it is held up: the workers the budgets keep busy.
    limit: Vec<Option<usize>>,
}

impl MemoryGate {
    pub(crate) fn new(nodes: usize, budgets: usize) -> Self {
        Self {
            last_wait: vec![0; nodes],
            held: vec![vec![[0; HELD_SAMPLES]; budgets]; nodes],
            cursor: 0,
            bound: vec![false; nodes],
            room: vec![usize::MAX; nodes],
            held_up: vec![0.0; nodes],
            limit: vec![None; nodes],
        }
    }

    /// `workers[node]`: active workers.
    pub(crate) fn sample(&mut self, resources: &ResourceSet, workers: &[usize], elapsed: Duration) {
        self.cursor = (self.cursor + 1) % HELD_SAMPLES;
        let elapsed_nanos = elapsed.as_nanos().max(1) as f64;
        for node in 0..workers.len() {
            let wait: u64 = resources
                .budget_wait_nanos(node)
                .into_iter()
                .chain(resources.pool_wait_nanos(node))
                .sum();
            let waited = wait.saturating_sub(self.last_wait[node]);
            self.last_wait[node] = wait;
            let count = workers[node].max(1);
            // Held up for more than a twentieth of its workers' time.
            let share = (waited as f64 / (elapsed_nanos * count as f64)).min(1.0);
            self.bound[node] = share > 0.05;
            self.held_up[node] = 0.9 * self.held_up[node] + 0.1 * share;
            // The workers that were not held up are the ones the budgets
            // can keep busy; the rest only wait.
            self.limit[node] = (self.bound[node] && self.held_up[node] > 0.05).then(|| {
                ((workers[node] as f64 * (1.0 - self.held_up[node])).ceil() as usize).max(1)
            });

            let mut room = usize::MAX;
            for (index, budget) in resources.budgets.iter().enumerate() {
                let per_worker = budget.held_by(node) / count as u64;
                self.held[node][index][self.cursor] = per_worker;
                // The most one worker was seen to hold recently: a new
                // worker is expected to need as much.
                let expected = self.held[node][index].iter().copied().max().unwrap_or(0);
                if expected > 0 {
                    room = room.min((budget.headroom_with_reclaim() / expected) as usize);
                }
            }
            self.room[node] = room;
        }
    }

    /// While `node` is held up on budgets: how many workers they keep busy.
    pub(crate) fn limit(&self, node: usize) -> Option<usize> {
        self.limit[node]
    }

    /// How many of `wanted` more workers `node` may be given.
    pub(crate) fn allow(&self, node: usize, wanted: usize) -> usize {
        if self.bound[node] {
            0
        } else {
            wanted.min(self.room[node])
        }
    }
}

/// Resident memory of this process, in bytes.
pub(crate) fn process_rss_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
        let pages: u64 = statm.split_whitespace().nth(1)?.parse().ok()?;
        // SAFETY: sysconf has no preconditions.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        return Some(pages * u64::try_from(page).ok()?);
    }
    #[cfg(target_vendor = "apple")]
    {
        let mut info = std::mem::MaybeUninit::<libc::mach_task_basic_info>::zeroed();
        let mut count = (std::mem::size_of::<libc::mach_task_basic_info>()
            / std::mem::size_of::<libc::integer_t>())
            as libc::mach_msg_type_number_t;
        // SAFETY: `info` is large enough for MACH_TASK_BASIC_INFO and `count`
        // says how large it is, in the units the call expects.
        #[allow(deprecated)]
        let result = unsafe {
            libc::task_info(
                libc::mach_task_self(),
                libc::MACH_TASK_BASIC_INFO,
                info.as_mut_ptr().cast(),
                &mut count,
            )
        };
        if result != libc::KERN_SUCCESS {
            return None;
        }
        // SAFETY: the call succeeded, so the struct was filled in.
        return Some(unsafe { info.assume_init() }.resident_size);
    }
    #[allow(unreachable_code)]
    None
}

/// The most resident memory this process has had, in bytes.
pub(crate) fn process_peak_rss_bytes() -> Option<u64> {
    #[cfg(unix)]
    {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
        // SAFETY: `usage` is a valid place for getrusage to write to.
        if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
            return None;
        }
        // SAFETY: the call succeeded.
        let max = unsafe { usage.assume_init() }.ru_maxrss;
        let max = u64::try_from(max).ok()?;
        // Kilobytes everywhere but on Apple systems, which report bytes.
        return Some(if cfg!(target_vendor = "apple") {
            max
        } else {
            max * 1024
        });
    }
    #[allow(unreachable_code)]
    None
}

/// Memory the operating system reports as available for new allocations,
/// in bytes: `MemAvailable` on Linux; free plus inactive pages on Apple
/// systems (an estimate: inactive pages can be reclaimed, not all at once).
/// `None` elsewhere, or if it cannot be read.
pub fn available_memory_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        let line = meminfo.lines().find(|line| line.starts_with("MemAvailable:"))?;
        let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
        return Some(kib * 1024);
    }
    #[cfg(target_vendor = "apple")]
    {
        let mut info = std::mem::MaybeUninit::<libc::vm_statistics64>::zeroed();
        let mut count = libc::HOST_VM_INFO64_COUNT;
        // SAFETY: `info` is a vm_statistics64 and `count` is its size in the
        // units host_statistics64 expects for HOST_VM_INFO64.
        #[allow(deprecated)]
        // One send right to the host port, taken once: every call to
        // mach_host_self adds a reference that is never given back.
        static HOST: std::sync::OnceLock<libc::mach_port_t> = std::sync::OnceLock::new();
        // SAFETY: mach_host_self has no preconditions.
        #[allow(deprecated)]
        let host = *HOST.get_or_init(|| unsafe { libc::mach_host_self() });
        let result = unsafe {
            libc::host_statistics64(
                host,
                libc::HOST_VM_INFO64,
                info.as_mut_ptr().cast(),
                &mut count,
            )
        };
        if result != libc::KERN_SUCCESS {
            return None;
        }
        // SAFETY: the call succeeded, so the struct was filled in.
        let info = unsafe { info.assume_init() };
        // SAFETY: sysconf has no preconditions.
        let page = u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).ok()?;
        return Some((info.free_count as u64 + info.inactive_count as u64) * page);
    }
    #[allow(unreachable_code)]
    None
}
