//! Tools for checking that a graph stays within its memory budgets.
//!
//! A budget bounds the bytes that are *charged* to it. Whether the process
//! really stays within that depends on everything large being charged: a node
//! that allocates without a charge, or a weight function that under-reports,
//! is not bounded. These tools measure the heap itself, so a test can check
//! the whole claim and not only the charged part.
//!
//! Install [`CountingAllocator`] as the global allocator of a test binary,
//! then wrap the run being checked in a [`HeapWatch`]:
//!
//! ```no_run
//! use pipefitter::testing::{CountingAllocator, HeapWatch};
//!
//! #[global_allocator]
//! static HEAP: CountingAllocator = CountingAllocator::new();
//!
//! # fn run_my_pipeline() {}
//! let watch = HeapWatch::start();
//! run_my_pipeline();
//! let report = watch.finish();
//! report.assert_within(64 << 20, "my pipeline with a 64 MiB budget");
//! ```
//!
//! The counters are process-wide, so check one run at a time: other threads
//! that allocate during a watch are counted too.

use std::alloc::{GlobalAlloc, Layout, System};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static INSTALLED: AtomicBool = AtomicBool::new(false);

/// The system allocator, counting the bytes that are live and the most that
/// were live at once. Install it with `#[global_allocator]`.
pub struct CountingAllocator;

impl CountingAllocator {
    /// Makes the allocator. It is `const` so that it can initialise the
    /// `#[global_allocator]` static. The value holds nothing: the counters
    /// are shared by the whole process.
    pub const fn new() -> Self {
        Self
    }
}

impl Default for CountingAllocator {
    fn default() -> Self {
        Self::new()
    }
}

fn grow(bytes: usize) {
    if !INSTALLED.load(Ordering::Relaxed) {
        INSTALLED.store(true, Ordering::Relaxed);
    }
    let live = LIVE.fetch_add(bytes, Ordering::Relaxed) + bytes;
    PEAK.fetch_max(live, Ordering::Relaxed);
}

fn shrink(bytes: usize) {
    LIVE.fetch_sub(bytes, Ordering::Relaxed);
}

// SAFETY: every call is passed straight to `System`; the counters only
// observe the sizes.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            grow(layout.size());
        }
        pointer
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc_zeroed(layout) };
        if !pointer.is_null() {
            grow(layout.size());
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) };
        shrink(layout.size());
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let moved = unsafe { System.realloc(pointer, layout, new_size) };
        if !moved.is_null() {
            if new_size > layout.size() {
                grow(new_size - layout.size());
            } else {
                shrink(layout.size() - new_size);
            }
        }
        moved
    }
}

/// Whether [`CountingAllocator`] is the global allocator (it has counted at
/// least one allocation).
pub fn installed() -> bool {
    INSTALLED.load(Ordering::Relaxed)
}

/// Heap bytes live now, as counted by [`CountingAllocator`].
pub fn live_bytes() -> usize {
    LIVE.load(Ordering::Relaxed)
}

/// Watches the heap from `start` to `finish`: how far it rose above where it
/// was at the start.
pub struct HeapWatch {
    baseline: usize,
}

impl HeapWatch {
    /// Starts a watch, resetting the peak to the bytes live now.
    ///
    /// Panics if [`CountingAllocator`] is not the global allocator.
    pub fn start() -> Self {
        // Makes sure at least one allocation has been counted.
        drop(std::hint::black_box(Box::new(0u8)));
        assert!(
            installed(),
            "HeapWatch needs `#[global_allocator] static A: pipefitter::testing::CountingAllocator`"
        );
        let baseline = live_bytes();
        PEAK.store(baseline, Ordering::Relaxed);
        Self { baseline }
    }

    /// The most the heap has risen above the start so far.
    pub fn growth_so_far(&self) -> usize {
        PEAK.load(Ordering::Relaxed).saturating_sub(self.baseline)
    }

    /// Ends the watch and reports the bytes live at its start, the most
    /// live at once since, and the bytes live now. The peak is one counter
    /// for the whole process, reset by [`HeapWatch::start`]: starting a
    /// second watch before this one finishes loses this one's earlier peak.
    pub fn finish(self) -> HeapReport {
        HeapReport {
            baseline: self.baseline,
            peak: PEAK.load(Ordering::Relaxed),
            end: live_bytes(),
        }
    }
}

/// What a [`HeapWatch`] saw.
#[derive(Clone, Copy, Debug)]
pub struct HeapReport {
    /// Heap bytes live when the watch started.
    pub baseline: usize,
    /// The most heap bytes live at once during the watch.
    pub peak: usize,
    /// Heap bytes live when the watch finished.
    pub end: usize,
}

impl HeapReport {
    /// How far the heap rose above where it started.
    pub fn growth(&self) -> usize {
        self.peak.saturating_sub(self.baseline)
    }

    /// Panics, naming `what`, if the heap rose more than `limit` bytes.
    pub fn assert_within(&self, limit: usize, what: &str) {
        assert!(
            self.growth() <= limit,
            "{what}: heap rose {} above its start, limit {}",
            Mib(self.growth()),
            Mib(limit)
        );
    }
}

impl fmt::Display for HeapReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "heap rose {} (baseline {}, peak {}, end {})",
            Mib(self.growth()),
            Mib(self.baseline),
            Mib(self.peak),
            Mib(self.end)
        )
    }
}

struct Mib(usize);

impl fmt::Display for Mib {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.1} MiB", self.0 as f64 / (1u64 << 20) as f64)
    }
}
