//! Processor time used by the calling thread.
//!
//! The scaler uses it to tell a worker that computes from one that waits (on
//! I/O, a lock, a sleep): both look equally busy on a wall clock, but only the
//! first one needs a core.

/// Processor time the calling thread has used so far, in nanoseconds, or
/// `None` where the platform does not provide it.
#[cfg(unix)]
pub(crate) fn thread_nanos() -> Option<u64> {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid timespec for the kernel to fill.
    let ok = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) } == 0;
    ok.then(|| (ts.tv_sec as u64).saturating_mul(1_000_000_000) + ts.tv_nsec as u64)
}

#[cfg(not(unix))]
pub(crate) fn thread_nanos() -> Option<u64> {
    None
}

/// How often the calling thread has given its processor up by itself, to
/// wait for something. A thread that lost it to another thread is not
/// counted, so a run in which this did not change did not wait, however long
/// it took. `None` where the platform does not say.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn thread_waits() -> Option<u64> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: `usage` is a valid rusage for the kernel to fill, and is read
    // only if it did.
    unsafe {
        (libc::getrusage(libc::RUSAGE_THREAD, usage.as_mut_ptr()) == 0)
            .then(|| usage.assume_init().ru_nvcsw as u64)
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn thread_waits() -> Option<u64> {
    None
}

/// How long the calling thread has been ready to run and had no processor,
/// in nanoseconds, the time after each wake included. `None` where the
/// platform does not say. It opens a file, which takes a few microseconds.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn thread_queued_nanos() -> Option<u64> {
    use std::io::Read;
    let mut text = [0; 64];
    let len = std::fs::File::open("/proc/thread-self/schedstat").ok()?.read(&mut text).ok()?;
    std::str::from_utf8(&text[..len]).ok()?.split_ascii_whitespace().nth(1)?.parse().ok()
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn thread_queued_nanos() -> Option<u64> {
    None
}

/// The two counts at the start of a run of items.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Waits {
    count: Option<u64>,
    queued_nanos: Option<u64>,
}

impl Waits {
    pub(crate) fn now() -> Self {
        Self { count: thread_waits(), queued_nanos: thread_queued_nanos() }
    }

    /// Why the thread was off the processors for `off_nanos` over the `items`
    /// since then. A thread that waited also queues for a processor
    /// afterwards, on a crowded machine for much longer than it waited: that
    /// part is not the work's own.
    pub(crate) fn explain(self, off_nanos: u64, items: u64) -> OffCpu {
        let (nanos, why) = match (self.count, thread_waits()) {
            (Some(before), Some(after)) if after == before => (off_nanos, Off::Pushed),
            (Some(_), Some(_)) => {
                let queued = match (self.queued_nanos, thread_queued_nanos()) {
                    (Some(before), Some(after)) => after.saturating_sub(before),
                    _ => 0,
                };
                (off_nanos.saturating_sub(queued), Off::Waited)
            }
            _ => (off_nanos, Off::Unknown),
        };
        OffCpu { nanos: nanos / items.max(1), why }
    }
}

/// What a worker measured of one run of items: how long it was off the
/// processors per item, and why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OffCpu {
    pub(crate) nanos: u64,
    pub(crate) why: Off,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Off {
    /// It waited: it gave its processor up at least once. Time it queued for
    /// one is left out where the platform tells it.
    Waited,
    /// It did not: other threads had the processor.
    Pushed,
    /// The platform does not say which.
    Unknown,
}

impl OffCpu {
    /// Packed for one atomic, never zero.
    pub(crate) fn pack(self) -> u64 {
        let why = match self.why {
            Off::Waited => 1,
            Off::Pushed => 2,
            Off::Unknown => 3,
        };
        (self.nanos.min(u64::MAX >> 2) << 2) | why
    }

    /// `None` for zero, which stands for no measurement.
    pub(crate) fn unpack(packed: u64) -> Option<Self> {
        let why = match packed & 3 {
            1 => Off::Waited,
            2 => Off::Pushed,
            3 => Off::Unknown,
            _ => return None,
        };
        Some(Self { nanos: packed >> 2, why })
    }
}

/// Whether the machine has had processors to spare. Where a run's time off
/// the processors cannot be put down to waiting directly
/// ([`thread_waits`]), this tells: a machine with idle cores pushes no
/// thread off one. Only filled where it is needed, on macOS.
#[derive(Default)]
pub(crate) struct Spare {
    #[cfg(target_os = "macos")]
    last: Option<(std::time::Instant, u64, u64)>,
    spare: bool,
}

/// Share of the processors' time that has to be idle.
#[cfg(target_os = "macos")]
const SPARE_IDLE: f64 = 0.15;

impl Spare {
    /// Looks at most every tenth of a second.
    #[cfg(target_os = "macos")]
    pub(crate) fn sample(&mut self) -> bool {
        let now = std::time::Instant::now();
        if self.last.is_some_and(|(at, ..)| now.duration_since(at).as_millis() < 100) {
            return self.spare;
        }
        let Some((idle, total)) = machine_ticks() else {
            return self.spare;
        };
        if let Some((_, last_idle, last_total)) = self.last
            && total > last_total
        {
            let share = idle.saturating_sub(last_idle) as f64 / (total - last_total) as f64;
            self.spare = share >= SPARE_IDLE;
        }
        self.last = Some((now, idle, total));
        self.spare
    }

    #[cfg(not(target_os = "macos"))]
    pub(crate) fn sample(&mut self) -> bool {
        self.spare
    }
}

/// The processors' idle time and all their time since boot, in ticks.
#[cfg(target_os = "macos")]
fn machine_ticks() -> Option<(u64, u64)> {
    let mut info = std::mem::MaybeUninit::<libc::host_cpu_load_info>::zeroed();
    let mut count = libc::HOST_CPU_LOAD_INFO_COUNT;
    // SAFETY: `info` holds `count` integers, as the call asks, and is read
    // only if it was filled.
    let info = unsafe {
        #[allow(deprecated)]
        let host = libc::mach_host_self();
        if libc::host_statistics(host, libc::HOST_CPU_LOAD_INFO, info.as_mut_ptr().cast(), &mut count)
            != libc::KERN_SUCCESS
        {
            return None;
        }
        info.assume_init()
    };
    let total = info.cpu_ticks.iter().map(|&ticks| u64::from(ticks)).sum();
    Some((u64::from(info.cpu_ticks[libc::CPU_STATE_IDLE as usize]), total))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_measurement_survives_packing() {
        for why in [Off::Waited, Off::Pushed, Off::Unknown] {
            for nanos in [0, 1, 5_000_000] {
                let off = OffCpu { nanos, why };
                assert_ne!(off.pack(), 0);
                assert_eq!(OffCpu::unpack(off.pack()), Some(off));
            }
        }
        assert_eq!(OffCpu::unpack(0), None);
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn a_sleep_counts_as_a_wait() {
        let before = thread_waits().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(1));
        assert!(thread_waits().unwrap() > before);
    }

    /// Two threads on one processor: the time one of them waits for the other
    /// is not its own, though it also sleeps.
    #[cfg(target_os = "linux")]
    #[test]
    fn queueing_for_a_processor_is_not_the_works_own_wait() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::{Duration, Instant};
        let pin = || {
            // SAFETY: the set is a plain bit field that lives through both calls.
            unsafe {
                let mut set: libc::cpu_set_t = std::mem::zeroed();
                let size = std::mem::size_of_val(&set);
                assert_eq!(libc::sched_getaffinity(0, size, &mut set), 0);
                let first = (0..libc::CPU_SETSIZE as usize).find(|&cpu| libc::CPU_ISSET(cpu, &set)).unwrap();
                libc::CPU_ZERO(&mut set);
                libc::CPU_SET(first, &mut set);
                assert_eq!(libc::sched_setaffinity(0, size, &set), 0);
            }
        };
        if thread_queued_nanos().is_none() {
            return;
        }
        let stop = AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                pin();
                while !stop.load(Ordering::Relaxed) {
                    std::hint::spin_loop();
                }
            });
            let (off, slept) = scope
                .spawn(|| {
                    pin();
                    let (started, cpu, waits) = (Instant::now(), thread_nanos().unwrap(), Waits::now());
                    let mut slept = Duration::ZERO;
                    for _ in 0..5 {
                        let before = Instant::now();
                        std::thread::sleep(Duration::from_millis(1));
                        slept += before.elapsed();
                        let used = thread_nanos().unwrap();
                        while thread_nanos().unwrap() - used < 10_000_000 {}
                    }
                    let off = started.elapsed().as_nanos() as u64 - (thread_nanos().unwrap() - cpu);
                    let explained = waits.explain(off, 1);
                    assert_eq!(explained.why, Off::Waited);
                    ((off, explained.nanos), slept)
                })
                .join()
                .unwrap();
            stop.store(true, Ordering::Relaxed);
            let (all, own) = off;
            assert!(own >= 5_000_000, "slept {slept:?}, {own} ns said to be its own");
            assert!(own < all / 2, "of {all} ns off the processor {own} ns said to be its own");
        });
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn the_machine_says_how_idle_it_is() {
        let (idle, total) = machine_ticks().unwrap();
        assert!(total > 0 && idle <= total);
    }

    #[cfg(unix)]
    #[test]
    fn spinning_uses_processor_time_and_sleeping_does_not() {
        let start = thread_nanos().expect("thread clock");
        let mut acc = 1u64;
        // Until the clock has moved, however long a crowded machine takes to
        // give this thread that much of a processor.
        let since = std::time::Instant::now();
        while thread_nanos().expect("thread clock") - start < 10_000_000 {
            assert!(since.elapsed().as_secs() < 30, "the clock stands still while the thread computes");
            acc = std::hint::black_box(acc.wrapping_mul(0x9e37_79b1_85eb_ca87) ^ 7);
        }
        let after_spin = thread_nanos().expect("thread clock");
        std::thread::sleep(std::time::Duration::from_millis(60));
        let after_sleep = thread_nanos().expect("thread clock");
        let spun = after_spin - start;
        let slept = after_sleep - after_spin;
        assert!(slept < spun, "sleeping used {slept} ns, spinning {spun} ns");
    }
}
