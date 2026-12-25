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
pub(crate) fn thread_waits() -> Option<u64> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: `usage` is a valid rusage for the kernel to fill, and is read
    // only if it did.
    unsafe {
        (libc::getrusage(libc::RUSAGE_THREAD, usage.as_mut_ptr()) == 0)
            .then(|| usage.assume_init().ru_nvcsw as u64)
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub(crate) fn thread_waits() -> Option<u64> {
    None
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
    /// It waited: it gave its processor up at least once.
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
