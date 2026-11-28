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

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn spinning_uses_processor_time_and_sleeping_does_not() {
        let start = thread_nanos().expect("thread clock");
        let mut acc = 1u64;
        let spin_until = std::time::Instant::now() + std::time::Duration::from_millis(30);
        while std::time::Instant::now() < spin_until {
            acc = std::hint::black_box(acc.wrapping_mul(0x9e37_79b1_85eb_ca87) ^ 7);
        }
        let after_spin = thread_nanos().expect("thread clock");
        std::thread::sleep(std::time::Duration::from_millis(60));
        let after_sleep = thread_nanos().expect("thread clock");
        let spun = after_spin - start;
        let slept = after_sleep - after_spin;
        assert!(spun > 5_000_000, "spinning used only {spun} ns");
        assert!(slept < spun, "sleeping used {slept} ns, spinning {spun} ns");
    }
}
