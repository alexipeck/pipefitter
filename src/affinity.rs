//! Optional CPU pinning for worker threads.

#[cfg(target_os = "linux")]
mod imp {
    use std::cell::{Cell, RefCell};

    thread_local! {
        static ORIGINAL: RefCell<Option<libc::cpu_set_t>> = const { RefCell::new(None) };
        static PINNED: Cell<bool> = const { Cell::new(false) };
    }

    /// Pins the current thread to `cpus`, or restores its original mask when
    /// `cpus` is `None` and the thread was pinned before.
    pub(crate) fn apply(cpus: Option<&[usize]>) {
        match cpus {
            Some(cpus) if !cpus.is_empty() => {
                ORIGINAL.with(|original| {
                    if original.borrow().is_none() {
                        // SAFETY: cpu_set_t is plain data; the kernel fills it.
                        let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
                        let ok = unsafe {
                            libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set)
                        } == 0;
                        if ok {
                            *original.borrow_mut() = Some(set);
                        }
                    }
                });
                // SAFETY: as above; CPU ids beyond the set size are skipped.
                let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
                let max = 8 * std::mem::size_of::<libc::cpu_set_t>();
                for &cpu in cpus {
                    if cpu < max {
                        unsafe { libc::CPU_SET(cpu, &mut set) };
                    }
                }
                let ok = unsafe {
                    libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set)
                } == 0;
                PINNED.with(|pinned| pinned.set(ok));
            }
            _ => {
                if PINNED.with(|pinned| pinned.get()) {
                    ORIGINAL.with(|original| {
                        if let Some(set) = original.borrow().as_ref() {
                            unsafe {
                                libc::sched_setaffinity(
                                    0,
                                    std::mem::size_of::<libc::cpu_set_t>(),
                                    set,
                                )
                            };
                        }
                    });
                    PINNED.with(|pinned| pinned.set(false));
                }
            }
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod imp {
    pub(crate) fn apply(_cpus: Option<&[usize]>) {}
}

pub(crate) use imp::apply;
