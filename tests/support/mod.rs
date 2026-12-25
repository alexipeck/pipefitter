//! Help for tests whose result depends on what else the machine is doing.
//!
//! Some tests set up a timing regime (a producer slower than its consumer, a
//! steady trickle, a quiet machine's memory) and check what the library does
//! in it. On a busy machine the regime itself can fail to hold, and the test
//! then fails without the library being wrong. Such a test:
//!
//! - holds [`alone`], so that it does not run beside another test of the same
//!   kind in its binary (they disturb each other even on a quiet machine);
//! - puts the regime-dependent part in [`load_sensitive`], which tries it up
//!   to [`attempts`] times and fails only if every attempt fails.
//!
//! A run that fails is never such a case: [`joined`] ends the test at once.
//!
//! Checks that must hold whatever the load (every item exactly once, no
//! error, a limit never exceeded) stay as plain assertions and fail at once.
//!
//! `PIPEFITTER_TEST_ATTEMPTS=1` turns the retries off, for a quiet machine where
//! a single failure should be looked at.
#![allow(dead_code)]

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

static ALONE: Mutex<()> = Mutex::new(());

/// Held by a load-sensitive test for as long as it runs.
pub fn alone() -> MutexGuard<'static, ()> {
    ALONE.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// How many times [`load_sensitive`] tries: `PIPEFITTER_TEST_ATTEMPTS`, default 3.
pub fn attempts() -> usize {
    std::env::var("PIPEFITTER_TEST_ATTEMPTS")
        .ok()
        .and_then(|value| value.parse().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(3)
}

/// Writes to the real standard error, past the test runner, which shows
/// nothing of a test that passes in the end. A test that needs its second
/// attempt every time should be seen.
pub fn say(message: &str) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr(), "{message}");
}

/// Runs `attempt` until it returns `Ok`, at most [`attempts`] times. Each
/// failed attempt is printed, also where the test passes in the end; if all
/// fail, panics with every message.
pub fn load_sensitive(what: &str, mut attempt: impl FnMut() -> Result<(), String>) {
    let tries = attempts();
    let mut failures = Vec::new();
    for n in 1..=tries {
        match attempt() {
            Ok(()) => {
                if n > 1 {
                    say(&format!("{what}: passed on attempt {n} of {tries}"));
                }
                return;
            }
            Err(message) => {
                say(&format!("{what}: attempt {n} of {tries} failed: {message}"));
                failures.push(message);
            }
        }
    }
    panic!("{what}: failed {tries} of {tries} attempts: {}", failures.join(" | "));
}

/// The result of `join`, in a test that may be tried again. A run fails
/// because something broke, the supervisor for one, and not because the
/// machine is busy, so this panics and nothing is tried again.
#[track_caller]
pub fn joined<T, E: std::fmt::Display>(result: Result<T, E>) -> T {
    result.unwrap_or_else(|error| panic!("the run failed: {error}"))
}

/// Sleeps, and keeps count of how long the sleeps really were. A sleep of a
/// millisecond takes ten on some machines (a virtual Mac, a throttled
/// process), so a test that compares a time with what its stage slept takes
/// the stage's true time from here and not from the figure it asked for.
#[derive(Clone, Default)]
pub struct Sleeper(Arc<(AtomicU64, AtomicU64)>);

impl Sleeper {
    pub fn sleep(&self, time: Duration) {
        let started = Instant::now();
        std::thread::sleep(time);
        self.0.0.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.0.1.fetch_add(1, Ordering::Relaxed);
    }

    /// All the sleeps together: what one worker alone would have needed.
    pub fn total(&self) -> Duration {
        Duration::from_nanos(self.0.0.load(Ordering::Relaxed))
    }

    /// How long one sleep took, in seconds.
    pub fn mean_secs(&self) -> f64 {
        self.total().as_secs_f64() / self.0.1.load(Ordering::Relaxed).max(1) as f64
    }
}

/// How many times longer than asked a sleep of 10 ms takes here, now: about
/// 1 on most machines. Pipefitter's supervisor sleeps that long between samples,
/// so a limit on how soon it acts is a number of samples, and is stretched
/// by this.
pub fn timer_stretch() -> f64 {
    let sleeper = Sleeper::default();
    for _ in 0..10 {
        sleeper.sleep(Duration::from_millis(10));
    }
    (sleeper.mean_secs() / 0.010).max(1.0)
}

/// `Ok` if `condition` holds, otherwise `Err` with the message.
pub fn expect(condition: bool, message: impl FnOnce() -> String) -> Result<(), String> {
    if condition { Ok(()) } else { Err(message()) }
}
