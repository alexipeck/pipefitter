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
//! Checks that must hold whatever the load (every item exactly once, no
//! error, a limit never exceeded) stay as plain assertions and fail at once.
//!
//! `PIPER_TEST_ATTEMPTS=1` turns the retries off, for a quiet machine where
//! a single failure should be looked at.
#![allow(dead_code)]

use std::sync::{Mutex, MutexGuard};

static ALONE: Mutex<()> = Mutex::new(());

/// Held by a load-sensitive test for as long as it runs.
pub fn alone() -> MutexGuard<'static, ()> {
    ALONE.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// How many times [`load_sensitive`] tries: `PIPER_TEST_ATTEMPTS`, default 3.
pub fn attempts() -> usize {
    std::env::var("PIPER_TEST_ATTEMPTS")
        .ok()
        .and_then(|value| value.parse().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(3)
}

/// Runs `attempt` until it returns `Ok`, at most [`attempts`] times. Each
/// failed attempt is printed; if all fail, panics with every message.
pub fn load_sensitive(what: &str, mut attempt: impl FnMut() -> Result<(), String>) {
    let tries = attempts();
    let mut failures = Vec::new();
    for n in 1..=tries {
        match attempt() {
            Ok(()) => {
                if n > 1 {
                    eprintln!("{what}: passed on attempt {n} of {tries}");
                }
                return;
            }
            Err(message) => {
                eprintln!("{what}: attempt {n} of {tries} failed: {message}");
                failures.push(message);
            }
        }
    }
    panic!("{what}: failed {tries} of {tries} attempts: {}", failures.join(" | "));
}

/// `Ok` if `condition` holds, otherwise `Err` with the message.
pub fn expect(condition: bool, message: impl FnOnce() -> String) -> Result<(), String> {
    if condition { Ok(()) } else { Err(message()) }
}
