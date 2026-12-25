//! Fair waiting across nested budgets.
//!
//! `total` holds two children, `a` and `b`, whose capacities add up to more
//! than `total` (no headroom). A large request waits on `a`. Room in `a` is
//! only freed by work that needs charges on `b`. Fairness must not let the
//! waiter on `a` hold `total` against `b` while it cannot proceed anyway
//! (`a` is full), or nothing moves.

use pipefitter::{Budget, BudgetError};
use std::thread;
use std::time::{Duration, Instant};

fn tree() -> (Budget, Budget, Budget) {
    let total = Budget::new("total", 100);
    let a = total.child("a", 60);
    let b = total.child("b", 60);
    (total, a, b)
}

fn wait_for_waiters(budget: &Budget, count: usize) {
    let started = Instant::now();
    while budget.snapshot().waiters < count {
        assert!(started.elapsed() < Duration::from_secs(5), "waiter never queued");
        thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn a_waiter_stuck_on_its_own_child_does_not_hold_the_parent_against_a_sibling() {
    let (total, a, b) = tree();
    let held_a = a.charge(50).unwrap(); // a 50/60, total 50
    let held_b = b.charge(50).unwrap(); // b 50/60, total 100

    // Needs 55 in `a` (has 10) and in `total` (has 0): waits.
    let waiter = {
        let a = a.clone();
        thread::spawn(move || a.reserve(55))
    };
    wait_for_waiters(&a, 1);

    // `b`'s work goes on: it gives back 50 and takes 30. `total` has room
    // and `b` has room; the waiter cannot go anyway, since `a` is full.
    drop(held_b);
    let next_b = b
        .charge_timeout(30, Duration::from_secs(2))
        .expect("a charge on `b` is not held up by a waiter that `a` blocks");

    // Now `a` frees its 50; the waiter fits everywhere and goes.
    drop(held_a);
    let reserved = waiter.join().unwrap().expect("the waiter gets its reservation");
    assert_eq!(total.snapshot().charged, 30 + 55);
    drop(reserved);
    drop(next_b);
}

#[test]
fn a_waiter_held_up_only_by_shared_room_still_goes_first() {
    let total = Budget::new("total", 100);
    let a = total.child("a", 60);
    let b = total.child("b", 60);
    let c = total.child("c", 60);
    let held_b = b.charge(60).unwrap(); // total 60
    let held_a = a.charge(30).unwrap(); // a 30/60, total 90

    // Fits `a` (30 + 25 <= 60) but not `total` (90 + 25 > 100): it waits on
    // shared room only.
    let waiter = {
        let a = a.clone();
        thread::spawn(move || a.reserve(25))
    };
    wait_for_waiters(&a, 1);

    // A later request on `c` would fit (90 + 5 <= 100), but it would take
    // room the earlier waiter is queued for: it must wait its turn.
    assert!(
        matches!(c.charge_timeout(5, Duration::from_millis(200)), Err(BudgetError::Timeout)),
        "a later request took the shared room an earlier waiter was queued for"
    );
    drop(held_b); // total 30: the waiter goes
    let reserved = waiter.join().unwrap().unwrap();
    assert_eq!(total.snapshot().charged, 30 + 25);
    drop((reserved, held_a));
}
