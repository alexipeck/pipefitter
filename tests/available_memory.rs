//! Budgets sized from, and following, the machine's available memory.

mod support;

use pipefitter::{Budget, available_memory_bytes};
use std::time::{Duration, Instant};

const MIB: u64 = 1 << 20;

#[test]
fn available_memory_is_read_on_linux_and_apple() {
    if cfg!(any(target_os = "linux", target_vendor = "apple")) {
        let available = available_memory_bytes().expect("available memory is readable");
        assert!(available > 16 * MIB, "{available} bytes available");
    }
}

#[test]
fn a_budget_from_available_memory_respects_its_floor() {
    let budget = Budget::from_available_memory("tiny", 0.0, 5 * MIB);
    assert_eq!(budget.capacity(), 5 * MIB);
    if let Some(available) = available_memory_bytes() {
        let half = Budget::from_available_memory("half", 0.5, 0);
        let expected = available / 2;
        // Other processes move the number a little between the two reads.
        assert!(half.capacity().abs_diff(expected) < expected / 4 + 64 * MIB);
    }
}

fn wait_for(what: &str, timeout: Duration, mut done: impl FnMut() -> bool) -> bool {
    let started = Instant::now();
    while started.elapsed() < timeout {
        if done() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    eprintln!("gave up waiting for {what}");
    false
}

/// How far the budget's capacity is from `fraction` of (available +
/// `charged`), in bytes: the middle of 40 comparisons, each against the
/// machine's count taken at the same moment, because other processes move
/// that count between the budget's reading and this one.
fn off_formula(budget: &Budget, fraction: f64, charged: u64) -> i64 {
    let mut off: Vec<i64> = (0..40)
        .filter_map(|_| {
            std::thread::sleep(Duration::from_millis(25));
            let available = available_memory_bytes()?;
            Some(budget.capacity() as i64 - ((available + charged) as f64 * fraction) as i64)
        })
        .collect();
    off.sort_unstable();
    off[off.len() / 2]
}

/// Another "process" (here, an uncharged allocation in this one) takes
/// memory: the budget shrinks; it frees it: the budget grows back.
#[test]
fn a_following_budget_shrinks_and_grows_with_available_memory() {
    let Some(_) = available_memory_bytes() else { return };
    // Other processes (and the other test here that takes memory) move the
    // number too, so this runs alone and is tried again if it fails.
    let _alone = support::alone();
    support::load_sensitive("following budget shrinks and grows", || {
        let budget = Budget::new("follow", 0);
        budget.follow_available_memory(1.0, 0, u64::MAX, Duration::from_millis(20));
        assert!(wait_for("a first capacity", Duration::from_secs(2), || budget.capacity() > 0));
        std::thread::sleep(Duration::from_millis(100));
        let before = budget.capacity();
        let available_before = available_memory_bytes().unwrap_or(0);

        // Take 768 MiB of incompressible bytes (macOS compresses idle pages, so
        // a block of one repeated byte would hardly count).
        let taken = 768 * MIB;
        let mut block = vec![0u64; (taken / 8) as usize];
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for word in &mut block {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *word = x;
        }
        let shrank = wait_for("the budget to shrink", Duration::from_secs(8), || {
            budget.capacity() + taken / 4 < before
        });
        let during = budget.capacity();
        // Whatever the machine's count did, the capacity must be following it.
        let off = off_formula(&budget, 1.0, 0);
        let available_during = available_memory_bytes().unwrap_or(0);
        drop(std::hint::black_box(block));
        // macOS reports freed pages as available again after about 2 s, but
        // under load it has taken 14 s and more, so there growing back is only
        // reported. Shrinking (the same code path) is checked everywhere.
        let grew = wait_for("the budget to grow back", Duration::from_secs(20), || {
            budget.capacity() > during + taken / 8
        });
        support::expect(off.unsigned_abs() < 128 * MIB, || {
            format!("capacity is {} MiB from available memory while the block is held", off / MIB as i64)
        })?;
        // The budget can only shrink if the machine's count fell. On a busy
        // machine other processes can give back as much in the same seconds
        // (and macOS keeps free plus inactive pages level by retiring other
        // pages), and then there is nothing to follow down.
        let count_fell = available_during + taken / 2 < available_before;
        if count_fell && !shrank {
            return Err(format!("capacity {before} -> {during} after taking {taken}"));
        }
        if !count_fell {
            eprintln!(
                "available memory went from {} to {} MiB while {} MiB were taken: shrinking not checked",
                available_before / MIB,
                available_during / MIB,
                taken / MIB
            );
        }
        if cfg!(target_os = "linux") {
            if count_fell && !grew {
                return Err(format!("capacity stayed near {during} after freeing {taken}"));
            }
        } else if !grew {
            eprintln!("capacity had not grown back 20 s after freeing {taken} bytes (macOS reports late)");
        }
        Ok(())
    });
}

#[test]
fn a_following_budget_counts_its_own_charges_back_in() {
    let Some(_) = available_memory_bytes() else { return };
    let _alone = support::alone();
    let budget = Budget::new("own", 0);
    budget.follow_available_memory(0.5, 0, u64::MAX, Duration::from_millis(20));
    assert!(wait_for("a first capacity", Duration::from_secs(2), || budget.capacity() > 0));
    let before = budget.capacity();
    // A quarter of what is available, reserved and not allocated: what is
    // available stays as it is. Counted back in, half of the charge comes on
    // top of the capacity; not counted, nothing does.
    let taken = before / 2;
    let charge = budget.charge(taken).unwrap();
    assert!(
        wait_for("the charge to be counted back in", Duration::from_secs(5), || budget.capacity() >= before + taken / 4),
        "capacity {} MiB with {} MiB charged, {} MiB before",
        budget.capacity() / MIB,
        taken / MIB,
        before / MIB
    );
    drop(charge);
    assert!(
        wait_for("the capacity to come down again", Duration::from_secs(5), || budget.capacity() < before + taken / 4),
        "capacity stayed at {} MiB, {} MiB before",
        budget.capacity() / MIB,
        before / MIB
    );
}

#[test]
fn ceiling_and_floor_bound_a_following_budget() {
    let Some(_) = available_memory_bytes() else { return };
    let budget = Budget::new("bounded", 0);
    budget.follow_available_memory(1.0, 10 * MIB, 20 * MIB, Duration::from_millis(10));
    assert!(wait_for("the ceiling", Duration::from_secs(2), || budget.capacity() == 20 * MIB));

    // A share so small that it is under the floor on any machine.
    let budget = Budget::new("floored", 0);
    budget.follow_available_memory(1e-9, 10 * MIB, 20 * MIB, Duration::from_millis(10));
    assert!(wait_for("the floor", Duration::from_secs(2), || budget.capacity() == 10 * MIB));
}

/// Memory a budget holds and has really allocated must not make it grow:
/// capacity is `fraction` of (available + charged), which stays put as the
/// budget fills, rather than creeping towards all available memory.
#[test]
fn a_following_budget_does_not_grow_from_its_own_allocations() {
    let Some(_) = available_memory_bytes() else { return };
    let _alone = support::alone();
    support::load_sensitive("following budget does not grow from its own allocations", || {
        let budget = Budget::new("full", 0);
        budget.follow_available_memory(0.5, 0, u64::MAX, Duration::from_millis(20));
        assert!(wait_for("a first capacity", Duration::from_secs(2), || budget.capacity() > 0));
        std::thread::sleep(Duration::from_millis(200));
        let before = budget.capacity();

        let held = 512 * MIB;
        let charge = budget.charge(held).unwrap();
        let mut block = vec![0u64; (held / 8) as usize];
        let mut x = 0x2545_f491_4f6c_dd1du64;
        for word in &mut block {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *word = x;
        }
        std::thread::sleep(Duration::from_secs(1));
        // The capacity must be half of (available + charged). The other
        // formula, charged + half of available, reads half the block
        // (256 MiB) higher.
        let middle = off_formula(&budget, 0.5, held);
        let after = budget.capacity();
        drop(std::hint::black_box(block));
        drop(charge);
        // Whether the capacity also stayed where it was depends on the
        // machine: a quiet one's available memory falls by the block, and the
        // capacity stays put. A busy macOS keeps free plus inactive pages
        // level by retiring other pages, and the capacity then rises by half
        // the block without the formula being wrong. So that is only printed.
        if after >= before + 160 * MIB {
            eprintln!(
                "capacity went from {} to {} MiB: available memory did not fall by the block",
                before / MIB,
                after / MIB
            );
        }
        support::expect(middle.unsigned_abs() < 128 * MIB, || {
            format!(
                "capacity is {} MiB from half of (available + charged); before {} MiB, after {} MiB",
                middle / MIB as i64,
                before / MIB,
                after / MIB
            )
        })
    });
}
