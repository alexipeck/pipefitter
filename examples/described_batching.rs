//! Batching in a described pipeline: three `map` stages of a given cost, with
//! batching off, automatic and at fixed sizes, unordered and ordered.
//!
//! With `SHAPE=head` the third stage is an `inline_node` that does the same
//! work, which is not a function of one item: the first two stages are then
//! batched and the third takes single items.
//!
//! Prints nanoseconds per input by the clock (the median of `REPEATS` runs,
//! default 3), the batch size nine tenths of the way through the run, and the
//! inputs per message over the whole run.
//!
//! ```text
//! cargo run --release --example described_batching            # every cost
//! cargo run --release --example described_batching -- 1us     # one of: 0 100ns 1us 5us 20us 100us
//! SHAPE=head cargo run --release --example described_batching # a batched head, the third stage unbatched
//! ```
//!
//! The runs are short (a fraction of a second to a few seconds each), so an
//! automatic run that starts cold spends a visible part of its time at a
//! batch size of one; a run seeded from a profile starts at its size.
//!
//! # Stage fusion, measured by hand
//!
//! ```text
//! cargo run --release --example described_batching -- fusion        # every case
//! cargo run --release --example described_batching -- fusion 1us    # one case
//! ```
//!
//! Pipefitter does not fuse stages. This mode measures what fusing could gain at
//! most: each case runs as its stages apart (one `map` each, so one node and
//! one hop between threads per stage) and as one `map` whose function calls
//! the same functions one after another (one node). The second is what a
//! fused node would do with nothing added for the fusing itself. The two
//! take turns, `REPEATS` times each (default 5), and the table gives the
//! least, the median and the most nanoseconds per input, the inputs per
//! message, and the most workers seen in all nodes together. The runs are
//! longer than in the other mode (the counts are set for about a second and
//! up on a 10-core machine), so that the cold start of an automatic run and
//! of the scaler is a small part. A difference inside the two spreads is not
//! a difference.
//!
//! Besides three equal stages at five costs, there are the cases where
//! fusing might do harm: a stage that waits (it sleeps a millisecond) beside
//! one that computes, and a heavy stage beside near-empty ones.
use pipefitter::{Batching, NodeContext, inline_node};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[inline(never)]
fn burn(iters: u64, seed: u64) -> u64 {
    let mut x = seed | 1;
    for _ in 0..iters { x ^= x << 13; x ^= x >> 7; x ^= x << 17; }
    std::hint::black_box(x)
}

fn calibrate() -> f64 {
    let t = Instant::now();
    burn(200_000_000, 7);
    200_000_000.0 / (t.elapsed().as_secs_f64() * 1e9)
}

fn run(iters: u64, items: u64, batching: Batching, ordered: bool, head: bool) -> (f64, Option<usize>, Option<f64>) {
    let step = move |x: u64| -> Result<u64, String> {
        Ok(if iters == 0 { x.wrapping_mul(3).wrapping_add(1) } else { burn(iters, x) })
    };
    let d = pipefitter::describe::<u64, String>().map("a", step).map("b", step);
    let d = if head {
        d.stage(inline_node(
            "c",
            || -> Result<(), String> { Ok(()) },
            move |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| { ctx.emit(step(x)?); Ok(()) },
        ))
    } else {
        d.map("c", step)
    };
    let mut d = d.batching(batching);
    if ordered { d = d.ordered(); }
    let (mut feed, outputs, run) = d.start().unwrap();
    let t = Instant::now();
    let feeder = std::thread::spawn(move || { for x in 0..items { feed.send(x).unwrap(); } });
    let mut n = 0u64;
    let mut size = None;
    for out in outputs { std::hint::black_box(out); n += 1; if n == items * 9 / 10 { size = run.batch_size(); } }
    let secs = t.elapsed().as_secs_f64();
    feeder.join().unwrap();
    assert_eq!(n, items);
    let finished = run.finish().unwrap();
    (secs * 1e9 / items as f64, size, finished.batch_mean)
}

/// One stage's function, for the fusion mode.
type Step = Arc<dyn Fn(u64) -> Result<u64, String> + Send + Sync>;

/// A stage that computes for `iters` rounds of `burn`.
fn computes(iters: u64) -> Step {
    Arc::new(move |x| Ok(if iters == 0 { x.wrapping_mul(3).wrapping_add(1) } else { burn(iters, x) }))
}

/// A stage that waits: it sleeps for `time`.
fn waits(time: Duration) -> Step {
    Arc::new(move |x| {
        std::thread::sleep(time);
        Ok(x)
    })
}

/// One run of `steps`, apart or fused by hand: nanoseconds per input, inputs
/// per message (0 with batching off), and the most workers seen.
fn run_steps(steps: &[Step], items: u64, batching: Batching, ordered: bool, fused: bool) -> (f64, f64, usize) {
    let mut d = pipefitter::describe::<u64, String>();
    if fused {
        let steps = steps.to_vec();
        d = d.map("all", move |mut x| {
            for step in &steps {
                x = step(x)?;
            }
            Ok(x)
        });
    } else {
        for (index, step) in steps.iter().enumerate() {
            let step = Arc::clone(step);
            d = d.map(format!("s{index}"), move |x| step(x));
        }
    }
    d = d.batching(batching);
    if ordered { d = d.ordered(); }
    let (mut feed, outputs, run) = d.start().unwrap();
    let t = Instant::now();
    let feeder = std::thread::spawn(move || { for x in 0..items { feed.send(x).unwrap(); } });
    let (mut n, mut workers) = (0u64, 0usize);
    let look_every = (items / 20).max(1);
    for out in outputs {
        std::hint::black_box(out);
        n += 1;
        if n % look_every == 0 {
            workers = workers.max(run.telemetry().nodes.iter().map(|node| node.active_threads).sum());
        }
    }
    let secs = t.elapsed().as_secs_f64();
    feeder.join().unwrap();
    assert_eq!(n, items);
    let finished = run.finish().unwrap();
    (secs * 1e9 / items as f64, finished.batch_mean.unwrap_or(0.0), workers)
}

/// The fusion mode: see the top of the file.
fn fusion(per_ns: f64, only: Option<String>, repeats: usize) {
    let c = |ns: f64| computes((ns * per_ns) as u64);
    let ms = Duration::from_millis(1);
    let both = [false, true];
    let any = [false];
    // (label, the stages, inputs, orders)
    let cases: Vec<(&str, Vec<Step>, u64, &[bool])> = vec![
        ("0", vec![c(0.0), c(0.0), c(0.0)], 100_000_000, &both),
        ("100ns", vec![c(100.0), c(100.0), c(100.0)], 30_000_000, &both),
        ("1us", vec![c(1_000.0), c(1_000.0), c(1_000.0)], 3_000_000, &both),
        ("5us", vec![c(5_000.0), c(5_000.0), c(5_000.0)], 600_000, &both),
        ("20us", vec![c(20_000.0), c(20_000.0), c(20_000.0)], 150_000, &both),
        ("wait+50us", vec![waits(ms), c(50_000.0)], 100_000, &both),
        ("50us+wait", vec![c(50_000.0), waits(ms)], 100_000, &any),
        ("0+wait+0", vec![c(0.0), waits(ms), c(0.0)], 100_000, &any),
        ("50us+0", vec![c(50_000.0), c(0.0)], 200_000, &both),
        ("0+50us+0", vec![c(0.0), c(50_000.0), c(0.0)], 200_000, &any),
    ];
    println!(
        "{:10} {:8} {:5} {:6} {:>9} {:>9} {:>9} {:>7} {:>7}",
        "case", "order", "batch", "stages", "least", "median", "most", "mean", "workers"
    );
    for (label, steps, items, orders) in &cases {
        if only.as_deref().is_some_and(|o| o != *label) { continue; }
        for &ordered in orders.iter() {
            for (mode, batching) in [("off", Batching::Off), ("auto", Batching::auto())] {
                // Single inputs cost ten times and more what batched ones do:
                // fewer of them make a run of the same length.
                let items = if mode == "off" { (*items).min(8_000_000) } else { *items };
                let mut runs = [Vec::new(), Vec::new()];
                for _ in 0..repeats {
                    for fused in [false, true] {
                        runs[fused as usize].push(run_steps(steps, items, batching, ordered, fused));
                    }
                }
                for fused in [false, true] {
                    let runs = &mut runs[fused as usize];
                    runs.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let (median, mean, workers) = runs[repeats / 2];
                    println!(
                        "{label:10} {:8} {mode:5} {:6} {:>9.1} {median:>9.1} {:>9.1} {mean:>7.1} {workers:>7}",
                        if ordered { "ordered" } else { "any" },
                        if fused { "fused" } else { "apart" },
                        runs[0].0,
                        runs[repeats - 1].0,
                    );
                }
            }
        }
    }
}

fn main() {
    let per_ns = calibrate();
    let only: Option<String> = std::env::args().nth(1);
    if only.as_deref() == Some("fusion") {
        let repeats: usize = std::env::var("REPEATS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
        return fusion(per_ns, std::env::args().nth(2), repeats.max(1));
    }
    let repeats: usize = std::env::var("REPEATS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    // (label, ns of work per stage, inputs)
    let costs: [(&str, f64, u64); 6] = [
        ("0", 0.0, 4_000_000),
        ("100ns", 100.0, 4_000_000),
        ("1us", 1_000.0, 2_000_000),
        ("5us", 5_000.0, 1_000_000),
        ("20us", 20_000.0, 300_000),
        ("100us", 100_000.0, 60_000),
    ];
    let head = std::env::var("SHAPE").is_ok_and(|shape| shape == "head");
    let hold = Duration::from_millis(1);
    let modes: [(&str, Batching); 6] = [
        ("off", Batching::Off),
        ("auto", Batching::auto()),
        ("fixed 1", Batching::Fixed { items: 1, hold }),
        ("fixed 8", Batching::fixed(8)),
        ("fixed 64", Batching::fixed(64)),
        ("fixed 512", Batching::fixed(512)),
    ];
    println!("{:8} {:8} {:10} {:>10} {:>8} {:>8}", "stage", "order", "mode", "ns/input", "size", "mean");
    for (label, ns, items) in costs {
        if only.as_deref().is_some_and(|o| o != label) { continue; }
        let iters = (ns * per_ns) as u64;
        for ordered in [false, true] {
            for (mode, batching) in modes {
                let mut runs: Vec<_> = (0..repeats).map(|_| run(iters, items, batching, ordered, head)).collect();
                runs.sort_by(|a, b| a.0.total_cmp(&b.0));
                let (t, size, mean) = runs[repeats / 2];
                println!("{label:8} {:8} {mode:10} {t:>10.1} {:>8} {:>8}", if ordered { "ordered" } else { "any" },
                    size.map_or("-".to_string(), |s| s.to_string()), mean.map_or("-".to_string(), |m| format!("{m:.1}")));
            }
        }
    }
}
