//! Epoch mode with weighted, charged and byte-bounded links, and with keyed
//! nodes: per-epoch results stay identical at any worker count.

use pipefitter::{
    KeyStep, KeyedNode, Node, NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig, inline_node,
    keyed_node, ordered_node,
};
use std::thread;
use std::time::{Duration, Instant};

fn spin(micros: u64) {
    let until = Instant::now() + Duration::from_micros(micros);
    while Instant::now() < until {
        std::hint::spin_loop();
    }
}

/// An order-sensitive fold of an epoch's blocks.
struct Digest;

impl Node for Digest {
    type Input = Vec<u8>;
    type Output = u64;
    type Error = String;
    type State = u64;

    fn init(&self) -> Result<u64, String> {
        Ok(0)
    }

    fn process(&self, digest: &mut u64, block: Vec<u8>, _: &mut NodeContext<u64, String>) -> Result<(), String> {
        for byte in block {
            *digest = digest.wrapping_mul(31).wrapping_add(byte as u64);
        }
        Ok(())
    }

    fn end_epoch(&self, digest: &mut u64, _: u64, ctx: &mut NodeContext<u64, String>) -> Result<(), String> {
        ctx.emit(std::mem::take(digest));
        Ok(())
    }
}

const BUDGET: u64 = 256 << 10;

/// Blocks of 1 to 16 KiB made by a scaled node, on a link charged to a
/// 256 KiB budget and bounded to 64 KiB queued, folded in order per epoch.
/// Returns the digests and the budget's peak.
fn charged_run(workers: usize, epochs: u64) -> (Vec<(u64, Vec<u64>)>, u64) {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.enable_epochs().epoch_window(8);
    let budget = builder.budget("blocks", BUDGET);
    let input = builder.input();
    let blocks = builder.add_node(
        input,
        inline_node(
            "make",
            || -> Result<(), String> { Ok(()) },
            |_: &mut (), x: u64, ctx: &mut NodeContext<Vec<u8>, String>| {
                if x % 7 == 0 {
                    spin(50);
                }
                let len = 1024 * (1 + (x * 2_654_435_761 % 16) as usize);
                ctx.emit((0..len).map(|i| (x as usize * 13 + i) as u8).collect());
                Ok(())
            },
        )
        .fixed_threads(workers),
    );
    builder.weigh_link(blocks, |block: &Vec<u8>| block.len() as u64);
    builder.charge_link(blocks, &budget);
    builder.byte_bounded_link(blocks, 64 << 10);
    let digests = builder.add_node(blocks, ordered_node("digest", Digest));
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(digests)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    let feeder = thread::spawn(move || {
        for epoch in 0..epochs {
            for i in 0..(epoch % 9) * 5 {
                sender.send(epoch * 1_000 + i).unwrap();
            }
            sender.close_epoch(epoch).unwrap();
        }
    });
    let mut receiver = pipefitter.epoch_receiver();
    let out: Vec<_> = (0..epochs).map(|_| receiver.recv_epoch().unwrap()).collect();
    feeder.join().unwrap();
    pipefitter.shutdown();
    pipefitter.join().unwrap();
    (out, budget.peak())
}

#[test]
fn charged_and_bounded_links_keep_epochs_identical() {
    let (one, peak_one) = charged_run(1, 80);
    assert_eq!(one.len(), 80);
    assert!(one.iter().enumerate().all(|(i, (epoch, digest))| *epoch == i as u64 && digest.len() == 1));
    let (eight, peak_eight) = charged_run(8, 80);
    assert_eq!(eight, one, "8 workers changed a digest");
    // The weights were read through the tags: the budget saw the blocks,
    // and never went over.
    for peak in [peak_one, peak_eight] {
        assert!(peak >= 1024, "peak {peak}: tagged items weighed nothing");
        assert!(peak <= BUDGET, "peak {peak}");
    }
}

/// A running sum per key, in floating point, so a change in the order a
/// key's items are seen changes the result. A key ends after 7 items and
/// its `end_key` emits a total.
struct Running;

impl KeyedNode for Running {
    type Input = u64;
    type Output = (u64, u64);
    type Error = String;
    type Key = u64;
    type KeyState = (f64, u32);

    fn key(&self, x: &u64) -> u64 {
        x % 24
    }

    fn start_key(&self, _: &u64) -> Result<(f64, u32), String> {
        Ok((0.0, 0))
    }

    fn process(
        &self,
        key: &u64,
        (sum, n): &mut (f64, u32),
        x: u64,
        ctx: &mut NodeContext<(u64, u64), String>,
    ) -> Result<KeyStep, String> {
        spin(15);
        *sum = *sum * 0.97 + (x as f64).sqrt();
        *n += 1;
        ctx.emit((*key, sum.to_bits()));
        Ok(if *n == 7 { KeyStep::End } else { KeyStep::Continue })
    }

    fn end_key(&self, key: u64, (sum, _): (f64, u32), ctx: &mut NodeContext<(u64, u64), String>) -> Result<(), String> {
        ctx.emit((key + 1_000, sum.to_bits()));
        Ok(())
    }
}

/// `Running` fed straight from the epoch sender, through a charged weighted
/// link. `scaled` lets flow scaling move keys between workers mid-run.
fn keyed_run(workers: usize, scaled: bool, epochs: u64) -> (Vec<(u64, Vec<(u64, u64)>)>, u64) {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.enable_epochs().epoch_window(16);
    if scaled {
        builder.flow_scaling();
    }
    let budget = builder.budget("items", 4 << 10);
    let input = builder.input();
    builder.weigh_link(input, |_: &u64| 8);
    builder.charge_link(input, &budget);
    // A key's last item emits twice: its value and the end_key total.
    let node = keyed_node("running", Running).max_outputs_per_item(2);
    let node = if scaled {
        node.scalable_threads(1, workers)
    } else {
        node.fixed_threads(workers)
    };
    let output = builder.add_node(input, node);
    let pipefitter = Pipefitter::start(
        PipefitterConfig::default().sample_interval(Duration::from_millis(3)),
        builder.finish(output),
    )
    .unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    let feeder = thread::spawn(move || {
        for epoch in 0..epochs {
            for i in 0..40 + epoch % 50 {
                sender.send(epoch * 7_919 + i * 13).unwrap();
            }
            sender.close_epoch(epoch).unwrap();
        }
    });
    let mut receiver = pipefitter.epoch_receiver();
    let mut out = Vec::new();
    for _ in 0..epochs {
        match receiver.recv_epoch() {
            Ok(epoch) => out.push(epoch),
            Err(error) => panic!("{error:?}: {:?}", pipefitter.join().err()),
        }
    }
    feeder.join().unwrap();
    let moved = pipefitter
        .get_telemetry()
        .node("running")
        .and_then(|node| node.keys.as_ref().map(|keys| keys.keys_moved))
        .unwrap_or(0);
    pipefitter.shutdown();
    pipefitter.join().unwrap();
    (out, moved)
}

#[test]
fn keyed_nodes_keep_epochs_identical() {
    let (one, _) = keyed_run(1, false, 150);
    assert_eq!(one.len(), 150);
    for (index, (epoch, items)) in one.iter().enumerate() {
        assert_eq!(*epoch, index as u64);
        assert!(items.len() >= 40);
    }
    assert_eq!(keyed_run(8, false, 150).0, one, "8 fixed workers");
    let (scaled, moved) = keyed_run(8, true, 150);
    assert_eq!(scaled, one, "scaling 1..8, keys moving");
    assert!(moved > 0, "no key was handed over, so the scaled run proved nothing");
}

/// A graph with `Running` behind a stage of `upstream` workers.
fn keyed_behind(upstream: usize, commutative: bool, sources: usize, keyed_workers: usize) -> pipefitter::PipelineGraph<u64, (u64, u64), String> {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.epoch_sources(sources).epoch_window(16);
    let input = builder.input();
    let up = builder.add_node(
        input,
        inline_node(
            "up",
            || -> Result<(), String> { Ok(()) },
            |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                if x % 3 == 0 {
                    spin(30);
                }
                ctx.emit(x);
                Ok(())
            },
        )
        .fixed_threads(upstream),
    );
    let keyed = keyed_node("running", Running).max_outputs_per_item(2).fixed_threads(keyed_workers);
    let keyed = if commutative { keyed.commutative() } else { keyed };
    let output = builder.add_node(up, keyed);
    builder.finish(output)
}

fn run_keyed_behind(keyed_workers: usize) -> Vec<(u64, Vec<(u64, u64)>)> {
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), keyed_behind(1, false, 1, keyed_workers)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    let feeder = thread::spawn(move || {
        for epoch in 0..60 {
            for i in 0..40 + epoch % 50 {
                sender.send(epoch * 7_919 + i * 13).unwrap();
            }
            sender.close_epoch(epoch).unwrap();
        }
    });
    let mut receiver = pipefitter.epoch_receiver();
    let out: Vec<_> = (0..60).map(|_| receiver.recv_epoch().unwrap()).collect();
    feeder.join().unwrap();
    pipefitter.shutdown();
    pipefitter.join().unwrap();
    out
}

/// A keyed node's state follows the order a key's items arrive in. Behind a
/// stage of several workers that order changes from run to run, so epoch
/// mode refuses the graph unless the keyed node says order does not matter.
#[test]
fn keyed_nodes_need_their_input_in_order() {
    let refused = |graph| {
        matches!(
            Pipefitter::start(PipefitterConfig::default(), graph),
            Err(pipefitter::PipefitterError::InvalidGraph { .. })
        )
    };
    assert!(refused(keyed_behind(8, false, 1, 4)), "8 workers upstream");
    assert!(refused(keyed_behind(1, false, 2, 4)), "two epoch sources");
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), keyed_behind(8, true, 1, 4)).unwrap();
    pipefitter.shutdown();
    pipefitter.join().unwrap();

    // Behind a one-worker stage the order holds, at any keyed worker count.
    let one = run_keyed_behind(1);
    assert_eq!(one.len(), 60);
    assert_eq!(run_keyed_behind(8), one);
}

/// Bytes of blocks alive anywhere: made by `make`, dropped by the digest.
static LIVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LIVE_PEAK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

struct Block(Vec<u8>);

impl Block {
    fn new(len: usize, seed: u64) -> Self {
        use std::sync::atomic::Ordering::Relaxed;
        let live = LIVE.fetch_add(len as u64, Relaxed) + len as u64;
        LIVE_PEAK.fetch_max(live, Relaxed);
        Block((0..len).map(|i| (seed as usize + i) as u8).collect())
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        LIVE.fetch_sub(self.0.len() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

struct BlockDigest;

impl Node for BlockDigest {
    type Input = Block;
    type Output = Block;
    type Error = String;
    type State = u64;

    fn init(&self) -> Result<u64, String> {
        Ok(0)
    }

    fn process(&self, digest: &mut u64, block: Block, _: &mut NodeContext<Block, String>) -> Result<(), String> {
        for &byte in &block.0 {
            *digest = digest.wrapping_mul(31).wrapping_add(byte as u64);
        }
        Ok(())
    }

    fn end_epoch(&self, digest: &mut u64, _: u64, ctx: &mut NodeContext<Block, String>) -> Result<(), String> {
        // The per-epoch result is itself a block, on the weighted, charged
        // and bounded output link, with the end-of-epoch markers.
        ctx.emit(Block::new(1024, std::mem::take(digest)));
        Ok(())
    }
}

struct BlockRun {
    live_peak: u64,
    budget_peak: u64,
    held_peak: u64,
    most_open: usize,
    elapsed: Duration,
}

/// `epochs` epochs of `per_epoch` 16 KiB blocks: see `run_sized`.
fn run_blocks(per_epoch: u64, epochs: u64, window: Option<usize>, budget: u64, charge: bool) -> BlockRun {
    run_sized(&vec![per_epoch; epochs as usize], window, budget, charge)
}

/// Epochs of `sizes[k]` 16 KiB blocks, made by 8 workers with the first item
/// of every epoch 20 ms slow, so an ordered node behind them holds nearly
/// whole epochs. With `charge`, the link into the ordered node is charged to
/// a budget of `budget` bytes and the results link to one of 8 KiB;
/// otherwise both are only weighed, and nothing but the window holds the
/// source back.
fn run_sized(sizes: &[u64], window: Option<usize>, budget: u64, charge: bool) -> BlockRun {
    use std::sync::atomic::Ordering::Relaxed;
    // `LIVE` counts every block in the process: one run at a time.
    static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|poison| poison.into_inner());
    const BLOCK: usize = 16 << 10;
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.enable_epochs();
    if let Some(window) = window {
        builder.epoch_window(window);
    }
    let blocks_budget = builder.budget("blocks", budget);
    let out_budget = builder.budget("results", 8 << 10);
    let input = builder.input();
    let blocks = builder.add_node(
        input,
        inline_node(
            "make",
            || -> Result<(), String> { Ok(()) },
            move |_: &mut (), x: u64, ctx: &mut NodeContext<Block, String>| {
                // The item number within its epoch is in the low 32 bits.
                if x & 0xffff_ffff == 0 {
                    thread::sleep(Duration::from_millis(20));
                }
                ctx.emit(Block::new(BLOCK, x));
                Ok(())
            },
        )
        .fixed_threads(8),
    );
    builder.weigh_link(blocks, |block: &Block| block.0.len() as u64);
    if charge {
        builder.charge_link(blocks, &blocks_budget);
    }
    let results = builder.add_node(blocks, ordered_node("digest", BlockDigest));
    builder.weigh_link(results, |block: &Block| block.0.len() as u64);
    if charge {
        builder.charge_link(results, &out_budget);
    }
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(results)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    LIVE_PEAK.store(LIVE.load(Relaxed), Relaxed);
    let started = Instant::now();
    let epochs = sizes.len() as u64;
    let sizes = sizes.to_vec();
    let feeder = thread::spawn(move || {
        for (epoch, &count) in sizes.iter().enumerate() {
            for i in 0..count {
                sender.send(((epoch as u64) << 32) | i).unwrap();
            }
            sender.close_epoch(epoch as u64).unwrap();
        }
    });
    let mut receiver = pipefitter.epoch_receiver();
    let mut most_open = 0;
    for epoch in 0..epochs {
        let (got, blocks) = receiver.recv_epoch().unwrap();
        assert_eq!((got, blocks.len()), (epoch, 1));
        most_open = most_open.max(pipefitter.open_epochs());
    }
    let elapsed = started.elapsed();
    feeder.join().unwrap();
    let (_, held_peak) = pipefitter.held_epoch_bytes();
    pipefitter.shutdown();
    pipefitter.join().unwrap();
    if charge {
        assert!(out_budget.peak() >= 1024, "the results were weighed through their tags");
    }
    BlockRun {
        live_peak: LIVE_PEAK.load(Relaxed),
        budget_peak: blocks_budget.peak(),
        held_peak,
        most_open,
        elapsed,
    }
}

/// Items an ordered node holds back to put in order have left their link, so
/// the link's budget no longer charges them (charging them could deadlock:
/// later items would fill the budget while the item they wait for still has
/// to be emitted). Instead the source opens a new epoch only while the held
/// items, the budget's charges and one more epoch of the size seen lately
/// fit in the budget. Memory then stays within the budget plus the one epoch
/// the ordered node must hold whole, whatever the window.
#[test]
fn held_back_items_count_against_the_budget() {
    const BLOCK: u64 = 16 << 10;
    // Workers each hold one block they made and have not sent yet.
    const SLACK: u64 = 16 * BLOCK;

    // Epochs of 3.2 MiB against a 128 KiB budget: no two fit, so epochs go
    // one at a time. The control has the same weights and no budget.
    let budget = 128 << 10;
    let epoch = 200 * BLOCK;
    let gated = run_blocks(200, 12, None, budget, true);
    let control = run_blocks(200, 12, None, budget, false);
    eprintln!(
        "3.2 MiB epochs, 128 KiB budget: live peak {} KiB (held {} KiB, budget peak {} KiB, open {}) in {:?}; \
         without the budget {} KiB (open {}) in {:?}",
        gated.live_peak >> 10,
        gated.held_peak >> 10,
        gated.budget_peak >> 10,
        gated.most_open,
        gated.elapsed,
        control.live_peak >> 10,
        control.most_open,
        control.elapsed
    );
    assert!(gated.budget_peak <= budget);
    assert!(gated.held_peak >= epoch / 2, "held items were weighed: {}", gated.held_peak);
    assert!(gated.live_peak <= budget + epoch + SLACK, "live peak {}", gated.live_peak);
    assert!(control.live_peak > 6 * epoch, "the control held many epochs: {}", control.live_peak);

    // Epochs of 256 KiB against 1 MiB: a few fit, so epochs still overlap.
    let budget = 1 << 20;
    let epoch = 16 * BLOCK;
    let gated = run_blocks(16, 40, None, budget, true);
    eprintln!(
        "256 KiB epochs, 1 MiB budget: live peak {} KiB, held {} KiB, open {}",
        gated.live_peak >> 10,
        gated.held_peak >> 10,
        gated.most_open
    );
    assert!(gated.live_peak <= budget + epoch + SLACK, "live peak {}", gated.live_peak);
    assert!(gated.most_open >= 2, "epochs still overlap: {}", gated.most_open);
}

/// The source sizes the next epoch by the largest of the last few. When
/// epochs suddenly grow, the epochs already let in at the old size overshoot
/// once, by at most what fitted at that size; after that the estimate has
/// caught up.
#[test]
fn a_jump_in_epoch_size_overshoots_once() {
    const BLOCK: u64 = 16 << 10;
    const SLACK: u64 = 16 * BLOCK;
    let budget = 1 << 20;
    // 10 epochs of 256 KiB (4 fit in the budget), then 10 of 3.2 MiB.
    let sizes: Vec<u64> = (0..20).map(|k| if k < 10 { 16 } else { 200 }).collect();
    let small = 16 * BLOCK;
    let large = 200 * BLOCK;
    let run = run_sized(&sizes, None, budget, true);
    let fitted = budget / small;
    eprintln!(
        "256 KiB then 3.2 MiB epochs, 1 MiB budget: live peak {} KiB, held {} KiB, open {}",
        run.live_peak >> 10,
        run.held_peak >> 10,
        run.most_open
    );
    // The bound: the epochs admitted at the small size, all turning out large.
    assert!(run.live_peak <= budget + fitted * large + SLACK, "live peak {}", run.live_peak);
}

/// Epoch mode read through the plain receiver: nothing is held at the output,
/// so the output's budget does not hold epochs back.
#[test]
fn a_plain_receiver_does_not_hold_epochs_back() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.enable_epochs();
    let budget = builder.budget("out", 1 << 20);
    let input = builder.input();
    let output = builder.add_node(
        input,
        inline_node(
            "make",
            || -> Result<(), String> { Ok(()) },
            |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                if x % 64 == 0 {
                    thread::sleep(Duration::from_millis(5));
                }
                ctx.emit(x);
                Ok(())
            },
        )
        .fixed_threads(4),
    );
    builder.weigh_link(output, |_: &u64| 64);
    builder.charge_link(output, &budget);
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    let receiver = pipefitter.receiver();
    let feeder = thread::spawn(move || {
        for epoch in 0..40u64 {
            for i in 0..64 {
                sender.send(epoch * 64 + i).unwrap();
            }
            sender.close_epoch(epoch).unwrap();
        }
    });
    let mut most_open = 0;
    for _ in 0..40 * 64 {
        receiver.recv().unwrap();
        most_open = most_open.max(pipefitter.open_epochs());
    }
    feeder.join().unwrap();
    pipefitter.shutdown();
    pipefitter.join().unwrap();
    assert!(most_open >= 2, "only {most_open} epoch open at once");
}

/// `epoch_window(n)` allows exactly `n` open epochs, not `n` rounded up, and
/// not fewer.
#[test]
fn the_window_is_exact() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    for window in [1usize, 2, 3, 5] {
        let open = Arc::new(AtomicBool::new(false));
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        builder.enable_epochs();
        builder.epoch_window(window);
        let input = builder.input();
        let gate = Arc::clone(&open);
        let output = builder.add_node(
            input,
            inline_node(
                "gate",
                || -> Result<(), String> { Ok(()) },
                move |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                    while !gate.load(Ordering::Acquire) {
                        thread::sleep(Duration::from_millis(1));
                    }
                    ctx.emit(x);
                    Ok(())
                },
            )
            .fixed_threads(1),
        );
        let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
        let mut sender = pipefitter.epoch_sender().unwrap();
        // Epochs of one item. No epoch can end before the gate opens, so the
        // source gets as many in as the window lets it.
        let let_in = Arc::new(AtomicU64::new(0));
        let count = Arc::clone(&let_in);
        let feeder = thread::spawn(move || {
            for epoch in 0..20u64 {
                sender.send(epoch).unwrap();
                count.fetch_add(1, Ordering::AcqRel);
                sender.close_epoch(epoch).unwrap();
            }
        });
        let since = Instant::now();
        while let_in.load(Ordering::Acquire) < window as u64 {
            assert!(since.elapsed() < Duration::from_secs(20), "window {window}: only {let_in:?} epochs let in");
            thread::sleep(Duration::from_millis(1));
        }
        for _ in 0..50 {
            thread::sleep(Duration::from_millis(1));
            assert_eq!(let_in.load(Ordering::Acquire), window as u64, "window {window}");
            assert_eq!(pipefitter.open_epochs(), window, "window {window}");
        }
        open.store(true, Ordering::Release);
        let mut receiver = pipefitter.epoch_receiver();
        for epoch in 0..20u64 {
            assert_eq!(receiver.recv_epoch().unwrap(), (epoch, vec![epoch]));
            assert!(pipefitter.open_epochs() <= window);
        }
        feeder.join().unwrap();
        pipefitter.shutdown();
        pipefitter.join().unwrap();
    }
}
