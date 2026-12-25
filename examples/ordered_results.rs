//! Results in a defined order, at any worker count.
//!
//! Parallel workers finish items in whatever order they finish them. When the
//! order matters (a floating-point sum, a log, frames of a video, ticks of a
//! simulation), epoch mode gives every item a tag and puts outputs back in
//! order, so the results are bit-identical whether 1 or 16 workers ran.
//!
//! Each tick here is an epoch: a group of items that flow through the graph
//! together. `ordered_node` folds a tick's items in tag order and emits the
//! tick's result once its last item is in.
//!
//! ```bash
//! cargo run --release --example ordered_results
//! ```

use pipefitter::{EpochEvent, Node, NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig, node, ordered_node};
use std::time::{Duration, Instant};

/// Per-item work, uneven so that workers finish out of order.
struct Simulate;

impl Node for Simulate {
    type Input = u64;
    type Output = f64;
    type Error = String;
    type State = ();

    fn init(&self) -> Result<(), String> {
        Ok(())
    }

    fn process(&self, _: &mut (), particle: u64, ctx: &mut NodeContext<f64, String>) -> Result<(), String> {
        let until = Instant::now() + Duration::from_micros(20 + particle % 50);
        while Instant::now() < until {
            std::hint::spin_loop();
        }
        // Values of very different sizes: their f64 sum depends on order.
        let x = particle as f64;
        ctx.emit((x * 1.37).sin() * 10f64.powi((particle % 7) as i32 * 4 - 8));
        Ok(())
    }
}

/// Sums a tick's values in tag order and emits the sum at the tick's end.
struct TickSum;

impl Node for TickSum {
    type Input = f64;
    type Output = f64;
    type Error = String;
    type State = f64;

    fn init(&self) -> Result<f64, String> {
        Ok(0.0)
    }

    fn process(&self, sum: &mut f64, value: f64, _: &mut NodeContext<f64, String>) -> Result<(), String> {
        *sum += value;
        Ok(())
    }

    fn end_epoch(&self, sum: &mut f64, _tick: u64, ctx: &mut NodeContext<f64, String>) -> Result<(), String> {
        ctx.emit(std::mem::take(sum));
        Ok(())
    }
}

fn run(workers: usize, ticks: u64, particles: u64) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.enable_epochs();
    let input = builder.input();
    let values = builder.add_node(input, node("simulate", Simulate).fixed_threads(workers));
    let sums = builder.add_node(values, ordered_node("sum", TickSum));
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(sums))?;

    let mut sender = pipefitter.epoch_sender()?;
    let mut receiver = pipefitter.epoch_receiver();
    let feeder = std::thread::spawn(move || {
        for tick in 0..ticks {
            for particle in 0..particles {
                sender.send(tick * particles + particle).unwrap();
            }
            // The tick is complete: no more items for it.
            sender.close_epoch(tick).unwrap();
        }
    });

    let mut sums = Vec::new();
    while sums.len() < ticks as usize {
        // Events come in tick order; within a tick, in tag order.
        match receiver.recv()? {
            EpochEvent::Item { value, .. } => sums.push(value),
            EpochEvent::EndOfEpoch { .. } | EpochEvent::Untagged(_) => {}
        }
    }
    feeder.join().unwrap();
    pipefitter.shutdown();
    pipefitter.join()?;
    Ok(sums)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let one = run(1, 20, 2_000)?;
    let many = run(8, 20, 2_000)?;
    for (tick, (a, b)) in one.iter().zip(&many).enumerate().take(3) {
        println!("tick {tick}: 1 worker {a:.17e}   8 workers {b:.17e}");
    }
    let identical = one.iter().zip(&many).all(|(a, b)| a.to_bits() == b.to_bits());
    println!("all {} tick sums bit-identical between 1 and 8 workers: {identical}", one.len());
    assert!(identical);
    Ok(())
}
