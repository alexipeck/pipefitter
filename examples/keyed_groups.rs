//! State per key: every item with the same key reaches the same worker.
//!
//! Readings from many sensors arrive mixed together. A keyed node keeps one
//! running summary per sensor, is told when a sensor's first reading arrives
//! (`start_key`) and finishes the summary when the sensor says it is done
//! (`KeyStep::End` → `end_key`). The node scales like any other: when workers
//! are added or removed, open sensors' summaries move with their keys.
//!
//! ```bash
//! cargo run --release --example keyed_groups
//! ```

use pipefitter::{KeyStep, KeyedNode, NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig, keyed_node};
use std::time::{Duration, Instant};

const SENSORS: u64 = 500;
const READINGS: u64 = 40;

struct Reading {
    sensor: u64,
    value: f64,
    last: bool,
}

#[derive(Debug)]
#[allow(dead_code)] // read through `Debug`
struct Summary {
    sensor: u64,
    count: u64,
    min: f64,
    max: f64,
    mean: f64,
}

struct Summarise;

struct Running {
    count: u64,
    sum: f64,
    min: f64,
    max: f64,
}

impl KeyedNode for Summarise {
    type Input = Reading;
    type Output = Summary;
    type Error = String;
    type Key = u64;
    type KeyState = Running;

    fn key(&self, reading: &Reading) -> u64 {
        reading.sensor
    }

    fn start_key(&self, _sensor: &u64) -> Result<Running, String> {
        Ok(Running {
            count: 0,
            sum: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
        })
    }

    fn process(
        &self,
        _sensor: &u64,
        running: &mut Running,
        reading: Reading,
        _ctx: &mut NodeContext<Summary, String>,
    ) -> Result<KeyStep, String> {
        // Some work per reading, so the node has something to scale for.
        let until = Instant::now() + Duration::from_micros(50);
        while Instant::now() < until {
            std::hint::spin_loop();
        }
        running.count += 1;
        running.sum += reading.value;
        running.min = running.min.min(reading.value);
        running.max = running.max.max(reading.value);
        Ok(if reading.last { KeyStep::End } else { KeyStep::Continue })
    }

    fn end_key(&self, sensor: u64, running: Running, ctx: &mut NodeContext<Summary, String>) -> Result<(), String> {
        ctx.emit(Summary {
            sensor,
            count: running.count,
            min: running.min,
            max: running.max,
            mean: running.sum / running.count as f64,
        });
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut builder = PipelineGraphBuilder::<Reading, String>::new();
    builder.flow_scaling();
    let input = builder.input();
    let output = builder.add_node(input, keyed_node("summarise", Summarise).scalable_threads(1, 8));
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output))?;

    // Readings interleaved across all sensors, as they would arrive.
    let readings = (0..READINGS).flat_map(|round| {
        (0..SENSORS).map(move |sensor| Reading {
            sensor,
            value: ((sensor * 31 + round * 7) % 100) as f64,
            last: round == READINGS - 1,
        })
    });

    let started = Instant::now();
    let mut summaries = pipefitter.run_all(readings)?;
    summaries.sort_by_key(|summary| summary.sensor);
    println!(
        "{} sensors summarised from {} readings in {:.2} s",
        summaries.len(),
        SENSORS * READINGS,
        started.elapsed().as_secs_f64()
    );
    for summary in summaries.iter().take(3) {
        println!("  {summary:?}");
    }
    assert_eq!(summaries.len() as u64, SENSORS);
    assert!(summaries.iter().all(|summary| summary.count == READINGS));
    Ok(())
}
