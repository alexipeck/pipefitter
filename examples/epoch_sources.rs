//! Bit-identical, ordered results from several producer threads.
//!
//! Four threads each read two sensors and send the readings through their own
//! `EpochSender`. A stateless stage (`calibrate`) runs on up to 8 workers, which
//! finish readings in any order. The next stage (`track`) keeps a moving average
//! per sensor, so its results depend on the order it sees a sensor's readings in.
//! Epoch mode gives that order back: every `EPOCH` readings per sensor form an
//! epoch, and an `ordered_node` applies an epoch's readings in the order of their
//! tags. The consumer folds every output into a checksum, in the order received.
//!
//! ```bash
//! cargo run --release --example epoch_sources            # same as `-- compare`
//! cargo run --release --example epoch_sources -- compare
//! cargo run --release --example epoch_sources -- slow
//! ```
//!
//! `compare` runs a plain loop on one thread, then the pipeline with `calibrate`
//! at 1 worker and at up to 8, and checks that the three checksums are equal:
//!
//! ```text
//! plain loop, one thread            checksum 5d0c...
//! pipeline, calibrate at 1 worker   checksum 5d0c...   0.52 s
//! pipeline, calibrate at up to 8    checksum 5d0c...   0.08 s
//! ```
//!
//! `slow` makes the consumer sleep after every epoch, and shows how far the
//! producers get ahead of it with and without a bound on the output link:
//!
//! ```text
//! output link unbounded     producers at most 31200 of 31200 readings ahead, 8 epochs open
//! output link bounded (64)  producers at most  3600 of 31200 readings ahead, 8 epochs open
//! ```
//!
//! Each mode exits with an error if its check fails.

use pipefitter::{EpochEvent, Node, NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig, inline_node, ordered_node};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

const PRODUCERS: u32 = 4;
const SENSORS_EACH: u32 = 2; // sensors read by one producer: 8 sensors in all
const READINGS: u32 = 4_000; // per sensor
/// Readings of each sensor in one epoch. A reading's epoch is `seq / EPOCH`: it
/// comes from the data, never from the clock, so it is the same in every run.
const EPOCH: u32 = 50;
const EPOCHS: u64 = (READINGS / EPOCH) as u64;
/// Epochs in flight inside the graph. More lets more workers overlap and holds
/// more readings in memory; fewer makes producers wait for the oldest epoch sooner.
const WINDOW: usize = 8;
/// Outputs the output link holds for the consumer. See `run` for what it trades.
const OUTPUT_BOUND: usize = 64;

#[derive(Clone, Copy)]
struct Reading {
    sensor: u32,
    seq: u32,
    value: f32,
}

/// What `track` emits: one `Smoothed` per reading, one `Summary` per epoch.
enum Out {
    Smoothed { sensor: u32, seq: u32, average: f32 },
    Summary { epoch: u32, mean_average: f32, outliers: u32 },
}

/// A sensor's state in `track`. The map is a `BTreeMap` because the summary
/// adds `f32`s over it: a `HashMap` iterates in a different order in every run.
#[derive(Default)]
struct Sensor {
    average: Option<f32>,
    outliers: u32,
}
type Sensors = BTreeMap<u32, Sensor>;

/// The readings `source` sends in `epoch`, in the order it sends them: its
/// sensors interleaved. The last producer's sensors are offline in every tenth
/// epoch, so it sends nothing there.
fn batch(source: u32, epoch: u64) -> Vec<Reading> {
    if source == PRODUCERS - 1 && epoch % 10 == 9 {
        return Vec::new();
    }
    let seqs = epoch as u32 * EPOCH..(epoch as u32 + 1) * EPOCH;
    seqs.flat_map(|seq| (0..SENSORS_EACH).map(move |i| raw(source * SENSORS_EACH + i, seq))).collect()
}

/// What a sensor measures: a sawtooth, noise, and a spike now and then.
fn raw(sensor: u32, seq: u32) -> Reading {
    let hash = (((sensor as u64) << 32 | seq as u64) + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let noise = (hash >> 40) as f32 / 16_777_216.0 - 0.5;
    let spike = if (hash >> 24) % 97 == 0 { 40.0 } else { 0.0 };
    Reading { sensor, seq, value: (seq % 500) as f32 * 0.02 + noise + spike }
}

/// Stage 1's work: pure, and about 15 microseconds of arithmetic per reading.
fn calibrate(r: Reading) -> Reading {
    let mut x = (r.sensor as u64) << 32 | r.seq as u64;
    let mut drift = 0f32;
    for _ in 0..15_000 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        drift += (x >> 40) as f32 / 16_777_216.0 - 0.5;
    }
    Reading { value: r.value * (1.0 + r.sensor as f32 * 0.01) + drift * 1e-3, ..r }
}

/// Stage 2's work per reading: an exponential moving average in `f32`. It is
/// not associative, so it comes out the same only if a sensor's readings are
/// applied in the same order every time.
fn track(sensors: &mut Sensors, r: Reading) -> Out {
    let sensor = sensors.entry(r.sensor).or_default();
    let average = match sensor.average {
        Some(average) => {
            sensor.outliers += ((r.value - average).abs() > 20.0) as u32;
            0.05 * r.value + 0.95 * average
        }
        None => r.value,
    };
    sensor.average = Some(average);
    Out::Smoothed { sensor: r.sensor, seq: r.seq, average }
}

/// Stage 2's work per epoch: the state of all sensors after the epoch's last reading.
fn summarise(sensors: &Sensors, epoch: u64) -> Out {
    let sum: f32 = sensors.values().filter_map(|sensor| sensor.average).sum();
    let outliers = sensors.values().map(|sensor| sensor.outliers).sum();
    Out::Summary { epoch: epoch as u32, mean_average: sum / sensors.len().max(1) as f32, outliers }
}

/// Folds one output into a checksum (FNV-1a over its fields). The result
/// depends on every bit of every output and on the order they are folded in.
fn fold(checksum: u64, out: &Out) -> u64 {
    let words = match *out {
        Out::Smoothed { sensor, seq, average } => [0, sensor, seq, average.to_bits()],
        Out::Summary { epoch, mean_average, outliers } => [1, epoch, mean_average.to_bits(), outliers],
    };
    let bytes = words.iter().flat_map(|word| word.to_le_bytes());
    bytes.fold(checksum, |checksum, byte| (checksum ^ byte as u64).wrapping_mul(0x100_0000_01b3))
}
const FOLD_START: u64 = 0xcbf2_9ce4_8422_2325;

/// The same work in a plain loop, in the order epoch mode defines: epoch by
/// epoch; within an epoch every source's first reading, then every source's
/// second, and so on, sources in the order of their rank; then the summary.
fn reference() -> u64 {
    let (mut sensors, mut checksum) = (Sensors::new(), FOLD_START);
    for epoch in 0..EPOCHS {
        let batches: Vec<_> = (0..PRODUCERS).map(|source| batch(source, epoch)).collect();
        for k in 0..batches.iter().map(Vec::len).max().unwrap_or(0) {
            for reading in batches.iter().filter_map(|batch| batch.get(k)) {
                checksum = fold(checksum, &track(&mut sensors, calibrate(*reading)));
            }
        }
        checksum = fold(checksum, &summarise(&sensors, epoch));
    }
    checksum
}

/// Stage 2 as a node. Per-key state normally goes in a `keyed_node`, but epoch
/// mode refuses one whose input order is not fixed, as here: after a stage with
/// several workers, and with several sources. An `ordered_node` has one state
/// for the whole node and applies each epoch's items in tag order, so state per
/// key that depends on order is a map inside it.
struct Track;

impl Node for Track {
    type Input = Reading;
    type Output = Out;
    type Error = String;
    type State = Sensors;

    fn init(&self) -> Result<Sensors, String> {
        Ok(Sensors::new())
    }

    fn process(&self, sensors: &mut Sensors, r: Reading, ctx: &mut NodeContext<Out, String>) -> Result<(), String> {
        ctx.emit(track(sensors, r));
        Ok(())
    }

    /// Called once per epoch, in epoch order, after the epoch's last item (also
    /// for an epoch with no items). What it emits comes after the epoch's other
    /// outputs and does not count towards `max_outputs_per_item`: with one output
    /// per input in `process`, the default of 1 is enough.
    fn end_epoch(&self, sensors: &mut Sensors, epoch: u64, ctx: &mut NodeContext<Out, String>) -> Result<(), String> {
        ctx.emit(summarise(sensors, epoch));
        Ok(())
    }
}

struct Run {
    checksum: u64,
    elapsed: Duration,
    /// The most readings sent and not yet received by the consumer.
    peak_ahead: u64,
    peak_open_epochs: usize,
}

/// Runs the pipeline with `calibrate` at up to `workers` workers and a consumer
/// that sleeps for `pause` after every epoch.
fn run(workers: usize, output_bound: Option<usize>, pause: Duration) -> Result<Run, Box<dyn std::error::Error>> {
    let mut builder = PipelineGraphBuilder::<Reading, String>::new();
    // One epoch sender per producer thread. This also turns epoch mode on.
    builder.flow_scaling().epoch_sources(PRODUCERS as usize).epoch_window(WINDOW);
    let input = builder.input();
    let calibrated = builder.add_node(
        input,
        inline_node(
            "calibrate",
            || -> Result<(), String> { Ok(()) },
            |_: &mut (), r: Reading, ctx: &mut NodeContext<Reading, String>| {
                ctx.emit(calibrate(r));
                Ok(())
            },
        )
        // Stateless, so any number of workers gives the same outputs; only
        // their order changes, and `track` puts that back.
        .scalable_threads(1, workers),
    );
    let tracked = builder.add_node(calibrated, ordered_node("track", Track));
    if let Some(bound) = output_bound {
        // The window does not hold producers back for a slow consumer. An epoch
        // leaves the window when all of it is on the output link, not when the
        // consumer has read it, and links are unbounded by default: the graph
        // finishes epoch after epoch and the output piles up in memory. With a
        // bound, `track` waits while the link is full, its epochs stay in the
        // window, and the producers wait in `send`. A bound smaller than one
        // epoch's output is fine: the `EpochReceiver` keeps taking items off
        // the link while it gathers an epoch. A small bound holds less and
        // stops the graph sooner when the consumer stalls; a large one holds
        // more and rides out longer stalls.
        builder.bounded_link(tracked, bound);
    }
    let pipefitter = Pipefitter::start(PipefitterConfig::default().sample_interval(Duration::from_millis(2)), builder.finish(tracked))?;

    let started = Instant::now();
    let sent = Arc::new(AtomicU64::new(0));
    let mut producers = Vec::new();
    for source in 0..PRODUCERS {
        // A sender's rank, which orders items with the same seq, is the order of
        // the `epoch_sender()` calls. So take every sender here, on one thread,
        // in a fixed order, and move it into its thread. Calling it inside the
        // threads compiles, and the ranks then differ from run to run.
        let mut sender = pipefitter.epoch_sender()?;
        let sent = Arc::clone(&sent);
        producers.push(std::thread::spawn(move || {
            for epoch in 0..EPOCHS {
                for reading in batch(source, epoch) {
                    // Waits while `WINDOW` epochs are in flight.
                    sender.send(reading).unwrap();
                    sent.fetch_add(1, Ordering::Relaxed);
                }
                // Every source closes every epoch, in order, even one it sent
                // nothing to: an epoch is released once all sources closed it.
                sender.close_epoch(epoch).unwrap();
            }
        }));
    }

    // Events come epoch by epoch; within an epoch by seq, then by sender rank.
    let mut receiver = pipefitter.epoch_receiver();
    let (mut checksum, mut received, mut peak_ahead, mut peak_open_epochs) = (FOLD_START, 0, 0, 0);
    loop {
        let event = receiver.recv()?;
        // `sent - received` only grows between two events, so sampling it at
        // every event finds its peak.
        peak_ahead = peak_ahead.max(sent.load(Ordering::Relaxed) - received);
        peak_open_epochs = peak_open_epochs.max(pipefitter.open_epochs());
        match event {
            EpochEvent::Item { value, .. } => {
                checksum = fold(checksum, &value);
                match value {
                    Out::Smoothed { .. } => received += 1,
                    Out::Summary { .. } => std::thread::sleep(pause),
                }
            }
            EpochEvent::EndOfEpoch { epoch } if epoch + 1 == EPOCHS => break,
            EpochEvent::EndOfEpoch { .. } => {}
            EpochEvent::Untagged(_) => unreachable!("nothing is sent through the plain sender"),
        }
    }
    let elapsed = started.elapsed();
    for producer in producers {
        producer.join().unwrap();
    }
    pipefitter.shutdown();
    pipefitter.join()?;
    Ok(Run { checksum, elapsed, peak_ahead, peak_open_epochs })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "compare".to_string());
    let expected = reference();
    let total: usize = (0..EPOCHS).flat_map(|epoch| (0..PRODUCERS).map(move |source| batch(source, epoch).len())).sum();
    let runs = match mode.as_str() {
        "compare" => {
            let one = run(1, Some(OUTPUT_BOUND), Duration::ZERO)?;
            let many = run(8, Some(OUTPUT_BOUND), Duration::ZERO)?;
            println!("plain loop, one thread            checksum {expected:016x}");
            println!("pipeline, calibrate at 1 worker   checksum {:016x}   {:.2?}", one.checksum, one.elapsed);
            println!("pipeline, calibrate at up to 8    checksum {:016x}   {:.2?}", many.checksum, many.elapsed);
            vec![one, many]
        }
        "slow" => {
            let pause = Duration::from_millis(5);
            let unbounded = run(8, None, pause)?;
            let bounded = run(8, Some(OUTPUT_BOUND), pause)?;
            for (name, run) in [("unbounded   ", &unbounded), ("bounded (64)", &bounded)] {
                println!(
                    "output link {name}  producers at most {:>5} of {total} readings ahead, {} epochs open",
                    run.peak_ahead, run.peak_open_epochs
                );
            }
            vec![unbounded, bounded]
        }
        other => return Err(format!("unknown mode `{other}`: use `compare` or `slow`").into()),
    };
    if runs.iter().any(|run| run.checksum != expected) {
        return Err("a pipeline run differs from the plain loop".into());
    }
    println!("every checksum equals the plain loop's");
    Ok(())
}
