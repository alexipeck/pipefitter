//! `describe!`: pipelines declared as named stages, with the stage values
//! given at run time. The graphs here are shaped like real callers' graphs.

use pipefitter::{
    KeyStep, KeyedNode, Node, NodeContext, Profile, inline_node, keyed_node, map_stage,
    map_stage_with, node,
};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

// --- One decode stage with settings, results wanted in input order, and a
// --- bound on what is in flight: what a caller otherwise writes as a window
// --- of sent minus received and a reorder map.

pipefitter::describe! {
    /// Decodes chunks of a file.
    struct Decode {
        decode: (usize, Vec<u8>) => Vec<u32>,
        ordered;
    }
}

/// Holds what the caller worked out before building the pipeline.
struct DecodeChunk {
    record_len: usize,
    scale: u32,
}

impl Node for DecodeChunk {
    type Input = (usize, Vec<u8>);
    type Output = Vec<u32>;
    type Error = String;
    type State = Vec<u32>; // scratch, one per worker

    fn init(&self) -> Result<Vec<u32>, String> {
        Ok(Vec::with_capacity(64))
    }

    fn process(
        &self,
        scratch: &mut Vec<u32>,
        (index, bytes): (usize, Vec<u8>),
        ctx: &mut NodeContext<Vec<u32>, String>,
    ) -> Result<(), String> {
        // Later chunks are quicker, so they finish out of order.
        std::thread::sleep(Duration::from_micros(2_000 / (index as u64 + 1)));
        scratch.clear();
        for record in bytes.chunks(self.record_len) {
            scratch.push(record.iter().map(|byte| *byte as u32).sum::<u32>() * self.scale);
        }
        ctx.emit(scratch.clone());
        Ok(())
    }
}

#[test]
fn one_stage_with_settings_ordered_and_bounded() {
    let (record_len, scale, threads) = (4usize, 3u32, 6usize); // known at run time
    let chunks: Vec<(usize, Vec<u8>)> =
        (0..300usize).map(|index| (index, vec![(index % 250) as u8; 16])).collect();
    let expected: Vec<Vec<u32>> =
        (0..300u32).map(|index| vec![(index % 250) * 4 * scale; 4]).collect();

    let decoded = Decode {
        decode: node("decode-chunk", DecodeChunk { record_len, scale }).scalable_threads(1, threads),
    }
    .describe()
    .in_flight(4 * threads) // a run-time value, so set on the description
    .run(chunks)
    .unwrap();
    assert_eq!(decoded, expected);
}

// --- Two stages: a closure that captures the caller's settings and emits
// --- several batches per input, and a keyed writer with a state per key.

#[derive(Debug, PartialEq)]
struct Batch {
    tile: u32,
    points: Vec<u64>,
}

pipefitter::describe! {
    /// Places points on tiles and writes one summary per tile.
    pub struct Tiles {
        type Error = String;
        place: usize => Batch,
        write: Batch => (u32, u64),
    }
}

struct TileWriter {
    written: Arc<AtomicUsize>,
}

impl KeyedNode for TileWriter {
    type Input = Batch;
    type Output = (u32, u64);
    type Error = String;
    type Key = u32;
    type KeyState = u64;

    fn key(&self, batch: &Batch) -> u32 {
        batch.tile
    }

    fn start_key(&self, _: &u32) -> Result<u64, String> {
        Ok(0)
    }

    fn process(&self, _: &u32, total: &mut u64, batch: Batch, _: &mut NodeContext<(u32, u64), String>) -> Result<KeyStep, String> {
        *total += batch.points.iter().sum::<u64>();
        self.written.fetch_add(batch.points.len(), Ordering::Relaxed);
        Ok(KeyStep::Continue)
    }

    fn end_key(&self, tile: u32, total: u64, ctx: &mut NodeContext<(u32, u64), String>) -> Result<(), String> {
        ctx.emit((tile, total));
        Ok(())
    }
}

/// The bare struct name is a type: every stage as a `NodeSpec`. An
/// `inline_node` becomes one through a thread setter or `into_node_spec`.
fn tiles_as_a_type(written: Arc<AtomicUsize>) -> Tiles {
    use pipefitter::IntoNodeSpec;
    Tiles {
        place: inline_node(
            "place",
            || -> Result<(), String> { Ok(()) },
            |_: &mut (), chunk: usize, ctx: &mut NodeContext<Batch, String>| {
                ctx.emit(Batch { tile: 0, points: vec![chunk as u64] });
                Ok(())
            },
        )
        .into_node_spec(),
        write: keyed_node("write", TileWriter { written }),
    }
}

#[test]
fn the_struct_name_alone_is_a_type() {
    let written = Arc::new(AtomicUsize::new(0));
    let totals = tiles_as_a_type(Arc::clone(&written)).run(0..100usize).unwrap();
    assert_eq!(totals, [(0, 4_950)]);
    assert_eq!(written.load(Ordering::Relaxed), 100);
}

#[test]
fn a_capturing_closure_and_a_keyed_stage() {
    let (tiles, points_per_chunk, threads) = (7u32, 50u64, 4usize);
    let written = Arc::new(AtomicUsize::new(0));
    let place = inline_node(
        "anything",
        || -> Result<BTreeMap<u32, Vec<u64>>, String> { Ok(BTreeMap::new()) },
        move |by_tile: &mut BTreeMap<u32, Vec<u64>>, chunk: usize, ctx: &mut NodeContext<Batch, String>| {
            for point in 0..points_per_chunk {
                let value = chunk as u64 * points_per_chunk + point;
                by_tile.entry((value % tiles as u64) as u32).or_default().push(value);
            }
            for (tile, points) in std::mem::take(by_tile) {
                ctx.emit(Batch { tile, points });
            }
            Ok(())
        },
    )
    .scalable_threads(1, threads);

    let (mut feed, outputs, run) = Tiles {
        place,
        write: keyed_node("anything else", TileWriter { written: Arc::clone(&written) }).scalable_threads(1, threads),
    }
    .start()
    .unwrap();
    // The stages are named after their fields, whatever they were called.
    let names: Vec<String> = run.telemetry().nodes.iter().map(|node| node.name.clone()).collect();
    assert_eq!(names, ["place", "write"]);

    let chunks = 400usize;
    let feeder = std::thread::spawn(move || {
        for chunk in 0..chunks {
            feed.send(chunk).unwrap();
        }
    });
    let mut totals: Vec<(u32, u64)> = outputs.collect();
    feeder.join().unwrap();
    run.finish().unwrap();
    totals.sort_unstable();

    let all = chunks as u64 * points_per_chunk;
    let expected: Vec<(u32, u64)> = (0..tiles)
        .map(|tile| (tile, (0..all).filter(|value| value % tiles as u64 == tile as u64).sum()))
        .collect();
    assert_eq!(totals, expected);
    assert_eq!(written.load(Ordering::Relaxed) as u64, all);
}

// --- Three plain functions, one with a state per worker, and a profile kept
// --- in a file named in the declaration.

pipefitter::describe! {
    struct Scores {
        parse: String => u64,
        fetch: u64 => (u64, u64),
        score: (u64, u64) => u64,
        profile = std::env::temp_dir().join(format!("pipefitter-describe-macro-{}.json", std::process::id()));
    }
}

fn scores() -> Scores {
    Scores {
        parse: map_stage(|line: String| line.trim().parse::<u64>().map_err(|error| error.to_string())),
        // Stands in for a call that waits, with a connection per worker.
        fetch: map_stage_with(
            || -> Result<u64, String> { Ok(0) },
            |calls: &mut u64, id: u64| {
                *calls += 1;
                std::thread::sleep(Duration::from_millis(1));
                Ok((id, id * 10))
            },
        ),
        score: map_stage(|(id, value): (u64, u64)| Ok(id + value)),
    }
}

#[test]
fn a_declared_profile_file_is_trained_and_used() {
    let path = std::env::temp_dir().join(format!("pipefitter-describe-macro-{}.json", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let lines = |count: u64| (0..count).map(|id| format!(" {id} "));

    let profile = scores().train(lines(1_500)).unwrap();
    assert!(profile.is_measured());
    assert_eq!(
        profile.nodes.iter().map(|node| node.name.as_str()).collect::<Vec<_>>(),
        ["parse", "fetch", "score"]
    );
    assert_eq!(Profile::load(&path).unwrap(), profile);

    let (mut feed, outputs, run) = scores().start().unwrap();
    assert!(run.seeded(), "the run after a training run starts from its profile");
    let feeder = std::thread::spawn(move || {
        for line in lines(1_000) {
            feed.send(line).unwrap();
        }
    });
    let mut results: Vec<u64> = outputs.collect();
    feeder.join().unwrap();
    assert!(run.finish().unwrap().seeded);
    results.sort_unstable();
    assert_eq!(results, (0..1_000u64).map(|id| id * 11).collect::<Vec<_>>());
    std::fs::remove_file(&path).unwrap();

    // A bad line fails the run with the stage's own error.
    let error = scores().run(["12".to_string(), "x".to_string()]).unwrap_err();
    assert!(error.user_error().is_some(), "{error}");
    assert_eq!(error.source_name().map(|name| name.split('/').next().unwrap().to_string()), Some("parse".to_string()));
    let _ = std::fs::remove_file(&path);
}

// --- Batching named in the declaration.

pipefitter::describe! {
    struct Tally {
        parse: String => u64,
        square: u64 => u64,
        ordered;
        batching = pipefitter::Batching::fixed(32);
    }
}

pipefitter::describe! {
    struct OneAtATime {
        pass: u64 => u64,
        batching = pipefitter::Batching::Off;
    }
}

#[test]
fn batching_is_set_in_the_declaration() {
    let lines: Vec<String> = (0..5_000u64).map(|x| x.to_string()).collect();
    let (mut feed, outputs, run) = Tally {
        parse: map_stage(|line: String| line.parse::<u64>().map_err(|error| error.to_string())),
        square: map_stage(|x: u64| Ok(x * x)).fixed_threads(3),
    }
    .start()
    .unwrap();
    assert_eq!(run.batch_size(), Some(32));
    let feeder = std::thread::spawn(move || {
        for line in lines {
            feed.send(line).unwrap();
        }
    });
    let squares: Vec<u64> = outputs.collect();
    feeder.join().unwrap();
    run.finish().unwrap();
    assert_eq!(squares, (0..5_000u64).map(|x| x * x).collect::<Vec<_>>());

    let (feed, outputs, run) = OneAtATime { pass: map_stage(|x: u64| Ok(x)) }.start().unwrap();
    assert_eq!(run.batch_size(), None);
    drop(feed);
    drop(outputs);
    run.finish().unwrap();
}

// --- The backlog limit named in the declaration.

pipefitter::describe! {
    struct NeverWaits {
        pass: u64 => u64,
        batching = pipefitter::Batching::Off;
        backlog_limit = pipefitter::BacklogLimit::Unbounded;
    }
}

#[test]
fn the_backlog_limit_is_set_in_the_declaration() {
    let (mut feed, outputs, run) = NeverWaits { pass: pipefitter::map_stage(|x: u64| Ok(x)) }
        .start()
        .unwrap();
    // Far more than the default limit lets wait, with nobody reading yet.
    for x in 0..50_000u64 {
        feed.send(x).unwrap();
    }
    drop(feed);
    assert_eq!(outputs.count(), 50_000);
    run.finish().unwrap();
}
