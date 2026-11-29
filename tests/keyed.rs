//! Keyed routing: partitioned links, per-key state, rebalancing.

use piper::{
    Budget, Charge, KeyStep, KeyedNode, NodeContext, PipelineGraphBuilder, Piper, PiperConfig,
    PiperError, keyed_node,
};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};
use std::time::{Duration, Instant};

fn config() -> PiperConfig {
    PiperConfig {
        sample_interval: Duration::from_millis(2),
        poll_interval: Duration::from_millis(1),
        global_worker_cap: None,
        csv_telemetry: None,
    }
}

#[derive(Clone, Copy, Debug)]
struct Item {
    key: u32,
    value: u64,
    last: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Reduced {
    key: u32,
    items: u64,
    chain: u64,
    sum_bits: u64,
}

struct Folded {
    items: u64,
    /// Depends on the order of the key's items.
    chain: u64,
    sum: f64,
    _reservation: Option<Charge>,
}

/// Folds each key's items in order and emits the result when the key ends.
#[derive(Clone)]
struct Reducer {
    work: Duration,
    budget: Option<Budget>,
    seen_by: Arc<Mutex<HashMap<u32, Vec<ThreadId>>>>,
    starts: Arc<Mutex<HashMap<u32, u32>>>,
    ends: Arc<Mutex<HashMap<u32, u32>>>,
}

impl Reducer {
    fn new(work: Duration, budget: Option<Budget>) -> Self {
        Self {
            work,
            budget,
            seen_by: Arc::default(),
            starts: Arc::default(),
            ends: Arc::default(),
        }
    }
}

impl KeyedNode for Reducer {
    type Input = Item;
    type Output = Reduced;
    type Error = String;
    type Key = u32;
    type KeyState = Folded;

    fn key(&self, input: &Item) -> u32 {
        input.key
    }

    fn start_key(&self, key: &u32) -> Result<Folded, String> {
        *self.starts.lock().unwrap().entry(*key).or_default() += 1;
        let reservation = match &self.budget {
            Some(budget) => Some(budget.reserve(1_000).map_err(|error| error.to_string())?),
            None => None,
        };
        Ok(Folded {
            items: 0,
            chain: 0x9e37_79b9_7f4a_7c15 ^ *key as u64,
            sum: 0.0,
            _reservation: reservation,
        })
    }

    fn process(
        &self,
        key: &u32,
        state: &mut Folded,
        input: Item,
        _ctx: &mut NodeContext<Reduced, String>,
    ) -> Result<KeyStep, String> {
        if !self.work.is_zero() {
            let until = Instant::now() + self.work;
            let mut acc = input.value;
            while Instant::now() < until {
                acc = std::hint::black_box(acc.wrapping_mul(31) ^ 7);
            }
        } else {
            let mut seen = self.seen_by.lock().unwrap();
            let workers = seen.entry(*key).or_default();
            let me = thread::current().id();
            if !workers.contains(&me) {
                workers.push(me);
            }
        }
        state.items += 1;
        state.chain = state.chain.rotate_left(5).wrapping_mul(0x100_0000_01b3) ^ input.value;
        state.sum += (input.value as f64).sqrt() * 1e-3;
        Ok(if input.last {
            KeyStep::End
        } else {
            KeyStep::Continue
        })
    }

    fn end_key(
        &self,
        key: u32,
        state: Folded,
        ctx: &mut NodeContext<Reduced, String>,
    ) -> Result<(), String> {
        *self.ends.lock().unwrap().entry(key).or_default() += 1;
        ctx.emit(Reduced {
            key,
            items: state.items,
            chain: state.chain,
            sum_bits: state.sum.to_bits(),
        });
        Ok(())
    }

    fn state_bytes(&self, _state: &Folded) -> u64 {
        1_000
    }
}

/// KEY-1: 10,000 keys, 8 workers: every key's items reach exactly one worker.
#[test]
fn every_key_reaches_exactly_one_worker() {
    const KEYS: u32 = 10_000;
    let reducer = Reducer::new(Duration::ZERO, None);
    let mut builder = PipelineGraphBuilder::<Item, String>::new();
    builder.fixed_mode();
    let input = builder.input();
    let output = builder.add_node(
        input,
        keyed_node("reduce", reducer.clone()).fixed_threads(8),
    );
    let piper = Piper::start(config(), builder.finish(output)).unwrap();
    let sender = piper.sender();
    for round in 0..4u64 {
        for key in 0..KEYS {
            sender
                .send(Item {
                    key,
                    value: round * 7 + key as u64,
                    last: round == 3,
                })
                .unwrap();
        }
    }
    let receiver = piper.receiver();
    let mut results = Vec::new();
    for _ in 0..KEYS {
        results.push(receiver.recv().unwrap());
    }
    assert!(results.iter().all(|result| result.items == 4));
    let seen = reducer.seen_by.lock().unwrap();
    assert_eq!(seen.len(), KEYS as usize);
    assert!(seen.values().all(|workers| workers.len() == 1));
    let mut workers: Vec<ThreadId> = seen.values().map(|workers| workers[0]).collect();
    workers.sort_by_key(|id| format!("{id:?}"));
    workers.dedup();
    assert_eq!(workers.len(), 8, "all eight workers got keys");
    drop(seen);
    piper.shutdown();
    piper.join().unwrap();
}

/// KEY-2: exactly one start and one end per key, and everything a key held
/// is free once it ended. Keys left open are ended at shutdown.
#[test]
fn one_start_and_one_end_per_key_and_memory_is_freed() {
    const KEYS: u32 = 2_000;
    let budget = Budget::new("buffers", 1_000 * KEYS as u64);
    let reducer = Reducer::new(Duration::ZERO, Some(budget.clone()));
    let mut builder = PipelineGraphBuilder::<Item, String>::new();
    builder.fixed_mode();
    builder.track_budget(&budget);
    let input = builder.input();
    let output = builder.add_node(
        input,
        keyed_node("reduce", reducer.clone()).fixed_threads(4),
    );
    let piper = Piper::start(config(), builder.finish(output)).unwrap();
    let sender = piper.sender();
    // Every key gets three items; only the even keys are told they ended.
    for round in 0..3u64 {
        for key in 0..KEYS {
            sender
                .send(Item {
                    key,
                    value: round,
                    last: round == 2 && key % 2 == 0,
                })
                .unwrap();
        }
    }
    let receiver = piper.receiver();
    let mut ended = Vec::new();
    for _ in 0..KEYS / 2 {
        ended.push(receiver.recv().unwrap().key);
    }
    assert!(ended.iter().all(|key| key % 2 == 0));
    // The odd keys are still open and still hold their reservations.
    let deadline = Instant::now() + Duration::from_secs(5);
    while budget.charged() != 1_000 * (KEYS as u64 / 2) {
        assert!(Instant::now() < deadline, "charged {}", budget.charged());
        thread::sleep(Duration::from_millis(1));
    }
    loop {
        let snapshot = piper.get_telemetry();
        let keys = snapshot.nodes[0].keys.clone().unwrap();
        if keys.keys_open == KEYS as u64 / 2 {
            assert_eq!(keys.keys_started, KEYS as u64);
            assert_eq!(keys.key_bytes_max, 1_000);
            assert_eq!(keys.key_bytes_mean, 1_000.0);
            break;
        }
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(1));
    }
    piper.shutdown();
    let mut at_shutdown = Vec::new();
    while let Ok(result) = receiver.recv() {
        at_shutdown.push(result.key);
    }
    piper.join().unwrap();
    assert_eq!(at_shutdown.len(), KEYS as usize / 2);
    assert!(at_shutdown.iter().all(|key| key % 2 == 1));
    let starts = reducer.starts.lock().unwrap();
    let ends = reducer.ends.lock().unwrap();
    assert_eq!(starts.len(), KEYS as usize);
    assert_eq!(ends.len(), KEYS as usize);
    assert!(starts.values().all(|count| *count == 1));
    assert!(ends.values().all(|count| *count == 1));
    assert_eq!(budget.charged(), 0);
}

fn workload() -> Vec<Item> {
    const KEYS: u32 = 400;
    const PER_KEY: u64 = 60;
    let mut items = Vec::new();
    let mut state = 0x2545_f491_4f6c_dd1du64;
    for round in 0..PER_KEY {
        for key in 0..KEYS {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            items.push(Item {
                key,
                value: state % 1_000_003,
                last: round == PER_KEY - 1,
            });
        }
    }
    items
}

struct ScalingRun {
    results: Vec<Reduced>,
    peak_workers: usize,
    low_workers_after_peak: usize,
    keys_moved: u64,
    rebalances: u64,
    handoff_wait: Duration,
}

fn run_reduce(scaling: bool) -> ScalingRun {
    let items = workload();
    let reducer = Reducer::new(Duration::from_micros(60), None);
    let mut builder = PipelineGraphBuilder::<Item, String>::new();
    let spec = keyed_node("reduce", reducer.clone());
    let spec = if scaling {
        builder.flow_scaling();
        spec.scalable_threads(1, 8)
    } else {
        builder.fixed_mode();
        spec.fixed_threads(3)
    };
    let input = builder.input();
    let output = builder.add_node(input, spec);
    let piper = Piper::start(
        PiperConfig {
            global_worker_cap: Some(12),
            ..config()
        },
        builder.finish(output),
    )
    .unwrap();
    let sender = piper.sender();
    let receiver = piper.receiver();
    let feeder = {
        let items = items.clone();
        thread::spawn(move || {
            // Three bursts with pauses long enough for the node to shrink:
            // keys are open throughout, so their state has to move.
            let third = items.len() / 3;
            for (index, item) in items.into_iter().enumerate() {
                if index > 0 && index % third == 0 {
                    thread::sleep(Duration::from_millis(1_500));
                }
                sender.send(item).unwrap();
            }
        })
    };
    let mut results = Vec::new();
    let mut peak = 0usize;
    let mut low_after_peak = usize::MAX;
    while results.len() < 400 {
        match receiver.recv_timeout(Duration::from_millis(5)) {
            Ok(result) => results.push(result),
            Err(piper::RecvOutputError::Timeout) => {}
            Err(error) => {
                // The pipeline stopped: say why.
                piper.shutdown();
                panic!("{error}: {:?}", piper.join().err());
            }
        }
        let threads = piper.get_telemetry().nodes[0].active_threads;
        if threads > peak {
            peak = threads;
            low_after_peak = usize::MAX;
        }
        low_after_peak = low_after_peak.min(threads);
    }
    feeder.join().unwrap();
    let snapshot = piper.get_telemetry();
    let keys = snapshot.nodes[0].keys.clone().unwrap();
    let handoff_wait = snapshot.nodes[0].time.waiting_for_key_handoff;
    piper.shutdown();
    piper.join().unwrap();
    results.sort();
    ScalingRun {
        results,
        peak_workers: peak,
        low_workers_after_peak: low_after_peak,
        keys_moved: keys.keys_moved,
        rebalances: keys.rebalances,
        handoff_wait,
    }
}

/// KEY-3: results while the node scales up and down are bit-identical to a
/// run at a fixed worker count.
#[test]
fn results_under_scaling_match_a_fixed_worker_count() {
    let fixed = run_reduce(false);
    assert_eq!(fixed.results.len(), 400);
    assert!(fixed.results.iter().all(|result| result.items == 60));
    for attempt in 0..3 {
        let scaled = run_reduce(true);
        assert_eq!(scaled.results, fixed.results, "attempt {attempt}");
        // The run did scale, in both directions, and open keys did move.
        assert!(scaled.peak_workers >= 3, "peak {}", scaled.peak_workers);
        assert!(
            scaled.low_workers_after_peak < scaled.peak_workers,
            "never shrank from {}",
            scaled.peak_workers
        );
        assert!(scaled.keys_moved > 0);
        assert!(scaled.rebalances >= 3, "rebalances {}", scaled.rebalances);
        let _ = scaled.handoff_wait;
    }
}

/// A keyed node must be the only reader of its input link, and keyed links
/// do not mix with epoch mode.
#[test]
fn keyed_node_graph_rules() {
    let reducer = Reducer::new(Duration::ZERO, None);
    let mut builder = PipelineGraphBuilder::<Item, String>::new();
    let input = builder.input();
    let output = builder.add_node(input, keyed_node("a", reducer.clone()));
    builder.add_node_to(input, keyed_node("b", reducer.clone()), output);
    assert!(matches!(
        Piper::start(config(), builder.finish(output)),
        Err(PiperError::InvalidGraph { .. })
    ));

    let mut builder = PipelineGraphBuilder::<Item, String>::new();
    builder.enable_epochs();
    let input = builder.input();
    let output = builder.add_node(input, keyed_node("a", reducer));
    assert!(matches!(
        Piper::start(config(), builder.finish(output)),
        Err(PiperError::InvalidGraph { .. })
    ));
}
