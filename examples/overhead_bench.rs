//! Per-item cost of Pipefitter itself, on graphs whose nodes do no work.
//!
//! This is the regression check for the hot path: run it on two builds (see
//! `scripts/ab_overhead.sh`) to see whether a change, or a feature that is
//! compiled in but not used, made items slower.
//!
//! Every case streams `OVERHEAD_ITEMS` `u64` items through the graph as fast
//! as the producers can send them and reports wall nanoseconds per item.
//!
//! - `chain1`  one node, 1 worker, 1 producer (two link hops)
//! - `chain3`  three nodes in a row, 1 worker each (four hops)
//! - `wide4`   one node, 4 workers, 4 producers
//! - `scaled`  one node under the default scaler, 1 to 4 workers
//! - `epoch1`  `chain1` in epoch mode, 1,000 items per epoch
//! - `keyed4`  one keyed node (64 keys), 4 workers, 1 producer
//! - `weigh1`  `chain1` with a weighted, byte-bounded output link
//! - `charge1` `chain1` with a weighted output link charged to a budget
//!
//! ```bash
//! cargo run --release --example overhead_bench
//! OVERHEAD_ITEMS=2000000 OVERHEAD_CASES=chain1,wide4 cargo run --release --example overhead_bench
//! ```
//!
//! Output is one `case ns_per_item` line per case, for scripts to read.
//!
//! `OVERHEAD_USE` puts optional features to use where they are compiled in
//! (otherwise it is ignored), to measure what using them costs rather than
//! only compiling them in:
//!
//! - `errors`  every node gets `on_error(OnError::Skip)` (no item fails)
//! - `control` `scaled` gets worker limits 1..4 through `pipefitter.control()`
//! - `data`    `epoch1` attaches a value to every epoch and the node reads it
//!   for every item with `epoch_data_ref`

use pipefitter::{
    EpochEvent, KeyStep, KeyedNode, Node, NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig,
    keyed_node, node,
};
use std::thread;
use std::time::Instant;

/// Whether `OVERHEAD_USE` names `feature`.
#[allow(dead_code)]
fn uses(feature: &str) -> bool {
    std::env::var("OVERHEAD_USE").is_ok_and(|list| list.split(',').any(|f| f == feature))
}

/// A node spec with the features in use applied.
fn spec<In: Send + 'static, Out: Send + 'static>(
    spec: pipefitter::NodeSpec<In, Out, String>,
) -> pipefitter::NodeSpec<In, Out, String> {
    #[cfg(feature = "error-policy")]
    if uses("errors") {
        return spec.on_error(pipefitter::OnError::Skip);
    }
    spec
}

/// `Pass`, reading the epoch's data for every item.
#[cfg(feature = "epoch-data")]
struct PassData;

#[cfg(feature = "epoch-data")]
impl Node for PassData {
    type Input = u64;
    type Output = u64;
    type Error = String;
    type State = ();

    fn init(&self) -> Result<(), String> {
        Ok(())
    }

    #[inline]
    fn process(&self, _: &mut (), x: u64, ctx: &mut NodeContext<u64, String>) -> Result<(), String> {
        let step = ctx.epoch_data_ref::<u64>().copied().unwrap_or(0);
        ctx.emit(x ^ std::hint::black_box(step));
        Ok(())
    }
}

struct Pass;

impl Node for Pass {
    type Input = u64;
    type Output = u64;
    type Error = String;
    type State = ();

    fn init(&self) -> Result<(), String> {
        Ok(())
    }

    #[inline]
    fn process(&self, _: &mut (), x: u64, ctx: &mut NodeContext<u64, String>) -> Result<(), String> {
        ctx.emit(x);
        Ok(())
    }
}

struct PassKeyed;

impl KeyedNode for PassKeyed {
    type Input = u64;
    type Output = u64;
    type Error = String;
    type Key = u64;
    type KeyState = ();

    fn key(&self, x: &u64) -> u64 {
        x % 64
    }

    fn start_key(&self, _: &u64) -> Result<(), String> {
        Ok(())
    }

    #[inline]
    fn process(&self, _: &u64, _: &mut (), x: u64, ctx: &mut NodeContext<u64, String>) -> Result<KeyStep, String> {
        ctx.emit(x);
        Ok(KeyStep::Continue)
    }

    fn end_key(&self, _: u64, _: (), _: &mut NodeContext<u64, String>) -> Result<(), String> {
        Ok(())
    }
}

fn keyed(workers: usize) -> Pipefitter<u64, u64, String> {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.fixed_mode();
    let input = builder.input();
    let output = builder.add_node(input, spec(keyed_node("keyed", PassKeyed).fixed_threads(workers)));
    Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap()
}

fn weighed() -> Pipefitter<u64, u64, String> {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.fixed_mode();
    let input = builder.input();
    let output = builder.add_node(input, spec(node("pass", Pass).fixed_threads(1)));
    builder.weigh_link(output, |_: &u64| 8);
    builder.byte_bounded_link(output, 1 << 20);
    Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap()
}

fn charged() -> Pipefitter<u64, u64, String> {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.fixed_mode();
    let budget = builder.budget("items", 1 << 20);
    let input = builder.input();
    let output = builder.add_node(input, spec(node("pass", Pass).fixed_threads(1)));
    builder.weigh_link(output, |_: &u64| 8);
    builder.charge_link(output, &budget);
    Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap()
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn chain(stages: usize, workers: usize, scaled: bool) -> Pipefitter<u64, u64, String> {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    if !scaled {
        builder.fixed_mode();
    }
    let mut link = builder.input();
    for i in 0..stages {
        let spec = node(format!("pass{i}"), Pass);
        let spec = if scaled {
            spec.scalable_threads(1, workers)
        } else {
            spec.fixed_threads(workers)
        };
        link = builder.add_node(link, self::spec(spec));
    }
    Pipefitter::start(PipefitterConfig::default(), builder.finish(link)).unwrap()
}

/// Streams `items` through `pipefitter` from `producers` threads; returns seconds.
fn stream(pipefitter: Pipefitter<u64, u64, String>, items: u64, producers: u64) -> f64 {
    let receiver = pipefitter.receiver();
    let started = Instant::now();
    let senders: Vec<_> = (0..producers)
        .map(|p| {
            let sender = pipefitter.sender();
            let share = items / producers + u64::from(p < items % producers);
            thread::spawn(move || {
                for i in 0..share {
                    sender.send(i).unwrap();
                }
            })
        })
        .collect();
    let mut got = 0;
    while got < items {
        std::hint::black_box(receiver.recv().unwrap());
        got += 1;
    }
    let seconds = started.elapsed().as_secs_f64();
    for sender in senders {
        sender.join().unwrap();
    }
    pipefitter.shutdown();
    pipefitter.join().unwrap();
    seconds
}

fn epoch_stream(items: u64) -> f64 {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.fixed_mode();
    builder.enable_epochs();
    let input = builder.input();
    #[cfg(feature = "epoch-data")]
    let with_data = uses("data");
    #[cfg(not(feature = "epoch-data"))]
    let with_data = false;
    let pass = if with_data {
        #[cfg(feature = "epoch-data")]
        {
            spec(node("pass", PassData).fixed_threads(1))
        }
        #[cfg(not(feature = "epoch-data"))]
        unreachable!()
    } else {
        spec(node("pass", Pass).fixed_threads(1))
    };
    let output = builder.add_node(input, pass);
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    let mut receiver = pipefitter.epoch_receiver();
    let started = Instant::now();
    let feeder = thread::spawn(move || {
        let mut epoch = 0;
        for i in 0..items {
            #[cfg(feature = "epoch-data")]
            if with_data && i % 1_000 == 0 {
                sender.set_epoch_data(epoch).unwrap();
            }
            sender.send(i).unwrap();
            if (i + 1) % 1_000 == 0 {
                sender.close_epoch(epoch).unwrap();
                epoch += 1;
            }
        }
        if items % 1_000 != 0 {
            sender.close_epoch(epoch).unwrap();
        }
    });
    let mut got = 0;
    while got < items {
        if let EpochEvent::Item { value, .. } = receiver.recv().unwrap() {
            std::hint::black_box(value);
            got += 1;
        }
    }
    let seconds = started.elapsed().as_secs_f64();
    feeder.join().unwrap();
    pipefitter.shutdown();
    pipefitter.join().unwrap();
    seconds
}

fn main() {
    let items = env_u64("OVERHEAD_ITEMS", 1_000_000);
    let cases = std::env::var("OVERHEAD_CASES")
        .unwrap_or_else(|_| "chain1,chain3,wide4,scaled,epoch1,keyed4,weigh1,charge1".to_string());
    for case in cases.split(',') {
        let seconds = match case {
            "chain1" => stream(chain(1, 1, false), items, 1),
            "chain3" => stream(chain(3, 1, false), items, 1),
            "wide4" => stream(chain(1, 4, false), items, 4),
            "scaled" => {
                let pipefitter = chain(1, 4, true);
                #[cfg(feature = "control")]
                if uses("control") {
                    pipefitter.control().set_worker_limits("pass0", 1, 4).unwrap();
                }
                stream(pipefitter, items, 1)
            }
            "epoch1" => epoch_stream(items),
            "keyed4" => stream(keyed(4), items, 1),
            "weigh1" => stream(weighed(), items, 1),
            "charge1" => stream(charged(), items, 1),
            other => {
                eprintln!("unknown case {other}");
                continue;
            }
        };
        println!("{case} {:.1}", seconds * 1e9 / items as f64);
    }
}
