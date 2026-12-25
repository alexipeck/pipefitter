//! Every item sent through a graph with a feeder link comes out, whether the
//! batch is drained by `run_all` or by `shutdown()` and reading to the end.
//! The feeder crate's own shutdown refuses sends at once, so the link must
//! not be shut down before its last writer has finished: 68,786 of 200,000
//! items came out at 1x1 when it was, and `join()` still returned Ok.
#![cfg(feature = "feeder")]

use piper::{
    FeederLinkConfig, IntoNodeSpec, NodeContext, PipelineGraphBuilder, Piper, PiperConfig,
    inline_node,
};

fn start(producers: usize, consumers: usize, fixed: bool) -> Piper<u64, u64, String> {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    let middle = builder.link();
    let produce = inline_node(
        "produce",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
            ctx.emit(x);
            Ok(())
        },
    )
    .into_node_spec()
    .fixed_threads(producers);
    let consume = inline_node(
        "consume",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
            ctx.emit(x);
            Ok(())
        },
    )
    .into_node_spec()
    .fixed_threads(consumers);
    builder.add_node_to(input, produce, middle);
    let output = builder.add_node(middle, consume);
    builder.feeder_link(middle, FeederLinkConfig::default());
    if fixed {
        builder.fixed_mode();
    }
    Piper::start(PiperConfig::default(), builder.finish(output)).unwrap()
}

const ITEMS: u64 = 200_000;

fn check(outputs: Vec<u64>, how: &str) {
    let mut seen = outputs;
    let came = seen.len();
    seen.sort_unstable();
    assert!(seen.iter().copied().eq(0..ITEMS), "{how}: {came} of {ITEMS} came out, or not those sent");
}

#[test]
fn run_all_through_a_feeder_link_loses_nothing() {
    for (producers, consumers) in [(1, 1), (4, 4)] {
        for fixed in [true, false] {
            let outputs = start(producers, consumers, fixed).run_all(0..ITEMS).unwrap();
            check(outputs, &format!("run_all {producers}x{consumers} fixed={fixed}"));
        }
    }
}

#[test]
fn shutdown_and_drain_through_a_feeder_link_loses_nothing() {
    for (producers, consumers) in [(1, 1), (4, 4)] {
        for fixed in [true, false] {
            let piper = start(producers, consumers, fixed);
            let receiver = piper.receiver();
            let collector = std::thread::spawn(move || {
                let mut out = Vec::new();
                while let Ok(x) = receiver.recv() {
                    out.push(x);
                }
                out
            });
            let sender = piper.sender();
            for x in 0..ITEMS {
                sender.send(x).unwrap();
            }
            drop(sender);
            piper.shutdown();
            let outputs = collector.join().unwrap();
            piper.join().unwrap();
            check(outputs, &format!("shutdown {producers}x{consumers} fixed={fixed}"));
        }
    }
}
