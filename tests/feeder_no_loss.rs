//! Every item sent through a graph with a feeder link should come out,
//! whether the batch is drained by `run_all` or by `shutdown()` and reading
//! to the end. KNOWN BUG, so these are ignored: a graceful shutdown closes a
//! feeder link at once (its producers are refused mid-batch), and a worker
//! reading one stops at its first idle poll after shutdown. 68,786 of
//! 200,000 items came out at 1x1 on the commit before this test, and
//! `join()` still returned Ok. Making the link wait for its producers fixed
//! these two tests but hung others where an external node feeds the link,
//! inside the feeder crate's own shutdown. Run with `--ignored`.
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
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len() as u64, ITEMS, "{how}: {} of {ITEMS} came out", seen.len());
}

#[test]
#[ignore = "known bug: feeder links lose items on graceful shutdown"]
fn run_all_through_a_feeder_link_loses_nothing() {
    for (producers, consumers) in [(1, 1), (4, 4)] {
        for fixed in [true, false] {
            let outputs = start(producers, consumers, fixed).run_all(0..ITEMS).unwrap();
            check(outputs, &format!("run_all {producers}x{consumers} fixed={fixed}"));
        }
    }
}

#[test]
#[ignore = "known bug: feeder links lose items on graceful shutdown"]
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
