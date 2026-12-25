//! A graceful shutdown drains the queued work; scaling keeps working while it
//! does, so a batch sent and shut down at once still spreads over workers.

use pipefitter::{IntoNodeSpec, NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig, anchor, inline_node};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
enum Scaler {
    Default,
    Anchor,
    Flow,
}

/// Sends `items`, calls `shutdown()` straight away, drains the output and
/// returns (outputs, most workers that ran at once).
fn send_then_shutdown(scaler: Scaler, items: u64) -> (usize, usize) {
    let running = Arc::new(AtomicUsize::new(0));
    let most = Arc::new(AtomicUsize::new(0));
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    if let Scaler::Flow = scaler {
        builder.flow_scaling();
    }
    let (r, m) = (Arc::clone(&running), Arc::clone(&most));
    let work = inline_node(
        "work",
        || -> Result<(), String> { Ok(()) },
        move |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
            m.fetch_max(r.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
            let until = Instant::now() + Duration::from_micros(400);
            while Instant::now() < until {
                std::hint::spin_loop();
            }
            r.fetch_sub(1, Ordering::SeqCst);
            ctx.emit(x);
            Ok(())
        },
    )
    .into_node_spec();
    let work = match scaler {
        Scaler::Anchor => anchor::<_, String>(work).scalable_threads(1, 4),
        _ => work.scalable_threads(1, 4),
    };
    let input = builder.input();
    let output = builder.add_node(input, work);
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let sender = pipefitter.sender();
    for x in 0..items {
        sender.send(x).unwrap();
    }
    drop(sender);
    pipefitter.shutdown();
    let receiver = pipefitter.receiver();
    let mut outputs = 0;
    while receiver.recv().is_ok() {
        outputs += 1;
    }
    pipefitter.join().unwrap();
    (outputs, most.load(Ordering::SeqCst))
}

#[test]
fn scaling_continues_while_a_graceful_shutdown_drains() {
    for scaler in [Scaler::Default, Scaler::Anchor, Scaler::Flow] {
        let (outputs, most) = send_then_shutdown(scaler, 2_000);
        assert_eq!(outputs, 2_000, "{scaler:?}: every queued item is processed");
        assert!(most >= 2, "{scaler:?}: the queued batch drained on one worker");
    }
}

#[test]
fn abort_still_stops_without_draining() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.flow_scaling();
    let work = inline_node(
        "work",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
            std::thread::sleep(Duration::from_millis(1));
            ctx.emit(x);
            Ok(())
        },
    )
    .into_node_spec()
    .scalable_threads(1, 4);
    let input = builder.input();
    let output = builder.add_node(input, work);
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let sender = pipefitter.sender();
    for x in 0..20_000u64 {
        sender.send(x).unwrap();
    }
    let started = Instant::now();
    pipefitter.abort();
    pipefitter.join().expect("an abort that was asked for is not a failure");
    assert!(started.elapsed() < Duration::from_secs(2), "abort took {:?}", started.elapsed());
}

fn spin(time: Duration) {
    let until = Instant::now() + time;
    while Instant::now() < until {
        std::hint::spin_loop();
    }
}

fn spin_node(name: &'static str, micros: u64, running: Option<(Arc<AtomicUsize>, Arc<AtomicUsize>)>) -> pipefitter::NodeSpec<u64, u64, String> {
    work_node(name, micros, spin, running)
}

/// A node whose items each take `micros` of `work`, computing or waiting.
fn work_node(
    name: &'static str,
    micros: u64,
    work: fn(Duration),
    running: Option<(Arc<AtomicUsize>, Arc<AtomicUsize>)>,
) -> pipefitter::NodeSpec<u64, u64, String> {
    inline_node(
        name,
        || -> Result<(), String> { Ok(()) },
        move |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
            if let Some((r, m)) = &running {
                m.fetch_max(r.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
            }
            work(Duration::from_micros(micros));
            if let Some((r, _)) = &running {
                r.fetch_sub(1, Ordering::SeqCst);
            }
            ctx.emit(x);
            Ok(())
        },
    )
    .into_node_spec()
}

/// input -> a -> fork [b1 (expensive, scalable), b2] -> join -> c -> output,
/// with a bounded link between a and the fork. Every item must come out,
/// in a drain that starts as soon as the batch is sent.
#[test]
fn multi_stage_graph_drains_completely_and_scales() {
    for flow in [false, true] {
        for _ in 0..5 {
            let running = Arc::new(AtomicUsize::new(0));
            let most = Arc::new(AtomicUsize::new(0));
            let mut builder = PipelineGraphBuilder::<u64, String>::new();
            if flow {
                builder.flow_scaling();
            }
            let input = builder.input();
            let a = builder.add_node(input, spin_node("a", 20, None).scalable_threads(1, 2));
            // Long enough that what waits in it calls for a second worker.
            builder.bounded_link(a, 1_024);
            let joined = builder.link();
            // Waiting, so that two of its workers are in an item at once
            // even where there are few cores and other work on them.
            let b1 = work_node("b1", 300, std::thread::sleep, Some((Arc::clone(&running), Arc::clone(&most))));
            let b1 = if flow { b1.scalable_threads(1, 4) } else { anchor::<_, String>(b1).scalable_threads(1, 4) };
            builder.add_node_to(a, b1, joined);
            builder.add_node_to(a, spin_node("b2", 300, None).fixed_threads(1), joined);
            let output = builder.add_node(joined, spin_node("c", 10, None).scalable_threads(1, 2));
            let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
            let sender = pipefitter.sender();
            for x in 0..3_000u64 {
                sender.send(x).unwrap();
            }
            drop(sender);
            pipefitter.shutdown();
            let receiver = pipefitter.receiver();
            let mut seen = vec![false; 3_000];
            while let Ok(x) = receiver.recv() {
                assert!(!std::mem::replace(&mut seen[x as usize], true), "item {x} came out twice");
            }
            pipefitter.join().unwrap();
            assert!(seen.iter().all(|s| *s), "flow {flow}: items were lost in the drain");
            assert!(most.load(Ordering::SeqCst) >= 2, "flow {flow}: b1 never grew during the drain");
        }
    }
}

/// A cheap first stage finishes almost at once; the expensive second stage
/// must keep growing for the rest of the drain (flow scaling).
#[test]
fn growth_continues_after_an_upstream_stage_has_finished() {
    for _ in 0..3 {
        let running = Arc::new(AtomicUsize::new(0));
        let most = Arc::new(AtomicUsize::new(0));
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        builder.flow_scaling();
        let input = builder.input();
        let cheap = builder.add_node(input, spin_node("cheap", 1, None).scalable_threads(1, 2));
        // Waiting work: what it asks for does not depend on the processors,
        // so every machine has to get to the same count.
        let expensive = work_node("expensive", 1_000, std::thread::sleep, Some((Arc::clone(&running), Arc::clone(&most))));
        let output = builder.add_node(cheap, expensive.scalable_threads(1, 8));
        let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
        let sender = pipefitter.sender();
        for x in 0..4_000u64 {
            sender.send(x).unwrap();
        }
        drop(sender);
        pipefitter.shutdown();
        let receiver = pipefitter.receiver();
        let mut outputs = 0;
        while receiver.recv().is_ok() {
            outputs += 1;
        }
        pipefitter.join().unwrap();
        assert_eq!(outputs, 4_000);
        // Four thousand waits of a millisecond are queued, so all eight are
        // wanted. Without the fix it stopped at 4 of 8.
        assert!(
            most.load(Ordering::SeqCst) == 8,
            "the expensive stage stopped growing at {} workers once `cheap` had finished",
            most.load(Ordering::SeqCst)
        );
    }
}
