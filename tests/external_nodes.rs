//! Hand-written external-node loops (no cargo feature): `join` waits for
//! every handle, sees what a loop reports while it drains, and reports a
//! loop's panic; an input-stage loop sees `Closed` after `shutdown`.

use pipefitter::{
    IntoNodeSpec, NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig, PipefitterError,
    RecvOutputError, inline_node,
};
use std::time::{Duration, Instant};

fn relay() -> impl IntoNodeSpec<String, Input = u64, Output = u64> {
    inline_node(
        "relay",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
            ctx.emit(x);
            Ok(())
        },
    )
    .into_node_spec()
}

/// relay -> external (last stage) when `after_node`, else external alone.
fn start(after_node: bool) -> (Pipefitter<u64, u64, String>, pipefitter::ExternalNode<u64, u64, String>) {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    let ext_in = if after_node { builder.add_node(input, relay()) } else { input };
    let (output, token) = builder.add_external_node::<u64, u64>(ext_in, "ext");
    let mut pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let node = pipefitter.take_external_node(token);
    (pipefitter, node)
}

#[test]
fn join_returns_an_error_reported_while_draining() {
    for after_node in [false, true] {
        let (pipefitter, node) = start(after_node);
        let worker = std::thread::spawn(move || {
            let mut seen = 0;
            loop {
                match node.recv_timeout(Duration::from_millis(5)) {
                    Ok(x) => {
                        seen += 1;
                        node.send(x).unwrap();
                    }
                    Err(RecvOutputError::Timeout) => {}
                    Err(_) => break,
                }
            }
            // Fails only after the input has closed, during the drain.
            std::thread::sleep(Duration::from_millis(50));
            node.fail(format!("late failure after {seen}"));
        });
        let sender = pipefitter.sender();
        for x in 0..100 {
            sender.send(x).unwrap();
        }
        drop(sender);
        pipefitter.shutdown();
        let joined = pipefitter.join();
        worker.join().unwrap();
        match joined {
            Err(PipefitterError::ExternalNode { node, error }) => {
                assert_eq!(node, "ext");
                assert_eq!(error, "late failure after 100");
            }
            other => panic!("after_node={after_node}: expected the late error, got {other:?}"),
        }
    }
}

#[test]
fn join_reports_a_panicking_loop() {
    for after_node in [false, true] {
        let (pipefitter, node) = start(after_node);
        let worker = std::thread::spawn(move || {
            let _x = node.recv().unwrap();
            panic!("loop bug");
        });
        pipefitter.sender().send(1).unwrap();
        assert!(worker.join().is_err());
        pipefitter.shutdown();
        match pipefitter.join() {
            Err(PipefitterError::NodePanicked { node, .. }) => assert_eq!(node, "ext"),
            other => panic!("after_node={after_node}: expected NodePanicked, got {other:?}"),
        }
    }
}

#[test]
fn fail_panicked_carries_the_message() {
    let (pipefitter, node) = start(true);
    let worker = std::thread::spawn(move || {
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            panic!("kernel launch failed");
        }));
        if caught.is_err() {
            node.fail_panicked("kernel launch failed");
        }
    });
    worker.join().unwrap();
    pipefitter.shutdown();
    match pipefitter.join() {
        Err(PipefitterError::NodePanicked { node, message, .. }) => {
            assert_eq!(node, "ext");
            assert_eq!(message, "kernel launch failed");
        }
        other => panic!("expected NodePanicked, got {other:?}"),
    }
}

#[test]
fn an_input_stage_loop_sees_closed_after_shutdown_while_a_sender_lives() {
    let (pipefitter, node) = start(false);
    let worker = std::thread::spawn(move || {
        let mut n = 0;
        loop {
            match node.recv() {
                Ok(x) => {
                    n += 1;
                    node.send(x).unwrap();
                }
                Err(RecvOutputError::Closed) => return n,
                Err(e) => panic!("{e}"),
            }
        }
    });
    let sender = pipefitter.sender();
    for x in 0..500 {
        sender.send(x).unwrap();
    }
    // `sender` stays alive across shutdown and join.
    pipefitter.shutdown();
    let started = Instant::now();
    pipefitter.join().unwrap();
    assert!(started.elapsed() < Duration::from_secs(5));
    assert_eq!(worker.join().unwrap(), 500);
    drop(sender);
}

#[test]
fn join_waits_for_the_loop_to_finish_emitting() {
    // The external node is the last stage and slow: every item must be
    // readable before join returns, not lost behind it.
    let (pipefitter, node) = start(true);
    let receiver = pipefitter.receiver();
    let worker = std::thread::spawn(move || {
        while let Ok(x) = node.recv() {
            std::thread::sleep(Duration::from_micros(200));
            node.send(x).unwrap();
        }
    });
    let sender = pipefitter.sender();
    for x in 0..300 {
        sender.send(x).unwrap();
    }
    drop(sender);
    pipefitter.shutdown();
    let reader = std::thread::spawn(move || {
        let mut got = 0;
        while receiver.recv().is_ok() {
            got += 1;
        }
        got
    });
    pipefitter.join().unwrap();
    worker.join().unwrap();
    assert_eq!(reader.join().unwrap(), 300);
}
