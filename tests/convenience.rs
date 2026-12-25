//! The shortcuts: `run_all`, `parallel_map`, user errors, telemetry lookup
//! and the config setters.

use pipefitter::{
    IntoNodeSpec, NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig, PipefitterError, inline_node,
    parallel_map,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

#[test]
fn parallel_map_keeps_input_order() {
    let inputs: Vec<u64> = (0..5_000).collect();
    let outputs = parallel_map(inputs.clone(), 8, |x| {
        // Uneven work, so items finish out of order.
        if x % 7 == 0 {
            std::thread::sleep(Duration::from_micros(200));
        }
        Ok::<_, String>(x * 3)
    })
    .unwrap();
    assert_eq!(outputs, inputs.iter().map(|x| x * 3).collect::<Vec<_>>());
}

#[test]
fn parallel_map_of_nothing_is_empty() {
    let outputs = parallel_map(Vec::<u8>::new(), 4, Ok::<_, String>).unwrap();
    assert!(outputs.is_empty());
}

#[test]
fn parallel_map_returns_the_first_user_error() {
    #[derive(Debug, PartialEq)]
    struct Bad(u64);
    impl std::fmt::Display for Bad {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "bad item {}", self.0)
        }
    }
    let error = parallel_map(0..1_000u64, 4, |x| if x == 500 { Err(Bad(x)) } else { Ok(x) })
        .unwrap_err();
    assert!(error.source_name().is_some_and(|name| name.contains("parallel_map")), "{error}");
    assert_eq!(error.into_user_error().unwrap(), Bad(500));
}

#[test]
fn parallel_map_uses_no_more_than_max_threads() {
    let running = Arc::new(AtomicUsize::new(0));
    let most = Arc::new(AtomicUsize::new(0));
    let (r, m) = (Arc::clone(&running), Arc::clone(&most));
    parallel_map(0..400u64, 3, move |x| {
        let now = r.fetch_add(1, Ordering::SeqCst) + 1;
        m.fetch_max(now, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(1));
        r.fetch_sub(1, Ordering::SeqCst);
        Ok::<_, String>(x)
    })
    .unwrap();
    assert!(most.load(Ordering::SeqCst) <= 3, "{} ran at once", most.load(Ordering::SeqCst));
}

fn fan_out() -> Pipefitter<u64, u64, String> {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    // Emits each input twice, so outputs are not one per input.
    let twice = inline_node(
        "twice",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
            ctx.emit(x);
            ctx.emit(x);
            Ok(())
        },
    )
    .into_node_spec()
    .scalable_threads(1, 4);
    let input = builder.input();
    let output = builder.add_node(input, twice);
    builder.bounded_link(output, 4);
    Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap()
}

#[test]
fn run_all_collects_every_output_through_a_bounded_output() {
    let mut outputs = fan_out().run_all(0..10_000u64).unwrap();
    outputs.sort_unstable();
    assert_eq!(outputs.len(), 20_000);
    assert!(outputs.chunks(2).enumerate().all(|(i, pair)| pair == [i as u64, i as u64]));
}

#[test]
fn run_all_reports_a_failing_node() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let fails = inline_node(
        "fails",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
            if x == 10 {
                return Err("ten".to_string());
            }
            ctx.emit(x);
            Ok(())
        },
    )
    .into_node_spec();
    let input = builder.input();
    let output = builder.add_node(input, fails);
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let error = pipefitter.run_all(0..100_000u64).unwrap_err();
    assert_eq!(error.user_error().map(String::as_str), Some("ten"));
}

#[test]
fn pipefitter_errors_without_a_user_error_are_returned_whole() {
    let error: PipefitterError<String> = PipefitterError::BudgetDeadlock { report: "r".into() };
    assert!(error.user_error().is_none());
    assert!(matches!(error.into_user_error(), Err(PipefitterError::BudgetDeadlock { .. })));
}

#[test]
fn telemetry_lookup_by_name() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let budget = builder.budget("items", 1 << 20);
    let pass = inline_node(
        "pass",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
            ctx.emit(x);
            Ok(())
        },
    )
    .into_node_spec();
    let input = builder.input();
    let output = builder.add_node(input, pass);
    let config = PipefitterConfig::default().sample_interval(Duration::from_millis(2));
    let pipefitter = Pipefitter::start(config, builder.finish(output)).unwrap();
    let _held = budget.charge(1000).unwrap();
    std::thread::sleep(Duration::from_millis(50));
    let snapshot = pipefitter.get_telemetry();
    assert_eq!(snapshot.node("pass").map(|node| node.name.as_str()), Some("pass"));
    assert!(snapshot.node("missing").is_none());
    assert_eq!(snapshot.budget("items").map(|budget| budget.charged), Some(1000));
    pipefitter.shutdown();
    pipefitter.join().unwrap();
}

#[test]
fn config_setters_set_their_fields() {
    let config = PipefitterConfig::default()
        .sample_interval(Duration::from_millis(3))
        .poll_interval(Duration::from_millis(4))
        .global_worker_cap(9);
    assert_eq!(config.sample_interval, Duration::from_millis(3));
    assert_eq!(config.poll_interval, Duration::from_millis(4));
    assert_eq!(config.global_worker_cap, Some(9));
    assert!(!pipefitter::VERSION.is_empty());
}

/// `run_all` must not shut down (which freezes scaling) before the queued
/// work has been spread over more workers.
#[test]
fn run_all_lets_the_pipeline_scale_before_shutting_down() {
    for flow in [false, true] {
        let running = Arc::new(AtomicUsize::new(0));
        let most = Arc::new(AtomicUsize::new(0));
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        if flow {
            builder.flow_scaling();
        }
        let (r, m) = (Arc::clone(&running), Arc::clone(&most));
        let work = inline_node(
            "work",
            || -> Result<(), String> { Ok(()) },
            move |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                m.fetch_max(r.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                let until = std::time::Instant::now() + Duration::from_micros(400);
                while std::time::Instant::now() < until {
                    std::hint::spin_loop();
                }
                r.fetch_sub(1, Ordering::SeqCst);
                ctx.emit(x);
                Ok(())
            },
        )
        .into_node_spec()
        .scalable_threads(1, 4);
        let input = builder.input();
        let output = builder.add_node(input, work);
        let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
        assert_eq!(pipefitter.run_all(0..2_000u64).unwrap().len(), 2_000);
        assert!(
            most.load(Ordering::SeqCst) >= 2,
            "flow scaling {flow}: never more than one worker ran"
        );
    }
}
