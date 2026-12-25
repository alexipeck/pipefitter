//! Starting a pipeline from a profile of an earlier run.
//!
//! A run on input that looks like the real input records what each stage
//! costs (`Pipefitter::profile`). The profile is saved as JSON and given to a
//! later run of the same graph (`seed_profile`), which then knows its
//! stages' costs before its first item: it takes its worker counts in one
//! step when work arrives, where a cold start grows by judged steps.
//!
//! The graph has a stage that waits (a 2 ms sleep, standing in for a remote
//! call), which is where a cold start loses the most time.
//!
//! ```bash
//! cargo run --release --example profile_start
//! ```

use pipefitter::{IntoNodeSpec, NodeContext, NodeSpec, PipelineGraphBuilder, Pipefitter, PipefitterConfig, Profile, inline_node};
use std::time::{Duration, Instant};

fn stage(name: &'static str, wait: Duration) -> NodeSpec<u64, u64, String> {
    inline_node(
        name,
        || -> Result<(), String> { Ok(()) },
        move |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
            if !wait.is_zero() {
                std::thread::sleep(wait);
            }
            ctx.emit(x.wrapping_mul(3).wrapping_add(1));
            Ok(())
        },
    )
    .into_node_spec()
}

fn start(seed: Option<&Profile>) -> pipefitter::Result<Pipefitter<u64, u64, String>, String> {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.flow_scaling(); // a profile is used by flow scaling only
    if let Some(seed) = seed {
        builder.seed_profile(seed);
    }
    let input = builder.input();
    builder.bounded_link(input, 8_192);
    let parsed = builder.add_node(input, stage("parse", Duration::ZERO));
    let fetched = builder.add_node(parsed, stage("fetch", Duration::from_millis(2)));
    let scored = builder.add_node(fetched, stage("score", Duration::ZERO));
    Pipefitter::start(PipefitterConfig::default(), builder.finish(scored))
}

/// Runs `items` through the graph; returns the seconds it took, the profile
/// it recorded and whether it started from one.
fn run(seed: Option<&Profile>, items: u64) -> Result<(f64, Profile, bool), Box<dyn std::error::Error>> {
    let pipefitter = start(seed)?;
    let seeded = pipefitter.seeded();
    let (sender, receiver) = (pipefitter.sender(), pipefitter.receiver());
    let started = Instant::now();
    let feeder = std::thread::spawn(move || {
        for x in 0..items {
            if sender.send(x).is_err() {
                break;
            }
        }
    });
    let mut sum = 0u64;
    for _ in 0..items {
        sum = sum.wrapping_add(receiver.recv()?);
    }
    let seconds = started.elapsed().as_secs_f64();
    feeder.join().unwrap();
    // Each stage maps x to 3x + 1, so the three together map x to 27x + 13.
    let expected = (0..items).fold(0u64, |sum, x| sum.wrapping_add(x.wrapping_mul(27).wrapping_add(13)));
    assert_eq!(sum, expected, "wrong results");
    // The profile is refreshed once per sample: give it one more.
    std::thread::sleep(Duration::from_millis(30));
    let profile = pipefitter.profile(); // before `join`, which consumes the pipeline
    pipefitter.shutdown();
    pipefitter.join()?;
    Ok((seconds, profile, seeded))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. A training run on a sample of the input. Keep what it measured.
    let (_, profile, _) = run(None, 3_000)?;
    assert!(profile.is_measured());
    let path = std::env::temp_dir().join(format!("pipefitter-profile-example-{}.json", std::process::id()));
    profile.save(&path)?;
    println!("profile saved to {}:", path.display());
    for node in &profile.nodes {
        println!(
            "  {:6} {:>8.1} µs per item, {:>6.1} µs of it on a processor",
            node.name,
            node.service_secs * 1e6,
            node.cpu_secs * 1e6
        );
    }

    // 2. Later runs load it. A profile holds no worker counts, so the same
    //    file serves a machine with other cores, or one that is busy.
    let profile = Profile::load(&path)?;
    std::fs::remove_file(&path)?;
    let items = 30_000;
    let mut cold = Vec::new();
    let mut seeded = Vec::new();
    for _ in 0..3 {
        cold.push(run(None, items)?.0);
        let (seconds, _, was_seeded) = run(Some(&profile), items)?;
        assert!(was_seeded, "the profile was measured on this graph and should be used");
        seeded.push(seconds);
    }
    cold.sort_by(f64::total_cmp);
    seeded.sort_by(f64::total_cmp);
    println!("{items} items, median of 3: cold start {:.3} s, from the profile {:.3} s", cold[1], seeded[1]);

    // 3. A profile of another graph is ignored, not an error.
    let mut other = profile.clone();
    other.graph.push_str("other;");
    let (_, _, was_seeded) = run(Some(&other), 1_000)?;
    assert!(!was_seeded);
    println!("a profile of another graph was ignored, and the run started cold");

    // The seeded start should not be slower; on an idle machine it is
    // clearly faster, but only the weak claim is checked here.
    assert!(seeded[1] < cold[1] * 1.10, "seeded {:.3} s against cold {:.3} s", seeded[1], cold[1]);
    Ok(())
}
