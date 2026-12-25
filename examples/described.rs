//! A pipeline given as a description: the stages, and what is wanted from the
//! run. No thread counts, no link bounds, no shutdown code.
//!
//! The job: lines of text in, one checked record per line out, in the order
//! the lines came in, with a stage in the middle that waits (it stands in
//! for a lookup over a network).
//!
//! ```text
//! cargo run --release --example described
//! ```

use pipefitter::{Node, NodeContext, Profile, map_stage, map_stage_with, node};
use std::time::{Duration, Instant};

pipefitter::describe! {
    /// Lines to checked records.
    struct Records {
        parse: String => (u64, u32),
        lookup: (u64, u32) => (u64, u32, u32),
        check: (u64, u32, u32) => Record,
        ordered;
    }
}

#[derive(Debug, PartialEq)]
struct Record {
    id: u64,
    score: u32,
}

/// A stage with settings: a `Node` holds what the caller knows at run time.
struct Check {
    rounds: u32,
}

impl Node for Check {
    type Input = (u64, u32, u32);
    type Output = Record;
    type Error = String;
    type State = ();

    fn init(&self) -> Result<(), String> {
        Ok(())
    }

    fn process(
        &self,
        _: &mut (),
        (id, value, factor): (u64, u32, u32),
        ctx: &mut NodeContext<Record, String>,
    ) -> Result<(), String> {
        let mut score = value;
        for round in 0..self.rounds {
            score = score.rotate_left(5) ^ factor.wrapping_mul(round | 1);
        }
        ctx.emit(Record { id, score });
        Ok(())
    }
}

/// The stage values. The declaration above fixed their names and types; what
/// they do, and with which settings, is given here, at run time.
fn records(
    rounds: u32,
    wait: Duration,
) -> Records {
    Records {
        parse: map_stage(|line: String| {
            let (id, value) = line.split_once(',').ok_or_else(|| format!("no comma in {line:?}"))?;
            Ok((
                id.parse().map_err(|error| format!("{id:?}: {error}"))?,
                value.parse().map_err(|error| format!("{value:?}: {error}"))?,
            ))
        }),
        // One "connection" per worker, made when the worker starts.
        lookup: map_stage_with(
            || -> Result<u32, String> { Ok(7) },
            move |connection: &mut u32, (id, value): (u64, u32)| {
                std::thread::sleep(wait);
                Ok((id, value, *connection))
            },
        ),
        check: node("check", Check { rounds }),
    }
}

fn lines(count: u64) -> impl Iterator<Item = String> {
    (0..count).map(|id| format!("{id},{}", id * 31 % 1_000))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (rounds, wait) = (20_000, Duration::from_millis(2));
    let count = 20_000;

    // 1. Everything at once: an iterator in, a vector out, in input order.
    let started = Instant::now();
    let all = records(rounds, wait).run(lines(count))?;
    let cold = started.elapsed();
    assert!(all.iter().map(|record| record.id).eq(0..count));
    println!("run: {count} lines in {:.2} s, in order", cold.as_secs_f64());

    // 2. A profile: train on a sample like the real input, keep the file,
    //    and later runs know what each stage costs before their first item.
    let path = std::env::temp_dir().join(format!("pipefitter-described-{}.json", std::process::id()));
    records(rounds, wait).describe().profile(&path).train(lines(count / 10))?;
    let profile = Profile::load(&path)?;
    for stage in &profile.nodes {
        println!(
            "  profile: {:<7} {:>8.1} us an item, {:>6.1} us of it on a processor",
            stage.name,
            stage.service_secs * 1e6,
            stage.cpu_secs * 1e6
        );
    }

    // 3. Feeding and reading as it goes, from the profile.
    let (mut feed, outputs, run) = records(rounds, wait).describe().profile(&path).start()?;
    let started = Instant::now();
    let feeder = std::thread::spawn(move || {
        for line in lines(count) {
            if feed.send(line).is_err() {
                break; // the run failed or was stopped; `finish` says why
            }
        }
        // Dropping the feed ends the input.
    });
    let mut next = 0;
    let mut busiest = 0;
    for record in outputs {
        assert_eq!(record.id, next);
        next += 1;
        if next % 2_000 == 0 {
            let workers: usize = run.telemetry().nodes.iter().map(|node| node.active_threads).sum();
            busiest = busiest.max(workers);
        }
    }
    feeder.join().expect("the feeding thread panicked");
    let finished = run.finish()?;
    println!(
        "start: {count} lines in {:.2} s (cold {:.2} s), from the profile: {}, up to {busiest} workers",
        started.elapsed().as_secs_f64(),
        cold.as_secs_f64(),
        finished.seeded
    );

    // 4. A failing stage fails the run with its own error.
    let error = records(rounds, wait).run(["1,2".to_string(), "oops".to_string()]).unwrap_err();
    println!("a bad line: {error}");

    std::fs::remove_file(&path)?;
    Ok(())
}
