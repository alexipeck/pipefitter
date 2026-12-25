//! Described pipelines: a chain of stages and what is wanted from the run.

mod support;

use pipefitter::{BacklogLimit, Batching, NodeContext, PipefitterConfig, PipefitterError, Profile, describe, inline_node, map_stage};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

fn temp_file(tag: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("pipefitter-describe-{tag}-{}.json", std::process::id()))
}

#[test]
fn a_batch_runs_through_plain_functions() {
    let mut outputs = describe::<u64, String>()
        .map("double", |x: u64| Ok(x * 2))
        .map("text", |x: u64| Ok(x.to_string()))
        .run(0..5_000u64)
        .unwrap();
    outputs.sort_by_key(|text| text.parse::<u64>().unwrap());
    let expected: Vec<String> = (0..5_000u64).map(|x| (x * 2).to_string()).collect();
    assert_eq!(outputs, expected);
}

#[test]
fn ordered_gives_outputs_in_input_order_at_any_worker_count() {
    // Items take between 0 and 3 ms, so they finish far out of order.
    let run = |workers: usize| {
        describe::<u64, String>()
            .stage(
                map_stage(|x: u64| {
                    std::thread::sleep(Duration::from_micros((x * 7919) % 3_000));
                    Ok(x)
                })
                .named("jitter")
                .fixed_threads(workers),
            )
            .map("square", |x: u64| Ok(x * x))
            .ordered()
            .run(0..600u64)
            .unwrap()
    };
    let expected: Vec<u64> = (0..600u64).map(|x| x * x).collect();
    assert_eq!(run(1), expected);
    assert_eq!(run(16), expected);
}

#[test]
fn ordered_keeps_the_outputs_of_one_input_together() {
    // Each input gives three outputs; a slow first input must still come first.
    let outputs = describe::<u64, String>()
        .stage(
            inline_node(
                "triple",
                || -> Result<(), String> { Ok(()) },
                |_: &mut (), x: u64, ctx: &mut NodeContext<(u64, u64), String>| {
                    if x == 0 {
                        std::thread::sleep(Duration::from_millis(50));
                    }
                    for part in 0..3 {
                        ctx.emit((x, part));
                    }
                    Ok(())
                },
            )
            .fixed_threads(8)
            .max_outputs_per_item(3),
        )
        .ordered()
        .run(0..200u64)
        .unwrap();
    let expected: Vec<(u64, u64)> = (0..200u64).flat_map(|x| (0..3).map(move |part| (x, part))).collect();
    assert_eq!(outputs, expected);
}

#[test]
fn the_in_flight_limit_holds_with_a_slow_consumer() {
    let limit = 8usize;
    let made = Arc::new(AtomicUsize::new(0));
    let made_in_stage = Arc::clone(&made);
    let (mut feed, outputs, run) = describe::<u64, String>()
        .stage(
            map_stage(move |x: u64| {
                made_in_stage.fetch_add(1, Ordering::SeqCst);
                Ok(x)
            })
            .named("make")
            .fixed_threads(4),
        )
        .in_flight(limit)
        .start()
        .unwrap();
    let feeder = std::thread::spawn(move || {
        for x in 0..400u64 {
            feed.send(x).unwrap();
        }
    });
    let mut received = 0usize;
    let mut most_ahead = 0usize;
    for (expected, output) in (0u64..).zip(outputs) {
        // The consumer is the slow part.
        std::thread::sleep(Duration::from_millis(1));
        assert_eq!(output, expected, "an in-flight limit also gives input order");
        received += 1;
        most_ahead = most_ahead.max(made.load(Ordering::SeqCst).saturating_sub(received));
    }
    feeder.join().unwrap();
    run.finish().unwrap();
    assert_eq!(received, 400);
    // An input holds its place until the consumer has read the last of its
    // outputs, so made and not yet read is the limit, and one more for the
    // item the consumer has taken while its place is not yet given back.
    assert!(most_ahead <= limit + 1, "{most_ahead} items were made ahead of the consumer");
}

#[test]
fn an_input_with_no_output_or_several_gives_its_place_back() {
    // With one place, a place that was not given back would stop the run.
    let outputs = describe::<u64, String>()
        .stage(
            inline_node(
                "spread",
                || Ok(()),
                |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                    for copy in 0..x % 4 {
                        ctx.emit(x * 10 + copy);
                    }
                    Ok(())
                },
            )
            .scalable_threads(1, 4)
            .max_outputs_per_item(3),
        )
        .in_flight(1)
        .run(0..200u64)
        .unwrap();
    let expected: Vec<u64> = (0..200u64).flat_map(|x| (0..x % 4).map(move |copy| x * 10 + copy)).collect();
    assert_eq!(outputs, expected);
}

#[test]
fn a_feed_does_not_wait_for_outputs_nobody_reads() {
    let (mut feed, outputs, run) = describe::<u64, String>()
        .map("pass", |x: u64| Ok(x))
        .in_flight(4)
        .start()
        .unwrap();
    assert_eq!(run.in_flight(), Some((0, 4)));
    drop(outputs);
    // Four places and nobody to give one back: the feed is told so.
    let sent = (0..100u64).take_while(|x| feed.send(*x).is_ok()).count();
    assert!(sent <= 4, "{sent} inputs were taken");
    drop(feed);
    drop(run);

    // The same for a run that is stopped while the feed waits for a place.
    let (mut feed, outputs, run) = describe::<u64, String>()
        .map("pass", |x: u64| Ok(x))
        .in_flight(2)
        .start()
        .unwrap();
    let feeder = std::thread::spawn(move || (0..100u64).take_while(|x| feed.send(*x).is_ok()).count());
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(run.in_flight(), Some((2, 2)));
    run.abort();
    assert_eq!(feeder.join().unwrap(), 2);
    drop(outputs);
    run.finish().unwrap();
}

#[test]
fn an_ordered_run_sizes_its_own_limit_from_its_pace() {
    // A given limit stays as given.
    let (mut feed, outputs, run) = describe::<u64, String>()
        .map("pass", |x: u64| Ok(x))
        .ordered()
        .in_flight(32)
        .start()
        .unwrap();
    let feeder = std::thread::spawn(move || {
        for x in 0..200_000u64 {
            feed.send(x).unwrap();
        }
    });
    assert!(outputs.eq(0..200_000u64));
    feeder.join().unwrap();
    assert_eq!(run.in_flight(), Some((0, 32)));
    run.finish().unwrap();

    // One that was not given starts at a count from the thread cap and
    // grows with the pace: a quick stage does far more than that count in
    // the time the limit is sized for.
    let (mut feed, outputs, run) = describe::<u64, String>()
        .map("pass", |x: u64| Ok(x))
        .ordered()
        .start()
        .unwrap();
    let (_, at_start) = run.in_flight().unwrap();
    // For a time and not a count: batched, a quick stage is through any
    // reasonable count before the pace has been looked at once.
    let feeder = std::thread::spawn(move || {
        let started = Instant::now();
        for x in 0u64.. {
            feed.send(x).unwrap();
            if x % 1_024 == 0 && started.elapsed() >= Duration::from_millis(600) {
                break;
            }
        }
    });
    let mut most = 0;
    for (expected, output) in (0u64..).zip(outputs) {
        assert_eq!(output, expected);
        if expected % 1_000 == 0 {
            most = most.max(run.in_flight().unwrap().0);
        }
    }
    feeder.join().unwrap();
    let (left, at_end) = run.in_flight().unwrap();
    assert_eq!(left, 0);
    assert!(at_end > at_start, "the limit stayed at {at_start}");
    assert!(most <= at_end, "{most} in flight above the limit of {at_end}");
    run.finish().unwrap();
}

#[test]
fn the_first_error_stops_the_run_and_comes_back() {
    let error = describe::<u64, String>()
        .map("check", |x: u64| if x == 300 { Err(format!("bad item {x}")) } else { Ok(x) })
        .ordered()
        .run(0..100_000u64)
        .unwrap_err();
    assert_eq!(error.user_error(), Some(&"bad item 300".to_string()));
}

#[test]
fn a_description_with_no_stage_is_refused() {
    let error = describe::<u64, String>().run(0..3u64).unwrap_err();
    assert!(error.to_string().contains("at least one stage"), "{error}");
}

#[test]
fn a_dropped_run_stops() {
    let (mut feed, outputs, run) = describe::<u64, String>()
        .map("slow", |x: u64| {
            std::thread::sleep(Duration::from_millis(1));
            Ok(x)
        })
        .start()
        .unwrap();
    for x in 0..2_000u64 {
        feed.send(x).unwrap();
    }
    let started = Instant::now();
    drop(run);
    assert!(started.elapsed() < Duration::from_secs(2), "dropping the run took {:?}", started.elapsed());
    assert!(feed.send(0).is_err(), "a stopped run takes no more input");
    assert!(outputs.count() < 2_000);
}

#[test]
fn abort_ends_feed_and_outputs() {
    let (mut feed, mut outputs, run) = describe::<u64, String>()
        .map("slow", |x: u64| {
            std::thread::sleep(Duration::from_millis(1));
            Ok(x)
        })
        .in_flight(64)
        .start()
        .unwrap();
    let feeder = std::thread::spawn(move || {
        let mut sent = 0u64;
        while feed.send(sent).is_ok() {
            sent += 1;
        }
        sent
    });
    assert_eq!(outputs.recv(), Some(0));
    run.abort();
    while outputs.recv().is_some() {}
    assert!(feeder.join().unwrap() > 0);
    // An abort that was asked for is not an error.
    run.finish().unwrap();
}

/// A chain whose middle stage waits, with the profile kept in `path`.
fn waiting_chain(path: &std::path::Path) -> pipefitter::Description<u64, u64, String> {
    describe::<u64, String>()
        .map("first", |x: u64| Ok(x))
        .map("wait", |x: u64| {
            std::thread::sleep(Duration::from_millis(1));
            Ok(x)
        })
        .map("last", |x: u64| Ok(x + 1))
        .profile(path)
}

#[test]
fn a_training_run_writes_the_profile_the_next_run_starts_from() {
    let _alone = support::alone();
    let path = temp_file("train");
    let _ = std::fs::remove_file(&path);

    // No file yet: the first start is cold.
    let (feed, outputs, run) = waiting_chain(&path).start().unwrap();
    assert!(!run.seeded());
    drop(feed);
    assert_eq!(outputs.count(), 0);
    let finished = run.finish().unwrap();
    assert!(finished.profile_saved.is_none(), "a run that measured nothing writes no file");
    assert!(!path.exists());

    let profile = waiting_chain(&path).train(0..2_000u64).unwrap();
    assert!(profile.is_measured());
    assert_eq!(Profile::load(&path).unwrap(), profile);
    assert!(profile.node("wait").unwrap().service_secs >= 0.001);

    // The next run finds the file, is seeded, and writes its own figures back.
    let (mut feed, outputs, run) = waiting_chain(&path).start().unwrap();
    assert!(run.seeded());
    let feeder = std::thread::spawn(move || {
        for x in 0..2_000u64 {
            feed.send(x).unwrap();
        }
    });
    let mut outputs: Vec<u64> = outputs.collect();
    feeder.join().unwrap();
    let finished = run.finish().unwrap();
    outputs.sort_unstable();
    assert_eq!(outputs, (1..=2_000u64).collect::<Vec<_>>());
    assert!(finished.seeded);
    assert_eq!(finished.profile_saved, Some(Ok(())));
    assert_eq!(Profile::load(&path).unwrap(), finished.profile);

    // A file that is not a profile means a cold start, and is replaced.
    std::fs::write(&path, "not a profile").unwrap();
    let (mut feed, outputs, run) = waiting_chain(&path).start().unwrap();
    assert!(!run.seeded());
    let feeder = std::thread::spawn(move || {
        for x in 0..2_000u64 {
            feed.send(x).unwrap();
        }
    });
    assert_eq!(outputs.count(), 2_000);
    feeder.join().unwrap();
    let finished = run.finish().unwrap();
    assert_eq!(finished.profile_saved, Some(Ok(())));
    assert_eq!(Profile::load(&path).unwrap(), finished.profile);
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_profile_file_that_cannot_be_written_does_not_fail_the_run() {
    let path = std::env::temp_dir().join("pipefitter-no-such-directory").join("profile.json");
    let (mut feed, outputs, run) = waiting_chain(&path).start().unwrap();
    let feeder = std::thread::spawn(move || {
        for x in 0..500u64 {
            feed.send(x).unwrap();
        }
    });
    assert_eq!(outputs.count(), 500);
    feeder.join().unwrap();
    let finished = run.finish().unwrap();
    assert!(matches!(finished.profile_saved, Some(Err(_))), "{:?}", finished.profile_saved);
}

#[test]
fn a_short_batch_still_spreads_over_workers() {
    let _alone = support::alone();
    // 300 items of 5 ms are sent in an instant and the feed is dropped at
    // once. One worker would need 1.5 s, more where a sleep runs over.
    support::load_sensitive("a short batch is scaled before it is shut down", || {
        let sleeper = support::Sleeper::default();
        let started = Instant::now();
        let slept = sleeper.clone();
        let outputs = describe::<u64, String>()
            .map("wait", move |x: u64| {
                slept.sleep(Duration::from_millis(5));
                Ok(x)
            })
            .ordered()
            .config(PipefitterConfig::default())
            .run(0..300u64)
            .unwrap();
        assert_eq!(outputs, (0..300u64).collect::<Vec<_>>());
        let took = started.elapsed();
        let alone = sleeper.total();
        support::expect(took < alone.mul_f64(0.45), || {
            format!("300 items took {took:?}, one worker would have needed {alone:?}")
        })
    });
}

#[test]
fn a_consumer_that_reads_in_bursts_does_not_inflate_the_limit() {
    let _alone = support::alone();
    // Four workers that each take a millisecond an input: at most 4,000
    // inputs a second, so at most 1,000 in the quarter second the limit is
    // sized for. The consumer stops for 200 ms every 1,000 outputs and then
    // reads off what has waited for it, far faster than the stage works.
    // Outputs read are not the pipeline's pace, and must not be taken for it.
    let (mut feed, outputs, run) = describe::<u64, String>()
        .stage(
            map_stage(|x: u64| {
                std::thread::sleep(Duration::from_millis(1));
                Ok(x)
            })
            .named("work")
            .fixed_threads(4),
        )
        .ordered()
        .start()
        .unwrap();
    let (_, at_start) = run.in_flight().unwrap();
    let feeder = std::thread::spawn(move || {
        for x in 0..9_000u64 {
            feed.send(x).unwrap();
        }
    });
    for (expected, output) in (0u64..).zip(outputs) {
        assert_eq!(output, expected);
        if expected % 1_000 == 999 {
            std::thread::sleep(Duration::from_millis(200));
        }
    }
    feeder.join().unwrap();
    let (_, at_end) = run.in_flight().unwrap();
    run.finish().unwrap();
    // A fifth over for the count's coarseness (it is read once a sample).
    let most = at_start.max(1_200);
    assert!(at_end <= most, "the limit went from {at_start} to {at_end}; the stage can do 4,000 a second");
}

#[cfg(feature = "error-policy")]
#[test]
fn a_skipped_input_gives_its_place_back() {
    use pipefitter::OnError;
    // One place: an input that is skipped and never gave its place back
    // would stop the run at the first one.
    let outputs = describe::<u64, String>()
        .stage(
            map_stage(|x: u64| if x.is_multiple_of(3) { Err(format!("bad {x}")) } else { Ok(x) })
                .named("check")
                .on_error(OnError::Skip),
        )
        .in_flight(1)
        .run(0..300u64)
        .unwrap();
    assert_eq!(outputs, (0..300u64).filter(|x| x % 3 != 0).collect::<Vec<_>>());
}

#[test]
fn the_weight_limit_holds_whatever_the_count_allows() {
    // Inputs weigh 1 to 4 units; 10 units may be in flight. The count would
    // let hundreds in.
    const MOST: u64 = 10;
    let weigh = |x: &u64| x % 4 + 1;
    let made_weight = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let made_in_stage = Arc::clone(&made_weight);
    let (mut feed, outputs, run) = describe::<u64, String>()
        .stage(
            map_stage(move |x: u64| {
                made_in_stage.fetch_add(x % 4 + 1, Ordering::SeqCst);
                Ok(x)
            })
            .named("make")
            .fixed_threads(4),
        )
        .ordered()
        .in_flight_bytes(MOST, weigh)
        .start()
        .unwrap();
    let feeder = std::thread::spawn(move || {
        for x in 0..300u64 {
            feed.send(x).unwrap();
        }
    });
    let mut read_weight = 0u64;
    let mut most_ahead = 0u64;
    let mut most_counted = 0u64;
    let mut received = 0u64;
    for (expected, output) in (0u64..).zip(outputs) {
        std::thread::sleep(Duration::from_micros(500));
        assert_eq!(output, expected);
        received += 1;
        let (now, limit) = run.in_flight_bytes().unwrap();
        assert_eq!(limit, MOST);
        most_counted = most_counted.max(now);
        most_ahead = most_ahead.max(made_weight.load(Ordering::SeqCst).saturating_sub(read_weight));
        read_weight += weigh(&output);
    }
    feeder.join().unwrap();
    assert_eq!(run.in_flight_bytes(), Some((0, MOST)));
    run.finish().unwrap();
    assert_eq!(received, 300);
    assert!(most_counted <= MOST, "{most_counted} units were counted in flight");
    assert!(most_counted > MOST / 2, "the limit was never neared: {most_counted}");
    // Made and not yet read: the limit, and the item the consumer holds
    // while its weight is not yet given back (4 at most).
    assert!(most_ahead <= MOST + 4, "{most_ahead} units were made ahead of the consumer");
}

#[test]
fn an_input_heavier_than_the_weight_limit_goes_through_alone() {
    let outputs = describe::<u64, String>()
        .map("pass", |x: u64| Ok(x))
        .in_flight_bytes(10, |x: &u64| if x.is_multiple_of(5) { 1_000 } else { 1 })
        .run(0..200u64)
        .unwrap();
    assert_eq!(outputs, (0..200u64).collect::<Vec<_>>());
}

#[test]
fn a_run_without_a_weight_limit_reports_none() {
    let (feed, outputs, run) = describe::<u64, String>()
        .map("pass", |x: u64| Ok(x))
        .ordered()
        .start()
        .unwrap();
    assert_eq!(run.in_flight_bytes(), None);
    drop(feed);
    assert_eq!(outputs.count(), 0);
    run.finish().unwrap();
}

// --- Batching: several inputs to a message.

#[test]
fn fixed_batches_carry_every_input_once_and_in_order() {
    // 10,001 inputs in batches of 64: the last batch is part-filled and goes
    // when the feed is dropped. Each worker counts what it saw.
    let seen = Arc::new(AtomicUsize::new(0));
    let seen_in_stage = Arc::clone(&seen);
    let (mut feed, outputs, run) = describe::<u64, String>()
        .map_with(
            "count",
            || Ok(0u64),
            move |mine: &mut u64, x: u64| {
                *mine += 1;
                seen_in_stage.fetch_add(1, Ordering::Relaxed);
                Ok(x)
            },
        )
        .map("triple", |x: u64| Ok(x * 3))
        .ordered()
        .batching(Batching::fixed(64))
        .start()
        .unwrap();
    assert_eq!(run.batch_size(), Some(64));
    assert_eq!(run.not_batched(), None);
    assert_eq!((run.batched_stages(), run.batching_ended_by()), (Some(2), None));
    let feeder = std::thread::spawn(move || {
        for x in 0..10_001u64 {
            feed.send(x).unwrap();
        }
    });
    let outputs: Vec<u64> = outputs.collect();
    feeder.join().unwrap();
    let finished = run.finish().unwrap();
    assert_eq!(outputs, (0..10_001u64).map(|x| x * 3).collect::<Vec<_>>());
    assert_eq!(seen.load(Ordering::Relaxed), 10_001);
    let mean = finished.batch_mean.unwrap();
    assert!(mean > 16.0 && mean <= 64.0, "{mean} inputs per message");
    assert_eq!(finished.not_batched, None);
}

#[test]
fn unordered_batches_carry_every_input_once() {
    let mut outputs = describe::<u64, String>()
        .map("double", |x: u64| Ok(x * 2))
        .map("text", |x: u64| Ok(x.to_string()))
        .batching(Batching::fixed(100))
        .run(0..12_345u64)
        .unwrap();
    outputs.sort_by_key(|text| text.parse::<u64>().unwrap());
    let expected: Vec<String> = (0..12_345u64).map(|x| (x * 2).to_string()).collect();
    assert_eq!(outputs, expected);
}

#[test]
fn a_batch_holds_no_more_than_the_in_flight_limit_lets_in() {
    // Ten places and batches of 64 asked for: a batch goes when the places
    // run out, so the limit holds and nothing waits for a batch to fill.
    let (mut feed, outputs, run) = describe::<u64, String>()
        .map("pass", |x: u64| Ok(x))
        .in_flight(10)
        .batching(Batching::fixed(64).hold(Duration::from_secs(60)))
        .start()
        .unwrap();
    let feeder = std::thread::spawn(move || {
        for x in 0..500u64 {
            feed.send(x).unwrap();
        }
    });
    let mut most = 0;
    let mut received = Vec::new();
    for output in outputs {
        let (now, limit) = run.in_flight().unwrap();
        assert_eq!(limit, 10);
        most = most.max(now);
        received.push(output);
    }
    feeder.join().unwrap();
    assert_eq!(run.in_flight(), Some((0, 10)));
    let finished = run.finish().unwrap();
    assert_eq!(received, (0..500u64).collect::<Vec<_>>());
    assert!(most <= 10, "{most} inputs were in flight");
    assert!(finished.batch_mean.unwrap() <= 10.0);
}

#[test]
fn the_weight_limit_holds_with_batches() {
    const MOST: u64 = 10;
    let weigh = |x: &u64| x % 4 + 1;
    let (mut feed, outputs, run) = describe::<u64, String>()
        .map("pass", |x: u64| Ok(x))
        .in_flight_bytes(MOST, weigh)
        .batching(Batching::fixed(32).hold(Duration::from_secs(60)))
        .start()
        .unwrap();
    let feeder = std::thread::spawn(move || {
        for x in 0..300u64 {
            feed.send(x).unwrap();
        }
    });
    let mut most = 0u64;
    let mut received = 0u64;
    for (expected, output) in (0u64..).zip(outputs) {
        assert_eq!(output, expected);
        received += 1;
        let (now, limit) = run.in_flight_bytes().unwrap();
        assert_eq!(limit, MOST);
        most = most.max(now);
    }
    feeder.join().unwrap();
    assert_eq!(run.in_flight_bytes(), Some((0, MOST)));
    run.finish().unwrap();
    assert_eq!(received, 300);
    assert!(most <= MOST, "{most} units were counted in flight");
}

#[test]
fn a_held_input_goes_on_when_its_time_is_up_or_when_flushed() {
    // Batches of 1,000 that never fill. With a hold of 20 ms the three
    // inputs come out anyway, while the feed is still open.
    let (mut feed, mut outputs, run) = describe::<u64, String>()
        .map("pass", |x: u64| Ok(x))
        .batching(Batching::fixed(1_000).hold(Duration::from_millis(20)))
        .start()
        .unwrap();
    for x in 0..3u64 {
        feed.send(x).unwrap();
    }
    let started = Instant::now();
    let mut got: Vec<u64> = (0..3).map(|_| outputs.recv().unwrap()).collect();
    got.sort_unstable();
    assert_eq!(got, [0, 1, 2]);
    assert!(started.elapsed() < Duration::from_secs(10));
    drop(feed);
    assert_eq!(outputs.recv(), None);
    run.finish().unwrap();

    // With a hold of an hour they wait until the feed is flushed.
    let (mut feed, mut outputs, run) = describe::<u64, String>()
        .map("pass", |x: u64| Ok(x))
        .ordered()
        .batching(Batching::fixed(1_000).hold(Duration::from_secs(3_600)))
        .start()
        .unwrap();
    feed.send(7).unwrap();
    feed.send(8).unwrap();
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(run.in_flight().map(|(now, _)| now), Some(2), "held inputs have their places");
    assert!(run.telemetry().nodes[0].processed_count == 0, "nothing was sent on before the flush");
    feed.flush().unwrap();
    assert_eq!(outputs.recv(), Some(7));
    assert_eq!(outputs.recv(), Some(8));
    drop(feed);
    assert_eq!(outputs.recv(), None);
    run.finish().unwrap();
}

#[test]
fn finish_sends_on_what_the_feed_holds() {
    // Many times over, and with a short hold so that the watcher wakes
    // often: it must not shut the pipeline down before what is held is sent.
    for round in 0..60 {
        let hold = if round % 2 == 0 { Duration::from_secs(3_600) } else { Duration::from_micros(200) };
        let mut description = describe::<u64, String>()
            .map("pass", |x: u64| Ok(x))
            .batching(Batching::fixed(1_000).hold(hold));
        if round % 3 == 0 {
            description = description.ordered();
        }
        let (mut feed, outputs, run) = description.start().unwrap();
        for x in 0..5u64 {
            feed.send(x).unwrap();
        }
        let reader = std::thread::spawn(move || {
            let mut outputs: Vec<u64> = outputs.collect();
            outputs.sort_unstable();
            outputs
        });
        run.finish().unwrap();
        assert_eq!(reader.join().unwrap(), [0, 1, 2, 3, 4], "round {round}");
        assert!(feed.send(9).is_err(), "a finished run takes no more input");
    }
}

#[test]
fn an_error_inside_a_batch_stops_the_run() {
    let error = describe::<u64, String>()
        .map("check", |x: u64| if x == 500 { Err("five hundred".to_string()) } else { Ok(x) })
        .batching(Batching::fixed(16))
        .run(0..2_000u64)
        .unwrap_err();
    assert_eq!(error.user_error(), Some(&"five hundred".to_string()));
}

#[test]
fn a_chain_with_no_leading_function_batches_nothing() {
    let other = || {
        inline_node(
            "other",
            || -> Result<(), String> { Ok(()) },
            |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                ctx.emit(x);
                Ok(())
            },
        )
    };
    // Auto: the run goes ahead with single items and says why.
    let (feed, outputs, run) = describe::<u64, String>()
        .stage(other())
        .map("pass", |x: u64| Ok(x))
        .start()
        .unwrap();
    assert_eq!(run.batch_size(), None);
    assert_eq!((run.batched_stages(), run.batching_ended_by()), (None, None));
    assert!(run.not_batched().unwrap().contains("`other`"), "{:?}", run.not_batched());
    drop(feed);
    drop(outputs);
    let finished = run.finish().unwrap();
    assert_eq!(finished.batch_mean, None);
    assert_eq!(finished.batched_stages, None);
    assert!(finished.not_batched.unwrap().contains("`other`"));

    // Fixed: refused, naming the stage. (With a function before `other` it
    // is not: tests/describe_partial_batching.rs.)
    let refused = describe::<u64, String>()
        .stage(other())
        .map("pass", |x: u64| Ok(x))
        .batching(Batching::fixed(8))
        .start();
    match refused {
        Err(PipefitterError::InvalidGraph { message }) => assert!(message.contains("`other`"), "{message}"),
        _ => panic!("a fixed batch on a pipeline that cannot batch was not refused"),
    }

    // A description whose builder was used carries single items.
    let mut description = describe::<u64, String>().map("pass", |x: u64| Ok(x));
    description.builder().budget_deadlock_timeout(Duration::from_secs(30));
    let (feed, outputs, run) = description.start().unwrap();
    assert!(run.not_batched().unwrap().contains("builder"));
    drop(feed);
    drop(outputs);
    run.finish().unwrap();

    // Off: no batching and nothing to explain.
    let (feed, outputs, run) = describe::<u64, String>()
        .map("pass", |x: u64| Ok(x))
        .batching(Batching::Off)
        .start()
        .unwrap();
    assert_eq!((run.batch_size(), run.not_batched()), (None, None));
    drop(feed);
    drop(outputs);
    run.finish().unwrap();
}

#[test]
fn auto_batches_light_work_and_leaves_heavy_work_alone() {
    let _alone = support::alone();
    // Heavy: 300 µs an input is more than a whole batch is meant to be, and
    // a measurement can only read higher than the truth.
    let (mut feed, outputs, run) = describe::<u64, String>()
        .map("heavy", |x: u64| {
            std::thread::sleep(Duration::from_micros(300));
            Ok(x)
        })
        .start()
        .unwrap();
    assert_eq!(run.batch_size(), Some(1));
    let feeder = std::thread::spawn(move || {
        for x in 0..20_000u64 {
            feed.send(x).unwrap();
        }
    });
    assert_eq!(outputs.count(), 20_000);
    feeder.join().unwrap();
    assert_eq!(run.batch_size(), Some(1));
    assert_eq!(run.finish().unwrap().batch_mean, Some(1.0));

    // Light: an addition. The size goes up once the work has been measured.
    support::load_sensitive("light work is batched", || {
        let (mut feed, outputs, run) = describe::<u64, String>()
            .map("add", |x: u64| Ok(x + 1))
            .map("add again", |x: u64| Ok(x + 1))
            .start()
            .unwrap();
        let reader = std::thread::spawn(move || outputs.map(|x| u128::from(x - 2)).fold((0, 0), |(n, sum), x| (n + 1, sum + x)));
        let started = Instant::now();
        let mut sent = 0u64;
        while run.batch_size() == Some(1) && started.elapsed() < Duration::from_secs(5) {
            for _ in 0..1_000 {
                feed.send(sent).unwrap();
                sent += 1;
            }
        }
        let size = run.batch_size().unwrap();
        drop(feed);
        // Every input once, whatever the size came to be.
        let all = u128::from(sent);
        assert_eq!(reader.join().unwrap(), (all, all * (all - 1) / 2));
        run.finish().unwrap();
        support::expect(size >= 8, || format!("the batch size stayed at {size} over {sent} inputs"))
    });
}

#[test]
fn a_profile_is_per_input_whatever_the_batch_size() {
    let _alone = support::alone();
    let sleeper = support::Sleeper::default();
    let chain = |batching: Batching| {
        let sleeper = sleeper.clone();
        describe::<u64, String>()
            .map("first", |x: u64| Ok(x))
            .map("wait", move |x: u64| {
                sleeper.sleep(Duration::from_millis(1));
                Ok(x)
            })
            .batching(batching)
    };
    let profile = chain(Batching::fixed(16)).train(0..3_200u64).unwrap();
    assert!(profile.is_measured());
    let wait = profile.node("wait").unwrap();
    // A message of sixteen takes sixteen sleeps; an input takes one.
    let one = sleeper.mean_secs();
    assert!(
        wait.service_secs >= 0.001 && wait.service_secs < 8.0 * one,
        "{} s per input, where a sleep took {one} s",
        wait.service_secs
    );
    // Inputs, not the 200 messages they went in. Not all 3,200 need be
    // there: a profile leaves out samples taken while a stage was given
    // workers, and those are long where the supervisor gets to run late.
    assert!((400..=3_300).contains(&wait.items), "{} inputs measured", wait.items);

    // It seeds a run that batches and one that does not.
    for batching in [Batching::fixed(16), Batching::Off, Batching::auto()] {
        let (feed, outputs, run) = chain(batching).seed(&profile).start().unwrap();
        assert!(run.seeded(), "{batching:?}");
        if batching == Batching::auto() {
            assert_eq!(run.batch_size(), Some(1), "a millisecond an input is not batched");
        }
        drop(feed);
        drop(outputs);
        run.finish().unwrap();
    }

    // A profile of light work starts an automatic run at its batch size.
    let mut light = profile.clone();
    for node in &mut light.nodes {
        node.service_secs = 0.000_000_5;
        node.cpu_secs = 0.000_000_5;
    }
    let (feed, outputs, run) = chain(Batching::auto()).seed(&light).start().unwrap();
    assert_eq!(run.batch_size(), Some(128), "250 µs over 1 µs an input, as a power of two");
    drop(feed);
    drop(outputs);
    run.finish().unwrap();

    // Under an in-flight limit a batch is at most the limit over twice the
    // cores, and that is the size reported.
    let cores = std::thread::available_parallelism().map_or(1, |cores| cores.get());
    let (feed, outputs, run) = chain(Batching::auto()).seed(&light).in_flight(64).start().unwrap();
    assert_eq!(run.batch_size(), Some((64 / (2 * cores)).clamp(1, 128)));
    drop(feed);
    drop(outputs);
    run.finish().unwrap();

    // The same figures as a profile of another graph (a stage has another
    // name): the run is cold, and starts with single inputs.
    let mut other = light.clone();
    other.graph = other.graph.replace("wait", "sleep");
    let (feed, outputs, run) = chain(Batching::auto()).seed(&other).start().unwrap();
    assert!(!run.seeded());
    assert_eq!(run.batch_size(), Some(1));
    drop(feed);
    drop(outputs);
    run.finish().unwrap();
}

#[test]
fn an_unordered_run_holds_its_feed_back_for_a_consumer_that_does_not_read() {
    // No in-flight limit was asked for. The stage is far quicker than the
    // feed, so everything sent would end up waiting to be read.
    let (mut feed, outputs, run) = describe::<u64, String>()
        .map("pass", |x: u64| Ok(x))
        .batching(Batching::Off)
        .start()
        .unwrap();
    let sent = Arc::new(AtomicU64::new(0));
    let feeder = {
        let sent = Arc::clone(&sent);
        std::thread::spawn(move || {
            for x in 0..200_000u64 {
                if feed.send(x).is_err() {
                    break;
                }
                sent.fetch_add(1, Ordering::Relaxed);
            }
        })
    };
    std::thread::sleep(Duration::from_millis(300));
    let held_at = sent.load(Ordering::Relaxed);
    assert!(held_at < 20_000, "{held_at} inputs were taken with nobody reading");
    // Reading lets the rest through, and none is lost.
    assert_eq!(outputs.count(), 200_000);
    feeder.join().unwrap();
    run.finish().unwrap();
}

#[test]
fn an_unordered_run_whose_outputs_are_dropped_takes_everything() {
    let done = Arc::new(AtomicU64::new(0));
    let counted = Arc::clone(&done);
    let (mut feed, outputs, run) = describe::<u64, String>()
        .map("count", move |x: u64| {
            counted.fetch_add(1, Ordering::Relaxed);
            Ok(x)
        })
        .start()
        .unwrap();
    drop(outputs);
    for x in 0..100_000u64 {
        feed.send(x).unwrap();
    }
    drop(feed);
    run.finish().unwrap();
    assert_eq!(done.load(Ordering::Relaxed), 100_000);
}

/// Sends 200,000 inputs through one quick stage with nobody reading, and
/// returns how many had been taken after 300 ms and how many came out.
fn taken_with_nobody_reading(limit: BacklogLimit) -> (u64, usize) {
    let (mut feed, outputs, run) = describe::<u64, String>()
        .map("pass", |x: u64| Ok(x))
        .batching(Batching::Off)
        .backlog_limit(limit)
        .start()
        .unwrap();
    let sent = Arc::new(AtomicU64::new(0));
    let feeder = {
        let sent = Arc::clone(&sent);
        std::thread::spawn(move || {
            for x in 0..200_000u64 {
                if feed.send(x).is_err() {
                    break;
                }
                sent.fetch_add(1, Ordering::Relaxed);
            }
        })
    };
    // Until the feed has sent everything or has stood still for a while: a
    // fixed wait would fail on a machine busy with other work.
    let (mut taken, mut still) = (0, 0);
    while taken < 200_000 && still < 3 {
        std::thread::sleep(Duration::from_millis(100));
        let now = sent.load(Ordering::Relaxed);
        still = if now == taken { still + 1 } else { 0 };
        taken = now;
    }
    let came_out = outputs.count();
    feeder.join().unwrap();
    run.finish().unwrap();
    (taken, came_out)
}

#[test]
fn a_given_backlog_limit_is_the_one_kept() {
    let (taken, came_out) = taken_with_nobody_reading(BacklogLimit::Inputs(500));
    // About, not exactly: the feed looks every few sends, and the worker
    // and the links' own slack hold a few more.
    assert!(taken < 1_500, "{taken} inputs were taken at a limit of 500");
    assert!(taken >= 400, "only {taken} inputs were taken at a limit of 500");
    assert_eq!(came_out, 200_000);
}

#[test]
fn an_unbounded_backlog_takes_everything_with_nobody_reading() {
    let (taken, came_out) = taken_with_nobody_reading(BacklogLimit::Unbounded);
    assert_eq!(taken, 200_000, "the feed waited with the limit turned off");
    assert_eq!(came_out, 200_000);
}

/// The description shuts its pipeline down by itself once its input has
/// ended, and must lose nothing on a flowline link by it: neither what is
/// queued nor what a worker still has in hand, however long that takes.
#[cfg(feature = "flowline")]
#[test]
fn a_description_with_a_flowline_link_loses_nothing_at_the_end() {
    let nz = |n: usize| std::num::NonZeroUsize::new(n).unwrap();
    for _ in 0..5 {
        let mut description = describe::<u64, String>().map("slow", |x: u64| {
            std::thread::sleep(Duration::from_micros(50));
            Ok(x)
        });
        let link = description.link();
        description.builder().flowline_link(link, pipefitter::FlowlineLinkConfig::new(nz(8), nz(64)));
        let outputs = description.map("pass", |x: u64| Ok(x)).run(0..3_000u64).unwrap();
        assert_eq!(outputs.len(), 3_000);
    }
    // Longer in hand than the queues have to read empty for.
    let mut description = describe::<u64, String>().map("very slow", |x: u64| {
        std::thread::sleep(Duration::from_millis(200));
        Ok(x)
    });
    let link = description.link();
    description.builder().flowline_link(link, pipefitter::FlowlineLinkConfig::new(nz(8), nz(64)));
    let outputs = description.map("pass", |x: u64| Ok(x)).run(0..30u64).unwrap();
    assert_eq!(outputs.len(), 30);
}

/// What `sent` comes to when the feed is held back: once it has not moved
/// for a while, however slowly the machine gets there.
fn held_at(sent: &AtomicU64) -> u64 {
    let (mut taken, mut since, started) = (0, Instant::now(), Instant::now());
    while since.elapsed() < Duration::from_millis(400) && started.elapsed() < Duration::from_secs(20) {
        std::thread::sleep(Duration::from_millis(10));
        let now = sent.load(Ordering::Relaxed);
        if now != taken || now == 0 {
            (taken, since) = (now, Instant::now());
        }
    }
    taken
}

/// How many of `total` inputs a batching run takes with nobody reading,
/// fed in bursts of `burst` with `after` run after each, and how many come
/// out once somebody reads.
fn taken_in_bursts(
    batching: Batching,
    limit: BacklogLimit,
    total: u64,
    burst: u64,
    after: fn(&mut pipefitter::Feed<u64>),
) -> (u64, usize) {
    let (mut feed, outputs, run) = describe::<u64, String>()
        .map("pass", |x: u64| Ok(x))
        .batching(batching)
        .backlog_limit(limit)
        .start()
        .unwrap();
    let sent = Arc::new(AtomicU64::new(0));
    let feeder = {
        let sent = Arc::clone(&sent);
        std::thread::spawn(move || {
            for x in 0..total {
                if feed.send(x).is_err() {
                    break;
                }
                sent.fetch_add(1, Ordering::Relaxed);
                if (x + 1) % burst == 0 {
                    after(&mut feed);
                }
            }
        })
    };
    let taken = held_at(&sent);
    let came_out = outputs.count();
    feeder.join().unwrap();
    run.finish().unwrap();
    (taken, came_out)
}

#[test]
fn the_backlog_limit_holds_for_batches_the_feed_does_not_fill() {
    // Each of these sends part-filled batches: by `flush`, or by the hold
    // running out. Nobody reads, so only the limit stops the feed.
    let flush = |feed: &mut pipefitter::Feed<u64>| feed.flush().unwrap();
    let pause = |_: &mut pipefitter::Feed<u64>| std::thread::sleep(Duration::from_millis(3));
    let (taken, came_out) = taken_in_bursts(Batching::auto(), BacklogLimit::Auto, 100_000, 20, flush);
    assert!((6_000..20_000).contains(&taken), "default limit, flushed bursts: {taken} taken");
    assert_eq!(came_out, 100_000);
    // The default is raised for large messages, and these could be large: a
    // run that chooses the size itself gets there on a busy machine. What
    // counts is what they hold, which is twenty.
    let (taken, came_out) =
        taken_in_bursts(Batching::fixed(1024), BacklogLimit::Auto, 100_000, 20, flush);
    assert!((6_000..20_000).contains(&taken), "default limit, small messages of a large size: {taken} taken");
    assert_eq!(came_out, 100_000);
    let (taken, came_out) =
        taken_in_bursts(Batching::fixed(1024), BacklogLimit::Inputs(500), 30_000, 100, pause);
    assert!((400..2_000).contains(&taken), "limit 500, slow source: {taken} taken");
    assert_eq!(came_out, 30_000);
    let (taken, came_out) =
        taken_in_bursts(Batching::fixed(64), BacklogLimit::Inputs(500), 100_000, 100, flush);
    assert!((400..1_000).contains(&taken), "limit 500, batches of 64: {taken} taken");
    assert_eq!(came_out, 100_000);
}

/// `finish` called while a feed on another thread waits for room: the feed's
/// sends fail from then on. The wait must not be lifted before sends are
/// refused, or the feed pours in for as long as that takes.
#[test]
fn a_held_feed_sends_no_more_once_finish_begins() {
    let (mut feed, outputs, run) = describe::<u64, String>()
        .map("pass", |x: u64| Ok(x))
        .batching(Batching::fixed(64))
        .start()
        .unwrap();
    let sent = Arc::new(AtomicU64::new(0));
    let feeder = {
        let sent = Arc::clone(&sent);
        std::thread::spawn(move || {
            for x in 0..10_000_000u64 {
                if feed.send(x).is_err() {
                    break;
                }
                sent.fetch_add(1, Ordering::Relaxed);
            }
        })
    };
    // Nobody reads until after `finish` has begun, so the feed is held.
    let reader = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(400));
        outputs.count() as u64
    });
    std::thread::sleep(Duration::from_millis(300));
    let before = sent.load(Ordering::Relaxed);
    run.finish().unwrap();
    feeder.join().unwrap();
    let accepted = sent.load(Ordering::Relaxed);
    let came_out = reader.join().unwrap();
    // The send in hand when `finish` began may go in, with its batch.
    assert!(accepted - before <= 128, "{} inputs were accepted after finish began", accepted - before);
    assert_eq!(came_out, accepted, "an input the feed was told was sent did not come out");
}

/// As above, with the feed held while it has a full batch in hand (the
/// input link is full behind a stage that stands still). The batch's inputs
/// were answered `Ok`, so they come out though `finish` has begun.
#[test]
fn a_batch_in_hand_when_finish_begins_is_not_lost() {
    let open = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stage_open = Arc::clone(&open);
    let (mut feed, outputs, run) = describe::<u64, String>()
        .map("stands", move |x: u64| {
            while !stage_open.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(1));
            }
            Ok(x)
        })
        .batching(Batching::fixed(64))
        .start()
        .unwrap();
    let sent = Arc::new(AtomicU64::new(0));
    let feeder = {
        let sent = Arc::clone(&sent);
        std::thread::spawn(move || {
            for x in 0..10_000_000u64 {
                if feed.send(x).is_err() {
                    break;
                }
                sent.fetch_add(1, Ordering::Relaxed);
            }
        })
    };
    let reader = std::thread::spawn(move || outputs.count() as u64);
    // Until the feed stands still.
    let (mut taken, mut still) = (0, 0);
    while still < 3 {
        std::thread::sleep(Duration::from_millis(100));
        let now = sent.load(Ordering::Relaxed);
        still = if now == taken && now > 0 { still + 1 } else { 0 };
        taken = now;
    }
    let opener = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(300));
        open.store(true, Ordering::Release);
    });
    run.finish().unwrap();
    opener.join().unwrap();
    feeder.join().unwrap();
    let accepted = sent.load(Ordering::Relaxed);
    let came_out = reader.join().unwrap();
    assert!(accepted - taken <= 128, "{} inputs were accepted after finish began", accepted - taken);
    assert_eq!(came_out, accepted, "an input the feed was told was sent did not come out");
}

/// As `taken_in_bursts`, with a stage after the function that is not a
/// function of one item, so that only the head of the chain is batched.
fn taken_in_bursts_behind_a_head(
    batching: Batching,
    limit: BacklogLimit,
    total: u64,
    burst: u64,
    after: fn(&mut pipefitter::Feed<u64>),
) -> (u64, usize) {
    let (mut feed, outputs, run) = describe::<u64, String>()
        .map("pass", |x: u64| Ok(x))
        .stage(inline_node(
            "emit",
            || -> Result<(), String> { Ok(()) },
            |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                ctx.emit(x);
                Ok(())
            },
        ))
        .batching(batching)
        .backlog_limit(limit)
        .start()
        .unwrap();
    assert_eq!(run.batched_stages(), Some(1));
    let sent = Arc::new(AtomicU64::new(0));
    let feeder = {
        let sent = Arc::clone(&sent);
        std::thread::spawn(move || {
            for x in 0..total {
                if feed.send(x).is_err() {
                    break;
                }
                sent.fetch_add(1, Ordering::Relaxed);
                if (x + 1) % burst == 0 {
                    after(&mut feed);
                }
            }
        })
    };
    let taken = held_at(&sent);
    let came_out = outputs.count();
    feeder.join().unwrap();
    run.finish().unwrap();
    (taken, came_out)
}

#[test]
fn the_backlog_limit_holds_behind_a_batched_head() {
    let flush = |feed: &mut pipefitter::Feed<u64>| feed.flush().unwrap();
    let pause = |_: &mut pipefitter::Feed<u64>| std::thread::sleep(Duration::from_millis(3));
    let (taken, came_out) =
        taken_in_bursts_behind_a_head(Batching::auto(), BacklogLimit::Auto, 100_000, 20, flush);
    assert!((6_000..20_000).contains(&taken), "default limit, flushed bursts: {taken} taken");
    assert_eq!(came_out, 100_000);
    // The default is raised for large messages, and these could be large: a
    // run that chooses the size itself gets there on a busy machine. What
    // counts is what they hold, which is twenty.
    let (taken, came_out) =
        taken_in_bursts_behind_a_head(Batching::fixed(1024), BacklogLimit::Auto, 100_000, 20, flush);
    assert!((6_000..20_000).contains(&taken), "default limit, small messages of a large size: {taken} taken");
    assert_eq!(came_out, 100_000);
    let (taken, came_out) =
        taken_in_bursts_behind_a_head(Batching::fixed(1024), BacklogLimit::Inputs(500), 30_000, 100, pause);
    assert!((400..2_000).contains(&taken), "limit 500, slow source: {taken} taken");
    assert_eq!(came_out, 30_000);
    let (taken, came_out) =
        taken_in_bursts_behind_a_head(Batching::fixed(64), BacklogLimit::Inputs(500), 100_000, 100, flush);
    assert!((400..1_500).contains(&taken), "limit 500, batches of 64: {taken} taken");
    assert_eq!(came_out, 100_000);
}

/// As `a_held_feed_sends_no_more_once_finish_begins`, for a run that does
/// not batch.
#[test]
fn a_held_feed_of_an_unbatched_run_sends_no_more_once_finish_begins() {
    let (mut feed, outputs, run) = describe::<u64, String>()
        .map("pass", |x: u64| Ok(x))
        .batching(Batching::Off)
        .start()
        .unwrap();
    let sent = Arc::new(AtomicU64::new(0));
    let feeder = {
        let sent = Arc::clone(&sent);
        std::thread::spawn(move || {
            for x in 0..10_000_000u64 {
                if feed.send(x).is_err() {
                    break;
                }
                sent.fetch_add(1, Ordering::Relaxed);
            }
        })
    };
    let reader = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(400));
        outputs.count() as u64
    });
    std::thread::sleep(Duration::from_millis(300));
    let before = sent.load(Ordering::Relaxed);
    run.finish().unwrap();
    feeder.join().unwrap();
    let accepted = sent.load(Ordering::Relaxed);
    let came_out = reader.join().unwrap();
    assert!(accepted - before <= 64, "{} inputs were accepted after finish began", accepted - before);
    assert_eq!(came_out, accepted, "an input the feed was told was sent did not come out");
}
