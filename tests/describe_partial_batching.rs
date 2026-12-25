//! Described pipelines whose chain is batched up to its first stage that is
//! not a function of one item: the stages before it take messages of several
//! inputs, the last of them emits single items, and the rest of the chain
//! runs as it does without batching.

mod support;

use pipefitter::{Batching, Description, IntoNodeSpec, Node, NodeContext, NodeSpec, PipefitterError, describe, inline_node, ordered_node};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// A stage that is not a function of one item: it drops multiples of five
/// and emits multiples of seven twice.
fn uneven() -> NodeSpec<u64, u64, String> {
    inline_node(
        "uneven",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
            if x.is_multiple_of(5) {
                return Ok(());
            }
            ctx.emit(x);
            if x.is_multiple_of(7) {
                ctx.emit(x + 1_000_000_000);
            }
            Ok(())
        },
    )
    .into_node_spec()
    .max_outputs_per_item(2)
}

/// Two functions, a stage that is not one, and a function after it.
fn chain(batching: Batching) -> Description<u64, String, String> {
    describe::<u64, String>()
        .map("double", |x: u64| Ok(x * 2))
        .map_with("add", || Ok(1u64), |one: &mut u64, x: u64| Ok(x + *one))
        .stage(uneven())
        .map("text", |x: u64| Ok(format!("<{x}>")))
        .batching(batching)
}

/// A stage that passes its input on and is not a function of one item.
fn pass(name: &str) -> NodeSpec<u64, u64, String> {
    inline_node(
        name,
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
            ctx.emit(x);
            Ok(())
        },
    )
    .into_node_spec()
}

const SIZES: [Batching; 4] = [
    Batching::fixed(1),
    Batching::fixed(7),
    Batching::fixed(64),
    Batching::auto(),
];

#[test]
fn a_batched_head_gives_the_outputs_of_the_unbatched_run() {
    const INPUTS: u64 = 20_011;
    let mut expected = chain(Batching::Off).run(0..INPUTS).unwrap();
    assert!(expected.len() as u64 > INPUTS / 2);
    expected.sort();
    for batching in SIZES {
        let mut outputs = chain(batching).run(0..INPUTS).unwrap();
        outputs.sort();
        assert_eq!(outputs, expected, "{batching:?}");
    }
}

#[test]
fn a_batched_head_keeps_input_order() {
    const INPUTS: u64 = 20_011;
    let expected = chain(Batching::Off).ordered().run(0..INPUTS).unwrap();
    // The unbatched ordered run is itself in input order.
    let by_hand: Vec<String> = (0..INPUTS)
        .map(|x| x * 2 + 1)
        .flat_map(|x| {
            let twice = (x % 7 == 0).then_some(x + 1_000_000_000);
            (x % 5 != 0).then_some(x).into_iter().chain(twice.filter(|_| x % 5 != 0))
        })
        .map(|x| format!("<{x}>"))
        .collect();
    assert_eq!(expected, by_hand);
    for batching in SIZES {
        let outputs = chain(batching).ordered().run(0..INPUTS).unwrap();
        assert_eq!(outputs, expected, "{batching:?}");
    }
}

#[test]
fn a_run_says_how_far_it_batches_and_what_ended_it() {
    // Auto: the two leading functions are batched, and `uneven` ends it.
    let (feed, outputs, run) = chain(Batching::auto()).start().unwrap();
    assert_eq!(run.batch_size(), Some(1), "a cold run starts with single inputs");
    assert_eq!(run.batched_stages(), Some(2));
    assert_eq!(run.not_batched(), None);
    let ended_by = run.batching_ended_by().unwrap().to_string();
    assert!(ended_by.contains("`uneven`") && ended_by.contains("not a function"), "{ended_by}");
    drop(feed);
    drop(outputs);
    let finished = run.finish().unwrap();
    assert_eq!(finished.batched_stages, Some(2));
    assert_eq!(finished.batching_ended_by, Some(ended_by));
    assert_eq!(finished.not_batched, None);
    assert_eq!(finished.batch_mean, Some(1.0));

    // Fixed: no longer refused. The head is batched at the size given.
    let (mut feed, outputs, run) = chain(Batching::fixed(32)).ordered().start().unwrap();
    assert_eq!(run.batch_size(), Some(32));
    assert_eq!(run.batched_stages(), Some(2));
    let feeder = std::thread::spawn(move || {
        for x in 0..5_000u64 {
            feed.send(x).unwrap();
        }
    });
    let count = outputs.count();
    feeder.join().unwrap();
    assert!(count > 3_000);
    let finished = run.finish().unwrap();
    let mean = finished.batch_mean.unwrap();
    assert!(mean > 8.0 && mean <= 32.0, "{mean} inputs per message");
    // Both are counted in inputs, whatever they came in.
    let (double, uneven) = (finished.profile.node("double").unwrap(), finished.profile.node("uneven").unwrap());
    assert!((1..=5_000).contains(&double.items) && (1..=5_000).contains(&uneven.items));

    // Fixed with a function stage that cannot be batched before `uneven`
    // (it declares several outputs per input): one stage is batched.
    let (feed, outputs, run) = describe::<u64, String>()
        .map("first", |x: u64| Ok(x))
        .stage(pipefitter::map_stage(|x: u64| -> Result<u64, String> { Ok(x) }).named("second").max_outputs_per_item(2))
        .batching(Batching::fixed(8))
        .start()
        .unwrap();
    assert_eq!(run.batched_stages(), Some(1));
    assert!(run.batching_ended_by().unwrap().contains("`second`"));
    drop(feed);
    drop(outputs);
    run.finish().unwrap();
}

#[test]
fn the_in_flight_limit_counts_inputs_past_the_batched_head() {
    // Ten places and batches of 64 asked for; the consumer is slow, so the
    // outputs wait to be read and the places stay taken.
    let (mut feed, outputs, run) = describe::<u64, String>()
        .map("pass", |x: u64| Ok(x))
        .stage(pass("other"))
        .map("after", |x: u64| Ok(x))
        .in_flight(10)
        .batching(Batching::fixed(64).hold(Duration::from_secs(60)))
        .start()
        .unwrap();
    assert_eq!(run.batched_stages(), Some(1));
    let feeder = std::thread::spawn(move || {
        for x in 0..400u64 {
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
        if received.len() % 50 == 0 {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    feeder.join().unwrap();
    assert_eq!(run.in_flight(), Some((0, 10)));
    let finished = run.finish().unwrap();
    assert_eq!(received, (0..400u64).collect::<Vec<_>>());
    assert!(most <= 10, "{most} inputs were in flight");
    assert!(finished.batch_mean.unwrap() <= 10.0);
}

#[test]
fn the_weight_limit_counts_inputs_past_the_batched_head() {
    const MOST: u64 = 10;
    let weigh = |x: &u64| x % 4 + 1;
    let (mut feed, outputs, run) = describe::<u64, String>()
        .map("pass", |x: u64| Ok(x))
        .stage(uneven())
        .in_flight_bytes(MOST, weigh)
        .batching(Batching::fixed(32).hold(Duration::from_secs(60)))
        .start()
        .unwrap();
    assert_eq!(run.batched_stages(), Some(1));
    let feeder = std::thread::spawn(move || {
        for x in 0..300u64 {
            feed.send(x).unwrap();
        }
    });
    let mut most = 0u64;
    let mut received = Vec::new();
    for output in outputs {
        received.push(output);
        let (now, limit) = run.in_flight_bytes().unwrap();
        assert_eq!(limit, MOST);
        most = most.max(now);
    }
    feeder.join().unwrap();
    // Inputs that gave no output gave their places back too.
    assert_eq!(run.in_flight_bytes(), Some((0, MOST)));
    assert_eq!(run.in_flight().map(|(now, _)| now), Some(0));
    run.finish().unwrap();
    let expected: Vec<u64> = (0..300u64)
        .filter(|x| x % 5 != 0)
        .flat_map(|x| [Some(x), (x % 7 == 0).then_some(x + 1_000_000_000)])
        .flatten()
        .collect();
    assert_eq!(received, expected);
    assert!(most <= MOST, "{most} units were counted in flight");
}

#[test]
fn the_backlog_limit_counts_inputs_past_the_batched_head() {
    // No in-flight limit and nobody reading: everything sent ends up on the
    // output link as single items, behind a head that takes batches of 256.
    // The feed is held back by the count of inputs, not of messages.
    let (mut feed, outputs, run) = describe::<u64, String>()
        .map("pass", |x: u64| Ok(x))
        .stage(pass("other"))
        .batching(Batching::fixed(256))
        .start()
        .unwrap();
    let sent = Arc::new(AtomicU64::new(0));
    let feeder = {
        let sent = Arc::clone(&sent);
        std::thread::spawn(move || {
            for x in 0..400_000u64 {
                if feed.send(x).is_err() {
                    break;
                }
                sent.fetch_add(1, Ordering::Relaxed);
            }
        })
    };
    std::thread::sleep(Duration::from_millis(300));
    let held_at = sent.load(Ordering::Relaxed);
    // About 8,192 inputs wait, and with batches of 256 no fewer messages
    // than four to a core; a count of messages would have let through 256
    // times as many.
    let cores = std::thread::available_parallelism().map_or(1, |cores| cores.get()) as u64;
    let most = (8_192 + 4 * cores * 256) * 2;
    assert!(held_at < most, "{held_at} inputs were taken with nobody reading (expected under {most})");
    assert_eq!(outputs.count(), 400_000);
    feeder.join().unwrap();
    run.finish().unwrap();
}

/// A function that is batched, and a stage after it that waits and is not.
fn waiting_tail(batching: Batching, sleeper: &support::Sleeper) -> Description<u64, u64, String> {
    let sleeper = sleeper.clone();
    describe::<u64, String>()
        .map("first", |x: u64| Ok(x))
        .stage(inline_node(
            "wait",
            || -> Result<(), String> { Ok(()) },
            move |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                sleeper.sleep(Duration::from_millis(1));
                ctx.emit(x);
                Ok(())
            },
        ))
        .batching(batching)
}

#[test]
fn a_partly_batched_profile_is_per_input_at_every_stage() {
    let _alone = support::alone();
    const INPUTS: u64 = 3_200;
    let sleeper = support::Sleeper::default();
    let profile = waiting_tail(Batching::fixed(16), &sleeper).train(0..INPUTS).unwrap();
    assert!(profile.is_measured());
    // Both stages are counted in inputs: the first took 200 messages and
    // the second 3,200 items. (A profile leaves out samples taken while a
    // stage was given workers, so it can be well short of everything, but
    // not as low as a count of messages.)
    let (first, wait) = (profile.node("first").unwrap(), profile.node("wait").unwrap());
    assert!((400..=INPUTS + 16).contains(&first.items), "{} inputs at the batched stage", first.items);
    assert!((400..=INPUTS).contains(&wait.items), "{} inputs at the stage after it", wait.items);
    // The stage after the batched part is not rescaled: one sleep an
    // input, not a sixteenth of one and not sixteen.
    let one = sleeper.mean_secs();
    assert!(
        wait.service_secs >= 0.001 && wait.service_secs < 8.0 * one,
        "{} s per input, where a sleep took {one} s",
        wait.service_secs
    );
    // A function of one item gives one output per input, whatever the
    // batch: not sixteen items per message.
    let between = &profile.links[1];
    assert_eq!(between.outputs_per_input, 1.0);
    assert!((400..=INPUTS).contains(&between.items));

    // The same profile from a run that does not batch, to the same figures.
    let unbatched = waiting_tail(Batching::Off, &sleeper).train(0..INPUTS).unwrap();
    assert_eq!(unbatched.graph, profile.graph, "one graph, batched or not");
    assert!((unbatched.links[1].outputs_per_input - 1.0).abs() < 1e-9);

    // Either seeds a run at any batch size, and the run does its work.
    for seed in [&profile, &unbatched] {
        for batching in [Batching::fixed(64), Batching::fixed(16), Batching::fixed(1), Batching::Off, Batching::auto()] {
            let (mut feed, outputs, run) = waiting_tail(batching, &sleeper).seed(seed).start().unwrap();
            assert!(run.seeded(), "{batching:?}");
            let feeder = std::thread::spawn(move || {
                for x in 0..1_000u64 {
                    feed.send(x).unwrap();
                }
            });
            assert_eq!(outputs.count(), 1_000, "{batching:?}");
            feeder.join().unwrap();
            let finished = run.finish().unwrap();
            // A run this short may end before the pipeline has sampled
            // itself; when it has, the figure is per input again: no less
            // than the millisecond slept. (Over so few items it may be well
            // more: the workers' starts are in it.)
            let wait = finished.profile.node("wait").unwrap();
            if wait.items > 0 {
                assert!(wait.service_secs >= 0.001, "{batching:?}: {} s", wait.service_secs);
                assert_eq!(finished.profile.links[1].outputs_per_input, 1.0, "{batching:?}");
            }
        }
    }

    // The batch is sized by the work of the stages it travels through: the
    // millisecond after them does not keep a light head from batching.
    let (feed, outputs, run) = waiting_tail(Batching::auto(), &sleeper).seed(&profile).start().unwrap();
    assert!(run.batch_size().unwrap() >= 8, "the head is light: {:?}", run.batch_size());
    drop(feed);
    drop(outputs);
    run.finish().unwrap();
}

#[test]
fn an_error_past_the_batched_head_names_its_stage() {
    // In the stage that takes batches and emits single items.
    let error = describe::<u64, String>()
        .map("check", |x: u64| if x == 500 { Err("five hundred".to_string()) } else { Ok(x) })
        .stage(pass("other"))
        .batching(Batching::fixed(16))
        .run(0..2_000u64)
        .unwrap_err();
    assert_eq!(error.user_error(), Some(&"five hundred".to_string()));
    assert!(error.to_string().contains("check"), "{error}");

    // In a stage after it, ordered and not.
    for ordered in [false, true] {
        let mut description = describe::<u64, String>()
            .map("pass", |x: u64| Ok(x))
            .stage(inline_node(
                "picky",
                || -> Result<(), String> { Ok(()) },
                |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                    if x == 700 {
                        return Err("seven hundred".to_string());
                    }
                    ctx.emit(x);
                    Ok(())
                },
            ))
            .batching(Batching::fixed(16));
        if ordered {
            description = description.ordered();
        }
        let error = description.run(0..2_000u64).unwrap_err();
        assert_eq!(error.user_error(), Some(&"seven hundred".to_string()));
        assert!(error.to_string().contains("picky"), "{error}");
    }
}

/// Adds up the items of each epoch and emits the sum when the epoch ends.
struct EpochSum;

impl Node for EpochSum {
    type Input = u64;
    type Output = u64;
    type Error = String;
    type State = u64;

    fn init(&self) -> Result<u64, String> {
        Ok(0)
    }

    fn process(&self, sum: &mut u64, input: u64, _ctx: &mut NodeContext<u64, String>) -> Result<(), String> {
        *sum += input;
        Ok(())
    }

    fn end_epoch(&self, sum: &mut u64, _epoch: u64, ctx: &mut NodeContext<u64, String>) -> Result<(), String> {
        ctx.emit(std::mem::take(sum));
        Ok(())
    }
}

#[test]
fn a_stage_that_works_by_epochs_keeps_its_epochs() {
    // Under an in-flight limit an epoch is an input, and this stage emits
    // one sum per epoch. Batching the function before it would make an
    // epoch a batch, so the run does not batch, and says why.
    let summed = |batching: Batching| {
        describe::<u64, String>()
            .map("pass", |x: u64| Ok(x))
            .stage(ordered_node("sum", EpochSum))
            .batching(batching)
            .ordered()
    };
    let (mut feed, outputs, run) = summed(Batching::auto()).start().unwrap();
    assert_eq!(run.batched_stages(), None);
    let why = run.not_batched().unwrap().to_string();
    assert!(why.contains("`sum`") && why.contains("epochs"), "{why}");
    let feeder = std::thread::spawn(move || {
        for x in 0..500u64 {
            feed.send(x).unwrap();
        }
    });
    assert_eq!(outputs.collect::<Vec<_>>(), (0..500u64).collect::<Vec<_>>());
    feeder.join().unwrap();
    run.finish().unwrap();

    // A fixed size is refused for the same reason.
    match summed(Batching::fixed(8)).start() {
        Err(PipefitterError::InvalidGraph { message }) => assert!(message.contains("`sum`"), "{message}"),
        _ => panic!("a fixed batch before a stage that works by epochs was not refused"),
    }
}

/// An ordered run of 4,000 inputs through a stage that does nothing and one
/// of four workers that take 1 ms each: at most 4,000 inputs a second, so at
/// most 1,000 in the quarter second the limit is sized for. Nearly all that
/// is in flight waits between the two stages. Returns the limit at the start
/// and at the end.
fn limit_behind_a_slow_last_stage(batching: Batching) -> (usize, usize) {
    let (mut feed, outputs, run) = describe::<u64, String>()
        .map("pass", |x: u64| Ok(x))
        .stage(
            inline_node(
                "slow",
                || -> Result<(), String> { Ok(()) },
                |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                    std::thread::sleep(Duration::from_millis(1));
                    ctx.emit(x);
                    Ok(())
                },
            )
            .fixed_threads(4),
        )
        .ordered()
        .batching(batching)
        .start()
        .unwrap();
    let (_, least) = run.in_flight().unwrap();
    let feeder = std::thread::spawn(move || {
        for x in 0..4_000u64 {
            feed.send(x).unwrap();
        }
    });
    assert_eq!(outputs.collect::<Vec<_>>(), (0..4_000u64).collect::<Vec<_>>());
    feeder.join().unwrap();
    let (_, limit) = run.in_flight().unwrap();
    run.finish().unwrap();
    (least, limit)
}

#[test]
fn an_ordered_run_with_a_batched_head_sizes_its_limit_in_inputs() {
    let _alone = support::alone();
    // The head takes messages of 64 and the stage after it single items: the
    // first stage's count of messages and the last stage's count of items
    // are not taken for the same unit. (With one batch size throughout, as
    // here, the inputs per message over the run and over the last stretch
    // are the same figure; a run whose size changes is where they differ,
    // and that is not tested here.)
    let (least, limit) = limit_behind_a_slow_last_stage(Batching::fixed(64));
    // A fifth over for the count's coarseness (it is read once a sample).
    assert!(limit >= least && limit <= least.max(1_200), "the limit went from {least} to {limit}");
}

#[test]
fn inputs_waiting_between_stages_are_not_taken_for_pace() {
    let _alone = support::alone();
    let (least, limit) = limit_behind_a_slow_last_stage(Batching::Off);
    assert!(limit >= least && limit <= least.max(1_200), "the limit went from {least} to {limit}");
}
