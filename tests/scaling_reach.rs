//! A node gets the workers its work asks for and its settings allow, whatever
//! its input link is, however long an item takes, and after limits were moved
//! and moved back.
//!
//! The work here waits instead of computing, so the worker counts do not
//! depend on how many cores the machine has.

mod support;

use pipefitter::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

type Res<T> = std::result::Result<T, String>;
type Node = NodeSpec<u64, u64, String>;

/// Workers here wait, so the cap that goes by the number of cores is raised:
/// with three cores it would let an anchor have six workers.
fn config() -> PipefitterConfig {
    PipefitterConfig::default().global_worker_cap(64)
}

/// What an item takes where the count of workers is checked. Long beside the
/// time a thread needs to wake up: through a link of one item the producer has
/// to wake for every item, and on a virtual machine with late timers a
/// millisecond of work would leave it, not the workers, as the bottleneck.
const WORK: Duration = Duration::from_millis(10);

/// Long enough for a slow machine; only a failure takes this long.
const LIMIT: Duration = Duration::from_secs(15);

fn wait_for(name: &str, time: Duration) -> Node {
    timed_wait(name, time, support::Sleeper::default())
}

/// As [`wait_for`]; `sleeper` counts how long the waits really were.
fn timed_wait(name: &str, time: Duration, sleeper: support::Sleeper) -> Node {
    inline_node(
        name,
        || -> Res<()> { Ok(()) },
        move |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
            if !time.is_zero() {
                sleeper.sleep(time);
            }
            ctx.emit(x);
            Ok(())
        },
    )
    .into_node_spec()
}

fn workers(pipefitter: &Pipefitter<u64, u64, String>, name: &str) -> usize {
    pipefitter.get_telemetry().node(name).map_or(0, |node| node.active_threads)
}

/// Waits until the node has `least` workers; says how far it got if not.
fn reaches(pipefitter: &Pipefitter<u64, u64, String>, name: &str, least: usize) -> Res<()> {
    let since = Instant::now();
    let mut most = 0;
    while since.elapsed() < LIMIT {
        most = most.max(workers(pipefitter, name));
        if most >= least {
            return Ok(());
        }
        thread::sleep(Duration::from_millis(5));
    }
    Err(format!("`{name}` had at most {most} workers, not {least}"))
}

/// Feeds the pipeline as fast as it takes items and discards what comes out,
/// until `check` returns.
fn while_fed(
    pipefitter: Pipefitter<u64, u64, String>,
    check: impl FnOnce(&Pipefitter<u64, u64, String>) -> Res<()>,
) -> Res<()> {
    let (sender, receiver) = (pipefitter.sender(), pipefitter.receiver());
    let reader = thread::spawn(move || while receiver.recv().is_ok() {});
    let feeder = thread::spawn(move || {
        // An unbounded input takes everything at once: enough for the check,
        // and not without end.
        for x in 0..200_000 {
            if sender.send(x).is_err() {
                break;
            }
        }
    });
    let checked = check(&pipefitter);
    pipefitter.abort();
    let joined = pipefitter.join();
    feeder.join().unwrap();
    reader.join().unwrap();
    support::joined(joined);
    checked
}

/// Behind a full link arrivals are only as fast as the node takes them, so
/// the rates alone never ask for more workers.
///
/// Fewer are asked of the link of one item: it is empty each time a worker
/// has taken from it, until the producer wakes, so how many workers it can
/// feed depends on the machine.
#[test]
fn a_node_grows_behind_a_full_link() {
    type Limit = fn(&mut PipelineGraphBuilder<u64, String>, GraphLink<u64>);
    let limits: [(&str, usize, Limit); 3] = [
        ("items", 16, |builder, link| {
            builder.bounded_link(link, 64);
        }),
        ("one item", 8, |builder, link| {
            builder.bounded_link(link, 1);
        }),
        ("bytes", 16, |builder, link| {
            builder.weigh_link(link, |_| 100);
            builder.byte_bounded_link(link, 6_400);
        }),
    ];
    for (name, least, limit) in limits {
        for anchored in [true, false] {
            support::load_sensitive("a node grows behind a full link", || {
                let mut builder = PipelineGraphBuilder::<u64, String>::new();
                let input = builder.input();
                limit(&mut builder, input);
                let work = wait_for("work", WORK);
                let output = if anchored {
                    builder.add_node(input, anchor(work.scalable_threads(1, least)))
                } else {
                    builder.add_node(input, work)
                };
                let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
                while_fed(pipefitter, |pipefitter| reaches(pipefitter, "work", least))
                    .map_err(|error| format!("bound by {name}, anchor {anchored}: {error}"))
            });
        }
    }
}

/// The node waits for its own reader, not for workers.
#[test]
fn a_node_does_not_grow_against_a_full_output() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    builder.bounded_link(input, 8);
    let middle = builder.add_node(input, anchor(wait_for("work", Duration::ZERO).scalable_threads(1, 8)));
    builder.bounded_link(middle, 8);
    let output = builder.add_node(middle, wait_for("slow", Duration::from_millis(2)).fixed_threads(1));
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    while_fed(pipefitter, |pipefitter| {
        thread::sleep(Duration::from_secs(1));
        let grown = workers(pipefitter, "work");
        support::expect(grown <= 3, || format!("{grown} workers wait for one reader"))
    })
    .unwrap();
}

/// The same where the full input holds a lot, which counts as a backlog, and
/// the reader is so slow that each worker is held up for many samples.
#[test]
fn a_node_does_not_grow_for_a_backlog_its_reader_holds_up() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    builder.bounded_link(input, 1_000);
    let middle = builder.add_node(input, wait_for("work", Duration::from_millis(5)));
    builder.bounded_link(middle, 8);
    let output = builder.add_node(middle, wait_for("slow", Duration::from_millis(50)).fixed_threads(1));
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    while_fed(pipefitter, |pipefitter| {
        let since = Instant::now();
        let mut most = 0;
        while since.elapsed() < Duration::from_secs(6) {
            most = most.max(workers(pipefitter, "work"));
            thread::sleep(Duration::from_millis(5));
        }
        support::expect(most <= 6, || format!("{most} workers wait for one reader"))
    })
    .unwrap();
}

/// A filter that passes one item in a hundred writes to a link beside an
/// external node. The filter has to get the workers its items need, though
/// next to nothing comes out of it, and the stage behind no more than it needs
/// for what does. What it needs is measured: a wait of 5 ms takes 15 on some
/// machines, and the stage then rightly has three times the workers.
#[test]
fn a_filter_beside_an_external_node_is_planned_by_what_it_passes() {
    support::load_sensitive("a filter beside an external node", || {
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        builder.flow_scaling();
        let waits = support::Sleeper::default();
        let (input, joined) = (builder.input(), builder.link::<u64>());
        let filter = inline_node(
            "filter",
            || -> Res<()> { Ok(()) },
            |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                thread::sleep(Duration::from_millis(1));
                if x % 100 == 0 {
                    ctx.emit(x);
                }
                Ok(())
            },
        )
        .into_node_spec();
        builder.add_node_to(input, filter, joined);
        let token = builder.add_external_node_to::<u64, u64>(input, "external", joined);
        let output = builder.add_node(joined, timed_wait("after", Duration::from_millis(5), waits.clone()));
        let mut pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
        // It takes twenty of the inputs a second and passes them on.
        let external = pipefitter.take_external_node(token);
        let external = thread::spawn(move || {
            while let Ok(x) = external.recv() {
                if external.send(x).is_err() {
                    break;
                }
                thread::sleep(Duration::from_millis(50));
            }
        });
        let (sender, receiver) = (pipefitter.sender(), pipefitter.receiver());
        let reader = thread::spawn(move || while receiver.recv().is_ok() {});
        for x in 0..200_000 {
            sender.send(x).unwrap();
        }
        // The first plans go by a handful of items, so the stage after the
        // filter is judged once the filter has its workers.
        thread::sleep(Duration::from_secs(1));
        let (since, waited) = (Instant::now(), waits.total());
        let (mut filters, mut after, mut looks) = (0, 0, 0);
        while since.elapsed() < Duration::from_secs(3) {
            filters = filters.max(workers(&pipefitter, "filter"));
            after += workers(&pipefitter, "after");
            looks += 1;
            thread::sleep(Duration::from_millis(5));
        }
        let after = after as f64 / looks as f64;
        let busy = (waits.total() - waited).as_secs_f64() / since.elapsed().as_secs_f64();
        pipefitter.abort();
        support::joined(pipefitter.join());
        external.join().unwrap();
        reader.join().unwrap();
        support::expect(filters >= 16 && after <= 2.0 * busy + 4.0, || {
            format!("the filter had at most {filters} workers, the stage after it {after:.1} for work for {busy:.1}")
        })
    });
}

/// One item takes seconds while the node, grown for a burst, shrinks. The
/// worker in it must not be the only one left: the others come every 50 ms and
/// take 5.
#[test]
fn a_long_item_does_not_hold_up_the_rest_while_a_node_shrinks() {
    const LONG: u64 = u64::MAX;
    support::load_sensitive("a long item while a node shrinks", || {
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        builder.flow_scaling();
        let input = builder.input();
        let node = inline_node(
            "work",
            || -> Res<()> { Ok(()) },
            |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                thread::sleep(Duration::from_millis(if x == LONG { 6_000 } else { 5 }));
                ctx.emit(x);
                Ok(())
            },
        )
        .into_node_spec();
        let output = builder.add_node(input, node);
        let pipefitter = Pipefitter::start(PipefitterConfig::default().global_worker_cap(16), builder.finish(output)).unwrap();
        let (sender, receiver) = (pipefitter.sender(), pipefitter.receiver());
        for x in 0..2_000 {
            sender.send(x).unwrap();
        }
        for _ in 0..2_000 {
            receiver.recv().unwrap();
        }
        let grown = workers(&pipefitter, "work");
        let since = Instant::now();
        sender.send(LONG).unwrap();
        let reader = thread::spawn(move || {
            let mut worst = 0;
            while let Ok(sent_at) = receiver.recv() {
                if sent_at != LONG {
                    worst = worst.max(since.elapsed().as_millis() as u64 - sent_at);
                }
            }
            worst
        });
        for _ in 0..110 {
            sender.send(since.elapsed().as_millis() as u64).unwrap();
            thread::sleep(Duration::from_millis(50));
        }
        let left = workers(&pipefitter, "work");
        pipefitter.shutdown();
        support::joined(pipefitter.join());
        let worst = reader.join().unwrap();
        support::expect(grown >= 8 && left <= 4, || format!("grown to {grown}, then {left} left"))?;
        support::expect(worst < 500, || format!("an item of 5 ms came out after {worst} ms"))
    });
}

/// The same where a limit takes the workers away: the one that stays is not
/// the one in the long item.
#[cfg(feature = "control")]
#[test]
fn a_limit_leaves_a_worker_that_is_free() {
    const LONG: u64 = u64::MAX;
    support::load_sensitive("a limit leaves a worker that is free", || {
        for _ in 0..4 {
            let in_long = Arc::new(AtomicBool::new(false));
            let done = Arc::new(AtomicU64::new(0));
            let (in_long_too, done_too) = (Arc::clone(&in_long), Arc::clone(&done));
            let mut builder = PipelineGraphBuilder::<u64, String>::new();
            builder.flow_scaling();
            let input = builder.input();
            let node = inline_node(
                "work",
                || -> Res<()> { Ok(()) },
                move |_: &mut (), x: u64, _: &mut NodeContext<u64, String>| {
                    in_long_too.fetch_or(x == LONG, Ordering::Relaxed);
                    thread::sleep(Duration::from_millis(if x == LONG { 2_000 } else { 1 }));
                    done_too.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                },
            )
            .into_node_spec();
            let output = builder.add_node(input, node);
            let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
            pipefitter.control().set_worker_limits("work", 8, 8).unwrap();
            let sender = pipefitter.sender();
            support::expect(reaches(&pipefitter, "work", 8).is_ok(), || "never had 8 workers".into())?;
            sender.send(LONG).unwrap();
            (0..20_000).for_each(|x| sender.send(x).unwrap());
            while !in_long.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(1));
            }
            thread::sleep(Duration::from_millis(150));
            pipefitter.control().set_worker_limits("work", 1, 1).unwrap();
            thread::sleep(Duration::from_millis(250));
            let before = done.load(Ordering::Relaxed);
            thread::sleep(Duration::from_millis(500));
            let finished = done.load(Ordering::Relaxed) - before;
            pipefitter.abort();
            let _ = pipefitter.join();
            support::expect(finished > 0, || "nothing was done until the long item was".into())?;
        }
        Ok(())
    });
}

#[cfg(feature = "flowline")]
#[test]
fn an_anchor_grows_behind_a_flowline_link() {
    support::load_sensitive("an anchor grows behind a flowline link", || {
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        let input = builder.input();
        let middle = builder.add_node(input, wait_for("pass", Duration::ZERO).fixed_threads(1));
        builder.flowline_link(middle, FlowlineLinkConfig::default());
        let work = wait_for("work", WORK).scalable_threads(1, 8);
        let output = builder.add_node(middle, anchor(work));
        let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
        while_fed(pipefitter, |pipefitter| reaches(pipefitter, "work", 8))
    });
}

/// Each item takes many samples of the scaler. The time measured for it has
/// to be all of it, or more workers never look worth having: the stage then
/// stops growing, or gives workers up, with work still queued for all.
#[test]
fn flow_scaling_grows_a_stage_with_long_items() {
    const ITEMS: u64 = 400;
    const MOST: usize = 64;
    support::load_sensitive("flow scaling grows a stage with long items", || {
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        builder.flow_scaling();
        let input = builder.input();
        let work = wait_for("work", Duration::from_millis(400)).scalable_threads(1, MOST);
        let output = builder.add_node(input, work);
        let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
        for x in 0..ITEMS {
            pipefitter.sender().send(x).unwrap();
        }
        let since = Instant::now();
        let mut most = 0;
        let checked = loop {
            let snapshot = pipefitter.get_telemetry();
            let node = snapshot.node("work").unwrap();
            if snapshot.links[node.input_link].len <= MOST && node.processed_count > 0 {
                break Ok(());
            }
            if node.active_threads < most {
                break Err(format!("back from {most} workers to {}", node.active_threads));
            }
            most = node.active_threads;
            if since.elapsed() > LIMIT {
                break Err(format!("{most} workers, {} items done", node.processed_count));
            }
            thread::sleep(Duration::from_millis(5));
        };
        pipefitter.abort();
        pipefitter.join().unwrap();
        checked?;
        support::expect(most >= 32, || format!("no more than {most} workers"))
    });
}

/// One item in five waits a hundred milliseconds and the rest take next to
/// nothing, as with a cache in front of something slow. At 1,000 items a
/// second that keeps twenty workers waiting. Planned as a stage that computes,
/// which the few that wait were once left out to find, it got a worker more
/// now and then while the queue grew.
#[test]
fn a_stage_of_which_few_items_wait_keeps_up() {
    support::load_sensitive("a stage of which few items wait keeps up", || {
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        builder.flow_scaling();
        let input = builder.input();
        let node = inline_node(
            "cached",
            || -> Res<()> { Ok(()) },
            |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                // At random, so that no worker and no sample gets only the one kind.
                if (x.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) % 5 == 0 {
                    thread::sleep(Duration::from_millis(100));
                } else {
                    let since = Instant::now();
                    while since.elapsed() < Duration::from_micros(100) {
                        std::hint::spin_loop();
                    }
                }
                ctx.emit(x);
                Ok(())
            },
        )
        .into_node_spec();
        let out = builder.add_node(input, node);
        let pipefitter = Pipefitter::start(config(), builder.finish(out)).unwrap();
        let (sender, receiver) = (pipefitter.sender(), pipefitter.receiver());
        let reader = thread::spawn(move || while receiver.recv().is_ok() {});
        let since = Instant::now();
        let (mut sent, mut most, mut queued) = (0, 0, usize::MAX);
        while since.elapsed() < Duration::from_secs(3) {
            while sent < since.elapsed().as_millis() as u64 {
                sender.send(sent).unwrap();
                sent += 1;
            }
            let telemetry = pipefitter.get_telemetry();
            most = most.max(telemetry.node("cached").unwrap().active_threads);
            if since.elapsed() > Duration::from_millis(1_500) {
                queued = queued.min(telemetry.links[0].len);
            }
            thread::sleep(Duration::from_millis(2));
        }
        pipefitter.abort();
        reader.join().unwrap();
        support::joined(pipefitter.join());
        support::expect(most >= 20 && queued <= 100, || {
            format!("at most {most} workers, never fewer than {queued} items queued")
        })
    });
}

/// Bursts and pauses keep a node of many workers growing and shrinking. The
/// scaler sorted its workers by what they were doing while they went on doing
/// it, which panicked and ended the supervisor: nothing was scaled from then
/// on, and only `join` said so.
#[test]
fn the_scaler_outlives_bursts_and_pauses() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.flow_scaling();
    let input = builder.input();
    let out = builder.add_node(input, wait_for("work", Duration::from_micros(300)));
    let config = PipefitterConfig::default().global_worker_cap(128);
    let pipefitter = Pipefitter::start(config, builder.finish(out)).unwrap();
    let (sender, receiver) = (pipefitter.sender(), pipefitter.receiver());
    let received = Arc::new(AtomicU64::new(0));
    let reader = {
        let received = Arc::clone(&received);
        thread::spawn(move || {
            while receiver.recv().is_ok() {
                received.fetch_add(1, Ordering::Relaxed);
            }
        })
    };
    let since = Instant::now();
    let mut sent = 0;
    while since.elapsed() < Duration::from_secs(8) {
        let burst = since.elapsed().as_millis() % 1_500 < 400;
        // A slow machine falls behind: no more than this may wait.
        if sent - received.load(Ordering::Relaxed) < 100_000 {
            for _ in 0..if burst { 200 } else { 12 } {
                sender.send(sent).unwrap();
                sent += 1;
            }
        }
        thread::sleep(Duration::from_millis(1));
    }
    pipefitter.shutdown();
    support::joined(pipefitter.join());
    reader.join().unwrap();
    assert_eq!(received.load(Ordering::Relaxed), sent);
}

/// A stage that turns one input into very many outputs says nothing about how
/// many until the input is finished. The next stage has to grow for what
/// arrives meanwhile.
#[test]
fn a_node_grows_while_its_producer_is_in_a_long_item() {
    let stop = Arc::new(AtomicBool::new(false));
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.flow_scaling();
    let input = builder.input();
    let stopped = Arc::clone(&stop);
    let files = inline_node(
        "files",
        || -> Res<()> { Ok(()) },
        move |_: &mut (), _: u64, ctx: &mut NodeContext<u64, String>| {
            while !stopped.load(Ordering::Relaxed) {
                for record in 0..10 {
                    ctx.emit(record);
                }
                thread::sleep(Duration::from_millis(1));
            }
            Ok(())
        },
    )
    .into_node_spec()
    .fixed_threads(4);
    let records = builder.add_node(input, files);
    builder.bounded_link(records, 256);
    let out = builder.add_node(records, wait_for("records", Duration::from_millis(1)));
    let pipefitter = Pipefitter::start(config(), builder.finish(out)).unwrap();
    // The files must end before the pipeline can.
    let grown = |pipefitter: &Pipefitter<u64, u64, String>| {
        let reached = reaches(pipefitter, "records", 16);
        stop.store(true, Ordering::Relaxed);
        reached
    };
    while_fed(pipefitter, grown).unwrap();
}

/// Until a node has finished an item nothing is known of its rate. It grows
/// all the same when its workers stay in their first items and more wait.
#[test]
fn a_node_grows_before_its_first_item_is_done() {
    let stop = Arc::new(AtomicBool::new(false));
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.flow_scaling();
    let input = builder.input();
    let stopped = Arc::clone(&stop);
    let node = inline_node(
        "long",
        || -> Res<()> { Ok(()) },
        move |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
            while !stopped.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(1));
            }
            ctx.emit(x);
            Ok(())
        },
    )
    .into_node_spec();
    let out = builder.add_node(input, node);
    let pipefitter = Pipefitter::start(config(), builder.finish(out)).unwrap();
    let grown = |pipefitter: &Pipefitter<u64, u64, String>| {
        let reached = reaches(pipefitter, "long", 2);
        stop.store(true, Ordering::Relaxed);
        reached
    };
    while_fed(pipefitter, grown).unwrap();
}

/// The time an item takes is that of the work alone: not of the wait for the
/// next item, nor of the wait for room in the output.
#[test]
fn time_per_item_leaves_out_the_waits() {
    support::load_sensitive("time per item leaves out the waits", || {
        let [held_up, slow_one, idle] = [(); 3].map(|()| support::Sleeper::default());
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        builder.flow_scaling();
        let input = builder.input();
        let middle = builder.add_node(
            input,
            timed_wait("held up", Duration::from_millis(1), held_up.clone()).fixed_threads(2),
        );
        builder.bounded_link(middle, 1);
        let slow = builder.add_node(
            middle,
            timed_wait("slow", Duration::from_millis(60), slow_one.clone()).fixed_threads(1),
        );
        let output = builder.add_node(
            slow,
            timed_wait("idle", Duration::from_millis(1), idle.clone()).fixed_threads(2),
        );
        let settings = config().sample_interval(Duration::from_millis(5));
        let pipefitter = Pipefitter::start(settings, builder.finish(output)).unwrap();
        for x in 0..40 {
            pipefitter.sender().send(x).unwrap();
        }
        thread::sleep(Duration::from_secs(2));
        let profile = pipefitter.profile();
        pipefitter.abort();
        pipefitter.join().unwrap();
        // Both workers of `held up` and of `idle` wait for the one of `slow`,
        // so with the waits in it an item of theirs would take two of its
        // items. Half of that is the limit: how late a thread wakes after a
        // wait is counted as its work, and depends on the machine.
        let one_slow = slow_one.mean_secs();
        for (name, sleeper, most) in
            [("held up", held_up, one_slow), ("slow", slow_one, one_slow * 1.5), ("idle", idle, one_slow)]
        {
            let secs = profile.node(name).unwrap().service_secs;
            let slept = sleeper.mean_secs();
            support::expect((slept * 0.7..most).contains(&secs), || {
                format!("`{name}`: {secs} s per item, of which it slept {slept} s; at most {most} s")
            })?;
        }
        Ok(())
    });
}

#[cfg(feature = "control")]
mod limits {
    use super::*;

    fn start(flow: bool, work: Node) -> Pipefitter<u64, u64, String> {
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        if flow {
            builder.flow_scaling();
        }
        let input = builder.input();
        let output = builder.add_node(input, work);
        let settings = config().sample_interval(Duration::from_millis(2));
        Pipefitter::start(settings, builder.finish(output)).unwrap()
    }

    fn settles_at(pipefitter: &Pipefitter<u64, u64, String>, count: usize) {
        let since = Instant::now();
        while workers(pipefitter, "work") != count {
            assert!(since.elapsed() < LIMIT, "{} workers, not {count}", workers(pipefitter, "work"));
            thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn a_fixed_node_gets_its_workers_back() {
        for flow in [false, true] {
            let pipefitter = start(flow, wait_for("work", Duration::ZERO).fixed_threads(8));
            let control = pipefitter.control();
            settles_at(&pipefitter, 8);
            control.set_global_worker_cap(2).unwrap();
            settles_at(&pipefitter, 2);
            control.set_global_worker_cap(64).unwrap();
            settles_at(&pipefitter, 8);
            control.set_worker_limits("work", 1, 3).unwrap();
            settles_at(&pipefitter, 3);
            control.clear_worker_limits("work").unwrap();
            settles_at(&pipefitter, 8);
            pipefitter.shutdown();
            pipefitter.join().unwrap();
        }
    }

    #[test]
    fn a_minimum_holds_on_an_idle_anchor() {
        let work = wait_for("work", Duration::ZERO).scalable_threads(1, 8);
        let pipefitter = start(false, anchor(work));
        pipefitter.control().set_worker_limits("work", 4, 6).unwrap();
        settles_at(&pipefitter, 4);
        let until = Instant::now() + Duration::from_secs(2);
        while Instant::now() < until {
            assert_eq!(workers(&pipefitter, "work"), 4);
            thread::sleep(Duration::from_millis(1));
        }
        pipefitter.shutdown();
        pipefitter.join().unwrap();
    }

    #[test]
    fn limits_replace_a_nodes_own_maximum() {
        for flow in [false, true] {
            support::load_sensitive("limits replace the node's maximum", || {
                let work = wait_for("work", WORK).scalable_threads(1, 2);
                let pipefitter = start(flow, anchor(work));
                while_fed(pipefitter, |pipefitter| {
                    reaches(pipefitter, "work", 2)?;
                    pipefitter.control().set_worker_limits("work", 1, 6).unwrap();
                    reaches(pipefitter, "work", 6)
                })
                .map_err(|error| format!("flow scaling {flow}: {error}"))
            });
        }
    }
}
