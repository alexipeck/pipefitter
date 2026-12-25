//! Profiles: what a run records, and a start seeded from one.

mod support;

use piper::{
    IntoNodeSpec, NodeContext, NodeSpec, PipelineGraphBuilder, Piper, PiperConfig, Profile,
    inline_node,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// A node that sleeps `micros` per item and emits `outputs` copies of it.
fn sleeper(name: &str, micros: u64, outputs: usize) -> NodeSpec<u64, u64, String> {
    timed_sleeper(name, micros, outputs, support::Sleeper::default())
}

/// The same, with the real length of its sleeps kept in `sleeps`.
fn timed_sleeper(name: &str, micros: u64, outputs: usize, sleeps: support::Sleeper) -> NodeSpec<u64, u64, String> {
    inline_node(
        name.to_string(),
        || -> Result<(), String> { Ok(()) },
        move |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
            if micros > 0 {
                sleeps.sleep(Duration::from_micros(micros));
            }
            for _ in 0..outputs {
                ctx.emit(x);
            }
            Ok(())
        },
    )
    .into_node_spec()
}

/// `first` (no work) -> `wait` (sleeps, two outputs per input) -> `last`.
fn chain(seed: Option<&Profile>) -> PipelineGraphBuilder<u64, String> {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.flow_scaling();
    if let Some(seed) = seed {
        builder.seed_profile(seed);
    }
    builder
}

fn start_chain(names: [&str; 3], seed: Option<&Profile>) -> Piper<u64, u64, String> {
    start_timed_chain(names, seed, support::Sleeper::default())
}

fn start_timed_chain(names: [&str; 3], seed: Option<&Profile>, sleeps: support::Sleeper) -> Piper<u64, u64, String> {
    let mut builder = chain(seed);
    let input = builder.input();
    let a = builder.add_node(input, sleeper(names[0], 0, 1));
    let b = builder.add_node(a, timed_sleeper(names[1], 1_000, 2, sleeps));
    let c = builder.add_node(b, sleeper(names[2], 0, 1));
    Piper::start(PiperConfig::default(), builder.finish(c)).unwrap()
}

/// Feeds `items`, waits for `2 * items` outputs, and returns the profile and
/// the peak worker count of the middle node before joining.
fn run_chain(names: [&str; 3], seed: Option<&Profile>, items: u64) -> (Profile, bool, u64) {
    run_timed_chain(names, seed, items, support::Sleeper::default())
}

fn run_timed_chain(
    names: [&str; 3],
    seed: Option<&Profile>,
    items: u64,
    sleeps: support::Sleeper,
) -> (Profile, bool, u64) {
    let piper = start_timed_chain(names, seed, sleeps);
    let seeded = piper.seeded();
    let (sender, receiver) = (piper.sender(), piper.receiver());
    let feeder = std::thread::spawn(move || {
        for x in 0..items {
            sender.send(x).unwrap();
        }
    });
    let mut received = 0u64;
    while received < 2 * items {
        receiver.recv().unwrap();
        received += 1;
    }
    feeder.join().unwrap();
    // One more sample, so the totals cover the last items.
    std::thread::sleep(Duration::from_millis(40));
    let profile = piper.profile();
    piper.shutdown();
    piper.join().unwrap();
    (profile, seeded, received)
}

const NAMES: [&str; 3] = ["first", "wait", "last"];

#[test]
fn a_run_records_each_node_and_link() {
    let sleeps = support::Sleeper::default();
    let (profile, seeded, received) = run_timed_chain(NAMES, None, 2_000, sleeps.clone());
    assert!(!seeded);
    assert_eq!(received, 4_000);
    assert!(profile.is_measured());
    assert_eq!(profile.nodes.len(), 3);
    assert_eq!(profile.links.len(), 4);
    let wait = profile.node("wait").unwrap();
    assert!(wait.items > 0 && wait.items <= 2_000, "{wait:?}");
    // The node sleeps a millisecond per item; by the clock it cannot be less,
    // and it is about what the sleeps really took.
    assert!(wait.service_secs >= 0.001, "{wait:?}");
    let slept = sleeps.mean_secs();
    assert!(wait.service_secs < 2.0 * slept + 0.002, "slept {slept} s an item: {wait:?}");
    // Two outputs per input on the link out of the waiting node, one elsewhere.
    let ratio = profile.links[2].outputs_per_input;
    assert!((1.8..=2.2).contains(&ratio), "{ratio}");
    let ratio = profile.links[1].outputs_per_input;
    assert!((0.9..=1.1).contains(&ratio), "{ratio}");
    #[cfg(unix)]
    {
        // Sleeping takes almost no processor time.
        assert!(wait.cpu_secs > 0.0 && wait.cpu_secs < wait.service_secs / 4.0, "{wait:?}");
    }

    // The text form reads back to the same profile, from a string and a file.
    assert_eq!(Profile::from_json(&profile.to_json()).unwrap(), profile);
    let path = std::env::temp_dir().join(format!("piper-profile-test-{}.json", std::process::id()));
    profile.save(&path).unwrap();
    assert_eq!(Profile::load(&path).unwrap(), profile);
    std::fs::remove_file(&path).unwrap();
    assert!(Profile::from_json("not a profile").is_err());
}

/// Starts the chain, feeds it flat out, and returns the waiting node's
/// workers before any item and how long after the first item it took to
/// reach `GROWN` workers (`None` if it had not within half a second).
fn early_workers(seed: Option<&Profile>) -> (bool, usize, Option<Duration>) {
    let piper = start_chain(NAMES, seed);
    let seeded = piper.seeded();
    std::thread::sleep(Duration::from_millis(30));
    let idle = piper.get_telemetry().node("wait").unwrap().active_threads;
    let (sender, receiver) = (piper.sender(), piper.receiver());
    let feeder = std::thread::spawn(move || {
        for x in 0..20_000u64 {
            if sender.send(x).is_err() {
                break;
            }
        }
    });
    let drain = std::thread::spawn(move || while receiver.recv().is_ok() {});
    let started = Instant::now();
    let mut grown = None;
    while grown.is_none() && started.elapsed() < Duration::from_millis(500) {
        if piper.get_telemetry().node("wait").unwrap().active_threads >= GROWN {
            grown = Some(started.elapsed());
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    piper.abort();
    feeder.join().unwrap();
    drain.join().unwrap();
    piper.join().unwrap();
    (seeded, idle, grown)
}

/// A worker count the waiting node needs several judged steps to reach from
/// nothing, and that the work asks for many times over.
const GROWN: usize = 40;

#[test]
fn a_seeded_node_takes_its_planned_workers_in_one_step() {
    let _alone = support::alone();
    let (profile, _, _) = run_chain(NAMES, None, 2_000);
    // With nothing to do, a seeded pipeline holds no more workers than a
    // cold one: the profile starts no thread by itself.
    let (seeded, idle, _) = early_workers(Some(&profile));
    assert!(seeded);
    assert_eq!(idle, 1, "a seeded pipeline with no input holds one worker per node");

    support::load_sensitive("a seeded node grows at once", || {
        let (_, _, cold) = early_workers(None);
        let (_, _, seeded) = early_workers(Some(&profile));
        // A cold node grows by judged steps (1, 4, 16, ..); a seeded one
        // takes what its plan asks for without them.
        support::expect(seeded.is_some() && cold.is_none_or(|cold| seeded.unwrap() < cold), || {
            format!("time to {GROWN} workers: seeded {seeded:?}, cold {cold:?}")
        })
    });
}

/// Feeds the chain `per_second` items a second for `for_millis` and returns
/// the most workers the waiting node had.
fn paced_peak(seed: Option<&Profile>, per_second: u64, for_millis: u64) -> usize {
    let piper = start_chain(NAMES, seed);
    assert_eq!(piper.seeded(), seed.is_some());
    let (sender, receiver) = (piper.sender(), piper.receiver());
    let drain = std::thread::spawn(move || while receiver.recv().is_ok() {});
    let started = Instant::now();
    let (mut sent, mut peak) = (0u64, 0usize);
    while started.elapsed() < Duration::from_millis(for_millis) {
        let due = started.elapsed().as_micros() as u64 * per_second / 1_000_000;
        while sent < due {
            sender.send(sent).unwrap();
            sent += 1;
        }
        peak = peak.max(piper.get_telemetry().node("wait").unwrap().active_threads);
        std::thread::sleep(Duration::from_millis(1));
    }
    drop(sender);
    piper.shutdown();
    drain.join().unwrap();
    piper.join().unwrap();
    peak
}

#[test]
fn a_seeded_node_takes_no_more_than_a_slow_source_needs() {
    let _alone = support::alone();
    // The profile comes from a run fed flat out, where the waiting node had
    // all the threads it could get. A source that sends a thousand items a
    // second needs a millisecond's sleep a thousand times a second: a
    // handful of workers, with or without the profile. Where a sleep takes
    // twenty milliseconds it is twenty, which a cold start does not reach in
    // the time given; so what the work needs counts beside what cold used.
    let (profile, _, _) = run_chain(NAMES, None, 2_000);
    let needed = (1_000.0 * profile.node("wait").unwrap().service_secs).ceil() as usize;
    support::load_sensitive("a seeded node is sized for the work that arrives", || {
        let cold = paced_peak(None, 1_000, 600);
        let seeded = paced_peak(Some(&profile), 1_000, 600);
        support::expect(seeded <= 2 * cold.max(4).max(needed), || {
            format!("1,000 items a second: seeded peak {seeded} workers, cold peak {cold}, needed {needed}")
        })
    });
}

/// A stage that waits on something more workers cannot speed up: at most
/// `places` calls (eight, if not said otherwise) are in flight at once, two
/// milliseconds each.
///
/// Sticky, a place that comes free is kept 3 ms for the worker that had it,
/// and a worker that has just finished is back for its place at once: the
/// same eight workers make all the calls while the others stay in their
/// first item, until one of the eight does not come back. A lock that is not
/// fair does this by itself (the standard library's on Linux).
struct Gate {
    sticky: bool,
    free: std::sync::Mutex<Vec<Option<(std::thread::ThreadId, Instant)>>>,
    freed: std::sync::Condvar,
}

impl Gate {
    fn enter(&self) {
        let me = std::thread::current().id();
        let mut free = self.free.lock().unwrap();
        loop {
            let mine = free.iter().position(|kept| kept.is_some_and(|(owner, _)| owner == me));
            let place = mine.or_else(|| {
                free.iter().position(|kept| {
                    let waited = kept.map(|(_, since)| since.elapsed());
                    !self.sticky || waited.is_none_or(|waited| waited > Duration::from_millis(3))
                })
            });
            if let Some(place) = place {
                free.swap_remove(place);
                return;
            }
            free = if self.sticky {
                drop(free);
                std::thread::sleep(Duration::from_millis(10));
                self.free.lock().unwrap()
            } else {
                self.freed.wait(free).unwrap()
            };
        }
    }

    fn leave(&self) {
        let place = Some((std::thread::current().id(), Instant::now()));
        self.free.lock().unwrap().push(place);
        self.freed.notify_one();
    }
}

fn start_gated(seed: Option<&Profile>, sticky: bool, cap: usize, places: usize) -> Piper<u64, u64, String> {
    let gate = std::sync::Arc::new(Gate {
        sticky,
        free: std::sync::Mutex::new(vec![None; places]),
        freed: std::sync::Condvar::new(),
    });
    let mut builder = chain(seed);
    let input = builder.input();
    let first = builder.add_node(input, sleeper("first", 0, 1));
    let call = builder.add_node(
        first,
        inline_node(
            "call",
            || Ok(()),
            move |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                gate.enter();
                std::thread::sleep(Duration::from_millis(2));
                gate.leave();
                ctx.emit(x);
                Ok(())
            },
        )
        .into_node_spec(),
    );
    Piper::start(PiperConfig::default().global_worker_cap(cap), builder.finish(call)).unwrap()
}

/// Worker caps the seeded runs are tried with: what machines of 10 and of 32
/// cores have by default. The more there are, the fewer of them finish an
/// item in a sample.
const CAPS: [usize; 2] = [160, 512];

/// Feeds the gated chain flat out for `for_millis` and returns its profile
/// and the workers the gated node held at the end.
fn gated_workers(cap: usize, for_millis: u64) -> (Profile, usize) {
    with_gated(None, false, cap, 8, |_| std::thread::sleep(Duration::from_millis(for_millis)))
}

/// Starts the gated chain from `seed` and waits until its gated node, having
/// had more than `most` workers, is down to that many. Where late timers made
/// the profile's items so long that `most` is near the cap, it only has to
/// stay within it for a while after its step. Workers leave as they
/// come to the end of an item, so how long it takes depends on how many calls
/// the machine makes: a second and a half from 512 workers on a quiet one.
fn shrinks_to(seed: &Profile, sticky: bool, cap: usize, most: usize) -> Result<(), String> {
    const LIMIT: Duration = Duration::from_secs(20);
    // The cap counts the other two nodes' workers as well.
    let may_exceed = most + 8 < cap;
    let mut peak = 0;
    let mut now = 0;
    with_gated(Some(seed), sticky, cap, 8, |piper| {
        let since = Instant::now();
        while since.elapsed() < LIMIT
            && (now > most || if may_exceed { peak <= most } else { since.elapsed() < Duration::from_secs(1) })
        {
            std::thread::sleep(Duration::from_millis(10));
            now = piper.get_telemetry().node("call").unwrap().active_threads;
            peak = peak.max(now);
        }
    });
    support::expect(now <= most && (peak > most || !may_exceed), || {
        format!("cap {cap}, eight calls at once: from {peak} workers to {now} in {LIMIT:?}, not to {most}")
    })
}

/// Keeps the gated chain's queue full while `body` runs: far more than the
/// gate lets through, but not without end, or the queue is gigabytes after
/// some seconds.
fn with_gated(
    seed: Option<&Profile>,
    sticky: bool,
    cap: usize,
    places: usize,
    body: impl FnOnce(&Piper<u64, u64, String>),
) -> (Profile, usize) {
    let piper = start_gated(seed, sticky, cap, places);
    assert_eq!(piper.seeded(), seed.is_some());
    let (sender, receiver) = (piper.sender(), piper.receiver());
    // The items that came out; `u64::MAX` once the run is over.
    let done = Arc::new(AtomicU64::new(0));
    let came_out = done.clone();
    let feeder = std::thread::spawn(move || {
        for x in 0u64.. {
            while x > came_out.load(Ordering::Relaxed).saturating_add(200_000) {
                std::thread::sleep(Duration::from_millis(1));
            }
            if sender.send(x).is_err() {
                break;
            }
        }
    });
    let count = done.clone();
    let drain = std::thread::spawn(move || {
        while receiver.recv().is_ok() {
            count.fetch_add(1, Ordering::Relaxed);
        }
    });
    body(&piper);
    let workers = piper.get_telemetry().node("call").unwrap().active_threads;
    let profile = piper.profile();
    piper.abort();
    drain.join().unwrap();
    done.store(u64::MAX, Ordering::Relaxed);
    feeder.join().unwrap();
    piper.join().unwrap();
    (profile, workers)
}

/// The most workers a gated node should keep when it was seeded with
/// `profile`: what the gate lets through (eight calls of two milliseconds,
/// 4,000 a second) at the profile's own time per item, and a quarter over.
/// That time includes the wait at the gate, so it is about 5 ms, for 20
/// workers, where the first run was soon down to the workers it needs, and
/// has been 12 ms where that run held 48 of them to its end.
fn gated_most(profile: &Profile) -> usize {
    let service_secs = profile.node("call").unwrap().service_secs;
    (4_000.0 * service_secs * 1.25).ceil() as usize
}

#[test]
fn a_seeded_node_gives_back_workers_that_bring_nothing() {
    let _alone = support::alone();
    // A profile holds no worker count, so the plan made from it asks for
    // every thread there is. The step is judged afterwards against the
    // profile's own time per item, and the workers that only queue for the
    // gate are given back, as they are in a run with no profile.
    for cap in CAPS {
        let (profile, _) = gated_workers(cap, 1_200);
        assert!(profile.is_measured());
        support::load_sensitive("a seeded node is judged after its step", || {
            let (_, cold) = gated_workers(cap, 1_500);
            shrinks_to(&profile, false, cap, gated_most(&profile).max(2 * cold.max(16)))
        });
    }
}

#[test]
fn workers_held_up_in_an_item_do_not_keep_a_node_from_shrinking() {
    let _alone = support::alone();
    // As above, with the workers that are asked to leave stuck behind the
    // ones that are not. The request has to go to a worker that gets to the
    // end of an item.
    for cap in CAPS {
        let (profile, _) = gated_workers(cap, 1_200);
        support::load_sensitive("a node shrinks past workers that are held up", || {
            shrinks_to(&profile, true, cap, gated_most(&profile).max(32))
        });
    }
}

#[test]
fn a_node_behind_a_limit_stays_near_it() {
    let _alone = support::alone();
    // A hundred calls at once is all there is. Planned for some spare time
    // that is 143 workers. Judged with
    // the items of a sample whose time was not counted, every step passed,
    // and the node was at the cap a second after the start.
    support::load_sensitive("a node behind a limit stays near it", || {
        let mut peak = 0;
        with_gated(None, false, 512, 100, |piper| {
            let since = Instant::now();
            while since.elapsed() < Duration::from_millis(2_500) {
                std::thread::sleep(Duration::from_millis(5));
                peak = peak.max(piper.get_telemetry().node("call").unwrap().active_threads);
            }
        });
        support::expect(peak >= 48, || format!("never grew: {peak} workers"))?;
        support::expect(peak <= 160, || format!("{peak} workers for a hundred calls at once"))
    });
}

#[test]
fn a_seeded_run_gives_every_item_once() {
    let (profile, _, _) = run_chain(NAMES, None, 1_000);
    let piper = start_chain(NAMES, Some(&profile));
    assert!(piper.seeded());
    let mut outputs = piper.run_all(0..3_000u64).unwrap();
    outputs.sort_unstable();
    let expected: Vec<u64> = (0..3_000u64).flat_map(|x| [x, x]).collect();
    assert_eq!(outputs, expected);
}

#[test]
fn a_profile_of_another_graph_is_ignored() {
    let (profile, _, _) = run_chain(NAMES, None, 500);

    // Another node name.
    let piper = start_chain(["first", "other", "last"], Some(&profile));
    assert!(!piper.seeded());
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(piper.get_telemetry().node("other").unwrap().active_threads, 1);
    piper.shutdown();
    piper.join().unwrap();

    // Another format version.
    let mut old = profile.clone();
    old.version += 1;
    let piper = start_chain(NAMES, Some(&old));
    assert!(!piper.seeded());
    piper.shutdown();
    piper.join().unwrap();

    // No measurements.
    let mut empty = profile.clone();
    for node in &mut empty.nodes {
        node.items = 0;
    }
    let piper = start_chain(NAMES, Some(&empty));
    assert!(!piper.seeded());
    piper.shutdown();
    piper.join().unwrap();

    // Outside flow scaling.
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.seed_profile(&profile);
    let input = builder.input();
    let a = builder.add_node(input, sleeper("first", 0, 1));
    let b = builder.add_node(a, sleeper("wait", 1_000, 2));
    let c = builder.add_node(b, sleeper("last", 0, 1));
    let piper = Piper::start(PiperConfig::default(), builder.finish(c)).unwrap();
    assert!(!piper.seeded());
    piper.shutdown();
    piper.join().unwrap();
}

#[test]
fn fixed_mode_records_nothing() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.fixed_mode();
    let input = builder.input();
    let out = builder.add_node(input, sleeper("only", 100, 1).fixed_threads(2));
    let piper = Piper::start(PiperConfig::default(), builder.finish(out)).unwrap();
    let (sender, receiver) = (piper.sender(), piper.receiver());
    for x in 0..200u64 {
        sender.send(x).unwrap();
    }
    for _ in 0..200 {
        receiver.recv().unwrap();
    }
    let profile = piper.profile();
    piper.shutdown();
    piper.join().unwrap();
    assert!(!profile.is_measured());
    assert_eq!(profile.nodes[0].name, "only");
}

#[test]
fn limits_hold_in_a_seeded_run() {
    let _alone = support::alone();
    let build = |seed: Option<&Profile>| {
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        builder.flow_scaling();
        if let Some(seed) = seed {
            builder.seed_profile(seed);
        }
        let input = builder.input();
        // Waiting nodes: one fixed, one capped, one free.
        let a = builder.add_node(input, sleeper("fixed", 1_000, 1).fixed_threads(12));
        let b = builder.add_node(a, sleeper("capped", 1_000, 1).scalable_threads(1, 5));
        let c = builder.add_node(b, sleeper("free", 1_000, 1));
        Piper::start(PiperConfig::default(), builder.finish(c)).unwrap()
    };
    // Feeds 3,000 items and returns the profile and the most workers each
    // node had while they ran.
    let run = |seed: Option<&Profile>| {
        let piper = build(seed);
        let seeded = piper.seeded();
        let (sender, receiver) = (piper.sender(), piper.receiver());
        let feeder = std::thread::spawn(move || {
            for x in 0..3_000u64 {
                sender.send(x).unwrap();
            }
        });
        let came_out = Arc::new(AtomicU64::new(0));
        let drain = {
            let came_out = Arc::clone(&came_out);
            std::thread::spawn(move || {
                while receiver.recv().is_ok() {
                    came_out.fetch_add(1, Ordering::Relaxed);
                }
                came_out.load(Ordering::Relaxed)
            })
        };
        // Until the outputs are there, not until the telemetry shows empty
        // links: its last sample may be from before the items were sent.
        let mut most = [0usize; 3];
        while came_out.load(Ordering::Relaxed) < 3_000 {
            let snapshot = piper.get_telemetry();
            for (slot, name) in most.iter_mut().zip(["fixed", "capped", "free"]) {
                *slot = (*slot).max(snapshot.node(name).unwrap().active_threads);
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        feeder.join().unwrap();
        std::thread::sleep(Duration::from_millis(40));
        let profile = piper.profile();
        piper.shutdown();
        assert_eq!(drain.join().unwrap(), 3_000);
        piper.join().unwrap();
        (profile, seeded, most)
    };
    let (profile, _, _) = run(None);
    for name in ["fixed", "capped", "free"] {
        assert!(profile.node(name).unwrap().items > 0, "{name} has no measurements");
    }
    let (_, seeded, [fixed, capped, free]) = run(Some(&profile));
    assert!(seeded);
    assert_eq!(fixed, 12, "a fixed node keeps its count");
    assert!((1..=5).contains(&capped), "the capped node ran {capped} workers");
    assert!(free >= 1);
}

#[test]
fn a_wrong_profile_is_corrected_while_running() {
    let _alone = support::alone();
    let (profile, _, _) = run_chain(NAMES, None, 2_000);
    // The waiting node's figures given to the last node, and the last node's
    // to the waiting node: the plan made from it wants the threads on the
    // wrong one, until the nodes' own measurements replace it.
    let mut wrong = profile.clone();
    let (wait, last) = (wrong.nodes[1].clone(), wrong.nodes[2].clone());
    wrong.nodes[1] = last;
    wrong.nodes[1].name = wait.name.clone();
    wrong.nodes[2] = wait;
    wrong.nodes[2].name = "last".to_string();

    support::load_sensitive("workers move to the node that needs them", || {
        let piper = start_chain(NAMES, Some(&wrong));
        assert!(piper.seeded());
        let (sender, receiver) = (piper.sender(), piper.receiver());
        // There is work for as long as the test looks: about 40,000 inputs
        // are kept in the pipeline until it is aborted. With a fixed number
        // the waiting node is through them in a quarter of a second, and
        // from then on the test would time how an idle pipeline shrinks.
        let received = Arc::new(AtomicU64::new(0));
        let taken = Arc::clone(&received);
        let feeder = std::thread::spawn(move || {
            for x in 0u64.. {
                while x > 40_000 + taken.load(Ordering::Relaxed) / 2 {
                    if sender.is_closed() {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
                if sender.send(x).is_err() {
                    return;
                }
            }
        });
        let drain = std::thread::spawn(move || {
            while receiver.recv().is_ok() {
                received.fetch_add(1, Ordering::Relaxed);
            }
        });
        // Within a second the waiting node has most of the threads and the
        // node that does nothing has given its surplus up.
        let started = Instant::now();
        let mut moved = None;
        while started.elapsed() < Duration::from_secs(3) {
            let snapshot = piper.get_telemetry();
            let wait = snapshot.node("wait").unwrap().active_threads;
            let last = snapshot.node("last").unwrap().active_threads;
            if wait >= 16 && last <= 4 {
                moved = Some(started.elapsed());
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        piper.abort();
        feeder.join().unwrap();
        drain.join().unwrap();
        piper.join().unwrap();
        match moved {
            Some(after) if after < Duration::from_secs(1) => Ok(()),
            Some(after) => Err(format!("workers moved only after {after:?}")),
            None => Err("workers never moved to the waiting node".to_string()),
        }
    });
}

/// What a profile is for: the node takes the workers it needs in its first
/// step, before it has finished an item to measure. A run without one cannot.
#[test]
fn a_seeded_stage_has_its_workers_before_its_first_item_ends() {
    let _alone = support::alone();
    const ITEM: Duration = Duration::from_millis(500);
    let start = |profile: Option<&Profile>| {
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        builder.flow_scaling();
        if let Some(profile) = profile {
            builder.seed_profile(profile);
        }
        let input = builder.input();
        let output = builder.add_node(input, sleeper("wait", ITEM.as_micros() as u64, 1).scalable_threads(1, 64));
        Piper::start(PiperConfig::default(), builder.finish(output)).unwrap()
    };
    let first = start(None);
    for x in 0..2 {
        first.sender().send(x).unwrap();
    }
    let since = Instant::now();
    while !first.profile().is_measured() {
        assert!(since.elapsed() < Duration::from_secs(20), "nothing was measured");
        std::thread::sleep(Duration::from_millis(5));
    }
    let profile = first.profile();
    first.abort();
    first.join().unwrap();

    support::load_sensitive("a seeded stage takes its workers at once", || {
        let workers_before_an_item = |profile: Option<&Profile>| {
            let piper = start(profile);
            for x in 0..400 {
                piper.sender().send(x).unwrap();
            }
            let mut most = 0;
            loop {
                let snapshot = piper.get_telemetry();
                let node = snapshot.node("wait").unwrap();
                if node.processed_count > 0 {
                    break;
                }
                most = most.max(node.active_threads);
                std::thread::sleep(Duration::from_millis(1));
            }
            piper.abort();
            piper.join().unwrap();
            most
        };
        let (cold, seeded) = (workers_before_an_item(None), workers_before_an_item(Some(&profile)));
        support::expect(seeded >= 32 && cold < 32, || {
            format!("before the first item ended: {seeded} workers seeded, {cold} not")
        })
    });
}
