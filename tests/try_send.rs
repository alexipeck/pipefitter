//! `PiperSender::try_send` and `send_timeout`: a source that must not stall.

use piper::{
    Budget, NodeContext, PipelineGraphBuilder, Piper, PiperConfig, TrySendInputError, inline_node,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

/// A one-node pipeline whose node holds every item until `open` is set.
fn held_pipeline<T: Send + Clone + 'static>(
    bound: impl FnOnce(&mut PipelineGraphBuilder<T, String>),
    open: Arc<AtomicBool>,
) -> Piper<T, T, String> {
    let mut builder = PipelineGraphBuilder::<T, String>::new();
    bound(&mut builder);
    let input = builder.input();
    let hold = inline_node(
        "hold",
        || -> Result<(), String> { Ok(()) },
        move |_: &mut (), item: T, ctx: &mut NodeContext<T, String>| {
            while !open.load(Ordering::Acquire) && !ctx.is_aborting() {
                thread::sleep(Duration::from_millis(1));
            }
            ctx.emit(item);
            Ok(())
        },
    )
    .fixed_threads(1);
    let output = builder.add_node(input, hold);
    Piper::start(PiperConfig::default(), builder.finish(output)).unwrap()
}

/// Fills the input with `try_send` until it refuses; returns how many went in.
fn fill<T: Clone + PartialEq + std::fmt::Debug + Send + 'static>(
    piper: &Piper<T, T, String>,
    item: impl Fn(u64) -> T,
) -> u64 {
    let sender = piper.sender();
    for i in 0..1_000 {
        match sender.try_send(item(i)) {
            Ok(()) => {}
            Err(TrySendInputError::Full(back)) => {
                assert_eq!(back, item(i), "the refused input comes back unchanged");
                return i;
            }
            Err(other) => panic!("unexpected {other:?}"),
        }
        // Let the worker take its first item, so the count is stable.
        if i == 0 {
            thread::sleep(Duration::from_millis(30));
        }
    }
    panic!("a bounded input never refused");
}

fn drain_and_join<T: Send + 'static>(piper: Piper<T, T, String>, open: &AtomicBool, sent: u64) {
    open.store(true, Ordering::Release);
    let receiver = piper.receiver();
    for _ in 0..sent {
        receiver.recv_timeout(Duration::from_secs(5)).unwrap();
    }
    piper.shutdown();
    piper.join().unwrap();
}

#[test]
fn bounded_input_refuses_when_full_and_gives_the_item_back() {
    let open = Arc::new(AtomicBool::new(false));
    let piper = held_pipeline::<u64>(
        |b| {
            let input = b.input();
            b.bounded_link(input, 4);
        },
        Arc::clone(&open),
    );
    let accepted = fill(&piper, |i| i);
    // 4 queued plus the one the worker holds.
    assert_eq!(accepted, 5);

    let sender = piper.sender();
    let started = Instant::now();
    let refused = sender.send_timeout(99, Duration::from_millis(60));
    assert_eq!(refused, Err(TrySendInputError::Full(99)));
    assert!(started.elapsed() >= Duration::from_millis(55));

    // Room appears while send_timeout waits: it goes in.
    let opener = {
        let open = Arc::clone(&open);
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(30));
            open.store(true, Ordering::Release);
        })
    };
    sender
        .send_timeout(100, Duration::from_secs(5))
        .expect("room appears before the timeout");
    opener.join().unwrap();

    let receiver = piper.receiver();
    let mut got: Vec<u64> = (0..accepted + 1)
        .map(|_| receiver.recv_timeout(Duration::from_secs(5)).unwrap())
        .collect();
    got.sort();
    assert_eq!(got, vec![0, 1, 2, 3, 4, 100]);

    piper.shutdown();
    assert_eq!(sender.try_send(7), Err(TrySendInputError::Closed(7)));
    assert_eq!(
        sender.send_timeout(8, Duration::from_millis(10)),
        Err(TrySendInputError::Closed(8))
    );
    piper.join().unwrap();
}

#[test]
fn byte_bounded_input_refuses_by_bytes() {
    let open = Arc::new(AtomicBool::new(false));
    let piper = held_pipeline::<Vec<u8>>(
        |b| {
            let input = b.input();
            b.weigh_link(input.clone(), |v: &Vec<u8>| v.len() as u64);
            b.byte_bounded_link(input, 10_000);
        },
        Arc::clone(&open),
    );
    // 4 KB items: two fit in 10 KB while the worker holds a third.
    let accepted = fill(&piper, |i| vec![i as u8; 4_000]);
    assert_eq!(accepted, 3);
    drain_and_join(piper, &open, accepted);
}

#[test]
fn budget_charged_input_refuses_when_the_budget_is_full() {
    let open = Arc::new(AtomicBool::new(false));
    let budget = Budget::new("input", 10_000);
    let piper = held_pipeline::<Vec<u8>>(
        |b| {
            let input = b.input();
            b.weigh_link(input.clone(), |v: &Vec<u8>| v.len() as u64);
            b.charge_link(input, &budget);
            b.track_budget(&budget);
        },
        Arc::clone(&open),
    );
    // The charge is held until the node has processed the item, so the
    // held item counts too: two 4 KB items fit in 10 KB.
    let accepted = fill(&piper, |i| vec![i as u8; 4_000]);
    assert_eq!(accepted, 2);
    assert!(budget.charged() <= 10_000);
    drain_and_join(piper, &open, accepted);
    assert_eq!(budget.charged(), 0, "a refused send holds no charge");
}

#[test]
fn unbounded_input_never_refuses() {
    let open = Arc::new(AtomicBool::new(true));
    let piper = held_pipeline::<u64>(|_| {}, open);
    let sender = piper.sender();
    for i in 0..10_000 {
        sender.try_send(i).unwrap();
    }
    assert_eq!(piper.run_all(std::iter::empty()).unwrap().len(), 10_000);
}

/// What `try_send` is for: a source with a fixed rate (a sensor) feeding a
/// stage that cannot keep up. With `send` the source falls behind its
/// schedule; with `try_send` it keeps it and drops what does not fit.
#[test]
fn a_fixed_rate_source_keeps_its_schedule() {
    const READINGS: u64 = 400; // at 1 per ms: 0.4 s of schedule
    fn run(non_blocking: bool) -> (Duration, u64, u64) {
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        let input = builder.input();
        builder.bounded_link(input.clone(), 8);
        let slow = inline_node(
            "slow",
            || -> Result<(), String> { Ok(()) },
            |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                thread::sleep(Duration::from_micros(2_500));
                ctx.emit(x);
                Ok(())
            },
        )
        .fixed_threads(1);
        let output = builder.add_node(input, slow);
        let piper = Piper::start(PiperConfig::default(), builder.finish(output)).unwrap();
        let receiver = piper.receiver();
        let collector = thread::spawn(move || {
            let mut n = 0u64;
            while receiver.recv().is_ok() {
                n += 1;
            }
            n
        });
        let sender = piper.sender();
        let started = Instant::now();
        let mut dropped = 0;
        for i in 0..READINGS {
            let due = started + Duration::from_millis(i);
            if let Some(wait) = due.checked_duration_since(Instant::now()) {
                thread::sleep(wait);
            }
            if non_blocking {
                if sender.try_send(i).is_err() {
                    dropped += 1;
                }
            } else {
                sender.send(i).unwrap();
            }
        }
        let source_time = started.elapsed();
        piper.shutdown();
        piper.join().unwrap();
        (source_time, dropped, collector.join().unwrap())
    }

    let (blocking_time, _, blocking_out) = run(false);
    let (try_time, dropped, try_out) = run(true);
    println!(
        "send: source took {blocking_time:?}, {blocking_out} out; \
         try_send: source took {try_time:?}, {dropped} dropped, {try_out} out"
    );
    // The stage handles 400 per second against 1,000 arriving: blocking
    // makes the source take ~1 s, try_send keeps it near 0.4 s.
    assert!(blocking_time > Duration::from_millis(800));
    assert!(try_time < Duration::from_millis(600));
    assert_eq!(blocking_out, READINGS);
    assert_eq!(try_out + dropped, READINGS);
    assert!(dropped > READINGS / 4);
}
