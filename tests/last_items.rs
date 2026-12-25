//! What was accepted is delivered: sends that race a shutdown or an abort,
//! and epochs left open.

use pipefitter::*;
use std::result::Result;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

const PATIENCE: Duration = Duration::from_secs(20);

fn config() -> PipefitterConfig {
    PipefitterConfig {
        sample_interval: Duration::from_millis(2),
        poll_interval: Duration::from_millis(1),
        ..PipefitterConfig::default()
    }
}

fn pass(name: &str, sleep: Duration) -> NodeSpec<u64, u64, String> {
    inline_node(
        name,
        || -> Result<(), String> { Ok(()) },
        move |_: &mut (), item: u64, ctx: &mut NodeContext<u64, String>| {
            if !sleep.is_zero() {
                thread::sleep(sleep);
            }
            ctx.emit(item);
            Ok(())
        },
    )
    .into_node_spec()
}

fn count(receiver: &PipefitterReceiver<u64>) -> usize {
    let mut n = 0;
    while receiver.recv_timeout(PATIENCE).is_ok() {
        n += 1;
    }
    n
}

#[derive(Clone, Copy, Debug)]
enum Input {
    Plain,
    Bounded,
    Charged,
    Keyed,
}

struct Echo;
impl KeyedNode for Echo {
    type Input = u64;
    type Output = u64;
    type Error = String;
    type Key = u64;
    type KeyState = ();
    fn key(&self, input: &u64) -> u64 {
        *input % 8
    }
    fn start_key(&self, _: &u64) -> Result<(), String> {
        Ok(())
    }
    fn process(&self, _: &u64, _: &mut (), item: u64, ctx: &mut NodeContext<u64, String>) -> Result<KeyStep, String> {
        ctx.emit(item);
        Ok(KeyStep::Continue)
    }
    fn end_key(&self, _: u64, _: (), _: &mut NodeContext<u64, String>) -> Result<(), String> {
        Ok(())
    }
}

/// Senders go on until they are refused; the shutdown falls among their
/// sends. Every send that said `Ok` has its output.
#[test]
fn every_send_accepted_around_a_shutdown_is_processed() {
    let until = Instant::now() + Duration::from_secs(4);
    let runs = AtomicUsize::new(0);
    thread::scope(|scope| {
        for input_kind in [Input::Plain, Input::Bounded, Input::Charged, Input::Keyed] {
            let runs = &runs;
            scope.spawn(move || {
                while Instant::now() < until {
                    let mut builder = PipelineGraphBuilder::<u64, String>::new();
                    let input = builder.input();
                    match input_kind {
                        Input::Plain | Input::Keyed => {}
                        Input::Bounded => {
                            builder.bounded_link(input, 1);
                        }
                        Input::Charged => {
                            let budget = builder.budget("in", 2);
                            builder.weigh_link(input, |_: &u64| 1);
                            builder.charge_link(input, &budget);
                        }
                    }
                    let output = match input_kind {
                        Input::Keyed => builder.add_node(input, keyed_node("echo", Echo).fixed_threads(2)),
                        _ => builder.add_node(input, pass("a", Duration::ZERO).fixed_threads(2)),
                    };
                    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
                    let receiver = pipefitter.receiver();
                    let senders: Vec<_> = (0..3)
                        .map(|k| {
                            let sender = pipefitter.sender();
                            thread::spawn(move || {
                                let mut accepted = 0;
                                loop {
                                    // One of them gives up when there is no
                                    // room, the others wait.
                                    let sent = match k {
                                        0 => match sender.try_send(accepted as u64) {
                                            Ok(()) => true,
                                            Err(TrySendInputError::Full(_)) => continue,
                                            Err(TrySendInputError::Closed(_)) => false,
                                        },
                                        _ => sender.send(accepted as u64).is_ok(),
                                    };
                                    if !sent {
                                        return accepted;
                                    }
                                    accepted += 1;
                                }
                            })
                        })
                        .collect();
                    thread::sleep(Duration::from_micros(500));
                    pipefitter.shutdown();
                    let got = count(&receiver);
                    let accepted: usize = senders.into_iter().map(|t| t.join().unwrap()).sum();
                    pipefitter.join().unwrap();
                    assert_eq!(got, accepted, "{input_kind:?}");
                    runs.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
    });
    println!("{} runs", runs.into_inner());
}

/// The send waits for room in the input link's budget when `shutdown` comes.
/// Nobody may ever make that room, so it is refused, and `join` returns.
#[test]
fn a_send_waiting_for_a_budget_at_shutdown_is_refused() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let budget = builder.budget("in", 1);
    let held = budget.charge(1).unwrap();
    let input = builder.input();
    builder.weigh_link(input, |_: &u64| 1);
    builder.charge_link(input, &budget);
    let output = builder.add_node(input, pass("a", Duration::ZERO));
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    let (sender, receiver) = (pipefitter.sender(), pipefitter.receiver());
    let waits = {
        let sender = sender.clone();
        thread::spawn(move || sender.send(1))
    };
    let waits_long = thread::spawn(move || sender.send_timeout(2, Duration::MAX));
    while budget.snapshot().waiters < 2 {
        thread::sleep(Duration::from_millis(1));
    }
    let started = Instant::now();
    pipefitter.shutdown();
    assert!(waits.join().unwrap().is_err());
    assert!(matches!(waits_long.join().unwrap(), Err(TrySendInputError::Closed(2))));
    assert_eq!(count(&receiver), 0);
    pipefitter.join().unwrap();
    assert!(started.elapsed() < PATIENCE);
    drop(held);
}

/// A send that waits for room on the link has its place: the nodes empty the
/// link, and take that item too.
#[test]
fn a_send_waiting_for_the_link_at_shutdown_goes_in() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    let input = builder.input();
    builder.bounded_link(input, 1);
    let output = builder.add_node(input, pass("a", Duration::from_millis(50)).fixed_threads(1));
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    let (sender, receiver) = (pipefitter.sender(), pipefitter.receiver());
    let sends = thread::spawn(move || (0..20).take_while(|&item| sender.send(item).is_ok()).count());
    thread::sleep(Duration::from_millis(20));
    pipefitter.shutdown();
    let got = count(&receiver);
    assert_eq!(got, sends.join().unwrap());
    pipefitter.join().unwrap();
}

/// After an abort a refused input comes back, whatever kind of link it is.
#[test]
fn try_send_after_an_abort_gives_the_input_back() {
    for keyed in [true, false] {
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        let input = builder.input();
        builder.weigh_link(input, |_: &u64| 1);
        builder.byte_bounded_link(input, 100);
        let output = if keyed {
            builder.add_node(input, keyed_node("echo", Echo).fixed_threads(2))
        } else {
            builder.add_node(input, pass("a", Duration::ZERO))
        };
        let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
        let (sender, receiver) = (pipefitter.sender(), pipefitter.receiver());
        pipefitter.abort();
        while receiver.recv_timeout(PATIENCE).is_ok() {}
        // The link closes when the last thread of the pipeline lets go of it.
        // `is_closed` does not see that on a keyed link, which closes first.
        while !keyed && !sender.is_closed() {
            thread::sleep(Duration::from_millis(1));
        }
        // Not after `join`, which shuts the pipeline down: that is refused
        // before the link is looked at.
        for item in 0..1000 {
            let sent = sender.try_send(item);
            assert!(
                matches!(sent, Err(TrySendInputError::Closed(back)) if back == item),
                "keyed {keyed}, item {item}: {sent:?}"
            );
        }
        assert!(sender.send(1).is_err());
        pipefitter.join().unwrap();
    }
}

// ------------------------------------------------------------------- epochs

struct Sum;
impl Node for Sum {
    type Input = u64;
    type Output = u64;
    type Error = String;
    type State = u64;
    fn init(&self) -> Result<u64, String> {
        Ok(0)
    }
    fn process(&self, sum: &mut u64, item: u64, _: &mut NodeContext<u64, String>) -> Result<(), String> {
        *sum += item;
        Ok(())
    }
    fn end_epoch(&self, sum: &mut u64, _: u64, ctx: &mut NodeContext<u64, String>) -> Result<(), String> {
        ctx.emit(std::mem::take(sum));
        Ok(())
    }
}

/// Drains `receiver`: the items of each epoch that ended, whether it was cut
/// short, and the epochs in the order they ended.
fn epochs(receiver: &mut EpochReceiver<u64>) -> Vec<(u64, Vec<u64>, bool)> {
    let mut ended = Vec::new();
    let mut items = Vec::new();
    loop {
        match receiver.recv_timeout(PATIENCE) {
            Ok(EpochEvent::Item { value, .. }) => items.push(value),
            Ok(EpochEvent::EndOfEpoch { epoch }) => {
                ended.push((epoch, std::mem::take(&mut items), receiver.was_cut_short(epoch)));
            }
            Ok(EpochEvent::Untagged(_)) => panic!("untagged item"),
            Err(error) => {
                assert!(matches!(error, RecvOutputError::Closed), "{error:?}");
                assert!(items.is_empty(), "items outside an epoch: {items:?}");
                return ended;
            }
        }
    }
}

/// Shut down in the middle of epoch 1: its items come out all the same, and
/// the receiver can tell that it was not finished. With the sender still
/// there, and with the sender dropped before.
#[test]
fn an_epoch_open_at_shutdown_is_delivered() {
    for (dropped, workers) in [(false, 1), (false, 4), (true, 1), (true, 4)] {
        let mut builder = PipelineGraphBuilder::<u64, String>::new();
        builder.enable_epochs();
        let input = builder.input();
        let a = builder.add_node(input, pass("a", Duration::ZERO).fixed_threads(workers));
        let output = builder.add_node(a, ordered_node("sum", Sum));
        let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
        let mut sender = pipefitter.epoch_sender().unwrap();
        let mut receiver = pipefitter.epoch_receiver();
        for item in 1..=5 {
            sender.send(item).unwrap();
        }
        sender.close_epoch(0).unwrap();
        for item in 1..=100 {
            sender.send(item).unwrap();
        }
        let kept = (!dropped).then_some(sender);
        pipefitter.shutdown();
        assert_eq!(
            epochs(&mut receiver),
            [(0, vec![15], false), (1, vec![5050], true)],
            "sender dropped {dropped}, {workers} workers"
        );
        if let Some(mut sender) = kept {
            assert_eq!(sender.send(1), Err(EpochSendError::Closed));
            assert_eq!(sender.close_epoch(1), Err(EpochSendError::Closed));
        }
        pipefitter.join().unwrap();
    }
}

/// Every item whose send said `Ok` is in some epoch, wherever the shutdown
/// falls.
#[test]
fn no_epoch_item_is_lost_around_a_shutdown() {
    let until = Instant::now() + Duration::from_secs(4);
    thread::scope(|scope| {
        for sources in [1usize, 3] {
            for charged in [false, true] {
                scope.spawn(move || {
                    while Instant::now() < until {
                        let mut builder = PipelineGraphBuilder::<u64, String>::new();
                        builder.epoch_sources(sources).epoch_window(4);
                        let input = builder.input();
                        if charged {
                            let budget = builder.budget("in", 5);
                            builder.weigh_link(input, |_: &u64| 1);
                            builder.charge_link(input, &budget);
                        }
                        let a = builder.add_node(input, pass("a", Duration::ZERO).fixed_threads(3));
                        let output = builder.add_node(a, ordered_node("sum", Sum));
                        let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
                        let mut receiver = pipefitter.epoch_receiver();
                        let senders: Vec<_> = (0..sources)
                            .map(|_| {
                                let mut sender = pipefitter.epoch_sender().unwrap();
                                thread::spawn(move || {
                                    let mut sent = 0;
                                    loop {
                                        for _ in 0..7 {
                                            if sender.send(1).is_err() {
                                                return sent;
                                            }
                                            sent += 1;
                                        }
                                        let epoch = sender.current_epoch();
                                        if sender.close_epoch(epoch).is_err() {
                                            return sent;
                                        }
                                    }
                                })
                            })
                            .collect();
                        thread::sleep(Duration::from_micros(700));
                        pipefitter.shutdown();
                        let ended = epochs(&mut receiver);
                        let sent: u64 = senders.into_iter().map(|t| t.join().unwrap()).sum();
                        pipefitter.join().unwrap();
                        let sums: u64 = ended.iter().flat_map(|(_, sums, _)| sums).sum();
                        assert_eq!(sums, sent, "{sources} sources, charged {charged}: {ended:?}");
                        assert!(ended.iter().enumerate().all(|(k, (epoch, ..))| k as u64 == *epoch));
                    }
                });
            }
        }
    });
}

/// One of several sources is dropped: the epochs go on without it.
#[test]
fn a_dropped_epoch_source_does_not_hold_up_the_others() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.epoch_sources(3).epoch_window(2);
    let input = builder.input();
    let output = builder.add_node(input, pass("a", Duration::ZERO));
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    let mut stays = pipefitter.epoch_sender().unwrap();
    let mut leaves = pipefitter.epoch_sender().unwrap();
    let never_sends = pipefitter.epoch_sender().unwrap();
    let mut receiver = pipefitter.epoch_receiver();
    let source = thread::spawn(move || {
        for epoch in 0..10 {
            stays.send(epoch).unwrap();
            stays.close_epoch(epoch).unwrap();
        }
    });
    leaves.close_epoch(0).unwrap();
    leaves.send(100).unwrap();
    drop(leaves);
    drop(never_sends);
    for epoch in 0..10 {
        let (got, items) = receiver.recv_epoch().unwrap();
        assert_eq!(got, epoch);
        // Only epoch 1 has items of a source that did not finish it.
        assert_eq!(receiver.was_cut_short(epoch), epoch == 1);
        assert_eq!(items, if epoch == 1 { vec![1, 100] } else { vec![epoch] });
    }
    source.join().unwrap();
    pipefitter.join().unwrap();
}

/// Two ordered nodes read one link: each item goes to one of them. The last
/// item of the epoch keeps a worker of one busy long after the workers of
/// the other have left.
#[test]
fn an_ordered_node_waits_for_the_other_readers_of_its_link() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.enable_epochs();
    let input = builder.input();
    let output = builder.link::<u64>();
    builder.add_node_to(input, ordered_node("sum", Sum), output);
    let slow_has_one = Arc::new(AtomicUsize::new(0));
    let slow = {
        let slow_has_one = Arc::clone(&slow_has_one);
        inline_node(
            "slow",
            || -> Result<(), String> { Ok(()) },
            move |_: &mut (), item: u64, ctx: &mut NodeContext<u64, String>| {
                slow_has_one.fetch_add(1, Ordering::SeqCst);
                thread::sleep(Duration::from_millis(200));
                ctx.emit(item);
                Ok(())
            },
        )
        .into_node_spec()
        .fixed_threads(1)
    };
    builder.add_node_to(input, slow, output);
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    let mut receiver = pipefitter.epoch_receiver();
    let mut sent = 0;
    while slow_has_one.load(Ordering::SeqCst) == 0 || sent < 20 {
        sender.send(1).unwrap();
        sent += 1;
    }
    sender.close_epoch(0).unwrap();
    pipefitter.shutdown();
    let ended = epochs(&mut receiver);
    pipefitter.join().unwrap();
    assert_eq!(ended.len(), 1);
    assert_eq!(ended[0].1.iter().sum::<u64>(), sent, "{ended:?}");
}

struct Slow(Arc<AtomicUsize>);
impl Node for Slow {
    type Input = u64;
    type Output = u64;
    type Error = String;
    type State = ();
    fn init(&self) -> Result<(), String> {
        Ok(())
    }
    fn process(&self, _: &mut (), item: u64, ctx: &mut NodeContext<u64, String>) -> Result<(), String> {
        self.0.fetch_add(1, Ordering::SeqCst);
        thread::sleep(Duration::from_millis(50));
        ctx.emit(item);
        Ok(())
    }
}

#[test]
fn an_abort_stops_an_ordered_node_after_its_item() {
    let seen = Arc::new(AtomicUsize::new(0));
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.enable_epochs();
    let input = builder.input();
    let output = builder.add_node(input, ordered_node("slow", Slow(Arc::clone(&seen))));
    let pipefitter = Pipefitter::start(config(), builder.finish(output)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    for item in 0..100 {
        sender.send(item).unwrap();
    }
    sender.close_epoch(0).unwrap();
    while seen.load(Ordering::SeqCst) == 0 {
        thread::sleep(Duration::from_millis(1));
    }
    let before = seen.load(Ordering::SeqCst);
    pipefitter.abort();
    pipefitter.join().unwrap();
    let after = seen.load(Ordering::SeqCst);
    assert!(after <= before + 1, "{before} items at the abort, {after} at the end");
}
