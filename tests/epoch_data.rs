//! Data attached to an epoch (feature `epoch-data`).
#![cfg(feature = "epoch-data")]

use pipefitter::{
    EpochDataError, Node, NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig, inline_node,
    ordered_node,
};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

/// What one time step carries: here a gain and an offset, as a stand-in for
/// a timestamp, a sun position or a camera pose.
#[derive(Debug, PartialEq)]
struct Step {
    gain: u64,
    offset: u64,
}

/// Uses the step's parameters on every item, and an ordered node folds them
/// per epoch, also reading the step in `end_epoch`.
struct Fold;

impl Node for Fold {
    type Input = u64;
    type Output = (u64, u64);
    type Error = String;
    type State = u64;

    fn init(&self) -> Result<u64, String> {
        Ok(0)
    }

    fn process(&self, sum: &mut u64, x: u64, _: &mut NodeContext<(u64, u64), String>) -> Result<(), String> {
        *sum += x;
        Ok(())
    }

    fn end_epoch(&self, sum: &mut u64, _: u64, ctx: &mut NodeContext<(u64, u64), String>) -> Result<(), String> {
        let step = ctx.epoch_data::<Step>().ok_or("no step data in end_epoch")?;
        ctx.emit((std::mem::take(sum), step.offset));
        Ok(())
    }
}

fn pipeline(workers: usize, window: usize) -> Pipefitter<u64, (u64, u64), String> {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.enable_epochs().epoch_window(window);
    let input = builder.input();
    let scaled = builder.add_node(
        input,
        inline_node(
            "apply",
            || -> Result<(), String> { Ok(()) },
            |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                let step = ctx.epoch_data_ref::<Step>().ok_or("no step data")?;
                let (gain, offset) = (step.gain, step.offset);
                if x % 3 == 0 {
                    thread::sleep(Duration::from_micros(100));
                }
                ctx.emit(x * gain + offset);
                Ok(())
            },
        )
        .scalable_threads(workers, workers),
    );
    let folded = builder.add_node(scaled, ordered_node("fold", Fold));
    Pipefitter::start(PipefitterConfig::default(), builder.finish(folded)).unwrap()
}

fn expected(epoch: u64) -> (u64, u64) {
    let gain = epoch % 5 + 1;
    let offset = epoch * 10;
    ((0..20).map(|x| x * gain + offset).sum(), offset)
}

/// Every item of an epoch is handled with that epoch's data, at any worker
/// count, and with a window of 4 (the data slots are reused many times).
#[test]
fn every_item_sees_its_own_epochs_data() {
    for (workers, window) in [(1, 64), (8, 64), (8, 4)] {
        let pipefitter = pipeline(workers, window);
        let mut sender = pipefitter.epoch_sender().unwrap();
        let mut receiver = pipefitter.epoch_receiver();
        const EPOCHS: u64 = 300;
        let feeder = thread::spawn(move || {
            for epoch in 0..EPOCHS {
                sender
                    .set_epoch_data(Step {
                        gain: epoch % 5 + 1,
                        offset: epoch * 10,
                    })
                    .unwrap();
                for x in 0..20 {
                    sender.send(x).unwrap();
                }
                sender.close_epoch(epoch).unwrap();
            }
        });
        for epoch in 0..EPOCHS {
            let (got, values, step) = receiver.recv_epoch_with_data::<Step>().unwrap();
            assert_eq!(got, epoch);
            assert_eq!(values, vec![expected(epoch)], "{workers} workers, window {window}");
            assert_eq!(step.unwrap().offset, epoch * 10, "the receiver gets the data too");
        }
        feeder.join().unwrap();
        pipefitter.shutdown();
        pipefitter.join().unwrap();
    }
}

/// The data is held only while its epoch is in flight.
#[test]
fn data_is_released_after_its_epoch() {
    let pipefitter = pipeline(4, 8);
    let mut sender = pipefitter.epoch_sender().unwrap();
    let mut receiver = pipefitter.epoch_receiver();
    let shared: Vec<Arc<Step>> = (0..50)
        .map(|epoch| Arc::new(Step { gain: 1, offset: epoch }))
        .collect();
    for (epoch, step) in shared.iter().enumerate() {
        sender.set_epoch_data_arc(Arc::clone(step)).unwrap();
        for x in 0..20 {
            sender.send(x).unwrap();
        }
        sender.close_epoch(epoch as u64).unwrap();
        receiver.recv_epoch().unwrap();
    }
    // The last one is still held as the receiver's last epoch data.
    receiver.recv_timeout(Duration::from_millis(50)).ok();
    let held: Vec<usize> = shared.iter().map(Arc::strong_count).collect();
    assert!(held[..49].iter().all(|&n| n == 1), "{held:?}");
    assert!(held[49] <= 2);
    pipefitter.shutdown();
    pipefitter.join().unwrap();
}

#[test]
fn misuse_is_refused_and_missing_data_is_none() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.enable_epochs();
    let input = builder.input();
    let output = builder.add_node(
        input,
        inline_node(
            "probe",
            || -> Result<(), String> { Ok(()) },
            |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                // No data, or data of another type, reads as None.
                let has_step = ctx.epoch_data::<Step>().is_some();
                let has_text = ctx.epoch_data_ref::<String>().is_some();
                ctx.emit(x * 100 + u64::from(has_step) * 10 + u64::from(has_text));
                Ok(())
            },
        )
        .fixed_threads(2),
    );
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let mut sender = pipefitter.epoch_sender().unwrap();
    let mut receiver = pipefitter.epoch_receiver();

    sender.send(1).unwrap();
    assert_eq!(sender.set_epoch_data(Step { gain: 1, offset: 0 }), Err(EpochDataError::ItemsAlreadySent));
    sender.close_epoch(0).unwrap();
    assert_eq!(receiver.recv_epoch().unwrap(), (0, vec![100]));
    assert!(receiver.last_epoch_data::<Step>().is_none());

    sender.set_epoch_data(String::from("only text")).unwrap();
    assert_eq!(sender.set_epoch_data(Step { gain: 1, offset: 0 }), Err(EpochDataError::AlreadySet));
    sender.send(2).unwrap();
    sender.close_epoch(1).unwrap();
    assert_eq!(receiver.recv_epoch().unwrap(), (1, vec![201]));
    assert_eq!(receiver.last_epoch_data::<String>().as_deref().map(String::as_str), Some("only text"));

    // Untagged items have no epoch, so no data.
    pipefitter.sender().send(3).unwrap();
    pipefitter.shutdown();
    assert_eq!(
        sender.set_epoch_data(Step { gain: 1, offset: 0 }),
        Err(EpochDataError::Closed)
    );
    pipefitter.join().unwrap();
}

/// With several sources, one sets the data and the others see it.
#[test]
fn one_source_sets_data_for_all() {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    builder.epoch_sources(2);
    let input = builder.input();
    let output = builder.add_node(
        input,
        inline_node(
            "apply",
            || -> Result<(), String> { Ok(()) },
            |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
                ctx.emit(x + ctx.epoch_data::<Step>().ok_or("no data")?.offset);
                Ok(())
            },
        )
        .fixed_threads(3),
    );
    let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
    let mut a = pipefitter.epoch_sender().unwrap();
    let mut b = pipefitter.epoch_sender().unwrap();
    let mut receiver = pipefitter.epoch_receiver();
    for epoch in 0..20u64 {
        a.set_epoch_data(Step { gain: 1, offset: epoch * 1_000 }).unwrap();
        a.send(1).unwrap();
        b.send(2).unwrap();
        a.close_epoch(epoch).unwrap();
        b.close_epoch(epoch).unwrap();
        let (_, values) = receiver.recv_epoch().unwrap();
        assert_eq!(values, vec![epoch * 1_000 + 1, epoch * 1_000 + 2]);
    }
    pipefitter.shutdown();
    pipefitter.join().unwrap();
}

/// Data of epochs still in flight when the pipeline stops is dropped with
/// it, once, after an abort as after a shutdown.
#[test]
fn data_in_flight_is_dropped_when_the_pipeline_stops() {
    for abort in [false, true] {
        let pipefitter = pipeline(2, 8);
        let mut sender = pipefitter.epoch_sender().unwrap();
        let steps: Vec<Arc<Step>> = (0..6).map(|epoch| Arc::new(Step { gain: 1, offset: epoch })).collect();
        for (epoch, step) in steps.iter().enumerate() {
            sender.set_epoch_data_arc(Arc::clone(step)).unwrap();
            for x in 0..20 {
                sender.send(x).unwrap();
            }
            // The last epoch stays open.
            if epoch < 5 {
                sender.close_epoch(epoch as u64).unwrap();
            }
        }
        if abort {
            pipefitter.abort();
            pipefitter.join().unwrap();
        } else {
            pipefitter.shutdown();
            pipefitter.join().unwrap();
        }
        drop(sender);
        let held: Vec<usize> = steps.iter().map(Arc::strong_count).collect();
        assert!(held.iter().all(|&n| n == 1), "abort={abort}: {held:?}");
    }
}
