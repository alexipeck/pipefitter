//! A stand-in backend with no GPU: each slot has a helper thread that
//! computes the job on the CPU. It exists to test the harness and to show the
//! shape of a backend; it says nothing about a GPU.
//!
//! ```bash
//! cargo run --release --example sim -- raw secs=3 rounds=8
//! cargo run --release --example sim -- pipe secs=3 rounds=8
//! ```
//!
//! It also tests the harness's checks, with an option of its own:
//! `fault=last` gets the last word of every submission wrong, and
//! `fault=stale` hands back each slot's previous results. Both must end with
//! `ok=false`.

use gpu_harness::{Backend, Out, Spec, Unit, hash, pack};
use pipefitter::device::{Device, Emit, Units};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex};

/// What a slot's helper thread works on.
struct Work {
    input: Vec<u32>,
    output: Vec<u32>,
}

struct Slot {
    work: Arc<Mutex<Work>>,
    /// Tells the helper how many words to do.
    start: Sender<usize>,
    /// Set by the helper when it has finished.
    done: Arc<AtomicBool>,
    in_flight: bool,
    /// For `fault=stale`: what this slot held one submission ago.
    previous: Vec<u32>,
}

struct Sim {
    spec: Spec,
}

impl Device for Sim {
    type In = Vec<Unit>;
    type Unit = Unit;
    type Out = Out;
    type Slot = Slot;
    type Error = String;

    fn slots(&mut self) -> Result<Vec<Slot>, String> {
        let rounds = self.spec.rounds;
        let words = self.spec.slot_words();
        let slot = |_| {
            let work = Arc::new(Mutex::new(Work { input: vec![0; words], output: vec![0; words] }));
            let done = Arc::new(AtomicBool::new(false));
            let (start, started) = channel::<usize>();
            let (theirs, flag) = (Arc::clone(&work), Arc::clone(&done));
            std::thread::spawn(move || {
                for n in started {
                    let mut work = theirs.lock().unwrap();
                    let Work { input, output } = &mut *work;
                    for (out, word) in output[..n].iter_mut().zip(&input[..n]) {
                        *out = hash(*word, rounds);
                    }
                    flag.store(true, Ordering::Release);
                }
            });
            Slot { work, start, done, in_flight: false, previous: vec![0; words] }
        };
        Ok((0..self.spec.slots).map(slot).collect())
    }

    fn capacity(&self) -> usize {
        self.spec.capacity
    }

    fn unpack(item: Vec<Unit>, units: &mut Units<'_, Unit>) {
        units.extend(item);
    }

    fn submit(&mut self, slot: &mut Slot, units: &[Unit]) -> Result<(), String> {
        let n = pack(units, &mut slot.work.lock().unwrap().input);
        slot.done.store(false, Ordering::Release);
        slot.start.send(n).map_err(|_| "the helper thread has gone".to_string())?;
        slot.in_flight = true;
        Ok(())
    }

    fn poll(&mut self, slot: &mut Slot) -> Result<bool, String> {
        Ok(!slot.in_flight || slot.done.load(Ordering::Acquire))
    }

    fn collect(&mut self, slot: &mut Slot, units: &[Unit], out: &mut Emit<'_, Out>) -> Result<(), String> {
        // One output a submission, in a buffer the pipeline hands back.
        let mut done = out.acquire();
        self.read(slot, units.len() * self.spec.words, &mut done.data)?;
        done.ids.extend(units.iter().map(|unit| unit.id));
        out.push(done);
        Ok(())
    }
}

impl Backend for Sim {
    fn read(&mut self, slot: &mut Slot, words: usize, into: &mut Vec<u32>) -> Result<(), String> {
        into.clear();
        into.extend_from_slice(&slot.work.lock().unwrap().output[..words]);
        slot.in_flight = false;
        match self.spec.option("fault") {
            Some("last") => *into.last_mut().ok_or("nothing to read")? ^= 1,
            Some("stale") => {
                let now = into.clone();
                into.copy_from_slice(&slot.previous[..words]);
                slot.previous[..words].copy_from_slice(&now);
            }
            Some(other) => return Err(format!("fault={other}: use last or stale")),
            None => {}
        }
        Ok(())
    }
}

fn main() -> std::process::ExitCode {
    gpu_harness::main("sim", |spec: &Spec| Ok(Sim { spec: spec.clone() }))
}
