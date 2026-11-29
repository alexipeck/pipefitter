//! What a link does beyond passing items on: weigh them, bound the bytes
//! queued, and charge a budget for items in flight.
//!
//! A link without any of this never comes here; its sends and receives take
//! the plain channel path.

use crate::budget::{self, Budget, Charge};
use crate::channel;
use crate::keyed::KeyControl;
use crate::message::Message;
use parking_lot::{Condvar, Mutex};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

pub(crate) type WeighFn = Arc<dyn Fn(&Message) -> u64 + Send + Sync>;

const GATE_POLL: Duration = Duration::from_millis(1);

/// Counts what is queued on a link and holds senders back at its bounds.
pub(crate) struct Gate {
    items: AtomicU64,
    bytes: AtomicU64,
    peak_bytes: AtomicU64,
    max_items: u64,
    max_bytes: u64,
    lock: Mutex<()>,
    room: Condvar,
    waiting: AtomicUsize,
}

impl Gate {
    pub(crate) fn new(max_items: Option<usize>, max_bytes: Option<u64>) -> Self {
        Self {
            items: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            peak_bytes: AtomicU64::new(0),
            max_items: max_items.map(|items| items as u64).unwrap_or(u64::MAX),
            max_bytes: max_bytes.unwrap_or(u64::MAX),
            lock: Mutex::new(()),
            room: Condvar::new(),
            waiting: AtomicUsize::new(0),
        }
    }

    pub(crate) fn is_bounded(&self) -> bool {
        self.max_items != u64::MAX || self.max_bytes != u64::MAX
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }

    pub(crate) fn peak_bytes(&self) -> u64 {
        self.peak_bytes.load(Ordering::Relaxed)
    }

    /// Counts the item in if the link has room. An item heavier than the
    /// whole byte bound is let in when nothing is queued.
    fn try_admit(&self, weight: u64) -> bool {
        let items = self.items.fetch_add(1, Ordering::AcqRel);
        let bytes = self.bytes.fetch_add(weight, Ordering::AcqRel);
        if items < self.max_items && (bytes == 0 || bytes.saturating_add(weight) <= self.max_bytes)
        {
            self.peak_bytes
                .fetch_max(bytes.saturating_add(weight), Ordering::Relaxed);
            true
        } else {
            self.items.fetch_sub(1, Ordering::AcqRel);
            self.bytes.fetch_sub(weight, Ordering::AcqRel);
            false
        }
    }

    /// Waits for room. Fails when `cancel` is set.
    pub(crate) fn admit(&self, weight: u64, cancel: &AtomicBool) -> Result<(), ()> {
        if self.try_admit(weight) {
            return Ok(());
        }
        let _blocked = channel::BlockedSend::start();
        loop {
            if cancel.load(Ordering::Acquire) {
                return Err(());
            }
            {
                let mut guard = self.lock.lock();
                self.waiting.fetch_add(1, Ordering::AcqRel);
                if self.try_admit(weight) {
                    self.waiting.fetch_sub(1, Ordering::AcqRel);
                    return Ok(());
                }
                self.room.wait_for(&mut guard, GATE_POLL);
                self.waiting.fetch_sub(1, Ordering::AcqRel);
            }
            if self.try_admit(weight) {
                return Ok(());
            }
        }
    }

    pub(crate) fn release(&self, weight: u64) {
        self.items.fetch_sub(1, Ordering::AcqRel);
        self.bytes.fetch_sub(weight, Ordering::AcqRel);
        if self.waiting.load(Ordering::Acquire) > 0 {
            let _guard = self.lock.lock();
            self.room.notify_all();
        }
    }
}

/// An item on a weighted link, with the weight it was admitted at and the
/// charge it holds.
struct Envelope {
    inner: Message,
    weight: u64,
    charge: Option<Charge>,
}

pub(crate) struct LinkPolicy {
    pub(crate) weigh: Option<WeighFn>,
    pub(crate) budget: Option<Budget>,
    pub(crate) gate: Gate,
    pub(crate) cancel: Arc<AtomicBool>,
}

impl LinkPolicy {
    /// Whether a send into the link can be held up.
    pub(crate) fn can_block(&self) -> bool {
        self.gate.is_bounded() || self.budget.is_some()
    }

    /// The sending side: weighs the item, charges the budget, waits for room
    /// on the link.
    pub(crate) fn seal(&self, message: Message) -> Result<Message, ()> {
        let Some(weigh) = &self.weigh else {
            self.gate.admit(0, &self.cancel)?;
            return Ok(message);
        };
        let weight = weigh(&message);
        let charge = match &self.budget {
            None => None,
            Some(budget) => {
                // A node that re-emits its input passes the charge on.
                match budget::take_forward_charge().filter(|charge| charge.is_in(budget)) {
                    Some(mut charge) => {
                        charge.resize(weight).map_err(|_| ())?;
                        Some(charge)
                    }
                    None => Some(budget.charge(weight).map_err(|_| ())?),
                }
            }
        };
        self.gate.admit(weight, &self.cancel)?;
        Ok(Message::new(Envelope {
            inner: message,
            weight,
            charge,
        }))
    }

    /// The receiving side: the item leaves the link. With `hold`, its charge
    /// is kept for the current thread until the item has been processed;
    /// otherwise it is released now.
    pub(crate) fn open(&self, message: Message, hold: bool) -> Message {
        if self.weigh.is_none() {
            if !message.is::<KeyControl>() {
                self.gate.release(0);
            }
            return message;
        }
        match message.downcast::<Envelope>() {
            Ok(envelope) => {
                self.gate.release(envelope.weight);
                if hold {
                    budget::set_input_charge(envelope.charge);
                }
                envelope.inner
            }
            Err(message) => message,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn mixed_sizes_stay_within_the_bound_by_at_most_one_item() {
        const BOUND: u64 = 64 << 20;
        let gate = Arc::new(Gate::new(None, Some(BOUND)));
        let cancel = Arc::new(AtomicBool::new(false));
        let (sender, receiver) = std::sync::mpsc::channel::<u64>();
        let sizes: Vec<u64> = (0..4000u64)
            .map(|index| match index % 7 {
                0 => 1,
                1 => 100 << 20,
                2 => 4096,
                3 => 25 << 20,
                4 => 17,
                5 => 60 << 20,
                _ => 1 << 20,
            })
            .collect();
        let largest = *sizes.iter().max().unwrap();
        let producers: Vec<_> = (0..4)
            .map(|part| {
                let gate = Arc::clone(&gate);
                let cancel = Arc::clone(&cancel);
                let sender = sender.clone();
                let sizes: Vec<u64> = sizes.iter().copied().skip(part).step_by(4).collect();
                thread::spawn(move || {
                    for size in sizes {
                        gate.admit(size, &cancel).unwrap();
                        sender.send(size).unwrap();
                    }
                })
            })
            .collect();
        drop(sender);
        let mut received = 0;
        while let Ok(size) = receiver.recv() {
            assert!(gate.bytes() <= BOUND + largest * 4);
            gate.release(size);
            received += 1;
        }
        for producer in producers {
            producer.join().unwrap();
        }
        assert_eq!(received, sizes.len());
        assert_eq!(gate.bytes(), 0);
        // Admitted bytes never passed the bound, except for one item let in
        // alone because it is larger than the bound.
        assert!(gate.peak_bytes() <= BOUND.max(largest));
        assert!(gate.peak_bytes() > BOUND / 2);
    }

    #[test]
    fn cancel_frees_a_blocked_sender() {
        let gate = Arc::new(Gate::new(Some(1), None));
        let cancel = Arc::new(AtomicBool::new(false));
        gate.admit(0, &cancel).unwrap();
        let waiter = {
            let gate = Arc::clone(&gate);
            let cancel = Arc::clone(&cancel);
            thread::spawn(move || gate.admit(0, &cancel))
        };
        thread::sleep(Duration::from_millis(20));
        cancel.store(true, Ordering::Release);
        assert!(waiter.join().unwrap().is_err());
    }
}
