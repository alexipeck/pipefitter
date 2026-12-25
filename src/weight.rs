//! What a link does beyond passing items on: weigh them, bound the bytes
//! queued, and charge a budget for items in flight.
//!
//! A link without any of this never comes here; its sends and receives take
//! the plain channel path.

use crate::budget::{self, Budget, BudgetError, Charge};
use crate::channel;
use crate::keyed::KeyControl;
use crate::message::Message;
use parking_lot::{Condvar, Mutex};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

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

    /// How near the bounds are, 1 at one of them; 0 without any.
    pub(crate) fn fill(&self) -> f64 {
        if !self.is_bounded() {
            return 0.0;
        }
        if self.waiting.load(Ordering::Relaxed) > 0 {
            return 1.0;
        }
        let items = self.items.load(Ordering::Relaxed) as f64 / self.max_items.max(1) as f64;
        let bytes = self.bytes() as f64 / self.max_bytes.max(1) as f64;
        items.max(bytes)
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

    /// Like `admit`, but gives up at `deadline` (`Ok(false)`); a deadline in
    /// the past makes this a single try.
    pub(crate) fn admit_until(
        &self,
        weight: u64,
        cancel: &AtomicBool,
        deadline: Instant,
    ) -> Result<bool, ()> {
        if self.try_admit(weight) {
            return Ok(true);
        }
        loop {
            if cancel.load(Ordering::Acquire) {
                return Err(());
            }
            let now = Instant::now();
            if now >= deadline {
                return Ok(false);
            }
            {
                let mut guard = self.lock.lock();
                self.waiting.fetch_add(1, Ordering::AcqRel);
                if self.try_admit(weight) {
                    self.waiting.fetch_sub(1, Ordering::AcqRel);
                    return Ok(true);
                }
                self.room.wait_for(&mut guard, GATE_POLL.min(deadline - now));
                self.waiting.fetch_sub(1, Ordering::AcqRel);
            }
            if self.try_admit(weight) {
                return Ok(true);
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

/// How many recent weights a charged link remembers to size the charge a
/// producer takes before it makes an item.
const RECENT_WEIGHTS: usize = 16;

pub(crate) struct LinkPolicy {
    pub(crate) weigh: Option<WeighFn>,
    pub(crate) budget: Option<Budget>,
    pub(crate) gate: Gate,
    /// The pipeline's abort flag: waits end when it is set.
    pub(crate) cancel: Arc<AtomicBool>,
    /// On the pipeline's input link, the shutdown flag. A send that waits for
    /// room in a budget then ends with an error: nothing says that there will
    /// be room again, and the shutdown would wait for it.
    pub(crate) stop: Option<Arc<AtomicBool>>,
    /// On the links nodes write to: where a cancelled budget is reported.
    /// The item that waited is lost, so the run has failed.
    pub(crate) on_cancelled: Option<Box<dyn Fn(&str) + Send + Sync>>,
    /// The last weights sent, `u64::MAX` where none yet.
    pub(crate) recent: RecentWeights,
    /// Who may make an item before any has been weighed.
    pub(crate) first: FirstTurns,
}

/// How many items in a row may be processed one worker at a time, with no
/// weight recorded, before the workers stop taking turns. A node that emits
/// nothing for its first items would otherwise run on one worker for good.
const FIRST_TURNS: u32 = 4;

/// Before a charged link has weighed anything, a worker cannot pay ahead for
/// the item it is about to make. Workers that start together (fixed mode)
/// would each make one unpaid item, and those finished after the others have
/// filled the budget would sit on top of it. So until a weight is known they
/// take turns: one makes an item, the rest wait for its weight.
#[derive(Default)]
pub(crate) struct FirstTurns {
    state: Mutex<FirstTurnsState>,
    ended: Condvar,
}

#[derive(Default)]
struct FirstTurnsState {
    taken: bool,
    /// Turns that ended with no weight recorded.
    fruitless: u32,
}

/// Held by the worker whose turn it is; dropped when its `process` returns.
pub(crate) struct FirstTurn<'a> {
    policy: &'a LinkPolicy,
}

impl Drop for FirstTurn<'_> {
    fn drop(&mut self) {
        let mut state = self.policy.first.state.lock();
        state.taken = false;
        if self.policy.recent.least().is_none() {
            state.fruitless += 1;
        }
        self.policy.first.ended.notify_all();
    }
}

pub(crate) struct RecentWeights {
    slots: [AtomicU64; RECENT_WEIGHTS],
    next: AtomicUsize,
}

impl Default for RecentWeights {
    fn default() -> Self {
        Self {
            slots: std::array::from_fn(|_| AtomicU64::new(u64::MAX)),
            next: AtomicUsize::new(0),
        }
    }
}

impl RecentWeights {
    fn record(&self, weight: u64) {
        let slot = self.next.fetch_add(1, Ordering::Relaxed) % RECENT_WEIGHTS;
        self.slots[slot].store(weight, Ordering::Relaxed);
    }

    /// The smallest recent weight, if any was recorded.
    fn least(&self) -> Option<u64> {
        let least = self
            .slots
            .iter()
            .map(|slot| slot.load(Ordering::Relaxed))
            .min()
            .unwrap_or(u64::MAX);
        (least != u64::MAX).then_some(least)
    }
}

impl LinkPolicy {
    /// Whether the link charges a budget for what it carries.
    pub(crate) fn charges(&self) -> bool {
        self.weigh.is_some() && self.budget.is_some()
    }

    /// The producing side, before `process`: charges the smallest weight seen
    /// on the link lately, so the item is paid for before it is made rather
    /// than while it waits to be emitted. The next `emit` takes the charge
    /// over and resizes it to the item's weight; what is left is released
    /// when `process` returns.
    ///
    /// Before anything has been weighed there is nothing to charge. Workers
    /// then take turns ([`FirstTurns`]): the caller either gets the turn,
    /// which it holds until `process` returns, or waits for the weight of the
    /// item another worker is making.
    ///
    /// It waits for room only when the item being processed holds no charge
    /// in the same budget tree. One that does may be passed on
    /// (`forward_input_charge`) or be all the room there is, and waiting for
    /// a second charge then could wait forever; it only takes room that is
    /// free now, and otherwise `emit` charges as before.
    pub(crate) fn precharge(&self) -> Result<Option<FirstTurn<'_>>, ()> {
        let Some(budget) = &self.budget else {
            return Ok(None);
        };
        let holds_charge = budget::input_charge_in_tree_of(budget);
        let least = match self.recent.least() {
            Some(least) => least,
            // An item that holds a charge in the same tree must not wait
            // here either: its turn may never come while it holds the room.
            None if holds_charge => return Ok(None),
            None => match self.first_turn()? {
                Ok(least) => least,
                Err(turn) => return Ok(turn),
            },
        };
        if least == 0 {
            return Ok(None);
        }
        let charge = if holds_charge {
            budget.try_charge(least)
        } else {
            let charge = budget.charge_ahead(least, &[&self.cancel]);
            Some(charge.map_err(|_| self.wait_cancelled(budget))?)
        };
        budget::set_forward_charge(charge);
        Ok(None)
    }

    /// A wait for `budget` ended without a charge. Told apart here: the
    /// pipeline is aborting (nothing to say), or the budget itself was
    /// cancelled under a running pipeline.
    fn wait_cancelled(&self, budget: &Budget) {
        if budget.is_cancelled()
            && !self.cancel.load(Ordering::Acquire)
            && let Some(report) = &self.on_cancelled
        {
            report(budget.name());
        }
    }

    /// Charges the budget for an item of `weight` that goes onto the link.
    fn charge(
        &self,
        budget: &Budget,
        weight: u64,
        deadline: Option<Instant>,
    ) -> Result<Charge, BudgetError> {
        self.recent.record(weight);
        // What was charged ahead, or the charge of an input that is passed on.
        let paid = budget::take_forward_charge();
        let stop = self.stop.as_ref().unwrap_or(&self.cancel);
        budget.charge_sent(weight, paid, &[&self.cancel, stop], deadline)
    }

    /// Waits until a weight is known (`Ok`), or takes the turn to make an
    /// item unpaid (`Err(Some)`), or finds that turns are over (`Err(None)`).
    /// Fails when the link is cancelled.
    #[allow(clippy::type_complexity)]
    fn first_turn(&self) -> Result<Result<u64, Option<FirstTurn<'_>>>, ()> {
        let mut state = self.first.state.lock();
        loop {
            if let Some(least) = self.recent.least() {
                return Ok(Ok(least));
            }
            if state.fruitless >= FIRST_TURNS {
                return Ok(Err(None));
            }
            if !state.taken {
                state.taken = true;
                return Ok(Err(Some(FirstTurn { policy: self })));
            }
            if self.cancel.load(Ordering::Acquire) {
                return Err(());
            }
            self.first.ended.wait_for(&mut state, GATE_POLL);
        }
    }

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
            Some(budget) => match self.charge(budget, weight, None) {
                Ok(charge) => Some(charge),
                Err(_) => {
                    self.wait_cancelled(budget);
                    return Err(());
                }
            },
        };
        self.gate.admit(weight, &self.cancel)?;
        Ok(Message::new(Envelope {
            inner: message,
            weight,
            charge,
        }))
    }

    /// `seal` for a sender that will not wait past `deadline`: the message
    /// comes back with `full = true` when the link or its budget had no room
    /// in time, and `full = false` when the link was cancelled.
    pub(crate) fn seal_until(
        &self,
        message: Message,
        deadline: Instant,
    ) -> Result<Message, (Message, bool)> {
        let weight = self.weigh.as_ref().map_or(0, |weigh| weigh(&message));
        let charge = match &self.budget {
            Some(budget) if self.weigh.is_some() => {
                match self.charge(budget, weight, Some(deadline)) {
                    Ok(charge) => Some(charge),
                    Err(BudgetError::Timeout) => return Err((message, true)),
                    Err(BudgetError::Cancelled) => return Err((message, false)),
                }
            }
            _ => None,
        };
        match self.gate.admit_until(weight, &self.cancel, deadline) {
            Ok(true) => {}
            Ok(false) => return Err((message, true)),
            Err(()) => return Err((message, false)),
        }
        if self.weigh.is_none() {
            return Ok(message);
        }
        Ok(Message::new(Envelope {
            inner: message,
            weight,
            charge,
        }))
    }

    /// Takes back what `seal` did, for a message that could not be delivered.
    pub(crate) fn unseal(&self, message: Message) -> Message {
        self.open(message, false)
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

    fn policy() -> LinkPolicy {
        LinkPolicy {
            weigh: None,
            budget: None,
            gate: Gate::new(None, None),
            cancel: Arc::new(AtomicBool::new(false)),
            stop: None,
            on_cancelled: None,
            recent: RecentWeights::default(),
            first: FirstTurns::default(),
        }
    }

    #[test]
    fn one_worker_at_a_time_until_a_weight_is_known() {
        let policy = Arc::new(policy());
        let turn = policy.first_turn().unwrap().unwrap_err();
        assert!(turn.is_some(), "the first caller takes the turn");
        let waiter = {
            let policy = Arc::clone(&policy);
            thread::spawn(move || policy.first_turn().map(|outcome| outcome.ok()))
        };
        thread::sleep(Duration::from_millis(20));
        assert!(!waiter.is_finished(), "a second caller waits");
        policy.recent.record(7);
        drop(turn);
        assert_eq!(waiter.join().unwrap(), Ok(Some(7)));
    }

    #[test]
    fn turns_end_when_the_first_items_emit_nothing() {
        let policy = policy();
        for _ in 0..FIRST_TURNS {
            let turn = policy.first_turn().unwrap().unwrap_err();
            assert!(turn.is_some());
        }
        // No weight was recorded in any of them: nobody waits any more.
        assert!(policy.first_turn().unwrap().unwrap_err().is_none());
        assert!(policy.first_turn().unwrap().unwrap_err().is_none());
    }

    #[test]
    fn cancel_frees_a_worker_waiting_for_its_turn() {
        let policy = Arc::new(policy());
        let _turn = policy.first_turn().unwrap().unwrap_err();
        let waiter = {
            let policy = Arc::clone(&policy);
            thread::spawn(move || policy.first_turn().is_err())
        };
        thread::sleep(Duration::from_millis(20));
        policy.cancel.store(true, Ordering::Release);
        assert!(waiter.join().unwrap());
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
