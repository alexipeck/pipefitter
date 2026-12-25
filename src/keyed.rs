//! Keyed routing: a link that sends every item with the same key to the same
//! worker of the node that reads it, and a node that keeps state per key.
//!
//! Keys map to one of [`BUCKETS`] buckets and a table maps buckets to
//! workers. Each worker has its own queue. When the worker count changes, as
//! few buckets as possible change hands. A bucket that moves is handed over
//! in order: the old worker gets a marker in its queue, behind every item it
//! was already sent, and gives up the state of the bucket's keys when it
//! reaches the marker; the new worker has a marker ahead of the bucket's
//! later items and waits at it for that state. No item is processed by a
//! worker that does not hold its key's state.

use crate::budget::WaitScope;
use crate::channel;
use crate::message::Message;
use crate::{BoxedAny, DynNode, NodeContext, NodeFailure, RuntimeNodeContext, build_context};
use parking_lot::RwLock;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fmt::{Debug, Display};
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

pub(crate) const BUCKETS: usize = 1024;

pub(crate) type KeyHashFn = Arc<dyn Fn(&Message) -> u64 + Send + Sync>;
pub(crate) type Handoff = (u64, BoxedAny);

#[inline]
pub(crate) fn bucket_of(partition: u64) -> u16 {
    (partition % BUCKETS as u64) as u16
}

/// What a keyed node's `process` says about its key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyStep {
    /// The key stays open.
    Continue,
    /// The key is finished: `end_key` is called and its state dropped.
    End,
}

/// A node that keeps state per key and is fed by a partitioned link: every
/// item with the same key reaches the same worker.
///
/// `start_key` is called once before a key's first item and `end_key` once
/// after `process` returns [`KeyStep::End`] for it (or, for keys still open,
/// when the pipeline shuts down). When the node scales, the states of the
/// keys that move go with them; neither call is repeated.
///
/// Items of one key are processed in the order one producer sent them.
pub trait KeyedNode: Send + Sync + 'static {
    /// What the node's input link carries.
    type Input: Send + 'static;
    /// What the node emits through the context given to `process` and
    /// `end_key`.
    type Output: Send + 'static;
    /// The error `start_key`, `process` and `end_key` return. The pipeline
    /// treats an error from any of the three as an error from the node's
    /// `process`.
    type Error: Debug + Display + Send + 'static;
    /// What tells keys apart: items whose keys are equal share one
    /// `KeyState`. A key is cloned for every item (to look its state up)
    /// and hashed, so keep it small.
    type Key: Hash + Eq + Clone + Send + 'static;
    /// The state kept for one key, from `start_key` until `end_key`. It is
    /// `Send` because it moves to another worker with its key when the
    /// node's worker count changes.
    type KeyState: Send + 'static;

    /// The key of `input`. It must depend on the input alone and give the
    /// same key each time: it is called on the sending side to route the
    /// item, and again on the worker that processes it.
    fn key(&self, input: &Self::Input) -> Self::Key;

    /// Maps a key to a partition; keys with the same value modulo 1024 always
    /// share a worker. The default is a fixed hash of the key.
    fn partition(&self, key: &Self::Key) -> u64 {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        key.hash(&mut hasher);
        hasher.finish()
    }

    /// Makes the state for `key`. Called on the worker the key is routed
    /// to, when an item arrives for a key that has no state there: before a
    /// key's first item, and again before the first item that follows a
    /// [`KeyStep::End`] for that key. On an error no state is stored and
    /// `process` is not called for the item.
    fn start_key(&self, key: &Self::Key) -> std::result::Result<Self::KeyState, Self::Error>;

    /// Processes one item with its key's state, emitting any outputs
    /// through `ctx`. Returns [`KeyStep::Continue`] to keep the state for
    /// the key's next item, or [`KeyStep::End`] to have `end_key` called at
    /// once and the state dropped. `self` is shared by every worker of the
    /// node; what changes from item to item belongs in `state`.
    fn process(
        &self,
        key: &Self::Key,
        state: &mut Self::KeyState,
        input: Self::Input,
        ctx: &mut NodeContext<Self::Output, Self::Error>,
    ) -> std::result::Result<KeyStep, Self::Error>;

    /// Finishes a key and takes its state. Called right after `process`
    /// returned [`KeyStep::End`] for the key, and for every key still open
    /// when the pipeline shuts down (in no set order). It may emit the
    /// key's final outputs through `ctx`.
    fn end_key(
        &self,
        key: Self::Key,
        state: Self::KeyState,
        ctx: &mut NodeContext<Self::Output, Self::Error>,
    ) -> std::result::Result<(), Self::Error>;

    /// The size of a key's state, for telemetry. Read when the key ends.
    fn state_bytes(&self, _state: &Self::KeyState) -> u64 {
        0
    }
}

#[derive(Default)]
pub(crate) struct KeyStats {
    pub(crate) started: AtomicU64,
    pub(crate) ended: AtomicU64,
    pub(crate) bytes_sum: AtomicU64,
    pub(crate) bytes_max: AtomicU64,
    /// Key states handed from one worker to another.
    pub(crate) moved: AtomicU64,
}

impl KeyStats {
    fn record_end(&self, bytes: u64) {
        self.ended.fetch_add(1, Ordering::Relaxed);
        self.bytes_sum.fetch_add(bytes, Ordering::Relaxed);
        self.bytes_max.fetch_max(bytes, Ordering::Relaxed);
    }
}

pub(crate) struct KeyedAdapter<N: KeyedNode> {
    pub(crate) node: Arc<N>,
    pub(crate) stats: Arc<KeyStats>,
}

struct KeyedState<N: KeyedNode> {
    open: HashMap<N::Key, N::KeyState>,
}

pub(crate) fn key_hash_fn<N: KeyedNode>(node: &Arc<N>) -> KeyHashFn {
    let node = Arc::clone(node);
    Arc::new(move |message: &Message| {
        crate::epoch::peek::<N::Input>(message)
            .map(|input| node.partition(&node.key(input)))
            .unwrap_or(0)
    })
}

impl<N: KeyedNode> KeyedAdapter<N> {
    fn typed<'a>(
        state: &'a mut dyn std::any::Any,
        ctx: &'a mut dyn std::any::Any,
    ) -> std::result::Result<
        (&'a mut KeyedState<N>, &'a mut NodeContext<N::Output, N::Error>),
        NodeFailure<N::Error>,
    > {
        let state = state
            .downcast_mut::<KeyedState<N>>()
            .ok_or_else(|| NodeFailure::Internal("keyed node state type mismatch".to_string()))?;
        let ctx = ctx
            .downcast_mut::<NodeContext<N::Output, N::Error>>()
            .ok_or_else(|| NodeFailure::Internal("keyed node context type mismatch".to_string()))?;
        Ok((state, ctx))
    }

    fn guarded<T>(
        epoch: Option<u64>,
        run: impl FnOnce() -> std::result::Result<T, N::Error>,
    ) -> std::result::Result<T, NodeFailure<N::Error>> {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
            Ok(Ok(value)) => Ok(value),
            Ok(Err(error)) => Err(NodeFailure::Process(error, epoch)),
            Err(payload) => Err(NodeFailure::Panic {
                message: crate::panic_payload_to_string(payload),
                epoch,
            }),
        }
    }
}

impl<N: KeyedNode> DynNode<N::Error> for KeyedAdapter<N> {
    fn init_box(&self) -> std::result::Result<BoxedAny, NodeFailure<N::Error>> {
        Ok(Box::new(KeyedState::<N> {
            open: HashMap::new(),
        }))
    }

    fn make_context(
        &self,
        ctx: RuntimeNodeContext,
    ) -> std::result::Result<BoxedAny, NodeFailure<N::Error>> {
        Ok(Box::new(build_context::<N::Output, N::Error>(ctx)?))
    }

    fn process_box(
        &self,
        state: &mut dyn std::any::Any,
        input: Message,
        ctx: &mut dyn std::any::Any,
    ) -> std::result::Result<Option<u64>, NodeFailure<N::Error>> {
        let (state, ctx) = Self::typed(state, ctx)?;
        let (input, meta) = crate::epoch::unpack::<N::Input>(input)
            .map_err(|_| NodeFailure::Internal("keyed node input type mismatch".to_string()))?;
        ctx.begin_item(meta);
        let epoch = meta.map(|(tag, _)| tag.epoch);
        let node = &self.node;
        let stats = &self.stats;
        Self::guarded(epoch, || {
            let key = node.key(&input);
            let key_state = match state.open.entry(key.clone()) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    let started = node.start_key(&key)?;
                    stats.started.fetch_add(1, Ordering::Relaxed);
                    entry.insert(started)
                }
            };
            if node.process(&key, key_state, input, ctx)? == KeyStep::End
                && let Some(ended) = state.open.remove(&key) {
                    stats.record_end(node.state_bytes(&ended));
                    node.end_key(key, ended, ctx)?;
                }
            Ok(())
        })
        .inspect_err(|_| ctx.failure = None)?;
        if let Some(message) = ctx.failure.take() {
            return Err(NodeFailure::Epoch { epoch, message });
        }
        Ok(epoch)
    }

    fn cleanup_box(&self, _state: BoxedAny) -> std::result::Result<(), NodeFailure<N::Error>> {
        Ok(())
    }

    fn finish_box(
        &self,
        state: &mut dyn std::any::Any,
        ctx: &mut dyn std::any::Any,
        on_failure: &mut crate::OnFailure<'_, N::Error>,
    ) -> std::result::Result<(), NodeFailure<N::Error>> {
        let (state, ctx) = Self::typed(state, ctx)?;
        ctx.begin_item(None);
        let open: Vec<(N::Key, N::KeyState)> = state.open.drain().collect();
        for (key, key_state) in open {
            self.stats.record_end(self.node.state_bytes(&key_state));
            if let Err(failure) = Self::guarded(None, || self.node.end_key(key, key_state, ctx)) {
                on_failure(failure)?;
            }
        }
        Ok(())
    }

    fn extract_keys(&self, state: &mut dyn std::any::Any, buckets: &[u16]) -> Option<BoxedAny> {
        let state = state.downcast_mut::<KeyedState<N>>()?;
        let mut wanted = [false; BUCKETS];
        for &bucket in buckets {
            wanted[bucket as usize] = true;
        }
        let keys: Vec<N::Key> = state
            .open
            .keys()
            .filter(|key| wanted[bucket_of(self.node.partition(key)) as usize])
            .cloned()
            .collect();
        let moved: Vec<(N::Key, N::KeyState)> = keys
            .into_iter()
            .filter_map(|key| state.open.remove(&key).map(|key_state| (key, key_state)))
            .collect();
        self.stats.moved.fetch_add(moved.len() as u64, Ordering::Relaxed);
        Some(Box::new(moved))
    }

    fn absorb_keys(
        &self,
        state: &mut dyn std::any::Any,
        moved: BoxedAny,
    ) -> std::result::Result<(), NodeFailure<N::Error>> {
        let state = state
            .downcast_mut::<KeyedState<N>>()
            .ok_or_else(|| NodeFailure::Internal("keyed node state type mismatch".to_string()))?;
        let moved = moved
            .downcast::<Vec<(N::Key, N::KeyState)>>()
            .map_err(|_| NodeFailure::Internal("keyed handoff type mismatch".to_string()))?;
        state.open.extend(*moved);
        Ok(())
    }

    fn key_stats(&self) -> Option<Arc<KeyStats>> {
        Some(Arc::clone(&self.stats))
    }
}

/// A marker in a worker's queue.
pub(crate) enum KeyControl {
    /// Give up the state of these buckets' keys.
    Release(Vec<KeyMove>),
    /// Wait for the state of transfer `id` before going on.
    Expect(u64),
    /// Leave: this worker's queue has been taken out of the table.
    Retire,
}

pub(crate) struct KeyMove {
    pub(crate) transfer: u64,
    pub(crate) to: channel::Sender<Handoff>,
    pub(crate) buckets: Vec<u16>,
}

struct Slot {
    queue: channel::Sender<Message>,
    /// Kept to read the queue's length.
    queue_len: channel::Receiver<Message>,
    handoff: channel::Sender<Handoff>,
}

struct Table {
    buckets: Box<[u16]>,
    slots: Vec<Option<Slot>>,
    next_transfer: u64,
    closed: bool,
}

/// A worker's end of a partitioned link.
pub(crate) struct SlotInput {
    pub(crate) index: usize,
    pub(crate) queue: channel::Receiver<Message>,
    pub(crate) handoff: channel::Receiver<Handoff>,
}

pub(crate) struct Router {
    hash: KeyHashFn,
    table: RwLock<Table>,
    pub(crate) rebalances: AtomicU64,
    pub(crate) buckets_moved: AtomicU64,
}

impl Router {
    pub(crate) fn new(hash: KeyHashFn) -> Self {
        Self {
            hash,
            table: RwLock::new(Table {
                buckets: vec![0u16; BUCKETS].into_boxed_slice(),
                slots: Vec::new(),
                next_transfer: 0,
                closed: false,
            }),
            rebalances: AtomicU64::new(0),
            buckets_moved: AtomicU64::new(0),
        }
    }

    #[inline]
    pub(crate) fn partition(&self, message: &Message) -> u64 {
        (self.hash)(message)
    }

    /// Sends `message` to the worker that owns `partition`'s bucket. Gives it
    /// back if the link has closed.
    pub(crate) fn deliver(&self, partition: u64, message: Message) -> Result<(), Message> {
        let table = self.table.read();
        if table.closed {
            return Err(message);
        }
        let slot = table.buckets[bucket_of(partition) as usize] as usize;
        match table.slots.get(slot).and_then(Option::as_ref) {
            Some(slot) => slot.queue.send_or_return(message),
            None => Err(message),
        }
    }

    fn owned_by(table: &Table) -> HashMap<usize, Vec<u16>> {
        let mut owned: HashMap<usize, Vec<u16>> = table
            .slots
            .iter()
            .enumerate()
            .filter_map(|(index, slot)| slot.as_ref().map(|_| (index, Vec::new())))
            .collect();
        for (bucket, &slot) in table.buckets.iter().enumerate() {
            if let Some(list) = owned.get_mut(&(slot as usize)) {
                list.push(bucket as u16);
            }
        }
        owned
    }

    /// Adds a worker's queue and gives it an even share of the buckets, taken
    /// from the workers that have the most.
    pub(crate) fn add_slot(&self) -> SlotInput {
        let (queue, queue_receiver) = channel::unbounded::<Message>();
        let (handoff, handoff_receiver) = channel::unbounded::<Handoff>();
        let mut table = self.table.write();
        let index = match table.slots.iter().position(Option::is_none) {
            Some(index) => index,
            None => {
                table.slots.push(None);
                table.slots.len() - 1
            }
        };
        if table.closed {
            return SlotInput {
                index,
                queue: queue_receiver,
                handoff: handoff_receiver,
            };
        }
        let mut owned = Self::owned_by(&table);
        if owned.is_empty() {
            table.buckets.fill(index as u16);
        } else {
            let share = BUCKETS / (owned.len() + 1);
            let mut taken: HashMap<usize, Vec<u16>> = HashMap::new();
            for _ in 0..share {
                let donor = owned
                    .iter()
                    .max_by_key(|(slot, list)| (list.len(), std::cmp::Reverse(**slot)))
                    .map(|(slot, _)| *slot)
                    .expect("there is a donor");
                let bucket = owned
                    .get_mut(&donor)
                    .and_then(Vec::pop)
                    .expect("donor owns a bucket");
                taken.entry(donor).or_default().push(bucket);
            }
            let mut donors: Vec<usize> = taken.keys().copied().collect();
            donors.sort_unstable();
            for donor in donors {
                let buckets = taken.remove(&donor).unwrap_or_default();
                let transfer = table.next_transfer;
                table.next_transfer += 1;
                for &bucket in &buckets {
                    table.buckets[bucket as usize] = index as u16;
                }
                self.buckets_moved
                    .fetch_add(buckets.len() as u64, Ordering::Relaxed);
                if let Some(slot) = table.slots[donor].as_ref() {
                    let _ = slot
                        .queue
                        .send(Message::new(KeyControl::Release(vec![KeyMove {
                            transfer,
                            to: handoff.clone(),
                            buckets,
                        }])));
                }
                let _ = queue.send(Message::new(KeyControl::Expect(transfer)));
            }
            self.rebalances.fetch_add(1, Ordering::Relaxed);
        }
        table.slots[index] = Some(Slot {
            queue,
            queue_len: queue_receiver.clone(),
            handoff,
        });
        SlotInput {
            index,
            queue: queue_receiver,
            handoff: handoff_receiver,
        }
    }

    /// Takes a worker's queue out of the table and spreads its buckets over
    /// the others. The worker hands its state over and leaves when it reaches
    /// the markers. Refuses to remove the last queue.
    pub(crate) fn remove_slot(&self, index: usize) -> bool {
        let mut table = self.table.write();
        if table.closed
            || table.slots.get(index).and_then(Option::as_ref).is_none()
            || table.slots.iter().flatten().count() <= 1
        {
            return false;
        }
        let mut owned = Self::owned_by(&table);
        let leaving = owned.remove(&index).unwrap_or_default();
        let slot = table.slots[index].take().expect("slot exists");
        let mut given: HashMap<usize, Vec<u16>> = HashMap::new();
        for bucket in leaving {
            let target = owned
                .iter()
                .min_by_key(|(slot, list)| (list.len(), **slot))
                .map(|(slot, _)| *slot)
                .expect("another slot exists");
            owned.entry(target).or_default().push(bucket);
            given.entry(target).or_default().push(bucket);
        }
        let mut targets: Vec<usize> = given.keys().copied().collect();
        targets.sort_unstable();
        let mut moves = Vec::new();
        for target in targets {
            let buckets = given.remove(&target).unwrap_or_default();
            let transfer = table.next_transfer;
            table.next_transfer += 1;
            for &bucket in &buckets {
                table.buckets[bucket as usize] = target as u16;
            }
            self.buckets_moved
                .fetch_add(buckets.len() as u64, Ordering::Relaxed);
            if let Some(target_slot) = table.slots[target].as_ref() {
                let _ = target_slot
                    .queue
                    .send(Message::new(KeyControl::Expect(transfer)));
                moves.push(KeyMove {
                    transfer,
                    to: target_slot.handoff.clone(),
                    buckets,
                });
            }
        }
        let _ = slot.queue.send(Message::new(KeyControl::Release(moves)));
        let _ = slot.queue.send(Message::new(KeyControl::Retire));
        self.rebalances.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Drops every queue's sending end: workers finish what is queued and
    /// then see their input end.
    pub(crate) fn close(&self) {
        let mut table = self.table.write();
        table.closed = true;
        for slot in &mut table.slots {
            *slot = None;
        }
    }

    pub(crate) fn queue_len(&self) -> usize {
        self.table
            .read()
            .slots
            .iter()
            .flatten()
            .map(|slot| slot.queue_len.len())
            .sum()
    }
}

/// Closes the router when the last sender of the link is gone.
pub(crate) struct RouterLease(pub(crate) Arc<Router>);

impl Drop for RouterLease {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// A worker's side of the handoffs: the states sent to it, by transfer.
pub(crate) struct HandoffInbox {
    receiver: channel::Receiver<Handoff>,
    early: HashMap<u64, BoxedAny>,
}

pub(crate) enum HandoffWait {
    State(BoxedAny),
    Cancelled,
}

impl HandoffInbox {
    pub(crate) fn new(receiver: channel::Receiver<Handoff>) -> Self {
        Self {
            receiver,
            early: HashMap::new(),
        }
    }

    /// Waits for the state of `transfer`. Returns the time waited in
    /// nanoseconds with it.
    pub(crate) fn wait(
        &mut self,
        transfer: u64,
        cancelled: &dyn Fn() -> bool,
    ) -> (HandoffWait, u64) {
        if let Some(state) = self.early.remove(&transfer) {
            return (HandoffWait::State(state), 0);
        }
        let scope = WaitScope::start();
        let outcome = loop {
            match self.receiver.recv_timeout(Duration::from_millis(2)) {
                Ok((id, state)) if id == transfer => break HandoffWait::State(state),
                Ok((id, state)) => {
                    self.early.insert(id, state);
                }
                Err(channel::RecvTimeoutError::Timeout) => {
                    if cancelled() {
                        break HandoffWait::Cancelled;
                    }
                }
                Err(channel::RecvTimeoutError::Closed) => break HandoffWait::Cancelled,
            }
        };
        // A handoff is not a budget wait: keep it out of that total.
        let nanos = u64::try_from(scope.elapsed().as_nanos()).unwrap_or(u64::MAX);
        drop(scope);
        let _ = crate::budget::take_blocked_nanos();
        (outcome, nanos)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn router() -> Router {
        Router::new(Arc::new(|message: &Message| {
            message.downcast_ref::<u64>().copied().unwrap_or(0)
        }))
    }

    fn drain(input: &SlotInput) -> (Vec<u64>, usize) {
        let mut items = Vec::new();
        let mut markers = 0;
        while let Ok(message) = input.queue.try_recv() {
            match message.downcast::<u64>() {
                Ok(item) => items.push(item),
                Err(_) => markers += 1,
            }
        }
        (items, markers)
    }

    #[test]
    fn every_key_reaches_exactly_one_worker() {
        let router = router();
        let inputs: Vec<SlotInput> = (0..8).map(|_| router.add_slot()).collect();
        for input in &inputs {
            drain(input);
        }
        for round in 0..3 {
            for key in 0..10_000u64 {
                let _ = round;
                assert!(router.deliver(key, Message::new(key)).is_ok());
            }
        }
        let mut owner: HashMap<u64, usize> = HashMap::new();
        let mut per_worker = Vec::new();
        for (worker, input) in inputs.iter().enumerate() {
            let (items, markers) = drain(input);
            assert_eq!(markers, 0);
            per_worker.push(items.len());
            for key in items {
                assert_eq!(*owner.entry(key).or_insert(worker), worker);
            }
        }
        assert_eq!(owner.len(), 10_000);
        // Buckets are shared out evenly.
        assert!(per_worker.iter().all(|&count| count > 30_000 / 8 / 2));
    }

    #[test]
    fn adding_a_worker_moves_only_its_share() {
        let router = router();
        let _inputs: Vec<SlotInput> = (0..4).map(|_| router.add_slot()).collect();
        let before = router.table.read().buckets.to_vec();
        let _fifth = router.add_slot();
        let after = router.table.read().buckets.to_vec();
        let moved = before
            .iter()
            .zip(&after)
            .filter(|(old, new)| old != new)
            .count();
        assert_eq!(moved, BUCKETS / 5);
        assert!(after.iter().filter(|&&slot| slot == 4).count() == BUCKETS / 5);
    }

    #[test]
    fn removing_a_worker_hands_its_buckets_on_and_keeps_the_last() {
        let router = router();
        let a = router.add_slot();
        let b = router.add_slot();
        drain(&a);
        drain(&b);
        assert!(router.remove_slot(b.index));
        assert!(router.table.read().buckets.iter().all(|&slot| slot == 0));
        // b: release, then retire. a: one marker to wait for b's state.
        assert_eq!(drain(&b).1, 2);
        assert_eq!(drain(&a).1, 1);
        assert!(!router.remove_slot(a.index));
    }
}
