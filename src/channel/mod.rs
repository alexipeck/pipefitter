//! The channels Pipefitter's links are built on: a thin wrapper over the channel
//! backend chosen by cargo feature.
//!
//! The backend is `crossbeam-channel` with the feature `channel-crossbeam`
//! (on by default) and `kanal` with the feature `channel-kanal`. With both
//! features on, `kanal` is used; one of the two is needed. The wrapper gives
//! both backends the same types, the same errors and the same meaning of
//! "closed", and adds a send that can be cancelled
//! ([`Sender::send_cancellable`]).
//!
//! A channel is made with [`bounded`] or [`unbounded`]. It is multi-producer
//! and multi-consumer: [`Sender`] and [`Receiver`] can both be cloned, and
//! each value is received by one receiver.
//!
//! A channel closes by its ends being dropped, never by a call. Once every
//! sender is dropped, receivers still get the values already queued and then
//! see the channel as closed. Once every receiver is dropped, sends fail.
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

/// Why [`Receiver::try_recv`] returned no value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TryRecvError {
    /// Nothing is queued now, but a sender still exists: a value may come.
    Empty,
    /// Nothing is queued and every sender has been dropped: no value will
    /// come.
    Closed,
}

/// Why [`Receiver::recv_timeout`] returned no value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecvTimeoutError {
    /// No value arrived within the time given.
    Timeout,
    /// Nothing is queued and every sender has been dropped: no value will
    /// come.
    Closed,
}

/// A send failed: every receiver has been dropped, or, for
/// [`Sender::send_cancellable`], the send was cancelled while the channel
/// was full. The value that was being sent is dropped; the error does not
/// say which of the two happened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SendError;

impl std::fmt::Display for SendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("channel send failed")
    }
}

impl std::error::Error for SendError {}

/// [`Receiver::recv`] failed: nothing is queued and every sender has been
/// dropped, so no value will come.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecvError;

/// Why a send with a deadline gave the value back.
pub(crate) enum SendDeadlineError<T> {
    /// The channel was still full at the deadline.
    Full(T),
    /// The channel is closed.
    Closed(T),
}

impl std::fmt::Display for RecvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("channel receive failed")
    }
}

impl std::error::Error for RecvError {}

thread_local! {
    static BLOCKED_SEND_NANOS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Measures how long the current thread is held up sending into a full
/// bounded channel. The clock is only read once a send has found the channel
/// full, so sends that go straight through cost nothing extra.
pub(crate) struct BlockedSend(std::time::Instant, #[allow(dead_code)] crate::budget::BlockMark);

impl BlockedSend {
    pub(crate) fn start() -> Self {
        Self(std::time::Instant::now(), crate::budget::BlockMark::start())
    }
}

impl Drop for BlockedSend {
    fn drop(&mut self) {
        let nanos = u64::try_from(self.0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        BLOCKED_SEND_NANOS.with(|total| total.set(total.get().saturating_add(nanos)));
    }
}

/// Time the current thread spent held up in `send_cancellable` since the last
/// call.
pub(crate) fn take_blocked_send_nanos() -> u64 {
    BLOCKED_SEND_NANOS.with(|total| total.replace(0))
}

#[derive(Clone)]
struct EndpointCounts {
    senders: Arc<AtomicUsize>,
    receivers: Arc<AtomicUsize>,
}

impl EndpointCounts {
    fn new() -> Self {
        Self {
            senders: Arc::new(AtomicUsize::new(1)),
            receivers: Arc::new(AtomicUsize::new(1)),
        }
    }

    fn sender_clone(&self) -> Self {
        self.senders.fetch_add(1, Ordering::Relaxed);
        Self {
            senders: Arc::clone(&self.senders),
            receivers: Arc::clone(&self.receivers),
        }
    }

    fn receiver_clone(&self) -> Self {
        self.receivers.fetch_add(1, Ordering::Relaxed);
        Self {
            senders: Arc::clone(&self.senders),
            receivers: Arc::clone(&self.receivers),
        }
    }

    fn shared(&self) -> Self {
        Self {
            senders: Arc::clone(&self.senders),
            receivers: Arc::clone(&self.receivers),
        }
    }

    fn drop_sender(&self) {
        self.senders.fetch_sub(1, Ordering::Relaxed);
    }

    fn drop_receiver(&self) {
        self.receivers.fetch_sub(1, Ordering::Relaxed);
    }

    fn senders(&self) -> usize {
        self.senders.load(Ordering::Relaxed)
    }

    fn receivers(&self) -> usize {
        self.receivers.load(Ordering::Relaxed)
    }

    fn is_terminated(&self) -> bool {
        self.senders() == 0
    }

    fn is_closed(&self) -> bool {
        self.senders() == 0 && self.receivers() == 0
    }
}

#[cfg(feature = "channel-kanal")]
mod backend {
    use super::*;
    use kanal::{ReceiveError, ReceiveErrorTimeout};
    use parking_lot::{Condvar, Mutex};
    use std::time::Instant;

    /// Where receivers sleep in [`Receiver::recv_timeout`].
    ///
    /// kanal's own `recv_timeout` does not sleep: it calls `sched_yield` in
    /// a loop until the time is up. A pipeline's idle workers wait that way
    /// all the time, so a few hundred of them kept every core busy, and the
    /// processor time they burned was counted as the cost of the items they
    /// did get. Here a receiver looks a few times and then sleeps until a
    /// sender wakes it.
    ///
    /// No wake is lost. A receiver adds itself to `sleepers` and then looks
    /// at the queue, a sender queues its value and then reads `sleepers`,
    /// and both go through the channel's own lock: either the receiver sees
    /// the value or the sender sees the receiver. The receiver holds `lock`
    /// from that look until it sleeps, and a sender takes `lock` before it
    /// wakes one, so the wake cannot fall in between.
    #[derive(Default)]
    struct Sleepers {
        sleepers: AtomicUsize,
        lock: Mutex<()>,
        arrived: Condvar,
    }

    impl Sleepers {
        /// Call after a value has been sent.
        fn value_sent(&self) {
            if self.sleepers.load(Ordering::Relaxed) > 0 {
                drop(self.lock.lock());
                self.arrived.notify_one();
            }
        }

        /// Call after the last sender has gone.
        fn closed(&self) {
            drop(self.lock.lock());
            self.arrived.notify_all();
        }
    }

    /// The sending end of a channel. Cloning gives another sender on the
    /// same channel. When the last sender is dropped, receivers get the
    /// values still queued and then see the channel as closed.
    pub struct Sender<T> {
        inner: kanal::Sender<T>,
        endpoints: EndpointCounts,
        sleepers: Arc<Sleepers>,
    }

    impl<T> Clone for Sender<T> {
        fn clone(&self) -> Self {
            Self {
                inner: self.inner.clone(),
                endpoints: self.endpoints.sender_clone(),
                sleepers: Arc::clone(&self.sleepers),
            }
        }
    }

    impl<T> Drop for Sender<T> {
        fn drop(&mut self) {
            self.endpoints.drop_sender();
            if self.endpoints.is_terminated() {
                self.sleepers.closed();
            }
        }
    }

    impl<T> Sender<T> {
        /// Sends `value`. On a bounded channel that is full, blocks until
        /// there is room or every receiver has been dropped. Fails when
        /// every receiver has been dropped; the value is then dropped.
        /// Nothing else ends the block: where a send must be interruptible,
        /// use [`Self::send_cancellable`].
        pub fn send(&self, value: T) -> Result<(), SendError> {
            self.inner.send(value).map_err(|_| SendError)?;
            self.sleepers.value_sent();
            Ok(())
        }

        /// `send` on an unbounded channel, giving the value back if every
        /// receiver has been dropped.
        pub(crate) fn send_or_return(&self, value: T) -> Result<(), T> {
            let mut slot = Some(value);
            loop {
                match self.inner.try_send_option(&mut slot) {
                    Ok(true) => {
                        self.sleepers.value_sent();
                        return Ok(());
                    }
                    // Another thread holds the channel's lock.
                    Ok(false) => std::hint::spin_loop(),
                    Err(_) => return Err(slot.take().expect("kanal keeps the value on failure")),
                }
            }
        }

        /// Whether every receiver has been dropped, so that a send would
        /// fail.
        pub fn is_closed(&self) -> bool {
            self.endpoints.receivers() == 0
                || self.endpoints.is_terminated()
                || self.inner.is_closed()
        }

        /// Sends `value`, blocking while a bounded channel is full, until it is
        /// sent or `cancel` becomes true (checked at least every `poll`).
        pub fn send_cancellable(
            &self,
            value: T,
            cancel: &AtomicBool,
            poll: Duration,
        ) -> Result<(), SendError> {
            let mut slot = Some(value);
            let mut spins = 0u32;
            let mut blocked = None;
            loop {
                match self.inner.try_send_option(&mut slot) {
                    Ok(true) => {
                        self.sleepers.value_sent();
                        return Ok(());
                    }
                    Ok(false) => {}
                    Err(_) => return Err(SendError),
                }
                if cancel.load(Ordering::Acquire) {
                    return Err(SendError);
                }
                blocked.get_or_insert_with(super::BlockedSend::start);
                spins = spins.saturating_add(1);
                if spins < 64 {
                    std::hint::spin_loop();
                } else if spins < 128 {
                    std::thread::yield_now();
                } else {
                    std::thread::sleep(poll.min(Duration::from_micros(50)));
                }
            }
        }
        /// Sends `value` if room appears before `deadline` (a deadline in
        /// the past makes this a single try).
        pub(crate) fn send_deadline(
            &self,
            value: T,
            deadline: std::time::Instant,
        ) -> Result<(), super::SendDeadlineError<T>> {
            let mut slot = Some(value);
            let mut spins = 0u32;
            loop {
                match self.inner.try_send_option(&mut slot) {
                    Ok(true) => {
                        self.sleepers.value_sent();
                        return Ok(());
                    }
                    Ok(false) => {}
                    Err(_) => {
                        return Err(super::SendDeadlineError::Closed(
                            slot.take().expect("kanal keeps the value on failure"),
                        ));
                    }
                }
                let now = std::time::Instant::now();
                if now >= deadline {
                    return Err(super::SendDeadlineError::Full(
                        slot.take().expect("kanal keeps the value when full"),
                    ));
                }
                spins = spins.saturating_add(1);
                if spins < 64 {
                    std::hint::spin_loop();
                } else {
                    std::thread::sleep((deadline - now).min(Duration::from_micros(50)));
                }
            }
        }
    }

    /// How often a receiver looks before it sleeps, and for how many of those
    /// it only spins in between (1, 2, 4, .. times) and does not yield.
    const LOOKS: u32 = 10;
    const LOOKS_SPINNING: u32 = 7;

    /// The receiving end of a channel. Cloning gives another receiver on
    /// the same channel: each value goes to one receiver, not to all. When
    /// the last receiver is dropped, sends fail.
    pub struct Receiver<T> {
        inner: kanal::Receiver<T>,
        endpoints: EndpointCounts,
        sleepers: Arc<Sleepers>,
        /// A channel of capacity 0: a sender hands its value to a receiver
        /// that is waiting inside kanal, so receivers have to wait there.
        rendezvous: bool,
    }

    impl<T> Clone for Receiver<T> {
        fn clone(&self) -> Self {
            Self {
                inner: self.inner.clone(),
                endpoints: self.endpoints.receiver_clone(),
                sleepers: Arc::clone(&self.sleepers),
                rendezvous: self.rendezvous,
            }
        }
    }

    impl<T> Drop for Receiver<T> {
        fn drop(&mut self) {
            self.endpoints.drop_receiver();
        }
    }

    impl<T> Receiver<T> {
        /// Blocks until a value arrives and returns it. Fails once nothing
        /// is queued and every sender has been dropped; values queued
        /// before the last sender was dropped are still returned first.
        pub fn recv(&self) -> Result<T, RecvError> {
            self.inner.recv().map_err(|_| RecvError)
        }

        /// Takes a value if one is queued, without blocking. Otherwise
        /// says whether one may still come ([`TryRecvError::Empty`]) or not
        /// ([`TryRecvError::Closed`]).
        pub fn try_recv(&self) -> Result<T, TryRecvError> {
            match self.inner.try_recv() {
                Ok(Some(value)) => Ok(value),
                Ok(None) => {
                    if self.endpoints.is_terminated() && self.inner.is_empty() {
                        Err(TryRecvError::Closed)
                    } else {
                        Err(TryRecvError::Empty)
                    }
                }
                Err(ReceiveError::Closed) | Err(ReceiveError::SendClosed) => {
                    Err(TryRecvError::Closed)
                }
            }
        }

        /// Waits up to `duration` for a value. Fails with
        /// [`RecvTimeoutError::Timeout`] if none arrived in time, and with
        /// [`RecvTimeoutError::Closed`] once nothing is queued and every
        /// sender has been dropped.
        pub fn recv_timeout(&self, duration: Duration) -> Result<T, RecvTimeoutError> {
            if self.rendezvous {
                return self.recv_timeout_rendezvous(duration);
            }
            // A value that is about to come is cheaper to look for than to
            // sleep for.
            for step in 0..LOOKS {
                match self.try_recv() {
                    Ok(value) => return Ok(value),
                    Err(TryRecvError::Closed) => return Err(RecvTimeoutError::Closed),
                    Err(TryRecvError::Empty) if step < LOOKS_SPINNING => {
                        for _ in 0..1u32 << step {
                            std::hint::spin_loop();
                        }
                    }
                    Err(TryRecvError::Empty) => std::thread::yield_now(),
                }
            }
            let deadline = Instant::now().checked_add(duration);
            let mut asleep = self.sleepers.lock.lock();
            self.sleepers.sleepers.fetch_add(1, Ordering::Relaxed);
            let result = loop {
                match self.try_recv() {
                    Ok(value) => break Ok(value),
                    Err(TryRecvError::Closed) => break Err(RecvTimeoutError::Closed),
                    Err(TryRecvError::Empty) => {}
                }
                match deadline {
                    Some(deadline) if Instant::now() >= deadline => {
                        break Err(RecvTimeoutError::Timeout);
                    }
                    Some(deadline) => {
                        self.sleepers.arrived.wait_until(&mut asleep, deadline);
                    }
                    None => self.sleepers.arrived.wait(&mut asleep),
                }
            };
            self.sleepers.sleepers.fetch_sub(1, Ordering::Relaxed);
            result
        }

        fn recv_timeout_rendezvous(&self, duration: Duration) -> Result<T, RecvTimeoutError> {
            if self.is_terminated() && self.is_empty() {
                return Err(RecvTimeoutError::Closed);
            }
            match self.inner.recv_timeout(duration) {
                Ok(value) => Ok(value),
                Err(ReceiveErrorTimeout::Timeout) => {
                    if self.is_terminated() && self.is_empty() {
                        Err(RecvTimeoutError::Closed)
                    } else {
                        Err(RecvTimeoutError::Timeout)
                    }
                }
                Err(ReceiveErrorTimeout::Closed) | Err(ReceiveErrorTimeout::SendClosed) => {
                    Err(RecvTimeoutError::Closed)
                }
            }
        }

        /// Values queued now. Other threads can change it at any moment, so
        /// it is a reading, not a promise about the next call.
        pub fn len(&self) -> usize {
            self.inner.len()
        }

        /// Whether nothing is queued now. Like [`Self::len`], a reading
        /// that another thread can change at once.
        pub fn is_empty(&self) -> bool {
            self.inner.is_empty()
        }

        /// Whether every sender has been dropped. Values may still be
        /// queued: see [`Self::is_closed`] for "nothing more will come".
        pub fn is_terminated(&self) -> bool {
            self.endpoints.is_terminated() || self.inner.is_terminated()
        }

        /// Whether no value will ever come: every sender has been dropped
        /// and nothing is queued.
        pub fn is_closed(&self) -> bool {
            self.endpoints.is_closed() || (self.endpoints.is_terminated() && self.inner.is_empty())
        }
    }

    /// A channel that queues at most `capacity` values: a send blocks while
    /// it is full, which holds a fast producer back to the pace of its
    /// consumers. With a capacity of 0 nothing is queued, and a send waits
    /// for a receiver to take the value.
    pub fn bounded<T>(capacity: usize) -> (Sender<T>, Receiver<T>) {
        let (inner_tx, inner_rx) = kanal::bounded::<T>(capacity);
        let endpoints = EndpointCounts::new();
        let sleepers = Arc::new(Sleepers::default());
        (
            Sender {
                inner: inner_tx,
                endpoints: endpoints.shared(),
                sleepers: Arc::clone(&sleepers),
            },
            Receiver {
                inner: inner_rx,
                endpoints,
                sleepers,
                rendezvous: capacity == 0,
            },
        )
    }

    /// A channel with no limit on what it queues: a send never blocks, and
    /// the queue grows for as long as producers are ahead of consumers,
    /// limited only by memory.
    pub fn unbounded<T>() -> (Sender<T>, Receiver<T>) {
        let (inner_tx, inner_rx) = kanal::unbounded::<T>();
        let endpoints = EndpointCounts::new();
        let sleepers = Arc::new(Sleepers::default());
        (
            Sender {
                inner: inner_tx,
                endpoints: endpoints.shared(),
                sleepers: Arc::clone(&sleepers),
            },
            Receiver {
                inner: inner_rx,
                endpoints,
                sleepers,
                rendezvous: false,
            },
        )
    }
}

#[cfg(all(feature = "channel-crossbeam", not(feature = "channel-kanal")))]
mod backend {
    use super::*;
    use crossbeam_channel::{self, RecvTimeoutError as CrossbeamRecvTimeoutError};

    /// The sending end of a channel. Cloning gives another sender on the
    /// same channel. When the last sender is dropped, receivers get the
    /// values still queued and then see the channel as closed.
    pub struct Sender<T> {
        inner: crossbeam_channel::Sender<T>,
        endpoints: EndpointCounts,
    }

    impl<T> Clone for Sender<T> {
        fn clone(&self) -> Self {
            Self {
                inner: self.inner.clone(),
                endpoints: self.endpoints.sender_clone(),
            }
        }
    }

    impl<T> Drop for Sender<T> {
        fn drop(&mut self) {
            self.endpoints.drop_sender();
        }
    }

    impl<T> Sender<T> {
        /// Sends `value`. On a bounded channel that is full, blocks until
        /// there is room or every receiver has been dropped. Fails when
        /// every receiver has been dropped; the value is then dropped.
        /// Nothing else ends the block: where a send must be interruptible,
        /// use [`Self::send_cancellable`].
        pub fn send(&self, value: T) -> Result<(), SendError> {
            self.inner.send(value).map_err(|_| SendError)
        }

        /// `send` on an unbounded channel, giving the value back if every
        /// receiver has been dropped.
        pub(crate) fn send_or_return(&self, value: T) -> Result<(), T> {
            self.inner.send(value).map_err(|error| error.into_inner())
        }

        /// Whether every receiver has been dropped, so that a send would
        /// fail.
        pub fn is_closed(&self) -> bool {
            self.endpoints.receivers() == 0 || self.endpoints.is_terminated()
        }

        /// Sends `value`, blocking while a bounded channel is full, until it is
        /// sent or `cancel` becomes true (checked at least every `poll`).
        pub fn send_cancellable(
            &self,
            value: T,
            cancel: &AtomicBool,
            poll: Duration,
        ) -> Result<(), SendError> {
            let mut value = match self.inner.try_send(value) {
                Ok(()) => return Ok(()),
                Err(crossbeam_channel::TrySendError::Full(value)) => value,
                Err(crossbeam_channel::TrySendError::Disconnected(_)) => return Err(SendError),
            };
            let _blocked = super::BlockedSend::start();
            loop {
                if cancel.load(Ordering::Acquire) {
                    return Err(SendError);
                }
                match self.inner.send_timeout(value, poll) {
                    Ok(()) => return Ok(()),
                    Err(crossbeam_channel::SendTimeoutError::Timeout(returned)) => value = returned,
                    Err(crossbeam_channel::SendTimeoutError::Disconnected(_)) => {
                        return Err(SendError);
                    }
                }
            }
        }
        /// Sends `value` if room appears before `deadline` (a deadline in
        /// the past makes this a single try).
        pub(crate) fn send_deadline(
            &self,
            value: T,
            deadline: std::time::Instant,
        ) -> Result<(), super::SendDeadlineError<T>> {
            let result = if deadline <= std::time::Instant::now() {
                self.inner.try_send(value).map_err(|error| match error {
                    crossbeam_channel::TrySendError::Full(v) => super::SendDeadlineError::Full(v),
                    crossbeam_channel::TrySendError::Disconnected(v) => {
                        super::SendDeadlineError::Closed(v)
                    }
                })
            } else {
                self.inner.send_deadline(value, deadline).map_err(|error| match error {
                    crossbeam_channel::SendTimeoutError::Timeout(v) => {
                        super::SendDeadlineError::Full(v)
                    }
                    crossbeam_channel::SendTimeoutError::Disconnected(v) => {
                        super::SendDeadlineError::Closed(v)
                    }
                })
            };
            result
        }
    }

    /// The receiving end of a channel. Cloning gives another receiver on
    /// the same channel: each value goes to one receiver, not to all. When
    /// the last receiver is dropped, sends fail.
    pub struct Receiver<T> {
        inner: crossbeam_channel::Receiver<T>,
        endpoints: EndpointCounts,
    }

    impl<T> Clone for Receiver<T> {
        fn clone(&self) -> Self {
            Self {
                inner: self.inner.clone(),
                endpoints: self.endpoints.receiver_clone(),
            }
        }
    }

    impl<T> Drop for Receiver<T> {
        fn drop(&mut self) {
            self.endpoints.drop_receiver();
        }
    }

    impl<T> Receiver<T> {
        /// Blocks until a value arrives and returns it. Fails once nothing
        /// is queued and every sender has been dropped; values queued
        /// before the last sender was dropped are still returned first.
        pub fn recv(&self) -> Result<T, RecvError> {
            self.inner.recv().map_err(|_| RecvError)
        }

        /// Takes a value if one is queued, without blocking. Otherwise
        /// says whether one may still come ([`TryRecvError::Empty`]) or not
        /// ([`TryRecvError::Closed`]).
        pub fn try_recv(&self) -> Result<T, TryRecvError> {
            match self.inner.try_recv() {
                Ok(value) => Ok(value),
                Err(crossbeam_channel::TryRecvError::Empty) => Err(TryRecvError::Empty),
                Err(crossbeam_channel::TryRecvError::Disconnected) => Err(TryRecvError::Closed),
            }
        }

        /// Waits up to `duration` for a value. Fails with
        /// [`RecvTimeoutError::Timeout`] if none arrived in time, and with
        /// [`RecvTimeoutError::Closed`] once nothing is queued and every
        /// sender has been dropped.
        pub fn recv_timeout(&self, duration: Duration) -> Result<T, RecvTimeoutError> {
            match self.inner.recv_timeout(duration) {
                Ok(value) => Ok(value),
                Err(CrossbeamRecvTimeoutError::Timeout) => Err(RecvTimeoutError::Timeout),
                Err(CrossbeamRecvTimeoutError::Disconnected) => Err(RecvTimeoutError::Closed),
            }
        }

        /// Values queued now. Other threads can change it at any moment, so
        /// it is a reading, not a promise about the next call.
        pub fn len(&self) -> usize {
            self.inner.len()
        }

        /// Whether nothing is queued now. Like [`Self::len`], a reading
        /// that another thread can change at once.
        pub fn is_empty(&self) -> bool {
            self.inner.is_empty()
        }

        /// Whether every sender has been dropped. Values may still be
        /// queued: see [`Self::is_closed`] for "nothing more will come".
        pub fn is_terminated(&self) -> bool {
            self.endpoints.is_terminated()
        }

        /// Whether no value will ever come: every sender has been dropped
        /// and nothing is queued.
        pub fn is_closed(&self) -> bool {
            self.endpoints.is_closed() || (self.endpoints.is_terminated() && self.is_empty())
        }
    }

    /// A channel that queues at most `capacity` values: a send blocks while
    /// it is full, which holds a fast producer back to the pace of its
    /// consumers. With a capacity of 0 nothing is queued, and a send waits
    /// for a receiver to take the value.
    pub fn bounded<T>(capacity: usize) -> (Sender<T>, Receiver<T>) {
        let (inner_tx, inner_rx) = crossbeam_channel::bounded::<T>(capacity);
        let endpoints = EndpointCounts::new();
        (
            Sender {
                inner: inner_tx,
                endpoints: endpoints.shared(),
            },
            Receiver {
                inner: inner_rx,
                endpoints,
            },
        )
    }

    /// A channel with no limit on what it queues: a send never blocks, and
    /// the queue grows for as long as producers are ahead of consumers,
    /// limited only by memory.
    pub fn unbounded<T>() -> (Sender<T>, Receiver<T>) {
        let (inner_tx, inner_rx) = crossbeam_channel::unbounded::<T>();
        let endpoints = EndpointCounts::new();
        (
            Sender {
                inner: inner_tx,
                endpoints: endpoints.shared(),
            },
            Receiver {
                inner: inner_rx,
                endpoints,
            },
        )
    }
}

pub use backend::{Receiver, Sender, bounded, unbounded};

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn send_recv_round_trip() {
        let (tx, rx) = unbounded::<u32>();
        tx.send(7).unwrap();
        assert_eq!(rx.recv().unwrap(), 7);
    }

    #[test]
    fn try_recv_empty() {
        let (_tx, rx) = unbounded::<u32>();
        assert_eq!(rx.try_recv(), Err(TryRecvError::Empty));
    }

    #[test]
    fn recv_timeout_times_out() {
        let (_tx, rx) = unbounded::<u32>();
        assert_eq!(
            rx.recv_timeout(Duration::from_millis(1)),
            Err(RecvTimeoutError::Timeout)
        );
    }

    #[test]
    fn closed_after_sender_drop() {
        let (tx, rx) = unbounded::<u32>();
        tx.send(1).unwrap();
        drop(tx);
        assert_eq!(rx.recv().unwrap(), 1);
        assert!(rx.is_terminated());
        assert_eq!(rx.try_recv(), Err(TryRecvError::Closed));
        assert_eq!(
            rx.recv_timeout(Duration::ZERO),
            Err(RecvTimeoutError::Closed)
        );
    }

    #[test]
    fn send_fails_after_receiver_drop() {
        let (tx, rx) = unbounded::<u32>();
        drop(rx);
        assert!(tx.is_closed());
        assert_eq!(tx.send(1), Err(SendError));
    }

    #[test]
    fn len_is_empty_and_closed_checks() {
        let (tx, rx) = unbounded::<u32>();
        assert!(rx.is_empty());
        assert_eq!(rx.len(), 0);
        tx.send(1).unwrap();
        tx.send(2).unwrap();
        assert!(!rx.is_empty());
        assert_eq!(rx.len(), 2);
        drop(tx);
        assert!(!rx.is_closed());
        assert_eq!(rx.recv().unwrap(), 1);
        assert_eq!(rx.recv().unwrap(), 2);
        assert!(rx.is_empty());
        assert!(rx.is_terminated());
        drop(rx);
    }

    #[test]
    fn cloned_endpoints_share_channel() {
        let (tx, rx) = unbounded::<u32>();
        let tx2 = tx.clone();
        let rx2 = rx.clone();
        tx.send(1).unwrap();
        tx2.send(2).unwrap();
        assert_eq!(rx.recv().unwrap(), 1);
        assert_eq!(rx2.recv().unwrap(), 2);
    }

    #[test]
    fn concurrent_send_recv() {
        let (tx, rx) = unbounded::<u32>();
        let producer = thread::spawn(move || {
            for value in 0..100 {
                tx.send(value).unwrap();
            }
        });
        for expected in 0..100 {
            assert_eq!(rx.recv().unwrap(), expected);
        }
        producer.join().unwrap();
    }

    #[test]
    fn many_producers_many_consumers_deliver_each_item_once() {
        const PRODUCERS: u64 = 4;
        const CONSUMERS: usize = 4;
        const PER_PRODUCER: u64 = 200_000;

        let (tx, rx) = unbounded::<(u64, u64)>();
        let consumers: Vec<_> = (0..CONSUMERS)
            .map(|_| {
                let rx = rx.clone();
                thread::spawn(move || {
                    let mut last_seen = [None::<u64>; PRODUCERS as usize];
                    let (mut count, mut sum) = (0_u64, 0_u64);
                    while let Ok((producer, value)) = rx.recv() {
                        // Each producer's items arrive in the order it sent them.
                        let last = &mut last_seen[producer as usize];
                        assert!(last.is_none_or(|last| last < value));
                        *last = Some(value);
                        count += 1;
                        sum += producer * PER_PRODUCER + value;
                    }
                    (count, sum)
                })
            })
            .collect();
        drop(rx);
        let producers: Vec<_> = (0..PRODUCERS)
            .map(|producer| {
                let tx = tx.clone();
                thread::spawn(move || {
                    for value in 0..PER_PRODUCER {
                        tx.send((producer, value)).unwrap();
                    }
                })
            })
            .collect();
        drop(tx);
        for producer in producers {
            producer.join().unwrap();
        }
        let (count, sum) = consumers
            .into_iter()
            .map(|consumer| consumer.join().unwrap())
            .fold((0, 0), |(count, sum), (c, s)| (count + c, sum + s));
        let total = PRODUCERS * PER_PRODUCER;
        assert_eq!(count, total);
        assert_eq!(sum, total * (total - 1) / 2);
    }

    #[test]
    fn consumers_that_sleep_between_items_lose_nothing() {
        // Small bursts with pauses, so receivers keep going to sleep and
        // being woken.
        let (tx, rx) = unbounded::<u64>();
        let consumers: Vec<_> = (0..3)
            .map(|index| {
                let rx = rx.clone();
                thread::spawn(move || {
                    let mut sum = 0_u64;
                    loop {
                        let received = if index == 0 {
                            rx.recv().ok()
                        } else {
                            match rx.recv_timeout(Duration::from_millis(1)) {
                                Ok(value) => Some(value),
                                Err(RecvTimeoutError::Timeout) => continue,
                                Err(RecvTimeoutError::Closed) => None,
                            }
                        };
                        match received {
                            Some(value) => sum += value,
                            None => return sum,
                        }
                    }
                })
            })
            .collect();
        drop(rx);
        let mut expected = 0_u64;
        for burst in 0..300_u64 {
            for value in 0..(burst % 5 + 1) {
                tx.send(burst * 10 + value).unwrap();
                expected += burst * 10 + value;
            }
            if burst % 3 == 0 {
                thread::sleep(Duration::from_micros(200));
            }
        }
        drop(tx);
        let sum: u64 = consumers.into_iter().map(|c| c.join().unwrap()).sum();
        assert_eq!(sum, expected);
    }

    #[test]
    fn items_left_in_the_channel_are_dropped_once() {
        use std::sync::atomic::AtomicUsize;

        struct CountsDrops(Arc<AtomicUsize>);
        impl Drop for CountsDrops {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        let (tx, rx) = unbounded::<CountsDrops>();
        // Enough to span several of the queue's internal blocks.
        for _ in 0..1_000 {
            tx.send(CountsDrops(Arc::clone(&drops))).unwrap();
        }
        for _ in 0..300 {
            drop(rx.recv().unwrap());
        }
        assert_eq!(drops.load(Ordering::Relaxed), 300);
        drop(tx);
        drop(rx);
        assert_eq!(drops.load(Ordering::Relaxed), 1_000);
    }

    #[test]
    fn order_is_kept_across_many_blocks() {
        let (tx, rx) = unbounded::<u32>();
        for round in 0..50 {
            for value in 0..997 {
                tx.send(round * 1_000 + value).unwrap();
            }
            assert_eq!(rx.len(), 997);
            for value in 0..997 {
                assert_eq!(rx.try_recv(), Ok(round * 1_000 + value));
            }
            assert!(rx.is_empty());
            assert_eq!(rx.try_recv(), Err(TryRecvError::Empty));
        }
    }

    #[test]
    fn blocked_receiver_wakes_when_the_last_sender_drops() {
        let (tx, rx) = unbounded::<u32>();
        let tx2 = tx.clone();
        let receiver = thread::spawn(move || rx.recv());
        thread::sleep(Duration::from_millis(50));
        drop(tx);
        thread::sleep(Duration::from_millis(20));
        assert!(!receiver.is_finished());
        drop(tx2);
        assert_eq!(receiver.join().unwrap(), Err(RecvError));
    }

    /// A worker with nothing to do waits in `recv_timeout` over and over. It
    /// must sleep there: hundreds of them that spin keep every core busy.
    #[cfg(unix)]
    #[test]
    fn waiting_with_a_timeout_uses_almost_no_processor_time() {
        for (sender, receiver) in [unbounded::<u32>(), bounded::<u32>(4)] {
            let before = crate::cputime::thread_nanos().expect("thread clock");
            for _ in 0..20 {
                assert_eq!(
                    receiver.recv_timeout(Duration::from_millis(10)),
                    Err(RecvTimeoutError::Timeout)
                );
            }
            let used = crate::cputime::thread_nanos().expect("thread clock") - before;
            assert!(used < 40_000_000, "200 ms of waiting used {used} ns of processor time");
            drop(sender);
        }
    }

    /// A wake that got lost would leave a receiver asleep for its whole
    /// timeout, here far longer than the test may take.
    #[test]
    fn no_wake_is_lost_for_receivers_that_wait_with_a_timeout() {
        const RECEIVERS: usize = 8;
        const LONG: Duration = Duration::from_secs(60);
        let started = std::time::Instant::now();
        for (sender, receiver) in [unbounded::<u64>(), bounded::<u64>(2), bounded::<u64>(0)] {
            let received = Arc::new(AtomicUsize::new(0));
            let threads: Vec<_> = (0..RECEIVERS)
                .map(|_| {
                    let (receiver, received) = (receiver.clone(), Arc::clone(&received));
                    thread::spawn(move || {
                        while receiver.recv_timeout(LONG).is_ok() {
                            received.fetch_add(1, Ordering::Relaxed);
                        }
                    })
                })
                .collect();
            // One at a time, each only once the last has been taken, so that
            // the receivers keep going to sleep.
            for sent in 1..=3_000usize {
                sender.send(sent as u64).unwrap();
                while received.load(Ordering::Relaxed) < sent {
                    assert!(started.elapsed() < LONG / 2, "a receiver slept through {sent}");
                    thread::yield_now();
                }
            }
            drop(sender);
            for thread in threads {
                thread.join().unwrap();
            }
            assert_eq!(received.load(Ordering::Relaxed), 3_000);
        }
        assert!(started.elapsed() < LONG / 2, "a receiver was not told of the close");
    }

    #[test]
    fn blocked_receiver_wakes_for_an_item() {
        let (tx, rx) = unbounded::<u32>();
        let receiver = thread::spawn(move || rx.recv_timeout(Duration::from_secs(30)));
        thread::sleep(Duration::from_millis(50));
        tx.send(5).unwrap();
        assert_eq!(receiver.join().unwrap(), Ok(5));
    }

    #[test]
    fn bounded_send_waits_for_room_and_gives_up_on_cancel() {
        let (tx, rx) = bounded::<u32>(2);
        let cancel = Arc::new(AtomicBool::new(false));
        let poll = Duration::from_millis(1);
        tx.send_cancellable(1, &cancel, poll).unwrap();
        tx.send_cancellable(2, &cancel, poll).unwrap();

        // Full: the send goes through once the receiver makes room.
        let sender = {
            let (tx, cancel) = (tx.clone(), Arc::clone(&cancel));
            thread::spawn(move || tx.send_cancellable(3, &cancel, poll))
        };
        thread::sleep(Duration::from_millis(50));
        assert!(!sender.is_finished());
        assert_eq!(rx.recv().unwrap(), 1);
        assert_eq!(sender.join().unwrap(), Ok(()));

        // Full again: the send gives up when cancelled.
        let sender = {
            let (tx, cancel) = (tx.clone(), Arc::clone(&cancel));
            thread::spawn(move || tx.send_cancellable(4, &cancel, poll))
        };
        thread::sleep(Duration::from_millis(50));
        assert!(!sender.is_finished());
        cancel.store(true, Ordering::Release);
        assert_eq!(sender.join().unwrap(), Err(SendError));
        assert_eq!(rx.recv().unwrap(), 2);
        assert_eq!(rx.recv().unwrap(), 3);
        assert_eq!(rx.try_recv(), Err(TryRecvError::Empty));
    }

    #[test]
    fn a_send_waiting_for_room_ends_when_the_receiver_goes() {
        let poll = Duration::from_millis(1);
        for clones in [0, 2] {
            let (tx, rx) = bounded::<u32>(1);
            let others: Vec<_> = (0..clones).map(|_| rx.clone()).collect();
            tx.send_cancellable(1, &AtomicBool::new(false), poll).unwrap();
            let sender = {
                let tx = tx.clone();
                thread::spawn(move || tx.send_cancellable(2, &AtomicBool::new(false), poll))
            };
            thread::sleep(Duration::from_millis(20));
            drop(rx);
            if clones > 0 {
                thread::sleep(Duration::from_millis(20));
                assert!(!sender.is_finished(), "ended while a receiver was left");
            }
            drop(others);
            let since = std::time::Instant::now();
            while !sender.is_finished() {
                assert!(since.elapsed() < Duration::from_secs(20), "the send still waits");
                thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(sender.join().unwrap(), Err(SendError));
        }
    }
}
