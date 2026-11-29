use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TryRecvError {
    Empty,
    Closed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecvTimeoutError {
    Timeout,
    Closed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SendError;

impl std::fmt::Display for SendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("channel send failed")
    }
}

impl std::error::Error for SendError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecvError;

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

    pub struct Sender<T> {
        inner: kanal::Sender<T>,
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
        pub fn send(&self, value: T) -> Result<(), SendError> {
            self.inner.send(value).map_err(|_| SendError)
        }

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
                    Ok(true) => return Ok(()),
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
    }

    pub struct Receiver<T> {
        inner: kanal::Receiver<T>,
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
        pub fn recv(&self) -> Result<T, RecvError> {
            self.inner.recv().map_err(|_| RecvError)
        }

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

        pub fn recv_timeout(&self, duration: Duration) -> Result<T, RecvTimeoutError> {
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

        pub fn len(&self) -> usize {
            self.inner.len()
        }

        pub fn is_empty(&self) -> bool {
            self.inner.is_empty()
        }

        pub fn is_terminated(&self) -> bool {
            self.endpoints.is_terminated() || self.inner.is_terminated()
        }

        pub fn is_closed(&self) -> bool {
            self.endpoints.is_closed() || (self.endpoints.is_terminated() && self.inner.is_empty())
        }
    }

    pub fn bounded<T>(capacity: usize) -> (Sender<T>, Receiver<T>) {
        let (inner_tx, inner_rx) = kanal::bounded::<T>(capacity);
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

    pub fn unbounded<T>() -> (Sender<T>, Receiver<T>) {
        let (inner_tx, inner_rx) = kanal::unbounded::<T>();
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

#[cfg(all(feature = "channel-crossbeam", not(feature = "channel-kanal")))]
mod backend {
    use super::*;
    use crossbeam_channel::{self, RecvTimeoutError as CrossbeamRecvTimeoutError};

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
        pub fn send(&self, value: T) -> Result<(), SendError> {
            self.inner.send(value).map_err(|_| SendError)
        }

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
    }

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
        pub fn recv(&self) -> Result<T, RecvError> {
            self.inner.recv().map_err(|_| RecvError)
        }

        pub fn try_recv(&self) -> Result<T, TryRecvError> {
            match self.inner.try_recv() {
                Ok(value) => Ok(value),
                Err(crossbeam_channel::TryRecvError::Empty) => Err(TryRecvError::Empty),
                Err(crossbeam_channel::TryRecvError::Disconnected) => Err(TryRecvError::Closed),
            }
        }

        pub fn recv_timeout(&self, duration: Duration) -> Result<T, RecvTimeoutError> {
            match self.inner.recv_timeout(duration) {
                Ok(value) => Ok(value),
                Err(CrossbeamRecvTimeoutError::Timeout) => Err(RecvTimeoutError::Timeout),
                Err(CrossbeamRecvTimeoutError::Disconnected) => Err(RecvTimeoutError::Closed),
            }
        }

        pub fn len(&self) -> usize {
            self.inner.len()
        }

        pub fn is_empty(&self) -> bool {
            self.inner.is_empty()
        }

        pub fn is_terminated(&self) -> bool {
            self.endpoints.is_terminated()
        }

        pub fn is_closed(&self) -> bool {
            self.endpoints.is_closed() || (self.endpoints.is_terminated() && self.is_empty())
        }
    }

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
}
