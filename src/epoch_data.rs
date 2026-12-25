//! Data attached to an epoch (cargo feature `epoch-data`).
//!
//! A source attaches a value to an epoch before sending its items
//! ([`EpochSender::set_epoch_data`]): the parameters of one time step, such
//! as its timestamp, a sensor pose or a calibration. Every node can read it
//! while it handles an item of that epoch ([`NodeContext::epoch_data`]),
//! including an ordered node's `end_epoch`, and the output side gets it with
//! the epoch's end ([`EpochReceiver::last_epoch_data`]). The data is shared
//! (`Arc`), held while the epoch is in flight, and dropped once the
//! receiver has moved past the epoch.

use super::*;
use std::sync::atomic::AtomicPtr;

pub(crate) type EpochValue = Arc<dyn Any + Send + Sync>;

/// Why [`EpochSender::set_epoch_data`] refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum EpochDataError {
    /// This sender already sent items of the open epoch; they may have been
    /// processed without the data.
    #[error("items of this epoch were already sent")]
    ItemsAlreadySent,
    /// Data was already attached to this epoch (by this or another sender).
    #[error("this epoch already has data")]
    AlreadySet,
    /// The pipeline has shut down or stopped.
    #[error("Pipefitter input channel is closed")]
    Closed,
}

struct Entry {
    epoch: u64,
    value: EpochValue,
}

/// One slot per epoch of the window. A slot is written when its epoch opens
/// (before the epoch's first item is sent) and cleared when the epoch reaches
/// the output, after every item of it has been handled; the window keeps two
/// epochs that share a slot from being in flight at once. So a read made
/// while handling an item of the epoch needs no lock, and the entry it reads
/// lives until that item is done.
pub(crate) struct DataRing {
    slots: Box<[AtomicPtr<Entry>]>,
    mask: usize,
}

impl DataRing {
    pub(crate) fn new(window: usize) -> Self {
        Self {
            slots: (0..window).map(|_| AtomicPtr::new(std::ptr::null_mut())).collect(),
            mask: window - 1,
        }
    }

    fn slot(&self, epoch: u64) -> &AtomicPtr<Entry> {
        &self.slots[(epoch as usize) & self.mask]
    }

    /// Only for an epoch whose window slot the caller holds.
    pub(crate) fn set(&self, epoch: u64, value: EpochValue) -> std::result::Result<(), EpochDataError> {
        let slot = self.slot(epoch);
        let entry = Box::into_raw(Box::new(Entry { epoch, value }));
        loop {
            let current = slot.load(Ordering::Acquire);
            if !current.is_null() {
                // SAFETY: a non-null slot holds a live entry; only `take` and
                // this function free one, for an epoch that is no longer in
                // flight.
                if unsafe { (*current).epoch } == epoch {
                    // SAFETY: `entry` was never shared.
                    drop(unsafe { Box::from_raw(entry) });
                    return Err(EpochDataError::AlreadySet);
                }
            }
            // A stale entry belongs to an epoch that ended without reaching
            // the output (a shutdown); nothing reads it any more.
            if slot
                .compare_exchange(current, entry, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                if !current.is_null() {
                    // SAFETY: swapped out, and its epoch is not in flight.
                    drop(unsafe { Box::from_raw(current) });
                }
                return Ok(());
            }
        }
    }

    /// The data of `epoch`. Only while an item of `epoch` is being handled:
    /// the reference is valid until that item is done.
    pub(crate) fn get(&self, epoch: u64) -> Option<&EpochValue> {
        let current = self.slot(epoch).load(Ordering::Acquire);
        if current.is_null() {
            return None;
        }
        // SAFETY: see the type's comment; the entry outlives the item.
        let entry = unsafe { &*current };
        (entry.epoch == epoch).then_some(&entry.value)
    }

    /// Removes the epoch's data (when the epoch reaches the output).
    pub(crate) fn take(&self, epoch: u64) -> Option<EpochValue> {
        let slot = self.slot(epoch);
        let current = slot.load(Ordering::Acquire);
        // SAFETY: as in `set`.
        if current.is_null() || unsafe { (*current).epoch } != epoch {
            return None;
        }
        if slot
            .compare_exchange(current, std::ptr::null_mut(), Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return None;
        }
        // SAFETY: swapped out; every item of the epoch has been handled.
        Some(unsafe { Box::from_raw(current) }.value)
    }
}

impl Drop for DataRing {
    fn drop(&mut self) {
        for slot in self.slots.iter() {
            let current = slot.swap(std::ptr::null_mut(), Ordering::AcqRel);
            if !current.is_null() {
                // SAFETY: the ring is being dropped; nothing can read it.
                drop(unsafe { Box::from_raw(current) });
            }
        }
    }
}

pub(crate) fn downcast<D: Send + Sync + 'static>(value: EpochValue) -> Option<Arc<D>> {
    value.downcast::<D>().ok()
}

impl<In> EpochSender<In>
where
    In: Send + 'static,
{
    /// Attaches `data` to the open epoch, for every node handling its items
    /// and for the receiver. Call it before sending the epoch's first item.
    /// With several epoch sources, one of them should set it, before any
    /// source sends items of that epoch.
    pub fn set_epoch_data<D: Send + Sync + 'static>(
        &mut self,
        data: D,
    ) -> std::result::Result<(), EpochDataError> {
        self.set_epoch_data_arc(Arc::new(data))
    }

    /// [`set_epoch_data`](Self::set_epoch_data) with data that is already
    /// shared.
    pub fn set_epoch_data_arc<D: Send + Sync + 'static>(
        &mut self,
        data: Arc<D>,
    ) -> std::result::Result<(), EpochDataError> {
        if self.begun {
            return Err(EpochDataError::ItemsAlreadySent);
        }
        self.ensure_open().map_err(|_| EpochDataError::Closed)?;
        self.rt.data.set(self.epoch, data)
    }
}

impl<Out, E> NodeContext<Out, E>
where
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    /// The data attached to the epoch of the item being handled, if it has
    /// data of type `D`. `None` for untagged items and outside epoch mode.
    /// The read takes no lock. The borrow ends before the next `emit`, so
    /// copy out what you need first, or use [`epoch_data`](Self::epoch_data).
    pub fn epoch_data_ref<D: Send + Sync + 'static>(&self) -> Option<&D> {
        let (tag, _) = self.input_meta?;
        let port = self.epoch.as_ref()?;
        port.rt.data.get(tag.epoch)?.downcast_ref::<D>()
    }

    /// Like [`epoch_data_ref`](Self::epoch_data_ref), as a shared handle.
    /// Cloning it costs an atomic update that all workers of the epoch
    /// share, about what an `Arc` carried in every item costs.
    pub fn epoch_data<D: Send + Sync + 'static>(&self) -> Option<Arc<D>> {
        let (tag, _) = self.input_meta?;
        let port = self.epoch.as_ref()?;
        port.rt.data.get(tag.epoch).cloned().and_then(downcast)
    }
}

impl<Out> EpochReceiver<Out>
where
    Out: Send + 'static,
{
    /// The data of the epoch whose `EndOfEpoch` was returned last (by
    /// `recv`, `recv_timeout` or `recv_epoch`), if it has data of type `D`.
    pub fn last_epoch_data<D: Send + Sync + 'static>(&self) -> Option<Arc<D>> {
        self.last_data.clone().and_then(downcast)
    }

    /// [`recv_epoch`](Self::recv_epoch), with the epoch's data.
    pub fn recv_epoch_with_data<D: Send + Sync + 'static>(
        &mut self,
    ) -> std::result::Result<(u64, Vec<Out>, Option<Arc<D>>), RecvOutputError> {
        let (epoch, items) = self.recv_epoch()?;
        Ok((epoch, items, self.last_epoch_data()))
    }
}
