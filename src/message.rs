//! The type-erased payload that travels on a link.
//!
//! A link carries values of several types (the item itself, a tagged item, an
//! end-of-epoch marker), so the payload is type-erased. A `Box<dyn Any>` would
//! cost one heap allocation per item, freed on another thread. `Message`
//! instead stores any value of up to seven words (56 bytes) in place and only
//! falls back to a heap allocation for larger (or over-aligned) values.

use std::any::TypeId;
use std::marker::PhantomData;
use std::mem::{self, MaybeUninit};

const INLINE_WORDS: usize = 7;
/// Largest value stored without a heap allocation.
#[cfg(test)]
pub(crate) const INLINE_BYTES: usize = INLINE_WORDS * mem::size_of::<usize>();

type Storage = MaybeUninit<[usize; INLINE_WORDS]>;

struct VTable {
    type_id: fn() -> TypeId,
    /// Drops the value held in the storage (and frees its box, if boxed).
    drop: unsafe fn(*mut Storage),
}

struct Kind<T>(PhantomData<T>);

impl<T: 'static> Kind<T> {
    const INLINE: bool = mem::size_of::<T>() <= mem::size_of::<Storage>()
        && mem::align_of::<T>() <= mem::align_of::<Storage>();

    const VTABLE: VTable = VTable {
        type_id: TypeId::of::<T>,
        drop: if Self::INLINE {
            drop_inline::<T>
        } else {
            drop_boxed::<T>
        },
    };
}

unsafe fn drop_inline<T>(storage: *mut Storage) {
    // SAFETY: the caller guarantees the storage holds a valid `T` in place.
    unsafe { storage.cast::<T>().drop_in_place() }
}

unsafe fn drop_boxed<T>(storage: *mut Storage) {
    // SAFETY: the caller guarantees the storage holds a `Box<T>` raw pointer.
    unsafe { drop(Box::from_raw(storage.cast::<*mut T>().read())) }
}

pub(crate) struct Message {
    vtable: &'static VTable,
    storage: Storage,
}

// SAFETY: a `Message` is only ever built from a `T: Send` value, which it owns.
unsafe impl Send for Message {}

impl Message {
    #[inline]
    pub(crate) fn new<T: Send + 'static>(value: T) -> Self {
        let mut storage = Storage::uninit();
        // SAFETY: `INLINE` guarantees `T` fits the storage's size and alignment;
        // a raw pointer always does.
        unsafe {
            if Kind::<T>::INLINE {
                storage.as_mut_ptr().cast::<T>().write(value);
            } else {
                storage
                    .as_mut_ptr()
                    .cast::<*mut T>()
                    .write(Box::into_raw(Box::new(value)));
            }
        }
        Self {
            vtable: &Kind::<T>::VTABLE,
            storage,
        }
    }

    #[inline]
    pub(crate) fn is<T: 'static>(&self) -> bool {
        (self.vtable.type_id)() == TypeId::of::<T>()
    }

    /// Takes the value out if it is a `T`, otherwise returns the message.
    #[inline]
    pub(crate) fn downcast<T: 'static>(self) -> Result<T, Self> {
        if !self.is::<T>() {
            return Err(self);
        }
        let mut this = mem::ManuallyDrop::new(self);
        let storage = this.storage.as_mut_ptr();
        // SAFETY: the type matches, so the storage holds a `T` (in place or
        // boxed, as `INLINE` says), and `ManuallyDrop` keeps it from being
        // dropped a second time.
        unsafe {
            if Kind::<T>::INLINE {
                Ok(storage.cast::<T>().read())
            } else {
                Ok(*Box::from_raw(storage.cast::<*mut T>().read()))
            }
        }
    }

    #[inline]
    pub(crate) fn downcast_ref<T: 'static>(&self) -> Option<&T> {
        if !self.is::<T>() {
            return None;
        }
        let storage = self.storage.as_ptr();
        // SAFETY: the type matches, see `downcast`.
        unsafe {
            if Kind::<T>::INLINE {
                Some(&*storage.cast::<T>())
            } else {
                Some(&*storage.cast::<*mut T>().read())
            }
        }
    }

    #[inline]
    pub(crate) fn downcast_mut<T: 'static>(&mut self) -> Option<&mut T> {
        if !self.is::<T>() {
            return None;
        }
        let storage = self.storage.as_mut_ptr();
        // SAFETY: the type matches, see `downcast`.
        unsafe {
            if Kind::<T>::INLINE {
                Some(&mut *storage.cast::<T>())
            } else {
                Some(&mut *storage.cast::<*mut T>().read())
            }
        }
    }
}

impl Drop for Message {
    fn drop(&mut self) {
        // SAFETY: the storage still holds the value the vtable was built for.
        unsafe { (self.vtable.drop)(&mut self.storage) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountsDrops(Arc<AtomicUsize>);

    impl Drop for CountsDrops {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[repr(align(64))]
    struct OverAligned(u8);

    #[test]
    fn inline_round_trip() {
        let message = Message::new(7u64);
        assert!(message.is::<u64>());
        assert!(!message.is::<i64>());
        assert_eq!(message.downcast_ref::<u64>(), Some(&7));
        assert_eq!(message.downcast::<u64>().ok(), Some(7));
    }

    #[test]
    fn boxed_round_trip() {
        let big = [9u64; 32];
        assert!(mem::size_of_val(&big) > INLINE_BYTES);
        let mut message = Message::new(big);
        message.downcast_mut::<[u64; 32]>().unwrap()[0] = 1;
        let value = message.downcast::<[u64; 32]>().ok().unwrap();
        assert_eq!(value[0], 1);
        assert_eq!(value[31], 9);
    }

    #[test]
    fn over_aligned_and_zero_sized_values() {
        let message = Message::new(OverAligned(3));
        let value = message.downcast_ref::<OverAligned>().unwrap();
        assert_eq!(value as *const OverAligned as usize % 64, 0);
        assert_eq!(value.0, 3);
        assert!(Message::new(()).downcast::<()>().is_ok());
    }

    #[test]
    fn wrong_type_returns_the_message_intact() {
        let message = Message::new(String::from("kept"));
        let message = message.downcast::<u64>().err().unwrap();
        assert_eq!(message.downcast::<String>().ok().unwrap(), "kept");
    }

    #[test]
    fn value_is_dropped_exactly_once() {
        let drops = Arc::new(AtomicUsize::new(0));

        drop(Message::new(CountsDrops(Arc::clone(&drops))));
        assert_eq!(drops.load(Ordering::Relaxed), 1);

        drop(Message::new((CountsDrops(Arc::clone(&drops)), [0u64; 32])));
        assert_eq!(drops.load(Ordering::Relaxed), 2);

        let taken = Message::new(CountsDrops(Arc::clone(&drops)))
            .downcast::<CountsDrops>()
            .ok()
            .unwrap();
        assert_eq!(drops.load(Ordering::Relaxed), 2);
        drop(taken);
        assert_eq!(drops.load(Ordering::Relaxed), 3);

        let refused = Message::new(CountsDrops(Arc::clone(&drops)))
            .downcast::<u64>()
            .err()
            .unwrap();
        assert_eq!(drops.load(Ordering::Relaxed), 3);
        drop(refused);
        assert_eq!(drops.load(Ordering::Relaxed), 4);
    }
}
