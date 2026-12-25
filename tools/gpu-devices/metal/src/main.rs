//! A Pipefitter device node on Metal compute, for Apple silicon.
//!
//! ```bash
//! cargo run --release -- raw secs=5
//! cargo run --release -- pipe secs=5
//! ```
//!
//! How Metal maps onto [`pipefitter::device::Device`]:
//!
//! - **Slot:** an input and an output `MTLBuffer` in shared storage, made
//!   once at full capacity, and the command buffer of the submission in
//!   flight. A command buffer is used once, so `submit` makes a new one.
//! - **`submit`:** write the units into the input buffer's `contents` (on
//!   Apple silicon that is the upload), encode one compute pass, `commit`.
//!   `commit` is what hands the work to the GPU and it returns at once.
//! - **`poll`:** the command buffer's `status`, a property read.
//! - **`wait`:** Metal has no wait with a timeout (`waitUntilCompleted` takes
//!   none), so the default is the polling loop. `wait=native` builds a timed
//!   wait from `addCompletedHandler` and a condition variable.
//! - **`collect`:** read the output buffer's `contents` (the download).
//!
//! The device thread is a plain thread with no run loop, so nothing drains
//! the objects Metal autoreleases on it: every call that makes Metal objects
//! (the factory, `slots`, `submit`) runs inside `autoreleasepool`.

use block2::RcBlock;
use gpu_harness::{Backend, Out, Spec, Unit, pack};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSError, NSString};
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary,
    MTLResourceOptions, MTLSize,
};
use pipefitter::device::{Device, Emit, Units};
use std::ptr::NonNull;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

// The binding's documentation says MTLCreateSystemDefaultDevice needs
// CoreGraphics linked. On macOS 26 the device opened without it; this is
// kept for older systems.
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

/// The kernel, compiled when the device is opened: no build step and no
/// Xcode needed.
const SHADER: &str = include_str!("hash.metal");

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Commands = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
type Handler = RcBlock<dyn Fn(NonNull<ProtocolObject<dyn MTLCommandBuffer>>)>;

/// What the kernel is told with each dispatch. Must match `Params` in
/// hash.metal.
#[repr(C)]
struct Params {
    count: u32,
    rounds: u32,
}

/// How many of a slot's submissions have had their completed handler run.
/// Counted on a thread of Metal's.
#[derive(Default)]
struct Finished {
    count: Mutex<u64>,
    changed: Condvar,
}

struct Slot {
    input: Buffer,
    output: Buffer,
    /// The submission in flight. `None`: nothing in flight.
    flying: Option<Commands>,
    /// With `wait=native` only: what `wait` sleeps on, and the block that
    /// wakes it. One block serves every submission of the slot.
    finished: Option<(Arc<Finished>, Handler)>,
    /// Submissions made in this slot so far, to compare with the handler's
    /// count. A flag would not do: `poll` can see a submission completed
    /// before its handler has run, so the handler of the last submission
    /// may run after the next one has started.
    submitted: u64,
}

struct Metal {
    spec: Spec,
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

fn describe(error: &NSError) -> String {
    error.localizedDescription().to_string()
}

impl Metal {
    /// The factory: runs on the device thread.
    fn open(spec: &Spec) -> Result<Self, String> {
        autoreleasepool(|_| {
            let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
            // A queue hands out at most 64 command buffers that have not
            // finished, and `commandBuffer` blocks for the 65th until one
            // does: `submit` would wait for the work. A device with more
            // than 64 slots needs `newCommandQueueWithMaxCommandBufferCount`.
            let queue = device.newCommandQueue().ok_or("Metal: no command queue")?;
            let library = device
                .newLibraryWithSource_options_error(&NSString::from_str(SHADER), None)
                .map_err(|error| format!("Metal: compiling the kernel: {}", describe(&error)))?;
            let function = library
                .newFunctionWithName(&NSString::from_str("hash_words"))
                .ok_or("Metal: the library has no function `hash_words`")?;
            let pipeline = device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|error| format!("Metal: making the pipeline: {}", describe(&error)))?;
            Ok(Self { spec: spec.clone(), device, queue, pipeline })
        })
    }
}

impl Device for Metal {
    type In = Vec<Unit>;
    type Unit = Unit;
    type Out = Out;
    type Slot = Slot;
    type Error = String;

    fn slots(&mut self) -> Result<Vec<Slot>, String> {
        autoreleasepool(|_| {
            let buffer = || {
                // Shared storage: the CPU and the GPU see the same pages, so
                // there is no upload or download to queue.
                self.device
                    .newBufferWithLength_options(self.spec.slot_bytes(), MTLResourceOptions::StorageModeShared)
                    .ok_or_else(|| format!("Metal: no buffer of {} bytes", self.spec.slot_bytes()))
            };
            let slot = |_| {
                let finished = self.spec.native_wait.then(|| {
                    let finished = Arc::new(Finished::default());
                    let theirs = Arc::clone(&finished);
                    let handler = RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                        // A poisoned lock still holds a usable count.
                        *theirs.count.lock().unwrap_or_else(|poison| poison.into_inner()) += 1;
                        theirs.changed.notify_one();
                    });
                    (finished, handler)
                });
                Ok(Slot { input: buffer()?, output: buffer()?, flying: None, finished, submitted: 0 })
            };
            (0..self.spec.slots).map(slot).collect()
        })
    }

    fn capacity(&self) -> usize {
        self.spec.capacity
    }

    fn unpack(item: Vec<Unit>, units: &mut Units<'_, Unit>) {
        units.extend(item);
    }

    fn submit(&mut self, slot: &mut Slot, units: &[Unit]) -> Result<(), String> {
        // The command buffer and the encoder come back autoreleased: without
        // this pool the thread keeps about 165 bytes more per submission
        // until it ends.
        autoreleasepool(|_| {
            // SAFETY: the buffer was made with `slot_bytes` bytes, page
            // aligned, and nothing is in flight in this slot to read it.
            let input = unsafe {
                std::slice::from_raw_parts_mut(slot.input.contents().as_ptr().cast::<u32>(), self.spec.slot_words())
            };
            let count = pack(units, input);
            let params = Params { count: count as u32, rounds: self.spec.rounds };

            // An error before `commit` leaves nothing queued, so there is
            // nothing to wait for before returning it.
            let commands = self.queue.commandBuffer().ok_or("Metal: no command buffer")?;
            let encoder = commands.computeCommandEncoder().ok_or("Metal: no compute encoder")?;
            encoder.setComputePipelineState(&self.pipeline);
            // SAFETY: both buffers live in the slot, which outlives the
            // submission, and hold `slot_words` words; `count` is no more.
            // `setBytes` copies `params` before it returns.
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(&slot.input), 0, 0);
                encoder.setBuffer_offset_atIndex(Some(&slot.output), 0, 1);
                encoder.setBytes_length_atIndex(NonNull::from(&params).cast(), size_of::<Params>(), 2);
            }
            // One GPU thread per word. `dispatchThreads` takes any count and
            // makes the last threadgroup smaller, so no rounding up is
            // needed (checked on an M4 with a count no multiple of the group).
            let group = self.pipeline.maxTotalThreadsPerThreadgroup().min(count.max(1));
            encoder.dispatchThreads_threadsPerThreadgroup(
                MTLSize { width: count, height: 1, depth: 1 },
                MTLSize { width: group, height: 1, depth: 1 },
            );
            encoder.endEncoding();
            if let Some((_, handler)) = &slot.finished {
                // A handler must be added before `commit`. Metal copies the
                // block, which only adds a reference to this one.
                // SAFETY: the block is a valid heap block and takes the one
                // argument Metal passes.
                unsafe { commands.addCompletedHandler(RcBlock::as_ptr(handler)) };
            }
            // The flush: nothing is scheduled before `commit`, and `commit`
            // does not wait. (`waitUntilScheduled` and `waitUntilCompleted`
            // do: never here.)
            commands.commit();
            slot.submitted += 1;
            slot.flying = Some(commands);
            Ok(())
        })
    }

    fn poll(&mut self, slot: &mut Slot) -> Result<bool, String> {
        let Some(commands) = &slot.flying else { return Ok(true) };
        // `status` is a property read: it never blocks.
        let status = commands.status();
        if status == MTLCommandBufferStatus::Completed {
            Ok(true)
        } else if status == MTLCommandBufferStatus::Error {
            // A failed kernel, a lost device and running out of memory all
            // arrive here.
            Err(autoreleasepool(|_| match commands.error() {
                Some(error) => format!("Metal: the command buffer failed: {}", describe(&error)),
                None => "Metal: the command buffer failed".to_string(),
            }))
        } else {
            Ok(false)
        }
    }

    fn wait(&mut self, slot: &mut Slot, timeout: Duration) -> Result<bool, String> {
        let deadline = Instant::now() + timeout;
        loop {
            if self.poll(slot)? {
                return Ok(true);
            }
            let now = Instant::now();
            if now >= deadline {
                return Ok(false);
            }
            match &slot.finished {
                // Sleep until this submission's completed handler has run or
                // the time is up, then let `status` decide.
                Some((finished, _)) => {
                    let count = finished.count.lock().unwrap_or_else(|poison| poison.into_inner());
                    let submitted = slot.submitted;
                    drop(finished.changed.wait_timeout_while(count, deadline - now, |done| *done < submitted));
                }
                // Metal has no wait with a timeout, so this is what the
                // trait's default does: sleep 100 µs between polls.
                None => std::thread::sleep(Duration::from_micros(100)),
            }
        }
    }

    fn collect(&mut self, slot: &mut Slot, units: &[Unit], out: &mut Emit<'_, Out>) -> Result<(), String> {
        // One output a submission, read straight into a buffer the pipeline
        // hands back for reuse (`acquire`): the device thread allocates
        // nothing and copies the results once.
        let mut done = out.acquire();
        self.read(slot, units.len() * self.spec.words, &mut done.data)?;
        done.ids.extend(units.iter().map(|unit| unit.id));
        out.push(done);
        Ok(())
    }
}

impl Backend for Metal {
    fn read(&mut self, slot: &mut Slot, words: usize, into: &mut Vec<u32>) -> Result<(), String> {
        // No autorelease pool here: nothing below makes a Metal object.
        // (Give `collect` one if yours calls a method that returns an
        // object, such as `error` or `label`.)
        // SAFETY: the buffer holds `slot_words` words and `words` is no
        // more; its command buffer has completed, so the GPU has finished
        // writing it.
        let output = unsafe { std::slice::from_raw_parts(slot.output.contents().as_ptr().cast::<u32>(), words) };
        into.clear();
        into.extend_from_slice(output);
        // Dropping the command buffer releases it.
        slot.flying = None;
        Ok(())
    }
}

fn main() -> std::process::ExitCode {
    gpu_harness::main("metal", Metal::open)
}
