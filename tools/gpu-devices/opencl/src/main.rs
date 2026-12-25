//! A Pipefitter device node for OpenCL.
//!
//! ```bash
//! cargo run --release -- raw secs=5
//! cargo run --release -- pipe secs=5
//! ```
//!
//! The job, the pipeline around the device node, the checks and the options
//! come from the `gpu-harness` crate. This file is the OpenCL side only: how
//! one submission is queued without waiting for it, how the loop learns that
//! it has finished, and what a slot must own for that to be safe.
//!
//! It needs OpenCL 1.2 and uses the first GPU the platforms list. The OpenCL
//! library is loaded at the first OpenCL call (the binding's default), so
//! the crate builds on a machine with no OpenCL installed. Each device
//! thread opens a context of its own.
//!
//! What was measured on an NVIDIA RTX 3080 Ti Laptop GPU, and is the reason
//! for the choices below:
//!
//! - A command queue per slot gave a few per cent more than one queue for
//!   all slots where the GPU was the limit (up to 11 %), and the same where
//!   the transfers were.
//! - Pinned host memory moved 40 to 50 % more than plain memory at 16 MiB a
//!   submission each way. The non-blocking calls returned within 80 us for
//!   both; with plain memory a driver thread took a second core and the
//!   copy into the slot's memory was slower.
//! - Leaving `clFlush` out changed nothing on that driver: an enqueue starts
//!   the work. The OpenCL specification does not promise that, so it stays.
//! - `clWaitForEvents` held the device thread at a whole core. The wait
//!   built on `clSetEventCallback` (used with `wait=native`) took the device
//!   thread from 0.33 of a core to 0.21, and the driver then used a whole
//!   core more to deliver the callbacks. Neither raised the rate. On that
//!   driver the default wait is the one to use.

use gpu_harness::{Backend, Out, Spec, Unit, pack};
use opencl3::command_queue::CommandQueue;
use opencl3::context::Context;
use opencl3::device::{CL_DEVICE_TYPE_GPU, Device as ClDevice, get_all_devices};
use opencl3::error_codes::ClError;
use opencl3::event::{CL_COMPLETE, Event};
use opencl3::kernel::Kernel;
use opencl3::memory::{
    Buffer, CL_MAP_READ, CL_MAP_WRITE, CL_MEM_ALLOC_HOST_PTR, CL_MEM_READ_ONLY, CL_MEM_WRITE_ONLY,
    ClMem,
};
use opencl3::program::Program;
use opencl3::types::{
    CL_BLOCKING, CL_NON_BLOCKING, cl_device_id, cl_event, cl_int, cl_mem, cl_uint,
};
use pipefitter::device::{Device, Emit, Units};
use std::ffi::c_void;
use std::ptr;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Names the OpenCL call in the error a driver result becomes.
fn failed(call: &'static str) -> impl Fn(ClError) -> String {
    move |error| format!("{call}: {error}")
}

/// Page-locked host memory one slot owns for one direction: a buffer made
/// with `CL_MEM_ALLOC_HOST_PTR` and mapped once. The driver copies between
/// it and the card without staging the bytes first. It stays mapped for the
/// life of the slot; it is never a kernel argument. It is a second buffer
/// beside the device buffer, and the driver counted it as card memory too:
/// a slot took four times its bytes each way, not two.
struct Pinned {
    buffer: Buffer<u32>,
    at: *mut u32,
    words: usize,
}

impl Pinned {
    fn new(context: &Context, queue: &CommandQueue, words: usize) -> Result<Self, String> {
        // SAFETY: no host pointer is given, so the driver allocates.
        let buffer = unsafe {
            Buffer::<u32>::create(context, CL_MEM_ALLOC_HOST_PTR, words, ptr::null_mut())
        }
        .map_err(failed("clCreateBuffer (pinned host memory)"))?;
        let mut at: cl_mem = ptr::null_mut();
        // A blocking map is fine here: this is `slots`, not `submit`. The
        // driver writes through this pointer as well as reads (it is the
        // target of the download), so it is mapped for both.
        // SAFETY: the region is the whole buffer, and `at` is valid to write.
        unsafe {
            queue.enqueue_map_buffer(
                &buffer,
                CL_BLOCKING,
                CL_MAP_READ | CL_MAP_WRITE,
                0,
                words * 4,
                &mut at,
                &[],
            )
        }
        .map_err(failed("clEnqueueMapBuffer"))?;
        Ok(Self {
            buffer,
            at: at.cast(),
            words,
        })
    }

    fn words(&self) -> &[u32] {
        // SAFETY: `at` points to `words` mapped words that live as long as
        // `self` (zero once unmapped).
        unsafe { std::slice::from_raw_parts(self.at, self.words) }
    }

    fn words_mut(&mut self) -> &mut [u32] {
        // SAFETY: as above, and `self` is borrowed mutably.
        unsafe { std::slice::from_raw_parts_mut(self.at, self.words) }
    }

    /// Only once nothing in flight uses the memory.
    fn unmap(&mut self, queue: &CommandQueue) {
        self.words = 0;
        // SAFETY: `at` is the pointer the map of this buffer returned.
        if let Ok(unmapped) =
            unsafe { queue.enqueue_unmap_mem_object(self.buffer.get(), self.at.cast(), &[]) }
        {
            // There is nobody to give an error to when a slot is dropped.
            let _ = unmapped.wait();
        }
    }
}

/// What a completion callback wakes: whether it has run, and the condition
/// variable `wait` sleeps on.
#[derive(Default)]
struct Signal {
    fired: Mutex<bool>,
    wake: Condvar,
}

/// Called by the driver, on a thread of its own, when the event it was
/// registered on completes or fails. It only wakes `wait`; whether the work
/// finished is always read from the event itself.
extern "C" fn notify(_event: cl_event, _status: cl_int, user_data: *mut c_void) {
    // SAFETY: `user_data` is the `Arc::into_raw` of `enqueue`, handed to
    // exactly one call of this function.
    let signal = unsafe { Arc::from_raw(user_data.cast::<Signal>()) };
    // A poisoned lock still holds the flag; a panic must not cross into C.
    *signal
        .fired
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = true;
    signal.wake.notify_all();
}

/// Everything one submission in flight needs, made once at full capacity.
struct Slot {
    /// A queue of its own: commands in one queue run in order, so slots that
    /// share a queue cannot overlap one's transfer with another's kernel.
    queue: CommandQueue,
    /// A kernel object of its own: arguments are state on the kernel object,
    /// and all but the count are set once, in `slots`.
    kernel: Kernel,
    input: Buffer<u32>,
    output: Buffer<u32>,
    host_in: Pinned,
    host_out: Pinned,
    /// The event of the download, the last command of the submission in
    /// flight. `None`: nothing in flight.
    done: Option<Event>,
    /// With `wait=native`: what the download's callback wakes.
    signal: Option<Arc<Signal>>,
}

impl Drop for Slot {
    fn drop(&mut self) {
        // Pipefitter drops a slot only after `wait` said it had finished (one
        // that never finishes is leaked), so nothing uses the memory now.
        self.host_in.unmap(&self.queue);
        self.host_out.unmap(&self.queue);
    }
}

struct OpenCl {
    spec: Spec,
    context: Context,
    device: cl_device_id,
    program: Program,
    /// Work items in a work group; the global size is a multiple of it.
    local: usize,
}

impl OpenCl {
    fn open(spec: &Spec) -> Result<Self, String> {
        let devices = get_all_devices(CL_DEVICE_TYPE_GPU).map_err(failed("clGetDeviceIDs"))?;
        let device = *devices.first().ok_or("no OpenCL GPU device")?;
        let context =
            Context::from_device(&ClDevice::new(device)).map_err(failed("clCreateContext"))?;
        // Built from source here, in the factory, so no device of the node
        // starts before it is done. A failed build returns the compiler's log.
        let program = Program::create_and_build_from_source(&context, include_str!("hash.cl"), "")
            .map_err(|log| format!("clBuildProgram: {log}"))?;
        let kernel = Kernel::create(&program, "hash_words").map_err(failed("clCreateKernel"))?;
        let local = kernel
            .get_work_group_size(device)
            .map_err(failed("clGetKernelWorkGroupInfo"))?
            .clamp(1, 256);
        Ok(Self {
            spec: spec.clone(),
            context,
            device,
            program,
            local,
        })
    }

    fn slot(&self) -> Result<Slot, String> {
        // In-order (no properties): within a slot the upload, the kernel and
        // the download must run one after another.
        // SAFETY: the device is the one the context was made for.
        let queue = unsafe { CommandQueue::create(&self.context, self.device, 0) }
            .map_err(failed("clCreateCommandQueue"))?;
        let words = self.spec.slot_words();
        let buffer = |flags| {
            // SAFETY: no host pointer is given.
            unsafe { Buffer::<u32>::create(&self.context, flags, words, ptr::null_mut()) }
                .map_err(failed("clCreateBuffer"))
        };
        let (input, output) = (buffer(CL_MEM_READ_ONLY)?, buffer(CL_MEM_WRITE_ONLY)?);
        let kernel =
            Kernel::create(&self.program, "hash_words").map_err(failed("clCreateKernel"))?;
        // SAFETY: the indices and types are those of `hash_words`.
        unsafe {
            kernel
                .set_arg(0, &input.get())
                .map_err(failed("clSetKernelArg"))?;
            kernel
                .set_arg(1, &output.get())
                .map_err(failed("clSetKernelArg"))?;
            kernel
                .set_arg(2, &(self.spec.rounds as cl_uint))
                .map_err(failed("clSetKernelArg"))?;
        }
        let host_in = Pinned::new(&self.context, &queue, words)?;
        let host_out = Pinned::new(&self.context, &queue, words)?;
        Ok(Slot {
            queue,
            kernel,
            input,
            output,
            host_in,
            host_out,
            done: None,
            signal: None,
        })
    }

    /// Queues the upload, the kernel and the download for `words` words and
    /// hands them to the device. Returns the download's event.
    fn enqueue(&self, slot: &mut Slot, words: usize) -> Result<Event, String> {
        let queue = &slot.queue;
        // `CL_NON_BLOCKING`: the call returns before the copy is made, and
        // the driver reads `host_in` later. That is why it is the slot's
        // memory and not the caller's units. The events of the upload and
        // the kernel are released at once (the wrapper's `Drop`): the
        // download's event covers them, since the queue runs in order.
        // SAFETY: `host_in` lives, unmoved and unwritten, until the slot is
        // collected, and `input` holds `slot_words` words.
        unsafe {
            queue.enqueue_write_buffer(
                &mut slot.input,
                CL_NON_BLOCKING,
                0,
                &slot.host_in.words()[..words],
                &[],
            )
        }
        .map_err(failed("clEnqueueWriteBuffer"))?;
        // The global size must be a multiple of the local size before
        // OpenCL 2.0; the kernel returns for items past the count.
        let global = words.next_multiple_of(self.local);
        // SAFETY: argument 3 is a `uint`; the sizes are one-dimensional.
        unsafe {
            slot.kernel
                .set_arg(3, &(words as cl_uint))
                .map_err(failed("clSetKernelArg"))?;
            queue
                .enqueue_nd_range_kernel(
                    slot.kernel.get(),
                    1,
                    ptr::null(),
                    &global,
                    &self.local,
                    &[],
                )
                .map_err(failed("clEnqueueNDRangeKernel"))?;
        }
        // SAFETY: `host_out` lives until the slot is dropped and nothing
        // reads it before `poll` says the download has finished.
        let done = unsafe {
            queue.enqueue_read_buffer(
                &slot.output,
                CL_NON_BLOCKING,
                0,
                &mut slot.host_out.words_mut()[..words],
                &[],
            )
        }
        .map_err(failed("clEnqueueReadBuffer"))?;
        if self.spec.native_wait {
            // `clSetEventCallback`. The callback owns one reference to the
            // signal, so it may run after the slot has moved on, and every
            // submission has a new signal, so a late callback of the last
            // one cannot wake this one. The driver may call it from inside
            // this call: no lock is held here.
            let signal = Arc::new(Signal::default());
            let theirs = Arc::into_raw(Arc::clone(&signal)).cast_mut();
            if let Err(error) = done.set_callback(CL_COMPLETE, notify, theirs.cast()) {
                // SAFETY: the callback was not registered, so the reference
                // is still ours to drop.
                drop(unsafe { Arc::from_raw(theirs) });
                return Err(failed("clSetEventCallback")(error));
            }
            slot.signal = Some(signal);
        }
        // `clFlush`: a driver may keep queued commands in the queue until a
        // flush, a finish or a blocking call, and this code makes none of
        // the others. Without it `poll` could stay false for ever.
        queue.flush().map_err(failed("clFlush"))?;
        Ok(done)
    }
}

impl Device for OpenCl {
    type In = Vec<Unit>;
    type Unit = Unit;
    type Out = Out;
    type Slot = Slot;
    type Error = String;

    fn slots(&mut self) -> Result<Vec<Slot>, String> {
        (0..self.spec.slots).map(|_| self.slot()).collect()
    }

    fn capacity(&self) -> usize {
        self.spec.capacity
    }

    fn unpack(item: Vec<Unit>, units: &mut Units<'_, Unit>) {
        units.extend(item);
    }

    fn submit(&mut self, slot: &mut Slot, units: &[Unit]) -> Result<(), String> {
        // The only host work here is this copy into the slot's memory.
        let words = pack(units, slot.host_in.words_mut());
        match self.enqueue(slot, words) {
            Ok(done) => {
                slot.done = Some(done);
                Ok(())
            }
            Err(error) => {
                // Part of the submission may be queued and using the slot's
                // memory: `clFinish` on the slot's own queue waits for it.
                // Blocking is right here, on the way to an error, and
                // nowhere else.
                let _ = slot.queue.finish();
                slot.signal = None;
                Err(error)
            }
        }
    }

    fn poll(&mut self, slot: &mut Slot) -> Result<bool, String> {
        let Some(done) = &slot.done else {
            return Ok(true);
        };
        // `clGetEventInfo(CL_EVENT_COMMAND_EXECUTION_STATUS)` never blocks.
        // A negative status is the error the command ended with.
        let status = done
            .command_execution_status()
            .map_err(failed("clGetEventInfo"))?
            .0;
        if status < 0 {
            return Err(format!("the submission failed: {}", ClError(status)));
        }
        Ok(status == CL_COMPLETE)
    }

    fn wait(&mut self, slot: &mut Slot, timeout: Duration) -> Result<bool, String> {
        // OpenCL has no wait with a timeout: `clWaitForEvents` and
        // `clFinish` take none, and may spin a core while they block.
        if let Some(signal) = &slot.signal {
            // `wait=native`: sleep until the download's callback fires or
            // the timeout passes. Either way the event's own status is the
            // answer.
            let fired = signal
                .fired
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            drop(
                signal
                    .wake
                    .wait_timeout_while(fired, timeout, |fired| !*fired),
            );
            return self.poll(slot);
        }
        // What the trait's default does: poll every 100 us.
        let deadline = Instant::now() + timeout;
        loop {
            if self.poll(slot)? {
                return Ok(true);
            }
            if Instant::now() >= deadline {
                return Ok(false);
            }
            std::thread::sleep(Duration::from_micros(100));
        }
    }

    fn collect(
        &mut self,
        slot: &mut Slot,
        units: &[Unit],
        out: &mut Emit<'_, Out>,
    ) -> Result<(), String> {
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

impl Backend for OpenCl {
    fn read(&mut self, slot: &mut Slot, words: usize, into: &mut Vec<u32>) -> Result<(), String> {
        into.clear();
        into.extend_from_slice(&slot.host_out.words()[..words]);
        // Dropping the event is `clReleaseEvent`.
        slot.done = None;
        slot.signal = None;
        Ok(())
    }
}

fn main() -> std::process::ExitCode {
    gpu_harness::main("opencl", OpenCl::open)
}
