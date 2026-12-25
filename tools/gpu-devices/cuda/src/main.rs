//! A Pipefitter device node for CUDA, through the driver API (the `cudarc`
//! bindings).
//!
//! ```bash
//! cargo run --release -- raw secs=5
//! cargo run --release -- pipe secs=5
//! ```
//!
//! The job, the pipeline around the device node, the checks and the options
//! come from the `gpu-harness` crate. This file is the CUDA side only:
//!
//! - **Factory** ([`Cuda::open`], on the device thread): retain the card's
//!   primary context, which makes it current on this thread, compile the
//!   kernel with NVRTC and load it. Two device threads get the same primary
//!   context; the driver counts the holders.
//! - **Slot**: a stream, an event, a page-locked host buffer each way
//!   (`cuMemHostAlloc`) and a device buffer each way, made once at capacity.
//! - **`submit`**: copy the units into the slot's host buffer, then on the
//!   slot's stream `cuMemcpyHtoDAsync`, `cuLaunchKernel`, `cuMemcpyDtoHAsync`
//!   and `cuEventRecord`. Each returns once the work is queued. CUDA has no
//!   flush: a call on a stream hands the work to the card.
//! - **`poll`**: `cuEventQuery`.
//! - **`wait`**: CUDA has no wait with a timeout (`cuEventSynchronize` and
//!   `cuStreamSynchronize` take none), so the default is the polling loop.
//!   `wait=native` builds a timed wait from `cuLaunchHostFunc` and a
//!   condition variable.
//! - **`collect`**: read the slot's host buffer.
//!
//! Only the context comes from the binding's safe layer. Streams, events,
//! memory and copies are the driver's own calls (`cudarc::driver::result`),
//! because the safe layer waits where a device node must not: see [`Host`].
//!
//! What was measured on an NVIDIA RTX 3080 Ti Laptop GPU (driver 620.85,
//! CUDA 13.2), and is the reason for the choices below:
//!
//! - From ordinary memory `submit` waited for its own kernel (22 ms a call
//!   against 1.6 ms), which turns three slots into one: 18 % less where the
//!   GPU was the limit and 20 to 40 % less on a job that moves 16 MiB each
//!   way. From page-locked memory it never waited.
//! - Write-combined page-locked memory, which is what the binding's own
//!   `alloc_pinned` gives, took 63 ms to read 16 MiB back in `collect`
//!   against 1.3 ms: 15 to 19 times less work done. For the upload buffer
//!   alone it was the faster memory, by 19 % in a bare loop over that job
//!   (`memory=wc-in`).
//! - A stream for each slot gave 10 % more than one stream for all slots
//!   where the GPU was the limit, and 40 % more in a bare loop with kernels
//!   of a fifth of a millisecond. It made no difference to the copy-heavy
//!   job.
//! - `cuEventSynchronize` as the wait held the device thread at a whole
//!   core, against 0.17 of a core for the polling loop at the same rate,
//!   under every scheduling flag of the context (`CU_CTX_SCHED_BLOCKING_SYNC`
//!   too). It slept (0.19) only when the event had been created with
//!   `CU_EVENT_BLOCKING_SYNC`. Either way it takes no timeout.
//! - The wait built on `cuLaunchHostFunc` (`wait=native`) sleeps, and gave
//!   the rate and the processor time of the polling loop for kernels of
//!   19 ms. For kernels under a millisecond it gave between nothing and 8 %.
//!   The polling loop is the one to use.
//!
//! Options of this crate's own, beside the harness's, kept so that those
//! measurements can be repeated on another card or driver:
//!
//! - `memory=`: `pinned` (the default), `plain` (ordinary memory), `wc`
//!   (page-locked and write-combined both ways) or `wc-in` (write-combined
//!   for the upload only).
//! - `streams=`: `slot` (a stream for each slot, the default) or `shared`
//!   (one stream for all the slots of a device thread).
//! - `sync=`: makes `wait` call `cuEventSynchronize`. `auto`, `spin`, `yield`
//!   or `blocking` set that scheduling flag on the context; `event` leaves
//!   the context alone and creates the events with `CU_EVENT_BLOCKING_SYNC`.
//!   The call ignores the timeout, so this is for measuring only.

use cudarc::driver::CudaContext;
use cudarc::driver::result::{self, DriverError};
use cudarc::driver::sys;
use cudarc::nvrtc::compile_ptx;
use gpu_harness::{Backend, Out, Spec, Unit, pack};
use pipefitter::device::{Device, Emit, Units};
use std::ffi::c_void;
use std::rc::Rc;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// The kernel, compiled when the device is opened: no build step.
const KERNEL: &str = include_str!("hash.cu");
/// Threads in a block; the grid is as many blocks as cover the words.
const BLOCK: usize = 256;

/// Names the driver call in the error its result becomes.
fn failed(call: &'static str) -> impl Fn(DriverError) -> String {
    move |error| format!("{call}: {error}")
}

/// What a slot's host buffers are made of (`memory=`).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Memory {
    Pinned,
    /// Page-locked and write-combined, both ways.
    WriteCombined,
    /// Write-combined for the upload only (`memory=wc-in`).
    WriteCombinedIn,
    Plain,
}

/// Host memory one slot owns for one direction.
///
/// Page-locked memory from `cuMemHostAlloc` is what makes the asynchronous
/// copies asynchronous: the driver moves it to and from the card later, with
/// no staging copy, while `submit` has long returned. For ordinary
/// (pageable) memory NVIDIA's documentation says only that an asynchronous
/// copy "might be synchronous with respect to host". On the card measured
/// it was: `submit` took as long as its own kernel.
///
/// The binding's own `PinnedHostSlice` is not used, for two reasons. Its
/// `as_slice` and `as_mut_slice` call `cuEventSynchronize`, and so does its
/// `Drop`. And it allocates with `CU_MEMHOSTALLOC_WRITECOMBINED`, which the
/// host cannot read at any speed: right for an upload buffer at best, and
/// wrong for the download buffer that `collect` reads.
struct Host {
    at: *mut u32,
    words: usize,
    /// `Some`: `at` is this vector's ordinary memory (`memory=plain`).
    /// `None`: it is page-locked and freed with `cuMemFreeHost`.
    plain: Option<Vec<u32>>,
}

impl Host {
    /// `upload`: the host only writes this buffer.
    fn new(words: usize, memory: Memory, upload: bool) -> Result<Self, String> {
        let flags = match memory {
            Memory::Plain => {
                let mut plain = vec![0u32; words];
                return Ok(Self {
                    at: plain.as_mut_ptr(),
                    words,
                    plain: Some(plain),
                });
            }
            Memory::WriteCombined => sys::CU_MEMHOSTALLOC_WRITECOMBINED,
            Memory::WriteCombinedIn if upload => sys::CU_MEMHOSTALLOC_WRITECOMBINED,
            Memory::Pinned | Memory::WriteCombinedIn => 0,
        };
        // SAFETY: the context is current on this thread; the size is not 0.
        let at = unsafe { result::malloc_host(words.max(1) * 4, flags) }
            .map_err(failed("cuMemHostAlloc"))?
            .cast::<u32>();
        // SAFETY: `at` is `words` words that nothing else knows of yet. They
        // are zeroed so that a slice over them is a slice of numbers.
        unsafe { at.write_bytes(0, words) };
        Ok(Self {
            at,
            words,
            plain: None,
        })
    }

    fn words(&self) -> &[u32] {
        // SAFETY: `at` points to `words` words that live as long as `self`.
        // A vector's buffer does not move when the vector does.
        unsafe { std::slice::from_raw_parts(self.at, self.words) }
    }

    fn words_mut(&mut self) -> &mut [u32] {
        // SAFETY: as above, and `self` is borrowed mutably.
        unsafe { std::slice::from_raw_parts_mut(self.at, self.words) }
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        if self.plain.is_none() {
            // SAFETY: from `cuMemHostAlloc`, freed once. Pipefitter drops a slot
            // only after `wait` said its work had finished (one that never
            // finishes is leaked), so no copy is using the memory. There is
            // nobody to give an error to.
            let _ = unsafe { result::free_host(self.at.cast()) };
        }
    }
}

/// Memory on the card, from `cuMemAlloc`.
struct DeviceBuffer(sys::CUdeviceptr);

impl DeviceBuffer {
    fn new(bytes: usize) -> Result<Self, String> {
        // SAFETY: the context is current on this thread; the size is not 0.
        unsafe { result::malloc_sync(bytes.max(4)) }
            .map(Self)
            .map_err(failed("cuMemAlloc"))
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        // SAFETY: from `cuMemAlloc`, freed once, with the slot's work done.
        let _ = unsafe { result::free_sync(self.0) };
    }
}

/// A stream: work queued on one runs in the order it was queued, and work on
/// different streams may overlap.
struct Stream(sys::CUstream);

impl Stream {
    fn new() -> Result<Self, String> {
        // `CU_STREAM_NON_BLOCKING`: no implicit waiting on the default stream.
        result::stream::create(result::stream::StreamKind::NonBlocking)
            .map(Self)
            .map_err(failed("cuStreamCreate"))
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: made by `cuStreamCreate`, destroyed once. `cuStreamDestroy`
        // does not wait: the driver frees a stream when its work is done.
        let _ = unsafe { result::stream::destroy(self.0) };
    }
}

struct Event(sys::CUevent);

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: made by `cuEventCreate`, destroyed once.
        let _ = unsafe { result::event::destroy(self.0) };
    }
}

/// The loaded kernel code, unloaded before the context goes.
struct Module(sys::CUmodule);

impl Drop for Module {
    fn drop(&mut self) {
        // SAFETY: from `cuModuleLoadData`, unloaded once, with nothing of it
        // in flight (the slots have gone before the device).
        let _ = unsafe { result::module::unload(self.0) };
    }
}

/// With `wait=native`: how many of a slot's submissions have had their host
/// function run. Counted on a thread of the driver's.
#[derive(Default)]
struct Finished {
    count: Mutex<u64>,
    changed: Condvar,
}

/// The host function `cuLaunchHostFunc` queues behind a submission. The
/// driver calls it on a thread of its own once everything before it on the
/// stream has finished. It may not call CUDA, and the stream waits for it to
/// return, so it only counts and wakes `wait`.
unsafe extern "C" fn notify(data: *mut c_void) {
    // SAFETY: `data` is the `Arc::into_raw` of `enqueue`, handed to exactly
    // one call of this function.
    let finished = unsafe { Arc::from_raw(data.cast::<Finished>()) };
    // A poisoned lock still holds the count; a panic must not cross into C.
    *finished
        .count
        .lock()
        .unwrap_or_else(PoisonError::into_inner) += 1;
    finished.changed.notify_all();
}

/// Everything one submission in flight needs, made once at full capacity.
struct Slot {
    /// A stream of its own (unless `streams=shared`), so that this slot's
    /// upload can overlap another slot's kernel or download.
    stream: Rc<Stream>,
    /// Recorded behind the download: complete when the submission is.
    event: Event,
    host_in: Host,
    host_out: Host,
    input: DeviceBuffer,
    output: DeviceBuffer,
    /// Set once `cuEventRecord` has succeeded, cleared when the results are
    /// read. The driver's documentation says an event that was never
    /// recorded queries as complete too, so the event alone might do; the
    /// flag does not depend on that and saves a driver call for an empty
    /// slot.
    in_flight: bool,
    /// With `wait=native` only: what `wait` sleeps on.
    finished: Option<Arc<Finished>>,
    /// Submissions that had a host function queued, to compare with its
    /// count. A flag would not do: `poll` can see a submission complete, and
    /// the slot be submitted again, before the last host function has run.
    notified: u64,
}

struct Cuda {
    spec: Spec,
    function: sys::CUfunction,
    memory: Memory,
    /// `streams=shared`: the one stream every slot uses.
    shared: Option<Rc<Stream>>,
    /// `sync=`: `wait` is `cuEventSynchronize`.
    sync: bool,
    // Fields are dropped in this order: the module before the context it
    // was loaded into.
    _module: Module,
    /// The card's primary context, released (`cuDevicePrimaryCtxRelease`)
    /// when this is dropped: on the device thread, after the slots.
    context: Arc<CudaContext>,
}

impl Cuda {
    /// The factory: runs on the device thread.
    fn open(spec: &Spec) -> Result<Self, String> {
        // One submission is one launch, whose count is a 32-bit number.
        if spec.slot_words() > u32::MAX as usize {
            return Err(format!(
                "{} words in a submission are more than one launch may cover",
                spec.slot_words()
            ));
        }
        let choice = |name: &str, default: &str| spec.option(name).unwrap_or(default).to_string();
        let memory = match choice("memory", "pinned").as_str() {
            "pinned" => Memory::Pinned,
            "wc" => Memory::WriteCombined,
            "wc-in" => Memory::WriteCombinedIn,
            "plain" => Memory::Plain,
            other => return Err(format!("memory=`{other}`: use pinned, plain, wc or wc-in")),
        };
        let shared = match choice("streams", "slot").as_str() {
            "slot" => false,
            "shared" => true,
            other => return Err(format!("streams=`{other}`: use slot or shared")),
        };
        use sys::CUctx_flags as Sched;
        let sched = match spec.option("sync") {
            None => None,
            Some("auto") => Some(Sched::CU_CTX_SCHED_AUTO),
            Some("spin") => Some(Sched::CU_CTX_SCHED_SPIN),
            Some("yield") => Some(Sched::CU_CTX_SCHED_YIELD),
            Some("blocking") => Some(Sched::CU_CTX_SCHED_BLOCKING_SYNC),
            // The context's flag is left as it is, and the slots' events are
            // made with `CU_EVENT_BLOCKING_SYNC` instead.
            Some("event") => Some(Sched::CU_CTX_SCHED_AUTO),
            Some(other) => {
                return Err(format!(
                    "sync=`{other}`: use auto, spin, yield, blocking or event"
                ));
            }
        };

        // `cuInit`, then `cuDevicePrimaryCtxRetain` on the first card and
        // `cuCtxSetCurrent` on this thread. Every device thread of the
        // process gets the same context, and the driver destroys it when the
        // last of them has released it. (The binding panics, rather than
        // returning an error, if the CUDA libraries cannot be loaded.)
        let context = CudaContext::new(0).map_err(failed("opening CUDA device 0"))?;
        if let Some(sched) = sched {
            // How a blocking call of this context waits: `cuCtxSetFlags`.
            context.set_flags(sched).map_err(failed("cuCtxSetFlags"))?;
        }

        // NVRTC compiles the source to PTX, and the driver compiles that
        // for the card when the module is loaded. No `--gpu-architecture`
        // is given: one card's would be refused by an older card, and this
        // kernel gains nothing from a newer one. A failed build carries
        // the compiler's log.
        let ptx = compile_ptx(KERNEL).map_err(|error| format!("nvrtc: {error}"))?;
        let image = ptx.as_bytes().ok_or("nvrtc: no PTX image")?;
        // SAFETY: the image is NVRTC's, which ends it with a zero byte.
        let module = unsafe { result::module::load_data(image.as_ptr().cast()) }
            .map(Module)
            .map_err(failed("cuModuleLoadData"))?;
        // SAFETY: the module is loaded and stays so for as long as `self`.
        let function = unsafe { result::module::get_function(module.0, c"hash_words".to_owned()) }
            .map_err(failed("cuModuleGetFunction"))?;

        let shared = if shared {
            Some(Rc::new(Stream::new()?))
        } else {
            None
        };
        Ok(Self {
            spec: spec.clone(),
            function,
            memory,
            shared,
            sync: sched.is_some(),
            _module: module,
            context,
        })
    }

    fn slot(&self) -> Result<Slot, String> {
        let stream = match &self.shared {
            Some(shared) => Rc::clone(shared),
            None => Rc::new(Stream::new()?),
        };
        // No timing: the event is only ever asked whether it is complete.
        // `CU_EVENT_BLOCKING_SYNC` matters to `cuEventSynchronize` alone.
        use sys::CUevent_flags as Flags;
        let flags = if self.spec.option("sync") == Some("event") {
            Flags::CU_EVENT_BLOCKING_SYNC
        } else {
            Flags::CU_EVENT_DISABLE_TIMING
        };
        let event = result::event::create(flags)
            .map(Event)
            .map_err(failed("cuEventCreate"))?;
        let words = self.spec.slot_words();
        Ok(Slot {
            stream,
            event,
            host_in: Host::new(words, self.memory, true)?,
            host_out: Host::new(words, self.memory, false)?,
            input: DeviceBuffer::new(words * 4)?,
            output: DeviceBuffer::new(words * 4)?,
            in_flight: false,
            finished: self.spec.native_wait.then(Arc::default),
            notified: 0,
        })
    }

    /// Queues the upload, the kernel and the download of `words` words on
    /// the slot's stream and records the slot's event behind them. No call
    /// here waits for the work (with page-locked host memory).
    fn enqueue(&self, slot: &mut Slot, words: usize) -> Result<(), String> {
        let stream = slot.stream.0;
        // The kernel's arguments: `cuLaunchKernel` takes a pointer to each
        // and copies the values before it returns.
        let (mut input, mut output, mut rounds, mut count) =
            (slot.input.0, slot.output.0, self.spec.rounds, words as u32);
        let mut arguments = [
            (&raw mut input).cast::<c_void>(),
            (&raw mut output).cast::<c_void>(),
            (&raw mut rounds).cast::<c_void>(),
            (&raw mut count).cast::<c_void>(),
        ];
        let blocks = words.div_ceil(BLOCK) as u32;
        // SAFETY: the stream, the buffers and the function are this slot's
        // or the device's and outlive the submission. The driver reads
        // `host_in` and writes `host_out` after these calls return: both
        // belong to the slot, which is not touched again until `poll` says
        // the event behind the download is complete.
        unsafe {
            result::memcpy_htod_async(slot.input.0, &slot.host_in.words()[..words], stream)
                .map_err(failed("cuMemcpyHtoDAsync"))?;
            result::launch_kernel(
                self.function,
                (blocks, 1, 1),
                (BLOCK as u32, 1, 1),
                0,
                stream,
                &mut arguments,
            )
            .map_err(failed("cuLaunchKernel"))?;
            result::memcpy_dtoh_async(
                &mut slot.host_out.words_mut()[..words],
                slot.output.0,
                stream,
            )
            .map_err(failed("cuMemcpyDtoHAsync"))?;
            // No flush follows: each call above has already handed its work
            // to the card. The event completes when all of it has.
            result::event::record(slot.event.0, stream).map_err(failed("cuEventRecord"))?;
        }
        if let Some(finished) = &slot.finished {
            // Queued last, so it runs when the event is already complete.
            // The host function owns one reference: it may run after `poll`
            // has seen the event and the slot has moved on.
            let theirs = Arc::into_raw(Arc::clone(finished)).cast_mut();
            // SAFETY: `notify` takes back the reference it is handed here.
            if let Err(error) =
                unsafe { result::stream::launch_host_function(stream, notify, theirs.cast()) }
            {
                // SAFETY: it was not queued, so the reference is still ours.
                drop(unsafe { Arc::from_raw(theirs) });
                return Err(failed("cuLaunchHostFunc")(error));
            }
            slot.notified += 1;
        }
        Ok(())
    }
}

impl Device for Cuda {
    type In = Vec<Unit>;
    type Unit = Unit;
    type Out = Out;
    type Slot = Slot;
    type Error = String;

    fn slots(&mut self) -> Result<Vec<Slot>, String> {
        let slots = (0..self.spec.slots)
            .map(|_| self.slot())
            .collect::<Result<Vec<_>, _>>()?;
        let name = self.context.name().map_err(failed("cuDeviceGetName"))?;
        let mut flags = 0;
        // SAFETY: the context is current, and `flags` is valid to write.
        unsafe { sys::cuCtxGetFlags(&mut flags) }
            .result()
            .map_err(failed("cuCtxGetFlags"))?;
        println!(
            "cuda device {}: {name}; host memory {:?}, {}, context flags {flags:#x}",
            self.spec.index,
            self.memory,
            if self.shared.is_some() {
                "one stream for all slots"
            } else {
                "a stream per slot"
            },
        );
        Ok(slots)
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
        if let Err(error) = self.enqueue(slot, words) {
            // Part of the submission may be queued and using the slot's
            // memory: `cuStreamSynchronize` waits for it. Blocking is right
            // here, on the way to an error, and nowhere else.
            // SAFETY: the stream is this slot's.
            let _ = unsafe { result::stream::synchronize(slot.stream.0) };
            return Err(error);
        }
        slot.in_flight = true;
        Ok(())
    }

    fn poll(&mut self, slot: &mut Slot) -> Result<bool, String> {
        if !slot.in_flight {
            return Ok(true);
        }
        // `cuEventQuery` never blocks. Not ready is its own result; any
        // other error is the one the work on the stream ended with.
        // SAFETY: the event is this slot's.
        match unsafe { result::event::query(slot.event.0) } {
            Ok(()) => Ok(true),
            Err(DriverError(sys::cudaError_enum::CUDA_ERROR_NOT_READY)) => Ok(false),
            Err(error) => Err(failed("cuEventQuery")(error)),
        }
    }

    fn wait(&mut self, slot: &mut Slot, timeout: Duration) -> Result<bool, String> {
        if self.sync && slot.in_flight {
            // `sync=`, for measuring only: `cuEventSynchronize` has no
            // timeout, so the loop cannot look at its other slots meanwhile.
            // SAFETY: the event is this slot's.
            unsafe { result::event::synchronize(slot.event.0) }
                .map_err(failed("cuEventSynchronize"))?;
            return Ok(true);
        }
        if let Some(finished) = &slot.finished {
            // `wait=native`: sleep until this submission's host function has
            // run or the timeout passes. Either way the event is the answer.
            let count = finished
                .count
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            drop(
                finished
                    .changed
                    .wait_timeout_while(count, timeout, |count| *count < slot.notified),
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

impl Backend for Cuda {
    fn read(&mut self, slot: &mut Slot, words: usize, into: &mut Vec<u32>) -> Result<(), String> {
        into.clear();
        // The download was queued by `submit`: the results are already in
        // the slot's host memory.
        into.extend_from_slice(&slot.host_out.words()[..words]);
        slot.in_flight = false;
        Ok(())
    }
}

fn main() -> std::process::ExitCode {
    gpu_harness::main("cuda", Cuda::open)
}
