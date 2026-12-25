//! A Pipefitter device node on wgpu (the native Rust WebGPU implementation), with
//! a WGSL compute shader. wgpu runs on Metal, Vulkan, Direct3D 12 and OpenGL,
//! so this one device node covers several systems.
//!
//! ```bash
//! cargo run --release -- raw secs=5
//! cargo run --release -- pipe secs=5
//! ```
//!
//! Written against wgpu 31.0.1, pinned in Cargo.toml: `Device::poll`, the
//! mapping calls and the descriptors have changed shape between versions.
//!
//! How wgpu maps onto [`pipefitter::device::Device`]:
//!
//! - **Shared by the device threads:** one `wgpu::Device`, its `Queue` and
//!   the compute pipeline. They are `Send + Sync` handles, cheap to clone.
//! - **Slot:** an input and an output storage buffer, a read-back buffer the
//!   host can map, a small uniform buffer (the count), a bind group over
//!   them, a flag the mapping callback sets, and the index of the submission
//!   in flight.
//! - **`submit`:** `queue.write_buffer_with` for the input, an encoder with
//!   one compute pass and a copy of the output into the read-back buffer,
//!   `queue.submit` (which hands the work to the driver and returns at once),
//!   then `map_async` on the read-back buffer. The mapping completes when the
//!   submission has, so its callback is the "finished" signal.
//! - **`poll`:** `device.poll(PollType::Poll)`, which never blocks and is
//!   what runs the callback, then the flag.
//! - **`wait`:** with `wait=native`, `device.poll(PollType::Wait { .. })` on
//!   the slot's own submission index, which takes a timeout. Otherwise the
//!   trait's default (poll, sleep 100 µs).
//! - **`collect`:** copy out of the mapped range, then `unmap`: a mapped
//!   buffer cannot be the target of the next submission's copy.
//!
//! wgpu reports a refused call (a validation error, out of memory) to an
//! error handler, and panics if there is none. The handler installed here
//! keeps the first error, and `submit` and `poll` return it as `Err`.
//!
//! Switches of this crate's own, each kept so that its measurement can be
//! repeated on another backend: `loops=trusted`, `upload=copy`,
//! `buffers=direct`, `device=own`. Each is explained where it is read.

use gpu_harness::{Backend, Out, Spec, Unit, pack};
use pipefitter::device::{Device, Emit, Units};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

const SHADER: &str = include_str!("hash.wgsl");

/// `@workgroup_size` in hash.wgsl: words one workgroup does.
const GROUP: usize = 256;

/// What a slot's mapping callback has said about the submission in flight.
const PENDING: u8 = 0;
const MAPPED: u8 = 1;
const MAP_FAILED: u8 = 2;

/// What every device thread shares: the wgpu device, its queue, the pipeline
/// and the first error wgpu reported.
struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    /// Set by the error handler and the device-lost callback. It is never
    /// cleared: a validation error is a bug in this file and a lost device
    /// stays lost, so every later `submit` and `poll` fails too.
    failed: Arc<OnceLock<String>>,
    /// `buffers=direct`: the output buffer is mapped itself (see `slots`).
    direct: bool,
}

impl Gpu {
    fn open(spec: &Spec) -> Result<Self, String> {
        let direct = match spec.option("buffers") {
            None | Some("staged") => false,
            Some("direct") => true,
            Some(other) => return Err(format!("buffers=`{other}`: use staged or direct")),
        };
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        // The two set-up calls are futures (in a browser they must be). On
        // the native backends they are ready at once, so `pollster` is enough
        // and no async runtime is needed.
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|error| format!("wgpu: no adapter: {error}"))?;

        // A device gets the default limits unless more is asked for, whatever
        // the card can do: 128 MiB in one storage binding and 256 MiB in one
        // buffer. Ask for what a full slot needs, and say which limit is in
        // the way if the adapter does not have it (`request_device` would
        // panic, and a buffer over a limit is refused later, in `slots`).
        let (have, mut limits) = (adapter.limits(), wgpu::Limits::default());
        let bytes = spec.slot_bytes() as u64;
        if bytes > have.max_storage_buffer_binding_size || bytes > have.max_buffer_size {
            return Err(format!(
                "wgpu: a slot of {bytes} bytes is over the adapter's limits (storage binding {}, buffer {})",
                have.max_storage_buffer_binding_size, have.max_buffer_size
            ));
        }
        limits.max_storage_buffer_binding_size = limits.max_storage_buffer_binding_size.max(bytes);
        limits.max_buffer_size = limits.max_buffer_size.max(bytes);
        // A dispatch takes at most 65,535 workgroups per dimension by
        // default, and the Metal adapter this was written on allows no more.
        // The kernel dispatches along one dimension, so that and GROUP cap a
        // slot (at 64 MiB); a larger one needs a two-dimensional dispatch.
        let groups = spec.slot_words().div_ceil(GROUP) as u64;
        if groups > have.max_compute_workgroups_per_dimension as u64 {
            return Err(format!(
                "wgpu: a slot needs {groups} workgroups in one dispatch; the adapter allows {}",
                have.max_compute_workgroups_per_dimension
            ));
        }
        limits.max_compute_workgroups_per_dimension = limits.max_compute_workgroups_per_dimension.max(groups as u32);

        let features = if direct { wgpu::Features::MAPPABLE_PRIMARY_BUFFERS } else { wgpu::Features::empty() };
        if !adapter.features().contains(features) {
            return Err("wgpu: buffers=direct needs MAPPABLE_PRIMARY_BUFFERS, which this adapter does not have".into());
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("pipefitter device node"),
            required_features: features,
            required_limits: limits,
            ..Default::default()
        }))
        .map_err(|error| format!("wgpu: no device: {error}"))?;

        // Without a handler wgpu panics on the first refused call, and a
        // panic in device code fails a Pipefitter run whatever its error policy.
        // The handler runs on the thread that made the call, before the call
        // returns, so the error is there to read straight after.
        let failed = Arc::new(OnceLock::new());
        let cell = Arc::clone(&failed);
        device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
            let _ = cell.set(format!("wgpu: {error}"));
        }));
        // A lost device refuses every later call without reporting an error
        // (that is WebGPU's rule), and this callback runs only at a later
        // poll. So the first `Err` after a loss can be the plain "refused
        // with no error reported" of `refused` below; this names the cause
        // for the calls after it.
        let cell = Arc::clone(&failed);
        device.set_device_lost_callback(move |reason, message| {
            let _ = cell.set(format!("wgpu: the device was lost ({reason:?}): {message}"));
        });

        let source = wgpu::ShaderSource::Wgsl(SHADER.into());
        let descriptor = wgpu::ShaderModuleDescriptor { label: Some("hash"), source };
        let module = match spec.option("loops") {
            None | Some("bounded") => device.create_shader_module(descriptor),
            // Kept so the cost can be measured again. wgpu's shader
            // translator adds a counter to every loop, so that a shader from
            // a stranger cannot hang the GPU. In this kernel, which is all
            // loop, that took 40 % of the rate on an Apple M4; without it
            // the compute job ran at the native Metal kernel's rate. Bounds
            // checks on the buffers stay on (they cost nothing measurable
            // here).
            // SAFETY: the one loop in hash.wgsl ends after `rounds` passes.
            Some("trusted") => unsafe {
                let checks = wgpu::ShaderRuntimeChecks { force_loop_bounding: false, ..wgpu::ShaderRuntimeChecks::checked() };
                device.create_shader_module_trusted(descriptor, checks)
            },
            Some(other) => return Err(format!("loops=`{other}`: use bounded or trusted")),
        };
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("hash"),
            // No layout given: wgpu derives one from the shader's bindings.
            layout: None,
            module: &module,
            entry_point: Some("hash_words"),
            compilation_options: Default::default(),
            cache: None,
        });
        let gpu = Self { device, queue, pipeline, failed, direct };
        // A shader that does not compile lands in the handler too.
        gpu.check()?;
        if spec.index == 0 {
            let info = adapter.get_info();
            // The driver strings are empty on Metal.
            println!("wgpu 31.0.1 on {} ({:?}) {} {}", info.name, info.backend, info.driver, info.driver_info);
        }
        Ok(gpu)
    }

    /// The first error wgpu has reported on this device, if any.
    fn check(&self) -> Result<(), String> {
        match self.failed.get() {
            Some(error) => Err(error.clone()),
            None => Ok(()),
        }
    }

    /// The error for a call that was refused: what wgpu reported, or, when
    /// it reported nothing, what was being done.
    fn refused(&self, what: &str) -> String {
        match self.failed.get() {
            Some(error) => error.clone(),
            None => format!("wgpu: {what} was refused with no error reported (a lost device does that)"),
        }
    }
}

struct Slot {
    input: wgpu::Buffer,
    output: wgpu::Buffer,
    /// What the host maps to read the results: a buffer of its own that the
    /// submission copies the output into, or with `buffers=direct` the
    /// output buffer itself (a second handle to it).
    download: wgpu::Buffer,
    /// The count and the rounds, as the kernel's `Params`.
    params: wgpu::Buffer,
    bind: wgpu::BindGroup,
    /// Set by the `map_async` callback, on whichever thread is inside a
    /// wgpu call when the submission has finished.
    mapped: Arc<AtomicU8>,
    /// The submission in flight, as `queue.submit` named it (the timed wait
    /// takes it). `None`: nothing in flight.
    flying: Option<wgpu::SubmissionIndex>,
    /// With `upload=copy` only: the batch as the kernel reads it.
    host: Vec<u32>,
}

struct Wgpu {
    spec: Spec,
    gpu: Arc<Gpu>,
    /// `upload=copy`: see `submit`.
    upload_copy: bool,
}

/// One wgpu device for the process, opened by the first device thread to
/// ask. `main` owns it.
type Shared = Arc<OnceLock<Result<Arc<Gpu>, String>>>;

impl Wgpu {
    /// The factory: runs on the device thread.
    fn open(spec: &Spec, shared: &Shared) -> Result<Self, String> {
        let gpu = match spec.option("device") {
            None | Some("shared") => shared.get_or_init(|| Gpu::open(spec).map(Arc::new)).clone()?,
            // Kept so the two can be compared: a `wgpu::Device` (with its
            // own queue and pipeline) for each device thread. On an Apple M4
            // two device threads ran at the same rate either way.
            Some("own") => Arc::new(Gpu::open(spec)?),
            Some(other) => return Err(format!("device=`{other}`: use shared or own")),
        };
        let upload_copy = match spec.option("upload") {
            None | Some("staging") => false,
            Some("copy") => true,
            Some(other) => return Err(format!("upload=`{other}`: use staging or copy")),
        };
        Ok(Self { spec: spec.clone(), gpu, upload_copy })
    }

    /// Whether the slot's submission has finished, from the slot alone and
    /// not from the device's error state: Pipefitter waits for every slot in
    /// flight before it drops them, also after another call has failed, and
    /// leaks the slots and the device if that wait does not say "finished".
    fn finished(&self, slot: &Slot) -> Result<bool, String> {
        if slot.flying.is_none() {
            return Ok(true);
        }
        if slot.mapped.load(Ordering::Acquire) == PENDING {
            // Mapping callbacks run only inside wgpu calls (`device.poll` in
            // either form, and `queue.submit`): without this call the flag
            // never changes while every slot is busy. This form never
            // blocks. It runs the callbacks of every submission that has
            // finished, not just this slot's. The errors it returns are a
            // wait's (a timeout). A driver error inside it is not returned:
            // wgpu 31 panics there, handler or not. Metal's cannot fail at
            // that point; on other backends a lost device may arrive so.
            let _ = self.gpu.device.poll(wgpu::PollType::Poll);
        }
        match slot.mapped.load(Ordering::Acquire) {
            PENDING => Ok(false),
            MAPPED => Ok(true),
            _ => Err(self.gpu.refused("mapping the results")),
        }
    }
}

impl Device for Wgpu {
    type In = Vec<Unit>;
    type Unit = Unit;
    type Out = Out;
    type Slot = Slot;
    type Error = String;

    fn slots(&mut self) -> Result<Vec<Slot>, String> {
        use wgpu::BufferUsages as Use;
        let device = &self.gpu.device;
        let size = self.spec.slot_bytes() as u64;
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: buffer.as_entire_binding() }
        }
        let layout = self.gpu.pipeline.get_bind_group_layout(0);
        let slot = |_| {
            let input = buffer("input", size, Use::STORAGE | Use::COPY_DST);
            // In WebGPU a buffer the host maps for reading may be nothing
            // else but a copy target, so the kernel writes `output` and the
            // submission copies that into `download`. Every slot needs its
            // own: a buffer is mapped from when its submission finishes
            // until `collect`, and no submission may copy into it then.
            //
            // `buffers=direct` is kept so the copy's cost can be measured:
            // wgpu on a desktop (not WebGPU in a browser) can map a storage
            // buffer, which saves the copy and gave 9 to 11 % on a job that
            // moves 16 MiB each way on an Apple M4. On a card with memory of
            // its own it makes the kernel write host-visible memory instead.
            let (output, download) = if self.gpu.direct {
                let output = buffer("output", size, Use::STORAGE | Use::MAP_READ);
                (output.clone(), output)
            } else {
                (buffer("output", size, Use::STORAGE | Use::COPY_SRC), buffer("results", size, Use::MAP_READ | Use::COPY_DST))
            };
            let params = buffer("params", 8, Use::UNIFORM | Use::COPY_DST);
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("slot"),
                layout: &layout,
                entries: &[entry(0, &input), entry(1, &output), entry(2, &params)],
            });
            let host = if self.upload_copy { vec![0; self.spec.slot_words()] } else { Vec::new() };
            Slot { input, output, download, params, bind, mapped: Arc::new(AtomicU8::new(PENDING)), flying: None, host }
        };
        let slots = (0..self.spec.slots).map(slot).collect();
        // Creating a buffer or a bind group returns no error: one that was
        // refused (over a limit, out of memory) is in the handler.
        self.gpu.check()?;
        Ok(slots)
    }

    fn capacity(&self) -> usize {
        self.spec.capacity
    }

    fn unpack(item: Vec<Unit>, units: &mut Units<'_, Unit>) {
        units.extend(item);
    }

    fn submit(&mut self, slot: &mut Slot, units: &[Unit]) -> Result<(), String> {
        let gpu = &*self.gpu;
        gpu.check()?;
        let count: usize = units.iter().map(|unit| unit.data.len()).sum();
        let bytes = count as u64 * 4;

        // The upload. `write_buffer_with` hands out staging memory that the
        // queue copies into `input` at the next `queue.submit`, so the units
        // are packed straight into it: one copy on this thread. (wgpu makes
        // that staging memory anew for every call, and copies it to `input`
        // on the GPU. For 16 MiB `submit` took three times as long as
        // native Metal's, which writes the buffer the kernel reads.)
        if self.upload_copy {
            // Kept so the measurement can be repeated: pack into host memory
            // of the slot's, then `write_buffer`, which copies it again.
            // 13 to 15 % slower on a job that moves 16 MiB each way.
            pack(units, &mut slot.host);
            gpu.queue.write_buffer(&slot.input, 0, bytemuck::cast_slice(&slot.host[..count]));
        } else {
            let size = wgpu::BufferSize::new(bytes).ok_or("wgpu: a submission with no words")?;
            let mut staging = gpu.queue.write_buffer_with(&slot.input, 0, size).ok_or_else(|| gpu.refused("the upload"))?;
            let mut at = 0;
            for unit in units {
                let unit: &[u8] = bytemuck::cast_slice(&unit.data);
                staging.slice(at..at + unit.len()).copy_from_slice(unit);
                at += unit.len();
            }
        }
        gpu.queue.write_buffer(&slot.params, 0, bytemuck::cast_slice(&[count as u32, self.spec.rounds]));

        // An encoder is used once. Encoding is host work only.
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&gpu.pipeline);
            pass.set_bind_group(0, &slot.bind, &[]);
            // Whole workgroups: the kernel skips the words past `count`.
            pass.dispatch_workgroups(count.div_ceil(GROUP) as u32, 1, 1);
        }
        if !gpu.direct {
            encoder.copy_buffer_to_buffer(&slot.output, 0, &slot.download, 0, bytes);
        }
        // The hand-over: `queue.submit` gives the writes above and the
        // commands to the driver and returns without waiting. There is no
        // separate flush. (`device.poll` with a wait is the call that would
        // block: never here.) Leaving it out does not hang: the mapping
        // below then completes at the next poll, and `collect` reads
        // whatever the buffer held before.
        let index = gpu.queue.submit([encoder.finish()]);
        // A refused submission queued nothing, so there is nothing to wait
        // for before returning the error.
        gpu.check()?;
        let index = index.ok_or_else(|| gpu.refused("the submission"))?;

        // After `queue.submit`, not before: a buffer the queue has work for
        // is mapped when that work has finished, and the callback says so.
        // Mapped before the submit it would be mapped at once, and the
        // submission refused for copying into a mapped buffer.
        slot.mapped.store(PENDING, Ordering::Release);
        let mapped = Arc::clone(&slot.mapped);
        slot.download.map_async(wgpu::MapMode::Read, ..bytes, move |result| {
            mapped.store(if result.is_ok() { MAPPED } else { MAP_FAILED }, Ordering::Release);
        });
        slot.flying = Some(index);
        Ok(())
    }

    fn poll(&mut self, slot: &mut Slot) -> Result<bool, String> {
        // A lost device is an error from here.
        self.gpu.check()?;
        self.finished(slot)
    }

    fn wait(&mut self, slot: &mut Slot, timeout: Duration) -> Result<bool, String> {
        let deadline = Instant::now() + timeout;
        loop {
            if self.finished(slot)? {
                return Ok(true);
            }
            let now = Instant::now();
            if now >= deadline {
                return Ok(false);
            }
            match &slot.flying {
                // wgpu's wait takes a submission and a timeout, and on Metal
                // it sleeps (on a condition variable the command buffer's
                // completion signals). It returns `Ok` when the submission
                // has finished and `PollError::Timeout` when the time is up;
                // either way the flag decides, at the top of the loop.
                Some(index) if self.spec.native_wait => {
                    let wait = wgpu::PollType::Wait { submission_index: Some(index.clone()), timeout: Some(deadline - now) };
                    if self.gpu.device.poll(wait).is_ok() {
                        // Finished, but another device thread sharing the
                        // device may be the one running this slot's
                        // callback: let it, rather than spin.
                        std::thread::yield_now();
                    }
                }
                // What the trait's default does: sleep 100 µs between polls.
                _ => std::thread::sleep(Duration::from_micros(100)),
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

impl Backend for Wgpu {
    fn read(&mut self, slot: &mut Slot, words: usize, into: &mut Vec<u32>) -> Result<(), String> {
        into.clear();
        {
            let view = slot
                .download
                .get_mapped_range(..words as u64 * 4)
                .map_err(|error| format!("wgpu: reading the results: {error}"))?;
            // A mapping starts on a multiple of 8 bytes, so this cast does
            // not fail; `try_` because the plain cast would panic if it did.
            let results: &[u32] = bytemuck::try_cast_slice(&view).map_err(|error| format!("wgpu: the mapped results: {error}"))?;
            into.extend_from_slice(results);
            // The view ends here: `unmap` panics while one is alive.
        }
        // Give the buffer back to the GPU. Without this the slot's next
        // submission is refused ("buffer is still mapped").
        slot.download.unmap();
        slot.flying = None;
        Ok(())
    }
}

fn main() -> std::process::ExitCode {
    // What the device threads share is owned here, by the closure: the last
    // handle is dropped on the main thread after the device threads have
    // been joined, never by a device thread on its way out.
    let shared: Shared = Arc::new(OnceLock::new());
    gpu_harness::main("wgpu", move |spec| Wgpu::open(spec, &shared))
}
