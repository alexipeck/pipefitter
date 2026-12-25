//! A Pipefitter `Device` on a real CUDA GPU. A slot is a stream, an event, pinned
//! host buffers and device buffers, all sized at capacity and reused.
//! `submit` queues the upload, the kernel(s) and the download, and records
//! the event; `poll` queries it. Raw driver calls for copies, so nothing
//! synchronizes behind our back.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{SyncSender, TrySendError};
use std::sync::{Arc, Mutex};

use cudarc::driver::sys::{CUdeviceptr, cudaError_enum};
use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaStream, DriverError, LaunchConfig, PinnedHostSlice, PushKernelArg,
    result,
};
use pipefitter::device::{Device, Emit, Units};

use crate::jobs::{Job, Kind, payload_word, unit_id, unit_weight};

const SOURCE: &str = include_str!("kernels.cu");

fn err(e: impl std::fmt::Display) -> String {
    format!("cuda: {e}")
}

/// Device memory, freed on drop.
struct DevBuf {
    ptr: CUdeviceptr,
}

impl DevBuf {
    fn new(bytes: usize) -> Result<Self, String> {
        let ptr = unsafe { result::malloc_sync(bytes.max(4)) }.map_err(err)?;
        Ok(Self { ptr })
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        unsafe {
            let _ = result::free_sync(self.ptr);
        }
    }
}

pub struct Slot {
    stream: Arc<CudaStream>,
    event: CudaEvent,
    busy: bool,
    units_h: PinnedHostSlice<u64>,
    out_h: PinnedHostSlice<u32>,
    units_d: DevBuf,
    out_d: DevBuf,
    /// stream: offsets (words) per unit, the payload and its echo.
    offsets_h: Option<PinnedHostSlice<u32>>,
    offsets_d: Option<DevBuf>,
    payload_h: Option<PinnedHostSlice<u32>>,
    payload_d: Option<DevBuf>,
    echo_h: Option<PinnedHostSlice<u32>>,
    echo_d: Option<DevBuf>,
    /// cliff: the batch's shared table.
    table_d: Option<DevBuf>,
}

/// Counters shared with the harness.
#[derive(Default)]
pub struct Checks {
    pub checked: AtomicU64,
    pub wrong: AtomicU64,
    /// Samples the checker could not keep up with (never slows the device).
    pub dropped: AtomicU64,
    pub batches: AtomicU64,
}

pub struct Options {
    pub job: Arc<Job>,
    pub slots: usize,
    /// Check one unit in this many on the host.
    pub check_every: u32,
    /// Where sampled results go to be recomputed, off the device thread.
    pub samples: Option<SyncSender<Sample>>,
    /// Fail this device's collect number N (1-based), for Retire tests.
    pub fail_collect_at: Option<u64>,
    /// Spin in `wait` (precise) instead of the default 100 µs polling.
    pub spin_wait: bool,
    pub checks: Arc<Checks>,
}

pub struct GpuDevice {
    ctx: Arc<CudaContext>,
    opts: Options,
    funcs: Vec<CudaFunction>,
    grid_d: Option<DevBuf>,
    /// stream: prefix sums of the fixed payload words.
    prefix: Arc<Vec<u32>>,
    collects: u64,
}

impl GpuDevice {
    /// Runs on the device's own thread (Pipefitter calls the factory there).
    pub fn new(opts: Options, grid_h: Arc<Vec<u8>>, prefix: Arc<Vec<u32>>) -> Result<Self, String> {
        let ctx = CudaContext::new(0).map_err(err)?;
        unsafe { ctx.disable_event_tracking() };
        let ptx = cudarc::nvrtc::compile_ptx_with_opts(
            SOURCE,
            cudarc::nvrtc::CompileOptions {
                fmad: Some(false),
                arch: Some("compute_89"),
                ..Default::default()
            },
        )
        .map_err(err)?;
        let module = ctx.load_module(ptx).map_err(err)?;
        let names: &[&str] = match opts.job.kind {
            Kind::Compute | Kind::Tiny => &["compute"],
            Kind::Burn => &["burn"],
            Kind::Cliff => &["cliff_fill", "cliff_probe"],
            Kind::Stream => &["stream_sum"],
            Kind::March => &["march"],
        };
        let funcs = names
            .iter()
            .map(|n| module.load_function(n).map_err(err))
            .collect::<Result<Vec<_>, _>>()?;
        let grid_d = if opts.job.kind == Kind::March {
            let buf = DevBuf::new(grid_h.len())?;
            unsafe { result::memcpy_htod_sync(buf.ptr, &grid_h[..]) }.map_err(err)?;
            Some(buf)
        } else {
            None
        };
        Ok(Self { ctx, opts, funcs, grid_d, prefix, collects: 0 })
    }

    fn pinned<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
        &self,
        len: usize,
    ) -> Result<PinnedHostSlice<T>, String> {
        unsafe { self.ctx.alloc_pinned::<T>(len.max(1)) }.map_err(err)
    }

    fn launch(&self, slot: &Slot, n: u32) -> Result<(), String> {
        let job = &*self.opts.job;
        let cfg = LaunchConfig { grid_dim: (n, 1, 1), block_dim: (job.threads, 1, 1), shared_mem_bytes: 0 };
        let stream = &slot.stream;
        unsafe {
            match job.kind {
                Kind::Compute | Kind::Tiny | Kind::Burn => {
                    let mut l = stream.launch_builder(&self.funcs[0]);
                    l.arg(&slot.units_d.ptr).arg(&n).arg(&slot.out_d.ptr).arg(&job.iters);
                    l.launch(cfg).map_err(err)?;
                }
                Kind::Cliff => {
                    let table = slot.table_d.as_ref().expect("cliff table").ptr;
                    let mut l = stream.launch_builder(&self.funcs[0]);
                    l.arg(&slot.units_d.ptr).arg(&n).arg(&table).arg(&job.words);
                    l.launch(cfg).map_err(err)?;
                    let mut l = stream.launch_builder(&self.funcs[1]);
                    l.arg(&slot.units_d.ptr).arg(&n).arg(&table).arg(&job.words).arg(&job.hops).arg(&slot.out_d.ptr);
                    l.launch(cfg).map_err(err)?;
                }
                Kind::Stream => {
                    let offsets = slot.offsets_d.as_ref().expect("offsets").ptr;
                    let payload = slot.payload_d.as_ref().expect("payload").ptr;
                    let echo: CUdeviceptr = slot.echo_d.as_ref().map_or(0, |b| b.ptr);
                    let mut l = stream.launch_builder(&self.funcs[0]);
                    l.arg(&slot.units_d.ptr).arg(&offsets).arg(&n).arg(&payload).arg(&echo).arg(&slot.out_d.ptr);
                    l.launch(cfg).map_err(err)?;
                }
                Kind::March => {
                    let grid = self.grid_d.as_ref().expect("grid").ptr;
                    let mut l = stream.launch_builder(&self.funcs[0]);
                    l.arg(&slot.units_d.ptr).arg(&n).arg(&grid).arg(&job.side).arg(&job.max_steps).arg(&slot.out_d.ptr);
                    l.launch(cfg).map_err(err)?;
                }
            }
        }
        Ok(())
    }

    fn query(event: &CudaEvent) -> Result<bool, String> {
        match unsafe { result::event::query(event.cu_event()) } {
            Ok(()) => Ok(true),
            Err(DriverError(cudaError_enum::CUDA_ERROR_NOT_READY)) => Ok(false),
            Err(e) => Err(err(e)),
        }
    }
}

impl Device for GpuDevice {
    type In = Vec<u64>;
    type Unit = u64;
    /// One output per batch: the ids it held.
    type Out = Vec<u64>;
    type Slot = Slot;
    type Error = String;

    fn slots(&mut self) -> Result<Vec<Slot>, String> {
        let job = self.opts.job.clone();
        let cap = job.capacity;
        let units = job.max_units();
        (0..self.opts.slots.max(1))
            .map(|_| {
                let stream = self.ctx.new_stream().map_err(err)?;
                let event = self.ctx.new_event(None).map_err(err)?;
                let stream_job = job.kind == Kind::Stream;
                let words = cap * 256;
                let payload_h = if stream_job {
                    let mut p = self.pinned::<u32>(words)?;
                    for (i, w) in p.as_mut_slice().map_err(err)?.iter_mut().enumerate() {
                        *w = payload_word(i);
                    }
                    Some(p)
                } else {
                    None
                };
                Ok(Slot {
                    event,
                    busy: false,
                    units_h: self.pinned(units)?,
                    out_h: self.pinned(units)?,
                    units_d: DevBuf::new(units * 8)?,
                    out_d: DevBuf::new(units * 4)?,
                    offsets_h: if stream_job { Some(self.pinned(units + 1)?) } else { None },
                    offsets_d: if stream_job { Some(DevBuf::new((units + 1) * 4)?) } else { None },
                    payload_h,
                    payload_d: if stream_job { Some(DevBuf::new(words * 4)?) } else { None },
                    echo_h: if stream_job && job.echo { Some(self.pinned(words)?) } else { None },
                    echo_d: if stream_job && job.echo { Some(DevBuf::new(words * 4)?) } else { None },
                    table_d: if job.kind == Kind::Cliff { Some(DevBuf::new(units * job.words as usize * 4)?) } else { None },
                    stream,
                })
            })
            .collect()
    }

    fn capacity(&self) -> usize {
        self.opts.job.capacity
    }

    fn weight(unit: &u64) -> usize {
        unit_weight(*unit)
    }

    fn unpack(item: Vec<u64>, units: &mut Units<'_, u64>) {
        units.extend(item);
    }

    fn submit(&mut self, slot: &mut Slot, units: &[u64]) -> Result<(), String> {
        let n = units.len();
        let s = slot.stream.cu_stream();
        slot.units_h.as_mut_slice().map_err(err)?[..n].copy_from_slice(units);
        unsafe {
            result::memcpy_htod_async(slot.units_d.ptr, &slot.units_h.as_slice().map_err(err)?[..n], s).map_err(err)?;
        }
        if self.opts.job.kind == Kind::Stream {
            let offsets = slot.offsets_h.as_mut().expect("offsets").as_mut_slice().map_err(err)?;
            let mut at = 0u32;
            for (i, u) in units.iter().enumerate() {
                offsets[i] = at;
                at += unit_weight(*u) as u32 * 256;
            }
            offsets[n] = at;
            let words = at as usize;
            unsafe {
                result::memcpy_htod_async(
                    slot.offsets_d.as_ref().expect("offsets").ptr,
                    &slot.offsets_h.as_ref().expect("offsets").as_slice().map_err(err)?[..=n],
                    s,
                )
                .map_err(err)?;
                result::memcpy_htod_async(
                    slot.payload_d.as_ref().expect("payload").ptr,
                    &slot.payload_h.as_ref().expect("payload").as_slice().map_err(err)?[..words],
                    s,
                )
                .map_err(err)?;
            }
            self.launch(slot, n as u32)?;
            if let (Some(h), Some(d)) = (slot.echo_h.as_mut(), slot.echo_d.as_ref()) {
                unsafe { result::memcpy_dtoh_async(&mut h.as_mut_slice().map_err(err)?[..words], d.ptr, s) }
                    .map_err(err)?;
            }
        } else {
            self.launch(slot, n as u32)?;
        }
        unsafe {
            result::memcpy_dtoh_async(&mut slot.out_h.as_mut_slice().map_err(err)?[..n], slot.out_d.ptr, s)
                .map_err(err)?;
        }
        slot.event.record(&slot.stream).map_err(err)?;
        slot.busy = true;
        Ok(())
    }

    fn poll(&mut self, slot: &mut Slot) -> Result<bool, String> {
        if !slot.busy {
            return Ok(true);
        }
        Self::query(&slot.event)
    }

    fn wait(&mut self, slot: &mut Slot, timeout: std::time::Duration) -> Result<bool, String> {
        let until = std::time::Instant::now() + timeout;
        loop {
            if self.poll(slot)? {
                return Ok(true);
            }
            if std::time::Instant::now() >= until {
                return Ok(false);
            }
            if self.opts.spin_wait {
                std::thread::yield_now();
            } else {
                std::thread::sleep(std::time::Duration::from_micros(100));
            }
        }
    }

    fn collect(&mut self, slot: &mut Slot, units: &[u64], out: &mut Emit<'_, Vec<u64>>) -> Result<(), String> {
        let mut ids = Vec::with_capacity(units.len());
        self.collect_into(slot, units, |id| ids.push(id))?;
        out.push(ids);
        Ok(())
    }
}

impl GpuDevice {
    /// `collect`, with outputs going to `push`: used directly (without
    /// Pipefitter) when calibrating.
    pub fn collect_into(&mut self, slot: &mut Slot, units: &[u64], mut push: impl FnMut(u64)) -> Result<(), String> {
        slot.busy = false;
        self.collects += 1;
        if self.opts.fail_collect_at == Some(self.collects) {
            return Err(format!("injected failure at collect {}", self.collects));
        }
        let job = &*self.opts.job;
        let results = &slot.out_h.as_slice().map_err(err)?[..units.len()];
        let offsets = slot.offsets_h.as_ref().map(|o| o.as_slice()).transpose().map_err(err)?;
        let every = self.opts.check_every.max(1);
        let (mut checked, mut wrong) = (0u64, 0u64);
        let mut picks = Vec::new();
        for (at, (&unit, &got)) in units.iter().zip(results).enumerate() {
            let id = unit_id(unit);
            if job.kind == Kind::Burn {
                // Cheap: checked here, every unit.
                checked += 1;
                if got >> 1 != id >> 1 {
                    wrong += 1;
                }
            } else if crate::jobs::mix(id ^ 0x1234_5678) % every == 0 {
                let payload_sum = offsets.map_or(0, |o| {
                    let (b, e) = (o[at] as usize, o[at + 1] as usize);
                    self.prefix[e].wrapping_sub(self.prefix[b])
                });
                picks.push((at, got, payload_sum));
            }
            push(id as u64);
        }
        let c = &self.opts.checks;
        if !picks.is_empty()
            && let Some(tx) = self.opts.samples.as_ref()
        {
            // cliff needs the whole batch (a unit reads the others'
            // entries); the rest need only the picked units.
            let sample = if job.kind == Kind::Cliff {
                Sample { units: units.to_vec(), picks }
            } else {
                Sample {
                    units: picks.iter().map(|p| units[p.0]).collect(),
                    picks: picks.iter().enumerate().map(|(i, p)| (i, p.1, p.2)).collect(),
                }
            };
            let n = sample.picks.len() as u64;
            match tx.try_send(sample) {
                Ok(()) => {}
                Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {
                    c.dropped.fetch_add(n, Ordering::Relaxed);
                }
            }
        }
        c.checked.fetch_add(checked, Ordering::Relaxed);
        c.wrong.fetch_add(wrong, Ordering::Relaxed);
        c.batches.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

/// Prefix sums of the payload words (wrapping), for checking `stream`.
pub fn payload_prefix(job: &Job) -> Vec<u32> {
    if job.kind != Kind::Stream {
        return vec![0];
    }
    let words = job.capacity * 256;
    let mut prefix = Vec::with_capacity(words + 1);
    let mut s = 0u32;
    prefix.push(0);
    for i in 0..words {
        s = s.wrapping_add(payload_word(i));
        prefix.push(s);
    }
    prefix
}

/// Sampled results to recompute: `picks` are (index into `units`, result
/// the device gave, payload sum for `stream`).
pub struct Sample {
    units: Vec<u64>,
    picks: Vec<(usize, u32, u32)>,
}

/// Starts `threads` checker threads; returns where to send samples. The
/// channel is bounded: a sample that does not fit is dropped and counted.
pub fn start_checker(job: Arc<Job>, grid: Arc<Vec<u8>>, checks: Arc<Checks>, threads: usize) -> SyncSender<Sample> {
    let (tx, rx) = std::sync::mpsc::sync_channel::<Sample>(256);
    let rx = Arc::new(Mutex::new(rx));
    for _ in 0..threads.max(1) {
        let (rx, job, grid, checks) = (rx.clone(), job.clone(), grid.clone(), checks.clone());
        std::thread::Builder::new()
            .name("checker".into())
            .spawn(move || {
                loop {
                    let sample = match rx.lock().expect("checker").recv() {
                        Ok(s) => s,
                        Err(_) => return,
                    };
                    for &(at, got, payload_sum) in &sample.picks {
                        if let Some(expected) = job.expected(&sample.units, at, payload_sum, &grid) {
                            checks.checked.fetch_add(1, Ordering::Relaxed);
                            if expected != got {
                                checks.wrong.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                }
            })
            .expect("checker thread");
    }
    tx
}
