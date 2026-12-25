//! Synthetic CUDA jobs that drive Pipefitter device nodes on a real GPU.
//!
//!   pipefitter-gpu-bench calibrate job=cliff [secs=2]
//!   pipefitter-gpu-bench run job=compute sizing=tune supply=sat secs=60
//!   pipefitter-gpu-bench sweep job=cliff secs=20 tune_secs=120
//!   pipefitter-gpu-bench burn secs=30            (raw, no Pipefitter: a load source)
//!
//! Settings are `key=value`; see `Args` for the list.

mod gpu;
mod jobs;
mod run;

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use pipefitter::device::Device;

use crate::gpu::{Checks, GpuDevice, Options, payload_prefix, start_checker};
use crate::jobs::{Job, Kind};

pub struct Args(HashMap<String, String>);

impl Args {
    fn parse(items: impl Iterator<Item = String>) -> Self {
        Args(
            items
                .filter_map(|a| a.split_once('=').map(|(k, v)| (k.to_string(), v.to_string())))
                .collect(),
        )
    }
    pub fn get(&self, k: &str) -> Option<&str> {
        self.0.get(k).map(String::as_str)
    }
    pub fn num<T: std::str::FromStr>(&self, k: &str, default: T) -> T {
        self.get(k).map_or(default, |v| v.parse().unwrap_or_else(|_| panic!("bad {k}={v}")))
    }
    pub fn flag(&self, k: &str, default: bool) -> bool {
        self.get(k).map_or(default, |v| matches!(v, "1" | "true" | "yes" | "on"))
    }

    /// The job, with any overrides.
    pub fn job(&self) -> Job {
        let kind = Kind::parse(self.get("job").unwrap_or("compute")).expect("job=compute|burn|cliff|stream|tiny|march");
        let mut job = Job::new(kind);
        job.capacity = self.num("capacity", job.capacity);
        job.iters = self.num("iters", job.iters);
        job.threads = self.num("threads", job.threads);
        job.words = self.num("words", job.words);
        job.hops = self.num("hops", job.hops);
        job.max_kib = self.num("max_kib", job.max_kib);
        job.echo = self.flag("echo", job.echo);
        job.side = self.num("side", job.side);
        job.solid_permille = self.num("solid", job.solid_permille);
        job.max_steps = self.num("steps", job.max_steps);
        job
    }
}

/// Half-octave steps from `capacity` down to `capacity / 16`, as the tuner
/// uses them.
pub fn ladder(capacity: usize) -> Vec<usize> {
    let mut steps: Vec<usize> = (0..=8)
        .map(|k| ((capacity as f64) * 2f64.powf(-(k as f64) / 2.0)).round().max(1.0) as usize)
        .collect();
    steps.dedup();
    steps
}

/// Times batches of each ladder size straight on the device (no Pipefitter),
/// with 1 and with `slots` in flight: the ground truth a run is judged by.
fn calibrate(args: &Args) {
    let job = Arc::new(args.job());
    let secs: f64 = args.num("secs", 2.0);
    let slots: usize = args.num("slots", 3);
    let sizes: Vec<usize> = match args.get("sizes") {
        Some(s) => s.split(',').map(|x| x.parse().expect("sizes")).collect(),
        None => ladder(job.capacity),
    };
    let checks = Arc::new(Checks::default());
    let prefix = Arc::new(payload_prefix(&job));
    let grid = Arc::new(job.grid());
    let opts = Options {
        job: job.clone(),
        slots,
        check_every: args.num("check_every", 256),
        samples: Some(start_checker(job.clone(), grid.clone(), checks.clone(), args.num("checkers", 8))),
        fail_collect_at: None,
        spin_wait: true,
        checks: checks.clone(),
    };
    let mut dev = GpuDevice::new(opts, grid, prefix).expect("device");
    let mut slot_list = dev.slots().expect("slots");
    println!("job {} capacity {} ({:?})", job.kind.name(), job.capacity, job);
    println!("{:>8} {:>8} {:>10} {:>12} {:>14} {:>14}", "batch", "inflight", "ms/batch", "units/s", "weight/s", "per-unit µs");
    let mut next_id = 0u64;
    for &size in &sizes {
        for inflight in [1usize, slots] {
            // Build one batch of `size` weight.
            let make = |next_id: &mut u64| {
                let mut units = Vec::new();
                let mut w = 0;
                loop {
                    let u = job.make_unit(*next_id);
                    let uw = jobs::unit_weight(u);
                    if !units.is_empty() && w + uw > size {
                        break;
                    }
                    *next_id += 1;
                    w += uw;
                    units.push(u);
                    if w >= size {
                        break;
                    }
                }
                (units, w)
            };
            let mut in_flight: std::collections::VecDeque<(usize, Vec<u64>, usize)> = Default::default();
            let mut free: Vec<usize> = (0..inflight).collect();
            let (mut batches, mut units_done, mut weight_done) = (0u64, 0u64, 0u64);
            let mut sink = Vec::new();
            // Warm up one round first.
            let started = Instant::now();
            let mut measuring_from: Option<Instant> = None;
            let mut warm = inflight * 2;
            loop {
                while let Some(i) = free.pop() {
                    let (units, w) = make(&mut next_id);
                    dev.submit(&mut slot_list[i], &units).expect("submit");
                    in_flight.push_back((i, units, w));
                }
                let (i, units, w) = in_flight.pop_front().expect("in flight");
                while !dev.wait(&mut slot_list[i], Duration::from_millis(100)).expect("wait") {}
                sink.clear();
                dev.collect_into(&mut slot_list[i], &units, |id| sink.push(id)).expect("collect");
                free.push(i);
                if warm > 0 {
                    warm -= 1;
                    if warm == 0 {
                        measuring_from = Some(Instant::now());
                    }
                    continue;
                }
                batches += 1;
                units_done += units.len() as u64;
                weight_done += w as u64;
                let t = measuring_from.expect("measuring").elapsed().as_secs_f64();
                if t >= secs || started.elapsed().as_secs_f64() > secs * 4.0 {
                    // Drain.
                    while let Some((i, units, _)) = in_flight.pop_front() {
                        while !dev.wait(&mut slot_list[i], Duration::from_millis(100)).expect("wait") {}
                        sink.clear();
                        dev.collect_into(&mut slot_list[i], &units, |id| sink.push(id)).expect("collect");
                    }
                    println!(
                        "{:>8} {:>8} {:>10.3} {:>12.0} {:>14.0} {:>14.3}",
                        size,
                        inflight,
                        t * 1e3 / batches as f64,
                        units_done as f64 / t,
                        weight_done as f64 / t,
                        t * 1e6 / units_done as f64
                    );
                    break;
                }
            }
        }
    }
    std::thread::sleep(Duration::from_millis(500));
    println!(
        "checked {} wrong {} dropped {}",
        checks.checked.load(std::sync::atomic::Ordering::Relaxed),
        checks.wrong.load(std::sync::atomic::Ordering::Relaxed),
        checks.dropped.load(std::sync::atomic::Ordering::Relaxed)
    );
}

/// A raw load source with no Pipefitter: burn kernels back to back on 4 streams.
fn burn(args: &Args) {
    let mut a = args.0.clone();
    a.insert("job".into(), "burn".into());
    let args = Args(a);
    let job = Arc::new(args.job());
    let secs: f64 = args.num("secs", 30.0);
    let checks = Arc::new(Checks::default());
    let opts = Options {
        job: job.clone(),
        slots: 4,
        check_every: 1,
        samples: None,
        fail_collect_at: None,
        spin_wait: false,
        checks,
    };
    let mut dev = GpuDevice::new(opts, Arc::new(Vec::new()), Arc::new(vec![0])).expect("device");
    let mut slots = dev.slots().expect("slots");
    let units: Vec<u64> = (0..job.capacity as u64).collect();
    let started = Instant::now();
    let mut sink = Vec::new();
    let mut n = 0u64;
    while started.elapsed().as_secs_f64() < secs {
        for s in slots.iter_mut() {
            dev.submit(s, &units).expect("submit");
        }
        for s in slots.iter_mut() {
            while !dev.wait(s, Duration::from_millis(100)).expect("wait") {}
            sink.clear();
            dev.collect_into(s, &units, |id| sink.push(id)).expect("collect");
            n += 1;
        }
    }
    let t = started.elapsed().as_secs_f64();
    let flops = n as f64 * job.capacity as f64 * job.threads as f64 * job.iters as f64 * 8.0 * 2.0;
    println!("burn: {n} batches in {t:.1} s, {:.1} TFLOP/s FP32", flops / t / 1e12);
}

fn main() {
    let mut argv = std::env::args().skip(1);
    let cmd = argv.next().unwrap_or_default();
    let args = Args::parse(argv);
    match cmd.as_str() {
        "calibrate" => calibrate(&args),
        "run" => run::run_and_print(&args),
        "sweep" => run::sweep(&args),
        "burn" => burn(&args),
        _ => eprintln!("usage: pipefitter-gpu-bench calibrate|run|sweep|burn key=value ..."),
    }
}
