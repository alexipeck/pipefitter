//! Flow scaling: worker counts for the whole graph, worked out together.
//!
//! The default scaler sizes each node from its own input queue and needs one
//! node marked as the anchor for the rest to follow. Flow scaling needs no
//! anchor. Each tick it
//!
//! 1. walks the graph from its sources and works out how many items per second
//!    each node would have to process if nothing upstream held back (queued
//!    items count as demand too), using each node's measured outputs per input;
//! 2. walks it backwards so that no node is asked to feed a limited node faster
//!    than that node can take;
//! 3. turns each node's demand into a worker count from its measured rate per
//!    worker;
//! 4. if the result needs more processor time or more threads than allowed,
//!    scales every node's demand down by one common factor until it fits, so
//!    the bottleneck gets what it needs and the rest get just enough to keep
//!    it fed.
//!
//! The budget is counted in processor time, not threads: a worker that mostly
//! waits (a cheap node, or one that blocks on I/O) costs what it actually
//! uses. The model follows DS2 (Kalavri et al., OSDI 2018); the shared budget
//! and the backward pass are additions.

use crate::cputime::{Off, OffCpu};
use std::time::{Duration, Instant};

/// Who produces and consumes each link, and an order of the nodes in which
/// every node comes after the nodes that feed it.
pub(crate) struct Topology {
    order: Vec<usize>,
    inputs: Vec<usize>,
    outputs: Vec<Vec<usize>>,
    producers: Vec<Vec<usize>>,
    consumers: Vec<Vec<usize>>,
    output_link: usize,
}

impl Topology {
    /// `nodes` gives each node's input link and output links.
    pub(crate) fn new(nodes: &[(usize, Vec<usize>)], link_count: usize, output_link: usize) -> Self {
        let mut producers = vec![Vec::new(); link_count];
        let mut consumers = vec![Vec::new(); link_count];
        for (index, (input, outputs)) in nodes.iter().enumerate() {
            consumers[*input].push(index);
            for output in outputs {
                producers[*output].push(index);
            }
        }

        // Kahn's algorithm; nodes left over by a cycle keep their index order.
        let mut waiting: Vec<usize> = nodes
            .iter()
            .map(|(input, _)| producers[*input].len())
            .collect();
        let mut ready: Vec<usize> = (0..nodes.len()).filter(|i| waiting[*i] == 0).collect();
        let mut placed = vec![false; nodes.len()];
        let mut order = Vec::with_capacity(nodes.len());
        while let Some(node) = ready.pop() {
            if placed[node] {
                continue;
            }
            placed[node] = true;
            order.push(node);
            for output in &nodes[node].1 {
                for &consumer in &consumers[*output] {
                    waiting[consumer] = waiting[consumer].saturating_sub(1);
                    if waiting[consumer] == 0 && !placed[consumer] {
                        ready.push(consumer);
                    }
                }
            }
        }
        order.extend((0..nodes.len()).filter(|i| !placed[*i]));

        Self {
            order,
            inputs: nodes.iter().map(|(input, _)| *input).collect(),
            outputs: nodes.iter().map(|(_, outputs)| outputs.clone()).collect(),
            producers,
            consumers,
            output_link,
        }
    }

    pub(crate) fn producers(&self, link: usize) -> &[usize] {
        &self.producers[link]
    }

    pub(crate) fn input(&self, node: usize) -> usize {
        self.inputs[node]
    }

    pub(crate) fn outputs(&self, node: usize) -> &[usize] {
        &self.outputs[node]
    }

    pub(crate) fn output_link(&self) -> usize {
        self.output_link
    }
}

/// What the planner may do with a node.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NodeLimits {
    /// False for a node the runtime has no workers on (an external node).
    pub(crate) managed: bool,
    pub(crate) min: usize,
    pub(crate) max: usize,
}

/// A node's measurements for one planning round.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct NodeRates {
    /// Seconds one worker needs per item, zero while unknown.
    pub(crate) service_secs: f64,
    /// Processor seconds the node uses per item.
    pub(crate) cpu_secs: f64,
    /// Workers on the node now.
    pub(crate) active: usize,
    /// Seconds in which the node's queue should be worked off.
    pub(crate) drain_secs: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct LinkRates {
    /// Items queued on the link.
    pub(crate) backlog: f64,
    /// Items per second arriving on the link.
    pub(crate) arrival_rate: f64,
    /// Items arriving on the link per item its producers process.
    pub(crate) ratio: f64,
    /// Whether more has arrived than `ratio` explains: a producer sends more
    /// for the item it is on than for those before ([`State::outgrown`]).
    pub(crate) outgrown: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Params {
    /// Processor time the graph may use, in cores.
    pub(crate) cpu_budget: f64,
    /// Most workers the graph may have.
    pub(crate) thread_cap: usize,
    /// How busy workers should be when processors are not the limit.
    pub(crate) utilization: f64,
    /// Nodes faster than this per item are never given a second worker: the
    /// hop between workers costs more than the work.
    pub(crate) min_scale_service_secs: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct Plan {
    /// Workers each node should have.
    pub(crate) targets: Vec<usize>,
    /// The common factor demand was scaled by to fit the budget (1 = no cut).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) scale: f64,
}

fn capacity(limits: &NodeLimits, rates: &NodeRates) -> f64 {
    if rates.service_secs > 0.0 {
        limits.max as f64 / rates.service_secs
    } else {
        f64::INFINITY
    }
}

/// Rounds up, but lets a count that is only just over a whole number be.
fn workers_for(load: f64) -> usize {
    if !load.is_finite() {
        return usize::MAX;
    }
    (load - 0.05).ceil().max(0.0) as usize
}

/// The largest share of a sample for which senders count as held back.
/// At this share they are taken to offer `1 / (1 - share)` times what
/// arrived, and no more however long they waited: a sender that waited the
/// whole sample says the pipeline is full, not how much it would take.
const HELD_MOST: f64 = 0.9;

/// What to multiply the arrival rate of a source link by, given that its
/// senders spent `held_secs` of the last `elapsed_secs` waiting for room (at
/// a bounded input link, an in-flight limit or a backlog limit).
///
/// A sender that was held back would have sent more: what arrived in the
/// time it was not waiting is the rate it offers. Without this a pipeline
/// with a small limit on what it holds plans from its own throughput, and
/// where its workers get less than a processor each, each plan is smaller
/// than the last. With several senders the time is their sum and may pass
/// the sample's length; it is capped the same.
pub(crate) fn offered_factor(held_secs: f64, elapsed_secs: f64) -> f64 {
    if elapsed_secs <= 0.0 || held_secs <= 0.0 || !held_secs.is_finite() {
        return 1.0;
    }
    1.0 / (1.0 - (held_secs / elapsed_secs).clamp(0.0, HELD_MOST))
}

pub(crate) fn plan(
    topology: &Topology,
    limits: &[NodeLimits],
    nodes: &[NodeRates],
    links: &[LinkRates],
    params: &Params,
) -> Plan {
    let count = limits.len();

    // Forward: what each node would process if upstream held nothing back.
    let mut flow = vec![0.0f64; count];
    for &node in &topology.order {
        if !limits[node].managed {
            continue;
        }
        let link = topology.inputs[node];
        let mut produced = 0.0;
        let mut measured_source = topology.producers[link].is_empty();
        for &producer in &topology.producers[link] {
            if limits[producer].managed {
                produced += flow[producer];
            } else {
                measured_source = true;
            }
        }
        let mut offered = links[link].backlog / nodes[node].drain_secs.max(0.01);
        let planned = produced * links[link].ratio;
        offered += if measured_source || links[link].outgrown {
            planned.max(links[link].arrival_rate)
        } else {
            planned
        };
        let sharing = topology.consumers[link]
            .iter()
            .filter(|consumer| limits[**consumer].managed)
            .count()
            .max(1);
        flow[node] = (offered / sharing as f64).min(capacity(&limits[node], &nodes[node]));
    }

    // Backward: nobody feeds a limited node faster than it can take.
    let mut allowed = vec![f64::INFINITY; count];
    for &node in topology.order.iter().rev() {
        if !limits[node].managed {
            continue;
        }
        let mut node_allowed = capacity(&limits[node], &nodes[node]);
        let mut downstream = 0.0f64;
        let mut ratio_total = 0.0f64;
        for &link in &topology.outputs[node] {
            ratio_total += links[link].ratio;
            let consumers = &topology.consumers[link];
            if link == topology.output_link
                || consumers.is_empty()
                || consumers.iter().any(|consumer| !limits[*consumer].managed)
            {
                downstream = f64::INFINITY;
            } else {
                downstream += consumers.iter().map(|consumer| allowed[*consumer]).sum::<f64>();
            }
        }
        if ratio_total > 1e-9 && downstream.is_finite() {
            node_allowed = node_allowed.min(downstream / ratio_total);
        }
        allowed[node] = node_allowed;
    }
    // Items per second each node is expected to process, before any cut.
    let demand: Vec<f64> = (0..count).map(|node| flow[node].min(allowed[node])).collect();

    let headroom = 1.0 / params.utilization.clamp(0.05, 1.0);
    let targets_at = |scale: f64| -> (Vec<usize>, f64) {
        let mut targets = Vec::with_capacity(count);
        let mut cpu = 0.0;
        for node in 0..count {
            let limit = limits[node];
            if !limit.managed {
                targets.push(0);
                continue;
            }
            let rates = nodes[node];
            let floor = limit.min.max(1).min(limit.max.max(1));
            let ceiling = limit.max.max(floor);
            let load = scale * demand[node] * headroom;
            let target = if rates.service_secs <= 0.0 {
                rates.active.clamp(floor, ceiling)
            } else if rates.service_secs < params.min_scale_service_secs {
                floor
            } else {
                workers_for(load * rates.service_secs).clamp(floor, ceiling)
            };
            // A node cannot use more processor time than it has workers, nor
            // more than its flow needs.
            cpu += (target as f64).min(load * rates.cpu_secs);
            targets.push(target);
        }
        (targets, cpu)
    };
    let fits = |targets: &[usize], cpu: f64| {
        cpu <= params.cpu_budget + 1e-9 && targets.iter().sum::<usize>() <= params.thread_cap
    };

    let (targets, cpu) = targets_at(1.0);
    if fits(&targets, cpu) {
        return Plan {
            targets,
            scale: 1.0,
        };
    }
    let (mut low, mut high) = (0.0f64, 1.0f64);
    let mut best = targets_at(0.0).0;
    for _ in 0..40 {
        let mid = (low + high) / 2.0;
        let (targets, cpu) = targets_at(mid);
        if fits(&targets, cpu) {
            low = mid;
            best = targets;
        } else {
            high = mid;
        }
    }
    Plan {
        targets: best,
        scale: low,
    }
}

const RATIO_ALPHA: f64 = 0.30;
const CPU_ALPHA: f64 = 0.30;

/// Items a profile's processor time per item counts as when a seeded node's
/// own first samples are averaged in.
const SEED_CPU_ITEMS: f64 = 16.0;
/// Samples of steady work before an added worker's effect is judged: samples
/// in which an item was finished. They also have to hold a round, one item
/// for each worker of the node: where most of many workers queue for a lock
/// or are in the middle of a long item, a few samples say little.
const PROBE_SAMPLES: u32 = 5;
/// Share of the sums behind [`Steady::service_secs`] kept over a round, or
/// over a sample if that holds more than one.
const STEADY_KEEP: f64 = 0.7;
/// A node counts as waiting when its workers are off the processors for more
/// than this share of an item's time. Below it the time off a processor is
/// put down to the machine being busy and the node is planned from its
/// processor time alone; that keeps a processor-bound node from being given
/// more and more workers because the ones it has are queueing for a core.
/// A waiting node is planned from its wall-clock time, but only grows one
/// judged step at a time: sleeping on I/O and queueing for a lock look the
/// same until more workers have been tried.
const WAITING_SHARE: f64 = 0.15;
/// Per-run measurements of time off the processors kept per node. Of those
/// that do not say why the worker was off its processor, this share of the
/// highest is left out of the average. A worker pushed off a processor by a
/// crowded machine shows up as a few very long runs, which is what the trim
/// removes; waiting that belongs to the work shows up in most runs. Where a
/// run is known to have waited it counts in full, so a stage of which one
/// item in ten waits long is planned for that wait.
const OFF_CPU_WINDOW: usize = 64;
const OFF_CPU_TRIM: f64 = 0.25;
/// An added worker must bring at least this share of what one more worker
/// would bring if the node scaled perfectly. Low on purpose: three workers on
/// a quarter-microsecond node bring only about 30% over one, and that 30% was
/// worth a fifth of the pipeline's rate in measurement. What this has to
/// catch is workers that bring nothing.
const PROBE_MIN_GAIN: f64 = 0.10;
const PROBE_MAX_AGE: Duration = Duration::from_secs(5);
/// How far the measured effect of a step is off by chance (one standard
/// deviation) when it is judged on `PROBE_SAMPLES` samples; it falls with
/// the square root of their number. From a node of 120 workers up a step of
/// 32 has to bring less than this. Judged on five samples, one such step in
/// five passed though it brought nothing, and the node went on to the next.
const STEP_NOISE: f64 = 0.03;
/// A step whose effect is within this many deviations of what it has to
/// bring is measured further.
const STEP_SURE: f64 = 3.0;
/// The same for the part of the noise that comes from items taking unequal
/// times ([`State::scatter`]), which is itself a rough figure.
const SCATTER_SURE: f64 = 2.0;
/// But no longer than this: then it is taken as measured.
const STEP_LONGEST: Duration = Duration::from_secs(2);
/// Share of the sums behind [`Steady::settled_secs`] kept over a sample:
/// about the last hundred count.
const SETTLED_KEEP: f64 = 0.99;
const CEILING_FIRST_HOLD: Duration = Duration::from_secs(5);
const CEILING_MAX_HOLD: Duration = Duration::from_secs(60);
/// A suspected ceiling is checked by taking this share of the node's workers
/// away again and seeing whether the node gets slower.
const CHECK_STEP: f64 = 0.5;
/// Samples of steady work at the lower count before the comparison; more
/// than for a probe, because workers are taken away on the strength of it.
const CHECK_SAMPLES: u32 = 8;
const CHECK_MAX_AGE: Duration = Duration::from_secs(3);

/// Other work on the machine is taken to be holding the pipeline's workers
/// off the processors when they are on them for less than this share of the
/// time they could be: their time on items by the clock, or the cores left
/// to them if that is less, against the processor time they got.
const PUSH_START: f64 = 1.25;
/// Below this the machine is taken to be quiet again.
const PUSH_END: f64 = 1.10;
/// How long the workers have to be held off before it is acted on. Several
/// times `PUSH_MEMORY`, so that the figure the trial is judged against has
/// forgotten the quiet machine.
const PUSH_AFTER: Duration = Duration::from_millis(500);
/// How long the machine has to be quiet before the budget goes back.
const PUSH_EASE_AFTER: Duration = Duration::from_millis(250);
/// The most the processor budget is multiplied by.
const PUSH_MOST: f64 = 4.0;
/// How long the larger budget is tried before its effect is judged, and the
/// least it must have added to the processor time the computing nodes get
/// (counted as items processed times each node's processor time per item, so
/// it is work done, not threads spinning) to be kept.
/// Without this, a node whose workers queue for a lock inside `process`
/// (which looks the same from outside: time on the clock, none on a
/// processor) would be given more of them.
const PUSH_TRIAL: Duration = Duration::from_millis(600);
const PUSH_MIN_GAIN: f64 = 0.05;
/// After a trial that brought nothing, how long before the next.
const PUSH_FIRST_HOLD: Duration = Duration::from_secs(5);
const PUSH_MAX_HOLD: Duration = Duration::from_secs(60);
/// The measurements are averaged over about this long.
const PUSH_MEMORY: Duration = Duration::from_millis(150);
/// Nodes that compute must be using at least this many cores for any of it
/// to apply.
const PUSH_MIN_CORES: f64 = 0.5;

/// One sample of how the machine treated the pipeline's workers.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MachineSample {
    /// Cores on the machine.
    pub(crate) cores: f64,
    pub(crate) elapsed_secs: f64,
    /// Worker-seconds the computing nodes spent on items, by the clock.
    pub(crate) work_secs: f64,
    /// Processor seconds those nodes used for them.
    pub(crate) cpu_secs: f64,
    /// Processor seconds the waiting nodes used.
    pub(crate) waiting_cpu_secs: f64,
}

#[derive(Clone, Copy, Debug)]
enum PushStage {
    Off { pressed_since: Option<Instant> },
    Trial { since: Instant, base_rate: f64 },
    On { eased_since: Option<Instant> },
    Refused { until: Instant },
}

/// Taking more than the pipeline's share of a busy machine.
///
/// Flow scaling budgets processor time at one core's worth per core, which
/// on a quiet machine is all there is. Beside other work the pipeline's
/// threads get only their share of the cores, and the same count of threads
/// does less. More threads get a larger share. So when the workers that
/// compute are measurably held off the processors, the budget is multiplied
/// by how far short they fall, tried for a while and kept only if the
/// pipeline then processes more.
#[derive(Clone, Copy, Debug)]
struct Push {
    /// Faded sums of the samples.
    sums: MachineSample,
    level: f64,
    stage: PushStage,
    hold: Duration,
}

impl Push {
    fn new() -> Self {
        Self {
            sums: MachineSample::default(),
            level: 1.0,
            stage: PushStage::Off { pressed_since: None },
            hold: PUSH_FIRST_HOLD,
        }
    }

    /// How far short of the processor time they could use the computing
    /// workers fall: 1 when they get all of it.
    fn pressure(&self) -> f64 {
        let sums = &self.sums;
        if sums.elapsed_secs <= 0.0 || sums.cpu_secs < PUSH_MIN_CORES * sums.elapsed_secs {
            return 1.0;
        }
        // What they could use: a processor each while on an item, but no
        // more than the cores the waiting nodes leave. Above that the
        // pipeline's own threads are queueing for each other.
        let room = (sums.cores * sums.elapsed_secs - sums.waiting_cpu_secs).max(sums.cpu_secs);
        (sums.work_secs.min(room) / sums.cpu_secs).max(1.0)
    }

    /// Cores' worth of work the computing nodes are getting done.
    fn rate(&self) -> f64 {
        if self.sums.elapsed_secs > 0.0 {
            self.sums.cpu_secs / self.sums.elapsed_secs
        } else {
            0.0
        }
    }

    fn observe(&mut self, sample: MachineSample, now: Instant) -> f64 {
        if sample.elapsed_secs <= 0.0 {
            return self.level;
        }
        let keep = (-sample.elapsed_secs / PUSH_MEMORY.as_secs_f64()).exp();
        let sums = &mut self.sums;
        sums.cores = sample.cores;
        sums.elapsed_secs = sums.elapsed_secs * keep + sample.elapsed_secs;
        sums.work_secs = sums.work_secs * keep + sample.work_secs;
        sums.cpu_secs = sums.cpu_secs * keep + sample.cpu_secs;
        sums.waiting_cpu_secs = sums.waiting_cpu_secs * keep + sample.waiting_cpu_secs;

        let pressure = self.pressure();
        let wanted = pressure.clamp(1.0, PUSH_MOST);
        // The level follows the pressure a part of the way each sample: the
        // pressure itself moves when the level does.
        let follow = 1.0 - keep;
        match self.stage {
            PushStage::Off { pressed_since } => {
                self.level = 1.0;
                if pressure < PUSH_START {
                    self.stage = PushStage::Off { pressed_since: None };
                } else {
                    let since = pressed_since.unwrap_or(now);
                    self.stage = if now.duration_since(since) >= PUSH_AFTER {
                        self.level = wanted;
                        PushStage::Trial { since: now, base_rate: self.rate() }
                    } else {
                        PushStage::Off { pressed_since: Some(since) }
                    };
                }
            }
            PushStage::Trial { since, base_rate } => {
                self.level += (wanted.max(PUSH_START) - self.level) * follow;
                if now.duration_since(since) >= PUSH_TRIAL {
                    if self.rate() >= base_rate * (1.0 + PUSH_MIN_GAIN) {
                        self.hold = PUSH_FIRST_HOLD;
                        self.stage = PushStage::On { eased_since: None };
                    } else {
                        self.level = 1.0;
                        self.stage = PushStage::Refused { until: now + self.hold };
                        self.hold = (self.hold * 2).min(PUSH_MAX_HOLD);
                    }
                }
            }
            PushStage::On { eased_since } => {
                self.level += (wanted - self.level) * follow;
                if pressure >= PUSH_END {
                    self.stage = PushStage::On { eased_since: None };
                } else {
                    let since = eased_since.unwrap_or(now);
                    self.stage = if now.duration_since(since) >= PUSH_EASE_AFTER {
                        self.level = 1.0;
                        PushStage::Off { pressed_since: None }
                    } else {
                        PushStage::On { eased_since: Some(since) }
                    };
                }
            }
            PushStage::Refused { until } => {
                self.level = 1.0;
                if now >= until {
                    self.stage = PushStage::Off { pressed_since: None };
                }
            }
        }
        self.level
    }
}

#[derive(Clone, Copy, Debug)]
struct Probe {
    base_workers: usize,
    /// Seconds a worker was taken up per item before the add.
    base_service: f64,
    /// Items that was measured over.
    base_items: f64,
    started: Instant,
}

/// A limit on a node's workers, learned from added workers that brought
/// nothing.
#[derive(Clone, Copy, Debug)]
struct Ceiling {
    workers: usize,
    until: Instant,
    check: Option<Check>,
}

/// The second half of learning a ceiling. Added workers can look useless
/// because the items got more expensive just then (a changed workload is
/// often what made the node grow). So before the ceiling is believed, some
/// workers are taken away: if the node then does less, they were helping.
#[derive(Clone, Copy, Debug)]
struct Check {
    /// Worker count and items per second the node could do when suspected.
    from_workers: usize,
    from_capacity: f64,
    /// Items that was measured over.
    from_items: f64,
    /// Count to step down to for the comparison.
    step_to: usize,
    started: Instant,
}

/// What a node has done since its worker count last changed. Steps are judged
/// on this alone. The time per item the node is planned from is smoothed
/// across such changes, and after a large step it tells of the node before
/// the step for as long as its workers take to finish a few items each: a
/// step judged by it can pass although it brought nothing, and the next one
/// is then larger.
#[derive(Clone, Copy, Debug, Default)]
struct Steady {
    workers: usize,
    /// Samples in which an item was finished.
    samples: u32,
    /// Items finished per worker, a sample counting for one at most.
    rounds: f64,
    /// Seconds the workers were taken up and the items they finished, faded
    /// by [`STEADY_KEEP`].
    busy_secs: f64,
    items: f64,
    /// Seconds taken up since the last sample that finished an item.
    pending_secs: f64,
    /// The same as `samples`, `rounds`, `busy_secs` and `items`, from the
    /// end of the first round on and faded by [`SETTLED_KEEP`]: slower to
    /// follow the work, and nearer the truth while the work stays the same.
    settled_samples: f64,
    settled_rounds: f64,
    settled_busy_secs: f64,
    settled_items: f64,
}

impl Steady {
    fn new(workers: usize) -> Self {
        Self { workers, ..Self::default() }
    }

    fn observe(&mut self, busy_secs: f64, items: u64) {
        self.pending_secs += busy_secs;
        if items == 0 {
            return;
        }
        let round = (items as f64 / self.workers.max(1) as f64).min(1.0);
        let keep = STEADY_KEEP.powf(round);
        let busy_secs = std::mem::take(&mut self.pending_secs);
        if self.rounds >= 0.999 {
            self.settled_samples = self.settled_samples * SETTLED_KEEP + 1.0;
            self.settled_rounds = self.settled_rounds * SETTLED_KEEP + round;
            self.settled_busy_secs = self.settled_busy_secs * SETTLED_KEEP + busy_secs;
            self.settled_items = self.settled_items * SETTLED_KEEP + items as f64;
        }
        self.samples = self.samples.saturating_add(1);
        self.rounds += round;
        self.busy_secs = self.busy_secs * keep + busy_secs;
        self.items = self.items * keep + items as f64;
    }

    /// The best figure for the seconds a worker is taken up per item.
    fn measured(&self) -> Measured {
        // Samples in which a node of long items finishes a few say as little
        // as the rounds they make up.
        let samples = self.settled_samples.min(self.settled_rounds * f64::from(PROBE_SAMPLES));
        let over = samples / f64::from(PROBE_SAMPLES);
        if over > 1.0 && self.settled_items > 0.0 && self.settled_busy_secs > 0.0 {
            Measured {
                service_secs: self.settled_busy_secs / self.settled_items,
                noise: STEP_NOISE / over.sqrt(),
                items: self.settled_items,
            }
        } else {
            Measured { service_secs: self.service_secs(), noise: STEP_NOISE, items: self.items }
        }
    }

    /// Whether there is enough to judge a step by. Less than a round by a
    /// hair is one: the shares of a round add up to a little under it.
    fn is_enough(&self, samples: u32) -> bool {
        self.samples >= samples && self.rounds >= 0.999 && self.service_secs() > 0.0
    }

    /// Seconds a worker is taken up per item, zero while unknown.
    fn service_secs(&self) -> f64 {
        if self.items > 0.0 { (self.busy_secs / self.items).max(0.0) } else { 0.0 }
    }
}

/// A time per item and what it rests on.
#[derive(Clone, Copy, Debug)]
struct Measured {
    service_secs: f64,
    /// How far an effect judged by it is off by chance ([`STEP_NOISE`]).
    noise: f64,
    /// Items it was taken over.
    items: f64,
}

/// How far a comparison of two measured times is off by chance.
struct Chance {
    /// One standard deviation.
    noise: f64,
    /// As many as it takes to be sure.
    sure: f64,
    /// Measuring on would make it little surer: what is uncertain is mostly
    /// how unequal the items are, and the time from before rests on no more
    /// of them than the one from after. A node just started is there at once,
    /// as its first worker has finished only a few.
    settled: bool,
}

fn chance(after: Measured, items_before: f64, scatter: f64) -> Chance {
    let uneven = scatter * (1.0 / after.items.max(1.0) + 1.0 / items_before.max(1.0)).sqrt();
    let (steady, uneven_sure) = (STEP_SURE * after.noise, SCATTER_SURE * uneven);
    Chance {
        noise: after.noise.hypot(uneven),
        sure: steady.hypot(uneven_sure),
        settled: after.items >= items_before && uneven_sure > steady,
    }
}

#[derive(Clone, Debug)]
struct NodeState {
    cpu_secs: f64,
    /// Seconds per item a worker spends off the processors while working on
    /// it (sleeping, blocked on I/O or a lock), as far as that belongs to the
    /// node's work and not to a crowded machine. `None` until measured.
    off_cpu_secs: Option<f64>,
    /// The last per-run measurements behind `off_cpu_secs`, in seconds, and
    /// whether each is known to be the work's own.
    off_cpu_window: std::collections::VecDeque<(f64, bool)>,
    probe: Option<Probe>,
    steady: Steady,
    ceiling: Option<Ceiling>,
    ceiling_hold: Duration,
    over_target_since: Option<Instant>,
    /// The sums behind `cpu_secs`: processor seconds and items, each sample
    /// added and both faded by `CPU_ALPHA` per sample.
    cpu_sum_secs: f64,
    cpu_sum_items: f64,
    /// Set by a profile's figures: while it holds, the node's target is
    /// taken at once, without the steps a node with no history grows by. It
    /// is cleared once the node has held its target ([`State::at_target`]),
    /// or when it turns out slower per item than the profile said.
    trusted: bool,
    /// The profile's seconds per item, if the profile described a node that
    /// waits; zero otherwise. What a trusted step is judged against. It is
    /// in items of `trusted_unit`.
    trusted_service_secs: f64,
    /// What an item of the node stands for now, as a multiple of what it
    /// stood for when the pipeline started ([`State::unit_changed`]). 1 for
    /// a node whose items never change.
    unit: f64,
    /// The unit `trusted_service_secs` is in: the largest `unit` has been
    /// since the node was seeded.
    trusted_unit: f64,
}

/// A trusted node that, once steady, takes more than this many times its
/// profile's seconds per item is not doing what the profile saw: the workers
/// it was given in one step are waiting on each other (a lock, a limit on
/// calls in flight), not on the work. It is then treated like a node whose
/// added workers brought nothing. Wide enough for a sleep that overruns on a
/// crowded machine; a wrong suspicion costs one check, which clears it.
const TRUST_MAX_SLOWDOWN: f64 = 1.5;

/// One tick's measurements of a node.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NodeSampleInput {
    pub(crate) workers: usize,
    /// Items processed this tick.
    pub(crate) items: u64,
    /// Processor time the node's workers published this tick, with the items
    /// of the same stretches.
    pub(crate) cpu_nanos: u64,
    pub(crate) cpu_items: u64,
    /// Seconds the node's workers were taken up this tick, added up (wall
    /// clock, without waiting for input or for room in the output). Not
    /// counted while `settling`.
    pub(crate) busy_secs: f64,
    pub(crate) settling: bool,
}

/// What flow scaling remembers between ticks.
pub(crate) struct State {
    nodes: Vec<NodeState>,
    ratios: Vec<f64>,
    /// Arrivals on each link since a producer of it last finished an item.
    unexplained: Vec<u64>,
    push: Push,
}

impl State {
    pub(crate) fn new(node_count: usize, link_count: usize) -> Self {
        Self {
            nodes: vec![
                NodeState {
                    cpu_secs: 0.0,
                    off_cpu_secs: None,
                    off_cpu_window: std::collections::VecDeque::new(),
                    probe: None,
                    steady: Steady::default(),
                    ceiling: None,
                    ceiling_hold: CEILING_FIRST_HOLD,
                    over_target_since: None,
                    trusted: false,
                    trusted_service_secs: 0.0,
                    unit: 1.0,
                    trusted_unit: 1.0,
                    cpu_sum_secs: 0.0,
                    cpu_sum_items: 0.0,
                };
                node_count
            ],
            ratios: vec![1.0; link_count],
            unexplained: vec![0; link_count],
            push: Push::new(),
        }
    }

    /// The time per item the node's last step is judged by.
    #[cfg(test)]
    pub(crate) fn steady_service_secs(&self, node: usize) -> f64 {
        self.nodes[node].steady.service_secs()
    }

    /// Whether `node` is planned as one whose workers wait (on I/O, a lock,
    /// another service) for part of each item.
    pub(crate) fn is_waiting(&self, node: usize) -> bool {
        Self::waiting(&self.nodes[node])
    }

    /// The measured processor seconds per item of `node`, zero while
    /// unknown.
    pub(crate) fn measured_cpu_secs(&self, node: usize) -> f64 {
        self.nodes[node].cpu_secs
    }

    /// What the processor budget is multiplied by now.
    pub(crate) fn push_level(&self) -> f64 {
        self.push.level
    }

    /// Takes one sample of how the machine treated the workers and returns
    /// what to multiply the processor budget by ([`Push`]): 1 on a quiet
    /// machine, more while other work is holding the workers off the
    /// processors and more threads have been found to help.
    pub(crate) fn observe_machine(&mut self, sample: MachineSample, now: Instant) -> f64 {
        self.push.observe(sample, now)
    }

    pub(crate) fn ratio(&self, link: usize) -> f64 {
        self.ratios[link]
    }

    /// Starts a node from an earlier run's measurements instead of from
    /// nothing. The node's own measurements replace them as they come in.
    pub(crate) fn seed_node(
        &mut self,
        node: usize,
        service_secs: f64,
        cpu_secs: f64,
        off_cpu_secs: Option<f64>,
    ) {
        let state = &mut self.nodes[node];
        state.trusted = true;
        state.trusted_unit = state.unit;
        state.trusted_service_secs = match off_cpu_secs {
            Some(off_cpu) if off_cpu > 0.0 && off_cpu / (off_cpu + cpu_secs) > WAITING_SHARE => {
                service_secs
            }
            _ => 0.0,
        };
        if cpu_secs > 0.0 {
            state.cpu_secs = cpu_secs;
            state.cpu_sum_secs = cpu_secs * SEED_CPU_ITEMS;
            state.cpu_sum_items = SEED_CPU_ITEMS;
        }
        if let Some(off_cpu) = off_cpu_secs.filter(|value| *value >= 0.0) {
            state.off_cpu_secs = Some(off_cpu);
        }
    }

    /// Tells the scaler that an item of `node` now stands for `factor` times
    /// what it stood for: a described pipeline that batches has changed how
    /// many inputs it puts in a message. The figures a node is *judged*
    /// against were taken per item of the old size, and are put into the
    /// new unit or dropped. For some samples after the change the node
    /// still works on messages of the old size (those queued and those its
    /// workers hold), so every rule here errs to the side that cannot make
    /// up a ceiling:
    ///
    /// - The profile's time per item that a seeded node is judged against
    ///   (`TRUST_MAX_SLOWDOWN`) follows the unit up and is not brought
    ///   down: it stays in the largest unit the node has had since it was
    ///   seeded. A message is then never held against the time of a smaller
    ///   one, whichever size the node is still working off. After the unit
    ///   has shrunk the judgement is the looser for it, by the ratio of the
    ///   two sizes, until the node's trust ends in the usual way.
    /// - A judgement of added workers that is under way ([`Probe`]) compares
    ///   items a second before and after. With a larger unit the time per
    ///   item from before is multiplied by `factor`; with a smaller one the
    ///   judgement is given up and the workers stay unjudged, because the
    ///   node's leftover larger messages would count against them.
    /// - A ceiling that is still being checked is given up: its check
    ///   compares items a second across the change. A ceiling that was
    ///   checked stands; it is a count of workers.
    /// - The count of steady samples starts again, so nothing is judged on
    ///   the samples that hold both sizes.
    ///
    /// The figures a node is *planned* from (its processor time and its time
    /// off the processors per item) are left to the node's own samples. They
    /// are measured on the messages the node is working on, as the arrivals
    /// they are multiplied by are counted in the messages that arrive, and
    /// the two change together when the first message of the new size
    /// reaches the node. Rescaling them when the size is set would put new
    /// costs against old arrivals for as long as the queue takes to drain.
    pub(crate) fn unit_changed(&mut self, node: usize, factor: f64) {
        if factor == 1.0 || factor <= 0.0 || !factor.is_finite() {
            return;
        }
        let state = &mut self.nodes[node];
        state.unit *= factor;
        if state.unit > state.trusted_unit {
            state.trusted_service_secs *= state.unit / state.trusted_unit;
            state.trusted_unit = state.unit;
        }
        state.probe = match state.probe {
            Some(probe) if factor > 1.0 => Some(Probe {
                base_service: probe.base_service * factor,
                ..probe
            }),
            _ => None,
        };
        if state.ceiling.is_some_and(|ceiling| ceiling.check.is_some()) {
            state.ceiling = None;
        }
        state.steady = Steady::new(state.steady.workers);
    }

    /// Whether the node still runs on a profile's figures: it has not yet
    /// held the worker count planned from them.
    pub(crate) fn trusted(&self, node: usize) -> bool {
        self.nodes[node].trusted
    }

    /// Call when `node` has the workers its plan asks for. A trusted node
    /// that has held that count while processing items, for as many samples
    /// as a growth step is judged over, has been seen at that size itself:
    /// its trust ends, and it grows from there like any other node. A count
    /// that is met for a sample while the target is still climbing (the
    /// stages before it are still starting) does not end it.
    pub(crate) fn at_target(&mut self, node: usize) {
        let state = &mut self.nodes[node];
        if state.trusted && state.steady.is_enough(PROBE_SAMPLES) {
            state.trusted = false;
        }
    }

    /// Starts a link's outputs per input from an earlier run's measurement.
    pub(crate) fn seed_ratio(&mut self, link: usize, ratio: f64) {
        if ratio.is_finite() && ratio >= 0.0 {
            self.ratios[link] = ratio;
        }
    }

    /// Seconds per item the node's workers spend off the processors because
    /// of the work itself, once measured.
    pub(crate) fn off_cpu_secs(&self, node: usize) -> Option<f64> {
        self.nodes[node].off_cpu_secs
    }

    /// Items that arrived on `link` against items its producers processed.
    /// What a producer sends before its item is finished counts with that
    /// item, however many samples that takes.
    pub(crate) fn observe_link(&mut self, link: usize, arrivals: u64, produced_from: u64) {
        let arrivals = std::mem::take(&mut self.unexplained[link]).saturating_add(arrivals);
        if produced_from == 0 {
            self.unexplained[link] = arrivals;
            return;
        }
        let sample = arrivals as f64 / produced_from as f64;
        self.ratios[link] = self.ratios[link] * (1.0 - RATIO_ALPHA) + sample * RATIO_ALPHA;
    }

    /// Whether more has arrived on `link` since its producers last finished an
    /// item than `workers` of them send for the item each is on. The ratio
    /// then says too little, and what arrives is the better figure.
    pub(crate) fn outgrown(&self, link: usize, workers: usize) -> bool {
        self.unexplained[link] as f64 > self.ratios[link] * workers.max(1) as f64
    }

    /// Takes this tick's per-run measurements of a node's time off the
    /// processors per item. `spare` says that the machine had processors
    /// idle, so that nothing was pushed off one.
    pub(crate) fn observe_off_cpu(&mut self, node: usize, samples: &[OffCpu], spare: bool) {
        if samples.is_empty() {
            return;
        }
        let state = &mut self.nodes[node];
        for sample in samples.iter().rev().take(OFF_CPU_WINDOW).rev() {
            if state.off_cpu_window.len() == OFF_CPU_WINDOW {
                state.off_cpu_window.pop_front();
            }
            let secs = sample.nanos as f64 / 1e9;
            state.off_cpu_window.push_back(match sample.why {
                Off::Waited => (secs, true),
                Off::Pushed => (0.0, true),
                Off::Unknown => (secs, spare),
            });
        }
        let known = |known: bool| state.off_cpu_window.iter().filter(move |run| run.1 == known).map(|run| run.0);
        let mut unknown: Vec<f64> = known(false).collect();
        unknown.sort_by(f64::total_cmp);
        let kept = (unknown.len() as f64 * (1.0 - OFF_CPU_TRIM)).ceil() as usize;
        let sum = known(true).chain(unknown[..kept].iter().copied()).sum::<f64>();
        state.off_cpu_secs = Some(sum / (known(true).count() + kept) as f64);
    }

    pub(crate) fn observe_node(
        &mut self,
        node: usize,
        sample: NodeSampleInput,
        now: Instant,
    ) {
        let state = &mut self.nodes[node];
        if sample.cpu_items > 0 {
            // Each sample counts by its items. A sample's weight in the
            // average is its items against the items remembered, so a node's
            // first few items (which carry the cost of a thread's start) do
            // not stand for the hundreds that follow.
            state.cpu_sum_secs =
                state.cpu_sum_secs * (1.0 - CPU_ALPHA) + sample.cpu_nanos as f64 / 1e9;
            state.cpu_sum_items =
                state.cpu_sum_items * (1.0 - CPU_ALPHA) + sample.cpu_items as f64;
            state.cpu_secs = state.cpu_sum_secs / state.cpu_sum_items;
        }
        if state.ceiling.is_some_and(|ceiling| now >= ceiling.until) {
            state.ceiling = None;
        }

        if sample.workers != state.steady.workers || sample.settling {
            state.steady = Steady::new(sample.workers);
        } else {
            state.steady.observe(sample.busy_secs, sample.items);
        }
        let steady = state.steady.is_enough(PROBE_SAMPLES);
        let service_secs = state.steady.service_secs();
        let items = state.steady.items;

        // Check a suspected ceiling once the node has stepped down.
        if let Some(Ceiling {
            check: Some(check), ..
        }) = state.ceiling
        {
            let stepped_down = sample.workers <= check.step_to && sample.workers > 0;
            let left = sample.workers as f64 / check.from_workers as f64;
            // Halfway between "no slower" and "slower in proportion".
            let slower = (1.0 + left) / 2.0;
            let measured = state.steady.measured();
            let kept = sample.workers as f64 / measured.service_secs / check.from_capacity;
            let chance = chance(measured, check.from_items, Self::scatter(state));
            if stepped_down
                && state.steady.is_enough(CHECK_SAMPLES)
                && ((kept - slower).abs() >= chance.sure
                    || chance.settled
                    || now.duration_since(check.started) >= STEP_LONGEST)
            {
                if kept < slower {
                    state.ceiling = None;
                    state.ceiling_hold = CEILING_FIRST_HOLD;
                } else if let Some(ceiling) = state.ceiling.as_mut() {
                    ceiling.check = None;
                }
            } else if now.duration_since(check.started) > CHECK_MAX_AGE
                && let Some(ceiling) = state.ceiling.as_mut() {
                    ceiling.check = None;
                }
        }

        // Judge a step taken on a profile's figures once the node has run
        // steadily. No probe was started for it, and a comparison with the
        // node at one worker would pass almost anything; the profile's own
        // time per item is the measure. Only a node that waits is judged, as
        // for a probe.
        if state.trusted && steady && sample.workers > 1 && Self::waiting(state) {
            let promised = state.trusted_service_secs;
            if promised <= 0.0 {
                // The profile took this for a node that computes: it says
                // nothing about how the node's waiting scales.
                state.trusted = false;
            } else if service_secs > promised * TRUST_MAX_SLOWDOWN {
                state.trusted = false;
                let capacity = sample.workers as f64 / service_secs;
                // The workers that would do the same at the profile's pace.
                let worth = sample.workers as f64 * promised / service_secs;
                let workers = (worth.round() as usize).clamp(1, sample.workers - 1);
                let step = ((sample.workers as f64 * CHECK_STEP).ceil() as usize).max(1);
                state.ceiling = Some(Ceiling {
                    workers,
                    until: now + state.ceiling_hold,
                    check: Some(Check {
                        from_workers: sample.workers,
                        from_capacity: capacity,
                        from_items: items,
                        step_to: sample.workers.saturating_sub(step).max(workers),
                        started: now,
                    }),
                });
                state.ceiling_hold = (state.ceiling_hold * 2).min(CEILING_MAX_HOLD);
                return;
            }
        }

        // Judge the last added workers once the node has run steadily.
        let Some(probe) = state.probe else {
            return;
        };
        if now.duration_since(probe.started) > PROBE_MAX_AGE || sample.workers <= probe.base_workers
        {
            state.probe = None;
            return;
        }
        if !steady {
            return;
        }
        // Only a node that waits is judged. One that computes is planned from
        // its processor time and cannot outgrow the processor budget, and its
        // wall-clock time says more about how crowded the machine is (as when
        // another node has not yet given its workers back) than about it.
        if !Self::waiting(state) {
            state.probe = None;
            return;
        }
        let measured = state.steady.measured();
        let service_secs = measured.service_secs;
        let capacity = sample.workers as f64 / service_secs;
        let gain = capacity / (probe.base_workers as f64 / probe.base_service);
        let added = (sample.workers - probe.base_workers) as f64;
        let needed = 1.0 + PROBE_MIN_GAIN * added / probe.base_workers as f64;
        let chance = chance(measured, probe.base_items, Self::scatter(state));
        if (gain - needed).abs() < chance.sure
            && !chance.settled
            && now.duration_since(probe.started) < STEP_LONGEST {
            return;
        }
        state.probe = None;
        if gain < needed {
            // The workers that would bring what the step brought beyond what
            // chance does: else each try of a ceiling would leave it a little
            // higher.
            let worth = probe.base_workers as f64 * (gain - 2.0 * chance.noise);
            let workers = (worth.round() as usize).clamp(probe.base_workers, sample.workers - 1);
            let step = ((sample.workers as f64 * CHECK_STEP).ceil() as usize).max(1);
            state.ceiling = Some(Ceiling {
                workers,
                until: now + state.ceiling_hold,
                check: Some(Check {
                    from_workers: sample.workers,
                    from_capacity: capacity,
                    from_items: measured.items,
                    step_to: sample.workers.saturating_sub(step).max(workers),
                    started: now,
                }),
            });
            state.ceiling_hold = (state.ceiling_hold * 2).min(CEILING_MAX_HOLD);
        } else {
            state.ceiling_hold = CEILING_FIRST_HOLD;
        }
    }

    /// Call when workers are added to `node`, with its count and smoothed
    /// service time from before.
    pub(crate) fn workers_added(&mut self, node: usize, before: usize, service_secs: f64, now: Instant) {
        let state = &mut self.nodes[node];
        // A step taken on a profile's figures is judged against the profile
        // (`observe_node`), not against the node before the step.
        if state.trusted {
            return;
        }
        if state.probe.is_none() && before > 0 && service_secs > 0.0 {
            // What the node did at this count, if it was measured there for
            // a while; `service_secs` holds the last few samples.
            let settled = state.steady.measured();
            let known = state.steady.workers == before && settled.noise < STEP_NOISE;
            state.probe = Some(Probe {
                base_workers: before,
                base_service: if known { settled.service_secs } else { service_secs },
                base_items: settled.items,
                started: now,
            });
        }
    }

    /// How unequal the times are that the node's items take: their standard
    /// deviation over their mean, from the runs measured on both clocks.
    /// Where one item in five waits a hundred times as long as the rest
    /// compute it is 2, and a dozen items say nothing about the node's rate.
    fn scatter(state: &NodeState) -> f64 {
        let runs = state.off_cpu_window.len() as f64;
        if runs < 2.0 {
            return 0.0;
        }
        let mean = state.off_cpu_window.iter().map(|run| run.0).sum::<f64>() / runs;
        let square = state.off_cpu_window.iter().map(|run| (run.0 - mean).powi(2)).sum::<f64>() / runs;
        let time = mean + state.cpu_secs;
        if time > 0.0 { square.sqrt() / time } else { 0.0 }
    }

    fn waiting(state: &NodeState) -> bool {
        match state.off_cpu_secs {
            Some(off_cpu) if off_cpu > 0.0 => off_cpu / (off_cpu + state.cpu_secs) > WAITING_SHARE,
            _ => false,
        }
    }

    /// Whether `node` should not be given more workers yet: it is a waiting
    /// node and its last added workers have not been judged.
    pub(crate) fn growth_on_hold(&self, node: usize) -> bool {
        let state = &self.nodes[node];
        Self::waiting(state) && state.probe.is_some()
    }

    /// The most workers worth giving `node` right now, if adding to it has
    /// recently failed to make it faster.
    pub(crate) fn ceiling(&self, node: usize) -> Option<usize> {
        self.nodes[node].ceiling.map(|ceiling| match ceiling.check {
            Some(check) => check.step_to,
            None => ceiling.workers,
        })
    }

    /// Whether `node` should give workers up without waiting out the usual
    /// hold: a suspected ceiling is being checked, or a checked one stands
    /// and the node is still above it. Either way the workers above the
    /// count were found to bring nothing.
    pub(crate) fn shrink_now(&self, node: usize, workers: usize) -> bool {
        match self.nodes[node].ceiling {
            Some(Ceiling { check: Some(check), .. }) => workers > check.step_to,
            Some(Ceiling { check: None, workers: ceiling, .. }) => workers > ceiling,
            None => false,
        }
    }

    /// Processor seconds per item; until measured, the node is taken to
    /// compute for all of its `service_secs`.
    pub(crate) fn cpu_secs(&self, node: usize, service_secs: f64) -> f64 {
        if self.nodes[node].cpu_secs > 0.0 {
            self.nodes[node].cpu_secs
        } else {
            service_secs
        }
    }

    /// Seconds per item to plan with. For a node that computes, its
    /// processor time per item (the wall clock also counts time its workers
    /// queued for a core). For a node that waits, the wall-clock time, less
    /// any such queueing.
    pub(crate) fn planning_service_secs(&self, node: usize, service_secs: f64) -> f64 {
        let state = &self.nodes[node];
        if service_secs <= 0.0 || state.cpu_secs <= 0.0 {
            return service_secs;
        }
        match state.off_cpu_secs {
            Some(off_cpu) if Self::waiting(state) => service_secs.min(state.cpu_secs + off_cpu),
            Some(_) => service_secs.min(state.cpu_secs),
            None => service_secs,
        }
    }

    /// Whether `node` has been above its target long enough to give a worker
    /// up. Call every tick.
    pub(crate) fn over_target(&mut self, node: usize, over: bool, hold: Duration, now: Instant) -> bool {
        let state = &mut self.nodes[node];
        if !over {
            state.over_target_since = None;
            return false;
        }
        let since = *state.over_target_since.get_or_insert(now);
        now.duration_since(since) >= hold
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A run off the processors for so long, with no word on why.
    fn unknown(nanos: u64) -> OffCpu {
        OffCpu { nanos, why: Off::Unknown }
    }

    fn chain(count: usize) -> Topology {
        let nodes: Vec<(usize, Vec<usize>)> = (0..count).map(|i| (i, vec![i + 1])).collect();
        Topology::new(&nodes, count + 1, count)
    }

    fn free(count: usize) -> Vec<NodeLimits> {
        vec![
            NodeLimits {
                managed: true,
                min: 1,
                max: 256,
            };
            count
        ]
    }

    fn rates(service_micros: &[f64]) -> Vec<NodeRates> {
        service_micros
            .iter()
            .map(|micros| NodeRates {
                service_secs: micros / 1e6,
                cpu_secs: micros / 1e6,
                active: 1,
                drain_secs: 1.0,
            })
            .collect()
    }

    fn links(count: usize) -> Vec<LinkRates> {
        vec![
            LinkRates {
                backlog: 0.0,
                arrival_rate: 0.0,
                ratio: 1.0,
                outgrown: false,
            };
            count
        ]
    }

    const PARAMS: Params = Params {
        cpu_budget: 10.0,
        thread_cap: 160,
        utilization: 1.0,
        min_scale_service_secs: 0.0,
    };

    #[test]
    fn a_step_from_a_few_items_is_judged_without_waiting_for_more() {
        let after = |items| Measured { service_secs: 0.01, noise: 0.02, items };
        // The one worker before the step finished six uneven items: however
        // many more come after it, six is what is known of the time before.
        assert!(chance(after(40.0), 6.0, 1.0).settled);
        // A node known from thousands: more items after the step do help. So
        // a node at its limit does not get past it by chance.
        assert!(!chance(after(200.0), 5_000.0, 1.0).settled);
        // Even items: only the noise of the samples counts, and that falls.
        assert!(!chance(after(40.0), 6.0, 0.0).settled);
        assert!(chance(after(40.0), 6.0, 1.0).sure > chance(after(400.0), 600.0, 1.0).sure);
    }

    #[test]
    fn order_follows_the_links() {
        // Node 0 reads link 2, which node 1 writes; node 1 reads the input.
        let topology = Topology::new(&[(2, vec![1]), (0, vec![2])], 3, 1);
        assert_eq!(topology.order, vec![1, 0]);
    }

    #[test]
    fn a_paced_chain_gets_just_enough_workers() {
        let topology = chain(3);
        let mut links = links(4);
        links[0].arrival_rate = 20_000.0;
        let plan = plan(&topology, &free(3), &rates(&[1.0, 100.0, 1.0]), &links, &PARAMS);
        // 20k items/s at 100 µs each is two processors' worth.
        assert_eq!(plan.targets, vec![1, 2, 1]);
        assert_eq!(plan.scale, 1.0);
    }

    #[test]
    fn a_sender_that_waited_offers_more_than_arrived() {
        assert_eq!(offered_factor(0.0, 0.01), 1.0);
        // Half the sample waiting: it would have sent twice as much.
        assert!((offered_factor(0.005, 0.01) - 2.0).abs() < 1e-9);
        assert!((offered_factor(0.0075, 0.01) - 4.0).abs() < 1e-9);
        // The whole sample, or several senders' waits added up: capped.
        let most = 1.0 / (1.0 - HELD_MOST);
        assert!((offered_factor(0.01, 0.01) - most).abs() < 1e-9);
        assert!((offered_factor(0.05, 0.01) - most).abs() < 1e-9);
        // Nothing to go by.
        assert_eq!(offered_factor(0.005, 0.0), 1.0);
        assert_eq!(offered_factor(f64::NAN, 0.01), 1.0);
        assert_eq!(offered_factor(-1.0, 0.01), 1.0);
    }

    #[test]
    fn a_held_back_source_is_planned_for_what_it_offers() {
        // The pipeline got 5,000 items a second through, with its sender
        // waiting three quarters of the time for room. Planned from what
        // arrived, the heavy node gets one worker and the pipeline never
        // gets faster; planned from what was offered, it gets two.
        let topology = chain(3);
        let service = rates(&[1.0, 100.0, 1.0]);
        let mut arrived = links(4);
        arrived[0].arrival_rate = 5_000.0;
        let low = plan(&topology, &free(3), &service, &arrived, &PARAMS);
        assert_eq!(low.targets, vec![1, 1, 1]);
        let mut offered = arrived.clone();
        offered[0].arrival_rate *= offered_factor(0.0075, 0.01);
        let high = plan(&topology, &free(3), &service, &offered, &PARAMS);
        assert_eq!(high.targets, vec![1, 2, 1]);
    }

    #[test]
    fn a_backlog_takes_the_whole_budget_at_the_bottleneck() {
        let topology = chain(3);
        let mut links = links(4);
        links[1].backlog = 1_000_000.0;
        let plan = plan(&topology, &free(3), &rates(&[1.0, 100.0, 1.0]), &links, &PARAMS);
        // The heavy node gets all ten processors, less what the cheap node
        // after it needs for the same flow.
        assert_eq!(plan.targets[0], 1);
        assert!((9..=10).contains(&plan.targets[1]), "{:?}", plan.targets);
        assert_eq!(plan.targets[2], 1);
        assert!(plan.scale < 1.0);
    }

    #[test]
    fn two_heavy_nodes_share_the_budget_by_cost() {
        let topology = chain(2);
        let mut links = links(3);
        links[0].backlog = 1_000_000.0;
        let plan = plan(&topology, &free(2), &rates(&[30.0, 90.0]), &links, &PARAMS);
        // Costs are 1 to 3, so ten processors split about 2.5 to 7.5.
        assert!((2..=3).contains(&plan.targets[0]), "{:?}", plan.targets);
        assert!((7..=8).contains(&plan.targets[1]), "{:?}", plan.targets);
    }

    #[test]
    fn outputs_per_input_scale_the_downstream_demand() {
        let topology = chain(2);
        let mut links = links(3);
        links[0].arrival_rate = 10_000.0;
        links[1].ratio = 4.0;
        let plan = plan(&topology, &free(2), &rates(&[10.0, 50.0]), &links, &PARAMS);
        // 10k/s in, 40k/s into the second node at 50 µs each.
        assert_eq!(plan.targets, vec![1, 2]);

        links[1].ratio = 0.25;
        let plan = super::plan(&topology, &free(2), &rates(&[10.0, 350.0]), &links, &PARAMS);
        // 2.5k/s into the second node at 350 µs each.
        assert_eq!(plan.targets, vec![1, 1]);
    }

    #[test]
    fn nodes_fall_in_line_behind_a_limited_node() {
        let topology = chain(2);
        let mut limits = free(2);
        limits[1].max = 2;
        let mut links = links(3);
        links[0].backlog = 1_000_000.0;
        let plan = plan(&topology, &limits, &rates(&[100.0, 100.0]), &links, &PARAMS);
        // The second node can take 20k/s, so the first needs two workers, not
        // the eight the budget would allow.
        assert_eq!(plan.targets, vec![2, 2]);
    }

    #[test]
    fn a_waiting_node_is_charged_what_it_uses() {
        let topology = chain(2);
        let mut links = links(3);
        links[0].backlog = 1_000_000.0;
        let mut nodes = rates(&[500.0, 50.0]);
        // The first node sleeps: 500 µs per item on the clock, 2 µs of processor.
        nodes[0].cpu_secs = 2e-6;
        let plan = plan(&topology, &free(2), &nodes, &links, &PARAMS);
        // The budget goes to the second node (about 9.6 processors at 52 µs
        // of processor time per item end to end), and the first gets the ~96
        // threads that takes.
        assert!((9..=10).contains(&plan.targets[1]), "{:?}", plan.targets);
        assert!((85..=100).contains(&plan.targets[0]), "{:?}", plan.targets);
    }

    #[test]
    fn the_thread_cap_holds() {
        let topology = chain(2);
        let mut links = links(3);
        links[0].backlog = 1_000_000.0;
        let mut nodes = rates(&[500.0, 50.0]);
        nodes[0].cpu_secs = 2e-6;
        let params = Params {
            thread_cap: 20,
            ..PARAMS
        };
        let plan = plan(&topology, &free(2), &nodes, &links, &params);
        assert!(plan.targets.iter().sum::<usize>() <= 20, "{:?}", plan.targets);
        // Ten to one in cost per item, so about ten to one in threads.
        assert!(plan.targets[0] >= 16, "{:?}", plan.targets);
    }

    #[test]
    fn cheap_nodes_stay_at_one_worker() {
        let topology = chain(2);
        let mut links = links(3);
        links[0].backlog = 10_000_000.0;
        let params = Params {
            min_scale_service_secs: 500e-9,
            ..PARAMS
        };
        let plan = plan(&topology, &free(2), &rates(&[0.2, 0.2]), &links, &params);
        assert_eq!(plan.targets, vec![1, 1]);
    }

    #[test]
    fn unknown_rates_keep_the_current_count() {
        let topology = chain(2);
        let mut links = links(3);
        links[0].backlog = 1_000.0;
        let mut nodes = rates(&[0.0, 0.0]);
        nodes[1].active = 3;
        let plan = plan(&topology, &free(2), &nodes, &links, &PARAMS);
        assert_eq!(plan.targets, vec![1, 3]);
    }

    fn steady(workers: usize, service_micros: f64) -> NodeSampleInput {
        NodeSampleInput {
            workers,
            items: 100,
            // 10 µs of processor time per item: the node mostly waits.
            cpu_nanos: 1_000_000,
            cpu_items: 100,
            busy_secs: 100.0 * service_micros / 1e6,
            settling: false,
        }
    }

    #[test]
    fn processor_time_per_item_is_weighted_by_items() {
        let at = Instant::now();
        let sample = |items: u64, micros_each: u64| NodeSampleInput {
            workers: 1,
            items,
            cpu_nanos: items * micros_each * 1_000,
            cpu_items: items,
            busy_secs: items as f64 * 1e-3,
            settling: false,
        };
        // A new node's first item carries its thread's start: a millisecond.
        let mut state = State::new(1, 2);
        state.observe_node(0, sample(1, 1_000), at);
        assert!((state.cpu_secs(0, 0.0) - 1e-3).abs() < 1e-9);
        // One sample of real work, 300 items at 10 µs, outweighs it.
        state.observe_node(0, sample(300, 10), at);
        let cpu = state.cpu_secs(0, 0.0);
        assert!(cpu < 13e-6, "{cpu}");
        // Equal samples leave the figure where it is.
        for _ in 0..20 {
            state.observe_node(0, sample(300, 10), at);
        }
        assert!((state.cpu_secs(0, 0.0) - 10e-6).abs() < 1e-7);

        // A profile's figure counts as a few items: one noisy item moves it,
        // one sample of real work replaces it.
        let mut state = State::new(1, 2);
        state.seed_node(0, 60e-6, 50e-6, Some(0.0));
        state.observe_node(0, sample(1, 1_000), at);
        let cpu = state.cpu_secs(0, 0.0);
        assert!(cpu > 50e-6 && cpu < 150e-6, "{cpu}");
        state.observe_node(0, sample(300, 10), at);
        let cpu = state.cpu_secs(0, 0.0);
        assert!(cpu < 15e-6, "{cpu}");
    }

    #[test]
    fn trust_ends_when_the_target_has_been_held() {
        let start = Instant::now();
        let mut state = State::new(1, 2);
        state.seed_node(0, 1e-3, 10e-6, Some(900e-6));
        assert!(state.trusted(0));
        // A node that is trusted is not held back for a judged step.
        state.workers_added(0, 1, 1e-3, start);
        assert!(!state.growth_on_hold(0));

        // At its target for a sample, while the target is still rising: the
        // worker count changes again before it has been steady.
        let mut at = start;
        for workers in [4, 4, 9, 9, 9, 20, 20] {
            at += Duration::from_millis(10);
            state.observe_node(0, steady(workers, 1_000.0), at);
            state.at_target(0);
            assert!(state.trusted(0), "at {workers} workers");
        }
        // Held for as long as a step is judged over: seen at that size.
        for _ in 0..PROBE_SAMPLES {
            at += Duration::from_millis(10);
            state.observe_node(0, steady(20, 1_000.0), at);
            state.at_target(0);
        }
        assert!(!state.trusted(0));
        // A node that was never seeded is not trusted.
        assert!(!State::new(1, 2).trusted(0));
    }

    /// A node seeded as waiting at 1 ms per item, grown in one step to 40
    /// workers, then steady at `service_micros` per item.
    fn trusted_step(service_micros: f64) -> State {
        let mut state = State::new(1, 2);
        state.seed_node(0, 1e-3, 10e-6, Some(990e-6));
        let mut at = Instant::now();
        state.workers_added(0, 1, 1e-3, at);
        for _ in 0..PROBE_SAMPLES + 1 {
            at += Duration::from_millis(10);
            state.observe_off_cpu(0, &[unknown((service_micros * 0.99e3) as u64)], false);
            state.observe_node(0, steady(40, service_micros), at);
        }
        state
    }

    /// Runs node 0 steadily for `samples` samples at `workers` workers and
    /// `service_micros` per item, a hundredth of it on a processor.
    fn run_steady(state: &mut State, at: &mut Instant, workers: usize, service_micros: f64, samples: u32) {
        for _ in 0..samples {
            *at += Duration::from_millis(10);
            state.observe_off_cpu(0, &[unknown((service_micros * 0.99e3) as u64)], false);
            let mut sample = steady(workers, service_micros);
            sample.cpu_nanos = (service_micros * 10.0 * sample.cpu_items as f64) as u64;
            state.observe_node(0, sample, *at);
        }
    }

    #[test]
    fn a_step_is_judged_when_the_workers_have_been_round() {
        // 512 workers behind something that lets 40 items a sample through.
        // Those that wait are taken up all the time: 128 ms per item.
        let (mut state, mut at) = seeded_waiting();
        let mut feed = |state: &mut State, samples: usize| {
            for _ in 0..samples {
                at += Duration::from_millis(10);
                state.observe_off_cpu(0, &[unknown(990_000)], false);
                let sample = NodeSampleInput { items: 40, busy_secs: 5.12, ..steady(512, 0.0) };
                state.observe_node(0, sample, at);
                state.at_target(0);
            }
        };
        // The first sample at a new count only marks the change.
        feed(&mut state, 1 + 12);
        assert!(state.trusted(0), "480 items are less than one each");
        feed(&mut state, 1);
        assert!(!state.trusted(0));
        assert_eq!(state.ceiling(0), Some(256));
    }

    #[test]
    fn a_step_is_not_judged_by_the_time_before_it() {
        // One worker, 1 ms an item for a while. Then 40 of them, who bring
        // nothing: an item takes 40 ms.
        let mut state = State::new(1, 2);
        let mut at = Instant::now();
        run_steady(&mut state, &mut at, 1, 1_000.0, 100);
        state.workers_added(0, 1, 1e-3, at);
        run_steady(&mut state, &mut at, 40, 40_000.0, PROBE_SAMPLES + 1);
        assert!(state.ceiling(0).is_some());
    }

    /// Steps of 32 workers from `base`, tried again and again as an expired
    /// ceiling is, with a stage behind it that takes `places` items of 2 ms at
    /// once. What each sample finishes is off by up to a tenth. Returns how
    /// many of 200 steps were kept.
    fn steps_kept(base: usize, places: usize) -> usize {
        let mut state = State::new(1, 2);
        let mut at = Instant::now();
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut feed = |state: &mut State, at: &mut Instant, workers: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let off = (seed % 2_001) as f64 / 10_000.0 - 0.1;
            *at += Duration::from_millis(10);
            state.observe_off_cpu(0, &[unknown(2_000_000)], false);
            let sample = NodeSampleInput {
                items: (workers.min(places) as f64 * 5.0 * (1.0 + off)).round() as u64,
                busy_secs: workers as f64 * 0.01,
                ..steady(workers, 0.0)
            };
            state.observe_node(0, sample, *at);
        };
        let mut kept = 0;
        for _ in 0..200 {
            for _ in 0..60 {
                feed(&mut state, &mut at, base);
            }
            let service_secs = state.nodes[0].steady.service_secs();
            state.workers_added(0, base, service_secs, at);
            // The hold is over: only this step's own outcome counts.
            state.nodes[0].ceiling = None;
            while state.growth_on_hold(0) {
                feed(&mut state, &mut at, base + 32);
            }
            kept += usize::from(state.ceiling(0).is_none());
        }
        kept
    }

    #[test]
    fn a_small_step_is_judged_beyond_the_noise() {
        // From 120 workers a step of 32 has to bring 2.7 %.
        let kept = steps_kept(120, 64);
        assert!(kept <= 4, "{kept} of 200 steps that brought nothing were kept");
        let kept = steps_kept(120, 1_000);
        assert!(kept >= 196, "{kept} of 200 steps that brought all they could were kept");
        let kept = steps_kept(480, 1_000);
        assert!(kept >= 196, "{kept} of 200 small steps that brought all they could were kept");
    }

    /// A node seeded as waiting at 1 ms per item (a message of 16 inputs at
    /// 62.5 µs each, say) that has taken 40 workers in one step.
    fn seeded_waiting() -> (State, Instant) {
        let mut state = State::new(1, 2);
        state.seed_node(0, 1e-3, 10e-6, Some(990e-6));
        let at = Instant::now();
        state.workers_added(0, 1, 1e-3, at);
        (state, at)
    }

    #[test]
    fn a_larger_batch_is_not_taken_for_a_slower_node() {
        // Without being told, a message four times the size looks like a
        // node four times slower than its profile: a ceiling is made up.
        let (mut untold, mut at) = seeded_waiting();
        run_steady(&mut untold, &mut at, 40, 4_000.0, PROBE_SAMPLES + 1);
        assert!(untold.ceiling(0).is_some(), "the false ceiling this guards against");
        assert!(!untold.trusted(0));

        // Told that an item is now four times what it was, the node is
        // judged against four times the profile's figure.
        let (mut state, mut at) = seeded_waiting();
        run_steady(&mut state, &mut at, 40, 1_000.0, 2);
        state.unit_changed(0, 4.0);
        // The figures it is planned from are its own samples' to change.
        assert!((state.measured_cpu_secs(0) - 10e-6).abs() < 1e-9, "{}", state.measured_cpu_secs(0));
        assert!((state.off_cpu_secs(0).unwrap() - 990e-6).abs() < 1e-9);
        run_steady(&mut state, &mut at, 40, 4_000.0, PROBE_SAMPLES + 4);
        assert_eq!(state.ceiling(0), None);
        assert!(state.trusted(0));
        // A fifth over four times the figure is still within what a
        // crowded machine explains.
        run_steady(&mut state, &mut at, 40, 4_800.0, PROBE_SAMPLES + 4);
        assert_eq!(state.ceiling(0), None);
        assert!(state.trusted(0));

        // It is still judged: twice four times the figure is a node that
        // does not do what its profile saw.
        run_steady(&mut state, &mut at, 40, 8_000.0, PROBE_SAMPLES + 1);
        assert!(!state.trusted(0));
        // Judged as soon as the average is past the limit, before all of it
        // is from the slower items: between 20 workers and 40 / 1.5.
        let ceiling = state.ceiling(0).unwrap();
        assert!((20..=27).contains(&ceiling), "{ceiling}");
    }

    #[test]
    fn a_change_of_unit_starts_the_steady_count_again() {
        // The samples just after a change hold messages of both sizes. A
        // node that was steady is not judged on them, whatever they show.
        let (mut state, mut at) = seeded_waiting();
        run_steady(&mut state, &mut at, 40, 1_000.0, PROBE_SAMPLES + 1);
        state.unit_changed(0, 2.0);
        run_steady(&mut state, &mut at, 40, 9_000.0, PROBE_SAMPLES - 1);
        assert_eq!(state.ceiling(0), None);
        assert!(state.trusted(0));
        // Nor does it count as having held its target through the change.
        state.at_target(0);
        assert!(state.trusted(0));
    }

    #[test]
    fn a_smaller_batch_does_not_bring_the_judged_figure_down() {
        // A quarter of the unit: the queue and the workers still hold
        // messages of the old size, at the old time per message. They are
        // not held against a quarter of the figure.
        let (mut state, mut at) = seeded_waiting();
        run_steady(&mut state, &mut at, 40, 1_000.0, 2);
        state.unit_changed(0, 0.25);
        run_steady(&mut state, &mut at, 40, 1_000.0, PROBE_SAMPLES + 4);
        assert_eq!(state.ceiling(0), None);
        assert!(state.trusted(0));
        // Nor are the messages of the new size, at a quarter of the time.
        run_steady(&mut state, &mut at, 40, 250.0, PROBE_SAMPLES + 4);
        assert_eq!(state.ceiling(0), None);
        // Back up to the size it started at: the figure is the profile's
        // again, not four times it.
        state.unit_changed(0, 4.0);
        run_steady(&mut state, &mut at, 40, 1_200.0, PROBE_SAMPLES + 4);
        assert_eq!(state.ceiling(0), None);
        assert!(state.trusted(0));
        run_steady(&mut state, &mut at, 40, 1_600.0, PROBE_SAMPLES + 1);
        assert!(!state.trusted(0), "1.6 times the profile's figure is judged as before");
        assert!(state.ceiling(0).is_some());
    }

    #[test]
    fn a_change_of_unit_spares_workers_that_are_being_judged() {
        // A waiting node, never seeded, at 10 workers and 1 ms an item is
        // given 10 more. `factor` is what its unit changes by just after.
        let grown = |factor: f64, micros_after: f64| {
            let mut state = State::new(1, 2);
            let mut at = Instant::now();
            run_steady(&mut state, &mut at, 10, 1_000.0, 1);
            assert!(state.is_waiting(0));
            state.workers_added(0, 10, 1e-3, at);
            assert!(state.growth_on_hold(0));
            state.unit_changed(0, factor);
            run_steady(&mut state, &mut at, 20, micros_after, PROBE_SAMPLES + 1);
            state
        };
        // The same time per item with twice the workers: they helped.
        assert_eq!(grown(1.0, 1_000.0).ceiling(0), None);
        // Four times the time per item, untold: they look worse than
        // useless, and a ceiling is made.
        assert!(grown(1.0, 4_000.0).ceiling(0).is_some());
        // Told that the item is four times what it was: they helped.
        assert_eq!(grown(4.0, 4_000.0).ceiling(0), None);
        // A smaller unit, while messages of the old size are still being
        // worked off at the old time: the judgement is given up, not made
        // on them, and the node may grow again.
        let state = grown(0.25, 1_000.0);
        assert_eq!(state.ceiling(0), None);
        assert!(!state.growth_on_hold(0));
    }

    #[test]
    fn a_ceiling_under_check_does_not_outlive_a_change_of_unit() {
        // Four times slower than its profile: a ceiling is suspected and
        // its check is under way.
        let (mut state, mut at) = seeded_waiting();
        run_steady(&mut state, &mut at, 40, 4_000.0, PROBE_SAMPLES + 1);
        assert_eq!(state.ceiling(0), Some(20));
        // The check compares items a second before and after the step
        // down. Across a change of unit that says nothing: it is given up.
        state.unit_changed(0, 2.0);
        assert_eq!(state.ceiling(0), None);
        assert!(!state.shrink_now(0, 40));
    }

    #[test]
    fn a_trusted_step_is_judged_against_the_profile() {
        // As fast per item as the profile said: nothing is suspected, and
        // the node is still trusted until it is told it is at its target.
        let state = trusted_step(1_000.0);
        assert_eq!(state.ceiling(0), None);
        assert!(state.trusted(0));

        // A fifth slower (a sleep that overruns on a crowded machine): the
        // same.
        let state = trusted_step(1_200.0);
        assert_eq!(state.ceiling(0), None);
        assert!(state.trusted(0));

        // Four times slower: the forty workers do what ten would at the
        // profile's pace. Ten is the suspected ceiling, and the check steps
        // down by half first.
        let state = trusted_step(4_000.0);
        assert!(!state.trusted(0));
        assert_eq!(state.ceiling(0), Some(20));
        assert!(state.shrink_now(0, 40));
        assert!(!state.shrink_now(0, 20));
    }

    #[test]
    fn a_profile_of_a_computing_node_says_nothing_about_waiting() {
        // Seeded as a node that computes (no time off the processors), and
        // found to wait: its trust ends, and no ceiling is made up from a
        // time per item that described something else.
        let mut state = State::new(1, 2);
        state.seed_node(0, 10e-6, 10e-6, Some(0.0));
        let mut at = Instant::now();
        for _ in 0..PROBE_SAMPLES + 1 {
            at += Duration::from_millis(10);
            state.observe_off_cpu(0, &[unknown(990_000)], false);
            state.observe_node(0, steady(40, 1_000.0), at);
        }
        assert!(!state.trusted(0));
        assert_eq!(state.ceiling(0), None);
    }

    /// Four workers at 100 µs per item, eight after an add at
    /// `service_after`; then, if a ceiling is suspected, the step down to
    /// four at `service_checked`. Returns the ceiling at the end.
    fn grow_and_check(service_after: f64, service_checked: f64) -> Option<usize> {
        let start = Instant::now();
        let mut at = start;
        let mut tick = |state: &mut State, sample: NodeSampleInput| {
            at += Duration::from_millis(10);
            state.observe_node(0, sample, at);
            // Nearly all of an item's time is spent off the processors.
            state.observe_off_cpu(0, &[unknown((sample.busy_secs / sample.items as f64 * 0.9e9) as u64)], false);
        };
        let mut state = State::new(1, 2);
        for _ in 0..10 {
            tick(&mut state, steady(4, 100.0));
        }
        state.workers_added(0, 4, 100e-6, start + Duration::from_millis(100));
        for _ in 0..10 {
            tick(&mut state, steady(8, service_after));
        }
        if state.ceiling(0).is_some() {
            // Suspected: the node is asked down to four at once.
            assert_eq!(state.ceiling(0), Some(4));
            assert!(state.shrink_now(0, 8));
            for _ in 0..10 {
                tick(&mut state, steady(4, service_checked));
            }
            assert!(!state.shrink_now(0, 4));
        }
        state.ceiling(0)
    }

    #[test]
    fn added_workers_that_bring_nothing_set_a_ceiling() {
        // Eight workers each twice as slow as four were: nothing gained. Four
        // are then no slower than eight were (100 µs each), so it holds.
        assert_eq!(grow_and_check(200.0, 100.0), Some(4));
    }

    #[test]
    fn a_node_that_computes_is_not_given_a_ceiling() {
        let start = Instant::now();
        let mut state = State::new(1, 2);
        let mut at = start;
        // 100 µs per item, all of it on a processor.
        for _ in 0..10 {
            at += Duration::from_millis(10);
            state.observe_node(0, measured(100.0, 100.0), at);
            state.observe_off_cpu(0, &[unknown(500)], false);
        }
        state.workers_added(0, 1, 100e-6, at);
        // More workers than cores for a moment: twice as long on the clock.
        let mut crowded = measured(200.0, 100.0);
        crowded.workers = 2;
        for tick in 0..10 {
            at += Duration::from_millis(10);
            state.observe_node(0, crowded, at);
            state.observe_off_cpu(0, &[unknown(if tick == 3 { 4_000_000 } else { 500 })], false);
        }
        assert_eq!(state.ceiling(0), None);
    }

    #[test]
    fn added_workers_that_help_leave_no_ceiling() {
        assert_eq!(grow_and_check(105.0, 105.0), None);
    }

    #[test]
    fn a_ceiling_is_dropped_when_stepping_down_makes_the_node_slower() {
        // The items doubled in cost just as the node grew, so eight workers
        // look no better than four did. But four are slower than eight (still
        // 200 µs each): the workers were helping, and the ceiling goes.
        assert_eq!(grow_and_check(200.0, 200.0), None);
    }

    fn measured(service_micros: f64, cpu_micros: f64) -> NodeSampleInput {
        NodeSampleInput {
            workers: 1,
            items: 100,
            cpu_nanos: (cpu_micros * 100_000.0) as u64,
            cpu_items: 100,
            busy_secs: 100.0 * service_micros / 1e6,
            settling: false,
        }
    }

    /// Feeds `push` samples of 10 ms for `millis`: `threads` computing
    /// workers on items the whole time, getting `cpu` cores between them on
    /// a machine of 10.
    fn press(push: &mut Push, now: &mut Instant, millis: u64, threads: f64, cpu: f64) -> f64 {
        let mut level = push.level;
        for _ in 0..millis / 10 {
            *now += Duration::from_millis(10);
            level = push.observe(
                MachineSample {
                    cores: 10.0,
                    elapsed_secs: 0.01,
                    work_secs: threads * 0.01,
                    cpu_secs: cpu * 0.01,
                    waiting_cpu_secs: 0.0,
                },
                *now,
            );
        }
        level
    }

    #[test]
    fn a_quiet_machine_leaves_the_budget_alone() {
        let mut push = Push::new();
        let mut now = Instant::now();
        // Nine workers, each with a processor.
        assert_eq!(press(&mut push, &mut now, 3_000, 9.0, 8.9), 1.0);
        // More threads than cores, all the cores used: the pipeline's own
        // threads queue for each other, which is not other work.
        assert_eq!(press(&mut push, &mut now, 3_000, 18.0, 9.9), 1.0);
    }

    #[test]
    fn workers_held_off_the_processors_raise_the_budget_when_that_brings_more() {
        let mut push = Push::new();
        let mut now = Instant::now();
        press(&mut push, &mut now, 1_000, 9.0, 8.9);
        // Other work arrives: nine workers get 4.7 cores.
        let level = press(&mut push, &mut now, 300, 9.0, 4.7);
        assert_eq!(level, 1.0, "not acted on before it has lasted");
        let level = press(&mut push, &mut now, 300, 9.0, 4.7);
        assert!(level > 1.5 && level <= PUSH_MOST, "{level}");
        // With the larger budget: 16 workers get 6.2 cores.
        let level = press(&mut push, &mut now, 1_000, 16.0, 6.2);
        assert!(matches!(push.stage, PushStage::On { .. }), "{:?}", push.stage);
        assert!((level - 10.0 / 6.2).abs() < 0.1, "the level follows the pressure: {level}");
        // The other work ends: 16 workers get all ten cores.
        let level = press(&mut push, &mut now, 1_000, 16.0, 9.9);
        assert_eq!(level, 1.0);
        assert!(matches!(push.stage, PushStage::Off { .. }));
    }

    #[test]
    fn a_larger_budget_that_brings_nothing_is_given_up() {
        let mut push = Push::new();
        let mut now = Instant::now();
        press(&mut push, &mut now, 1_000, 9.0, 8.9);
        // Workers on the clock but not on a processor, and more of them
        // change nothing: they queue for something of the node's own.
        press(&mut push, &mut now, 600, 9.0, 4.7);
        assert!(matches!(push.stage, PushStage::Trial { .. }), "{:?}", push.stage);
        let level = press(&mut push, &mut now, 700, 16.0, 4.7);
        assert_eq!(level, 1.0);
        assert!(matches!(push.stage, PushStage::Refused { .. }), "{:?}", push.stage);
        // Not tried again for a while, and for longer after each failure.
        assert_eq!(press(&mut push, &mut now, 4_000, 9.0, 4.7), 1.0);
        assert_eq!(push.hold, PUSH_FIRST_HOLD * 2);
        press(&mut push, &mut now, 1_500, 9.0, 4.7);
        assert!(matches!(push.stage, PushStage::Trial { .. }), "{:?}", push.stage);
    }

    #[test]
    fn a_pipeline_that_hardly_computes_is_left_alone() {
        let mut push = Push::new();
        let mut now = Instant::now();
        // A third of a core of work, however it is treated.
        assert_eq!(press(&mut push, &mut now, 3_000, 1.0, 0.3), 1.0);
    }

    #[test]
    fn waiting_for_a_processor_does_not_inflate_the_planning_time() {
        let mut state = State::new(1, 2);
        let start = Instant::now();
        // 100 µs of processor time per item. On a crowded machine most runs
        // are still undisturbed, but one in ten loses 5 ms waiting for a
        // core, and the time per item on the clock doubles.
        for tick in 0..20u64 {
            state.observe_node(0, measured(200.0, 100.0), start);
            let off_cpu = if tick % 10 == 0 { 5_000_000 } else { 1_000 };
            state.observe_off_cpu(0, &[unknown(off_cpu)], false);
        }
        let planned = state.planning_service_secs(0, 200e-6);
        assert!(planned < 105e-6, "{planned}");
    }

    #[test]
    fn a_stage_of_which_few_items_wait_is_planned_for_the_wait() {
        // One item in ten waits 100 ms, the rest compute 1 ms: 11 ms an item.
        let planned = |why: Off, spare: bool| {
            let mut state = State::new(1, 2);
            let start = Instant::now();
            for tick in 0..60u64 {
                state.observe_node(0, measured(11_000.0, 1_000.0), start);
                let nanos = if tick % 10 == 0 { 100_000_000 } else { 1_000 };
                state.observe_off_cpu(0, &[OffCpu { nanos, why }], spare);
            }
            state.planning_service_secs(0, 11e-3)
        };
        assert!(planned(Off::Waited, false) > 10e-3);
        // Where it is not known why, a machine with idle processors says it.
        assert!(planned(Off::Unknown, true) > 10e-3);
        // The same times lost to other threads are not the stage's.
        assert!(planned(Off::Pushed, false) < 1.1e-3);
        assert!(planned(Off::Unknown, false) < 1.1e-3);
    }

    #[test]
    fn a_node_that_waits_is_planned_at_its_wall_clock_time() {
        let mut state = State::new(1, 2);
        let start = Instant::now();
        // Sleeps 600 µs per item, 6 µs of processor time.
        for _ in 0..20 {
            state.observe_node(0, measured(606.0, 6.0), start);
            state.observe_off_cpu(0, &[unknown(600_000), unknown(598_000), unknown(603_000)], false);
        }
        let planned = state.planning_service_secs(0, 606e-6);
        assert!((planned - 606e-6).abs() < 5e-6, "{planned}");
        // The clock running longer on a crowded machine does not move it.
        let planned = state.planning_service_secs(0, 700e-6);
        assert!((planned - 606e-6).abs() < 5e-6, "{planned}");
    }

    #[test]
    fn what_a_producer_sends_within_an_item_counts_with_the_item() {
        let mut state = State::new(1, 2);
        // An item sends 1,000 over ten samples; each time it ends in the last.
        for sample in 1..=50 {
            state.observe_link(1, 100, u64::from(sample % 10 == 0));
            // From the second sample of the first item on, more has come than
            // the one per item the link starts with.
            if sample == 5 {
                assert!(state.outgrown(1, 1));
                assert_eq!(state.ratio(1), 1.0);
            }
        }
        assert!(state.ratio(1) > 800.0, "{}", state.ratio(1));
        assert!(!state.outgrown(1, 1));
        // The rest of an item like those before explains itself.
        state.observe_link(1, 500, 0);
        assert!(!state.outgrown(1, 1));
        state.observe_link(1, 2_000, 0);
        assert!(state.outgrown(1, 1));
    }

    #[test]
    fn an_outgrown_link_is_planned_from_what_arrives() {
        // One worker sends 50,000 a second within its first item; the next
        // node does 10,000 a second each.
        let topology = chain(2);
        let nodes = rates(&[0.0, 100.0]);
        let mut links = links(3);
        links[1].arrival_rate = 50_000.0;
        let plan_of = |links: &[LinkRates]| {
            plan(&topology, &free(2), &nodes, links, &PARAMS).targets
        };
        assert_eq!(plan_of(&links), [1, 1]);
        links[1].outgrown = true;
        assert_eq!(plan_of(&links), [1, 5]);
    }
}
