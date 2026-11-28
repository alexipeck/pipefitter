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
        offered += if measured_source {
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
/// Samples of steady work before an added worker's effect is judged.
const PROBE_SAMPLES: u32 = 5;
/// A node counts as waiting when its workers are off the processors for more
/// than this share of an item's time. Below it the time off a processor is
/// put down to the machine being busy and the node is planned from its
/// processor time alone; that keeps a processor-bound node from being given
/// more and more workers because the ones it has are queueing for a core.
/// A waiting node is planned from its wall-clock time, but only grows one
/// judged step at a time: sleeping on I/O and queueing for a lock look the
/// same until more workers have been tried.
const WAITING_SHARE: f64 = 0.15;
/// Per-run measurements of time off the processors kept per node, and the
/// share of the highest ones left out of the average. A worker pushed off a
/// processor by a crowded machine shows up as a few very long runs, which is
/// what the trim removes; waiting that belongs to the work shows up in most
/// runs.
const OFF_CPU_WINDOW: usize = 32;
const OFF_CPU_TRIM: f64 = 0.25;
/// An added worker must bring at least this share of what one more worker
/// would bring if the node scaled perfectly. Low on purpose: three workers on
/// a quarter-microsecond node bring only about 30% over one, and that 30% was
/// worth a fifth of the pipeline's rate in measurement. What this has to
/// catch is workers that bring nothing.
const PROBE_MIN_GAIN: f64 = 0.10;
const PROBE_MAX_AGE: Duration = Duration::from_secs(5);
const CEILING_FIRST_HOLD: Duration = Duration::from_secs(5);
const CEILING_MAX_HOLD: Duration = Duration::from_secs(60);
/// A suspected ceiling is checked by taking this share of the node's workers
/// away again and seeing whether the node gets slower.
const CHECK_STEP: f64 = 0.5;
/// Samples of steady work at the lower count before the comparison; more
/// than for a probe, because the measured time per item trails a change.
const CHECK_SAMPLES: u32 = 8;
const CHECK_MAX_AGE: Duration = Duration::from_secs(3);

#[derive(Clone, Copy, Debug)]
struct Probe {
    base_workers: usize,
    /// Seconds a worker was taken up per item before the add.
    base_service: f64,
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
    /// Count to step down to for the comparison.
    step_to: usize,
    started: Instant,
}

#[derive(Clone, Debug)]
struct NodeState {
    cpu_secs: f64,
    /// Seconds per item a worker spends off the processors while working on
    /// it (sleeping, blocked on I/O or a lock), as far as that belongs to the
    /// node's work and not to a crowded machine. `None` until measured.
    off_cpu_secs: Option<f64>,
    /// The last per-run measurements behind `off_cpu_secs`, in seconds.
    off_cpu_window: std::collections::VecDeque<f64>,
    probe: Option<Probe>,
    steady_workers: usize,
    steady_samples: u32,
    ceiling: Option<Ceiling>,
    ceiling_hold: Duration,
    over_target_since: Option<Instant>,
}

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
    /// Smoothed seconds a worker is taken up per item (wall clock, without
    /// waiting for input or for room in the output), zero while unknown.
    pub(crate) service_secs: f64,
    pub(crate) settling: bool,
}

/// What flow scaling remembers between ticks.
pub(crate) struct State {
    nodes: Vec<NodeState>,
    ratios: Vec<f64>,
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
                    steady_workers: 0,
                    steady_samples: 0,
                    ceiling: None,
                    ceiling_hold: CEILING_FIRST_HOLD,
                    over_target_since: None,
                };
                node_count
            ],
            ratios: vec![1.0; link_count],
        }
    }

    pub(crate) fn ratio(&self, link: usize) -> f64 {
        self.ratios[link]
    }

    /// Items that arrived on `link` against items its producers processed.
    pub(crate) fn observe_link(&mut self, link: usize, arrivals: u64, produced_from: u64) {
        if produced_from == 0 {
            return;
        }
        let sample = arrivals as f64 / produced_from as f64;
        self.ratios[link] = self.ratios[link] * (1.0 - RATIO_ALPHA) + sample * RATIO_ALPHA;
    }

    /// Takes this tick's per-run measurements of a node's time off the
    /// processors per item, in nanoseconds.
    pub(crate) fn observe_off_cpu(&mut self, node: usize, samples_nanos: &[u64]) {
        if samples_nanos.is_empty() {
            return;
        }
        let state = &mut self.nodes[node];
        for sample in samples_nanos.iter().rev().take(OFF_CPU_WINDOW).rev() {
            if state.off_cpu_window.len() == OFF_CPU_WINDOW {
                state.off_cpu_window.pop_front();
            }
            state.off_cpu_window.push_back(*sample as f64 / 1e9);
        }
        let mut sorted: Vec<f64> = state.off_cpu_window.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        let kept = ((sorted.len() as f64 * (1.0 - OFF_CPU_TRIM)).ceil() as usize).max(1);
        state.off_cpu_secs = Some(sorted[..kept].iter().sum::<f64>() / kept as f64);
    }

    pub(crate) fn observe_node(
        &mut self,
        node: usize,
        sample: NodeSampleInput,
        now: Instant,
    ) {
        let state = &mut self.nodes[node];
        if sample.cpu_items > 0 {
            let items = sample.cpu_items as f64;
            let cpu = sample.cpu_nanos as f64 / 1e9 / items;
            state.cpu_secs = if state.cpu_secs == 0.0 {
                cpu
            } else {
                state.cpu_secs * (1.0 - CPU_ALPHA) + cpu * CPU_ALPHA
            };
        }
        if state.ceiling.is_some_and(|ceiling| now >= ceiling.until) {
            state.ceiling = None;
        }

        if sample.workers != state.steady_workers || sample.settling {
            state.steady_workers = sample.workers;
            state.steady_samples = 0;
        } else if sample.items > 0 {
            state.steady_samples = state.steady_samples.saturating_add(1);
        }
        let steady = state.steady_samples >= PROBE_SAMPLES && sample.service_secs > 0.0;

        // Check a suspected ceiling once the node has stepped down.
        if let Some(Ceiling {
            check: Some(check), ..
        }) = state.ceiling
        {
            let stepped_down = sample.workers <= check.step_to && sample.workers > 0;
            if stepped_down && steady && state.steady_samples >= CHECK_SAMPLES {
                let capacity = sample.workers as f64 / sample.service_secs;
                let removed =
                    (check.from_workers - sample.workers) as f64 / check.from_workers as f64;
                // Halfway between "no slower" and "slower in proportion".
                if capacity < check.from_capacity * (1.0 - removed / 2.0) {
                    state.ceiling = None;
                    state.ceiling_hold = CEILING_FIRST_HOLD;
                } else if let Some(ceiling) = state.ceiling.as_mut() {
                    ceiling.check = None;
                }
            } else if now.duration_since(check.started) > CHECK_MAX_AGE {
                if let Some(ceiling) = state.ceiling.as_mut() {
                    ceiling.check = None;
                }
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
        state.probe = None;
        // Only a node that waits is judged. One that computes is planned from
        // its processor time and cannot outgrow the processor budget, and its
        // wall-clock time says more about how crowded the machine is (as when
        // another node has not yet given its workers back) than about it.
        if !Self::waiting(state) {
            return;
        }
        let capacity = sample.workers as f64 / sample.service_secs;
        let gain = capacity / (probe.base_workers as f64 / probe.base_service);
        let added = (sample.workers - probe.base_workers) as f64;
        let needed = 1.0 + PROBE_MIN_GAIN * added / probe.base_workers as f64;
        if gain < needed {
            let worth = probe.base_workers as f64 * gain;
            let workers = (worth.round() as usize).clamp(probe.base_workers, sample.workers - 1);
            let step = ((sample.workers as f64 * CHECK_STEP).ceil() as usize).max(1);
            state.ceiling = Some(Ceiling {
                workers,
                until: now + state.ceiling_hold,
                check: Some(Check {
                    from_workers: sample.workers,
                    from_capacity: capacity,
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
        if state.probe.is_none() && before > 0 && service_secs > 0.0 {
            state.probe = Some(Probe {
                base_workers: before,
                base_service: service_secs,
                started: now,
            });
        }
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
    /// hold: a suspected ceiling is being checked.
    pub(crate) fn shrink_now(&self, node: usize, workers: usize) -> bool {
        matches!(
            self.nodes[node].ceiling,
            Some(Ceiling { check: Some(check), .. }) if workers > check.step_to
        )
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
            service_secs: service_micros / 1e6,
            settling: false,
        }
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
            state.observe_off_cpu(0, &[(sample.service_secs * 0.9e9) as u64]);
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
            state.observe_off_cpu(0, &[500]);
        }
        state.workers_added(0, 1, 100e-6, at);
        // More workers than cores for a moment: twice as long on the clock.
        let mut crowded = measured(200.0, 100.0);
        crowded.workers = 2;
        for tick in 0..10 {
            at += Duration::from_millis(10);
            state.observe_node(0, crowded, at);
            state.observe_off_cpu(0, &[if tick == 3 { 4_000_000 } else { 500 }]);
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
            service_secs: service_micros / 1e6,
            settling: false,
        }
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
            state.observe_off_cpu(0, &[off_cpu]);
        }
        let planned = state.planning_service_secs(0, 200e-6);
        assert!(planned < 105e-6, "{planned}");
    }

    #[test]
    fn a_node_that_waits_is_planned_at_its_wall_clock_time() {
        let mut state = State::new(1, 2);
        let start = Instant::now();
        // Sleeps 600 µs per item, 6 µs of processor time.
        for _ in 0..20 {
            state.observe_node(0, measured(606.0, 6.0), start);
            state.observe_off_cpu(0, &[600_000, 598_000, 603_000]);
        }
        let planned = state.planning_service_secs(0, 606e-6);
        assert!((planned - 606e-6).abs() < 5e-6, "{planned}");
        // The clock running longer on a crowded machine does not move it.
        let planned = state.planning_service_secs(0, 700e-6);
        assert!((planned - 606e-6).abs() < 5e-6, "{planned}");
    }
}
