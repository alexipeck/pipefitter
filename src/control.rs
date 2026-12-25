//! Changing worker limits while a pipeline runs (cargo feature `control`).
//!
//! [`Pipefitter::control`](crate::Pipefitter::control) gives a [`PipefitterControl`], a
//! cloneable handle that can be used from any thread. Its changes are applied
//! by the supervisor at its next sample (within `sample_interval`):
//!
//! - [`PipefitterControl::set_worker_limits`] keeps a node between `min` and `max`
//!   workers, whatever its scaler would choose; `min == max` pins it.
//! - [`PipefitterControl::set_global_worker_cap`] changes the cap on workers
//!   across the pipeline, for example when another job needs the machine.
//!
//! Workers above a new limit are retired one per sample, the way the scaler
//! retires them (a keyed node hands its keys on, a node with merged state
//! merges it). Every node keeps at least one worker.

use super::*;

/// Why a control request was refused.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ControlError {
    /// No node of the pipeline has the name that was given (the name is the
    /// payload). Names are matched exactly; with several nodes of one name,
    /// requests reach the first.
    #[error("no node is named `{0}`")]
    UnknownNode(String),
    /// [`PipefitterControl::set_worker_limits`] was given a `min` of 0 or a `min`
    /// greater than `max`. `min` and `max` are the values that were given;
    /// nothing was changed.
    #[error("worker limits need 1 <= min <= max, got {min}..={max}")]
    InvalidLimits {
        /// The `min` that was given.
        min: usize,
        /// The `max` that was given.
        max: usize,
    },
    /// [`PipefitterControl::set_global_worker_cap`] was given 0.
    #[error("the global worker cap must be at least 1")]
    InvalidCap,
    /// The pipeline was built in fixed mode, which never changes worker
    /// counts, so every request is refused. Invalid arguments are reported
    /// first, so a request can fail with another variant in fixed mode too.
    #[error("the pipeline runs in fixed mode, which does not change worker counts")]
    FixedMode,
    /// The request could not be handed to the pipeline's supervisor because
    /// the supervisor has ended. Nothing would apply it.
    #[error("the pipeline has stopped")]
    Stopped,
    /// [`PipefitterControl::set_worker_limits`] asked for a `max` above 1 on the
    /// named node, which is held to one worker: in epoch mode a keyed node
    /// downstream needs each key's items in the same order every run, and
    /// gets it only while this node has one worker. Limits of `1..=1` are
    /// accepted.
    #[error("node `{0}` feeds a keyed node in epoch mode in order, so it keeps one worker")]
    OrderPinned(String),
    /// [`PipefitterControl::set_worker_limits`] or
    /// [`PipefitterControl::clear_worker_limits`] named an external node, whose
    /// threads are the caller's own, or a weighted branch, which always has
    /// one worker. There is nothing to limit.
    #[error("node `{0}` has no workers that could be limited")]
    NotScaled(String),
}

pub(crate) enum Command {
    Limits {
        node: usize,
        limits: Option<(usize, usize)>,
    },
    GlobalCap(usize),
}

/// A handle that changes worker limits while the pipeline runs.
#[derive(Clone)]
pub struct PipefitterControl {
    pub(crate) commands: channel::Sender<Command>,
    pub(crate) names: Arc<[String]>,
    pub(crate) fixed_mode: bool,
    /// Nodes held to one worker so a keyed node downstream sees each key's
    /// items in the same order every run (epoch mode).
    pub(crate) single_worker: Arc<[bool]>,
    /// External nodes and weighted branches.
    pub(crate) unmanaged: Arc<[bool]>,
}

impl PipefitterControl {
    fn node_index(&self, node: &str) -> std::result::Result<usize, ControlError> {
        self.names
            .iter()
            .position(|name| name == node)
            .ok_or_else(|| ControlError::UnknownNode(node.to_string()))
    }

    /// The node called `node`, if its workers can be limited.
    fn limited_node(&self, node: &str) -> std::result::Result<usize, ControlError> {
        let index = self.node_index(node)?;
        if self.unmanaged[index] {
            return Err(ControlError::NotScaled(node.to_string()));
        }
        Ok(index)
    }

    fn send(&self, command: Command) -> std::result::Result<(), ControlError> {
        if self.fixed_mode {
            return Err(ControlError::FixedMode);
        }
        self.commands.send(command).map_err(|_| ControlError::Stopped)
    }

    /// Keeps `node` between `min` and `max` workers (both at least 1),
    /// overriding its scaler and its own `scalable_threads` / `fixed_threads`
    /// until [`clear_worker_limits`](Self::clear_worker_limits). The global
    /// cap still applies.
    pub fn set_worker_limits(
        &self,
        node: &str,
        min: usize,
        max: usize,
    ) -> std::result::Result<(), ControlError> {
        if min == 0 || min > max {
            return Err(ControlError::InvalidLimits { min, max });
        }
        let index = self.limited_node(node)?;
        if max > 1 && self.single_worker[index] {
            return Err(ControlError::OrderPinned(node.to_string()));
        }
        self.send(Command::Limits {
            node: index,
            limits: Some((min, max)),
        })
    }

    /// Hands `node` back to its scaler and its own thread settings.
    pub fn clear_worker_limits(&self, node: &str) -> std::result::Result<(), ControlError> {
        let node = self.limited_node(node)?;
        self.send(Command::Limits { node, limits: None })
    }

    /// Changes the cap on workers across the pipeline. A cap below the
    /// number of nodes leaves one worker per node.
    pub fn set_global_worker_cap(&self, cap: usize) -> std::result::Result<(), ControlError> {
        if cap == 0 {
            return Err(ControlError::InvalidCap);
        }
        self.send(Command::GlobalCap(cap))
    }
}

/// Applies the requests that arrived since the last sample.
#[cold]
#[inline(never)]
pub(crate) fn apply_commands(
    commands: &channel::Receiver<Command>,
    controls: &mut [NodeControl],
    global_worker_cap: &mut usize,
    managed_nodes: usize,
) {
    while let Ok(command) = commands.try_recv() {
        match command {
            Command::Limits { node, limits } => {
                if let Some(control) = controls.get_mut(node) {
                    control.limit_override = limits;
                }
            }
            Command::GlobalCap(cap) => *global_worker_cap = cap.max(managed_nodes),
        }
    }
}

/// Keeps every node's target within its override.
#[cold]
#[inline(never)]
pub(crate) fn clamp_targets(controls: &mut [NodeControl]) {
    for control in controls.iter_mut() {
        if let Some((min, max)) = control.limit_override
            && !control.is_external
            && !control.is_weighted_branch
        {
            control.desired_workers = control.desired_workers.clamp(min, max);
        }
    }
}

/// The step that brings worker counts back within the overrides and the
/// global cap, if one is needed: first removals (over a node's max, then
/// over the cap), then additions up to each node's min, or its count
/// if it is fixed.
#[cold]
#[inline(never)]
pub(crate) fn enforce(
    active_by_node: &[Vec<usize>],
    leaving_by_node: &[usize],
    controls: &[NodeControl],
    global_worker_cap: usize,
    draining: bool,
) -> Option<ScaleOperation> {
    let managed = |node: usize| !controls[node].is_external && !controls[node].is_weighted_branch;
    // Workers already asked to leave are not to be asked for again.
    let staying = |node: usize| active_by_node[node].len() - leaving_by_node[node];
    let settling = |node: usize| {
        controls[node].scaling_state == NodeScalingState::Merging
    };
    for (node, control) in controls.iter().enumerate() {
        if let Some((_, max)) = control.limit_override
            && managed(node)
            && !settling(node)
            && staying(node) > max
        {
            return Some(ScaleOperation::Remove {
                node_index: node,
            });
        }
    }
    let total = active_worker_count(active_by_node);
    if total - leaving_by_node.iter().sum::<usize>() > global_worker_cap {
        // From the node with the most workers above its floor.
        return (0..controls.len())
            .filter(|&node| managed(node) && !settling(node))
            .map(|node| {
                let floor = controls[node].limit_override.map_or(1, |(min, _)| min);
                (node, staying(node).saturating_sub(floor.max(1)))
            })
            .filter(|&(_, spare)| spare > 0)
            .max_by_key(|&(_, spare)| spare)
            .map(|(node_index, _)| ScaleOperation::Remove {
                node_index,
            });
    }
    let room = global_worker_cap.saturating_sub(total);
    // Workers of a pipeline that is shutting down leave as their input ends,
    // and are not to be replaced.
    if room == 0 || draining {
        return None;
    }
    for (node, control) in controls.iter().enumerate() {
        let min = match (control.limit_override, control.thread_policy) {
            // A fixed node keeps its count within the limits set for it.
            (Some((min, max)), ResolvedThreadPolicy::Fixed(count)) => count.clamp(min, max),
            (Some((min, _)), _) => min,
            // Back to its own count after a cap or limits took workers.
            (None, ResolvedThreadPolicy::Fixed(count)) => count,
            (None, _) => continue,
        };
        if managed(node)
            && !active_by_node[node].is_empty()
            && active_by_node[node].len() < min
        {
            return Some(ScaleOperation::AddMany {
                node_index: node,
                count: (min - active_by_node[node].len()).min(room),
            });
        }
    }
    None
}
