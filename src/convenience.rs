//! Shortcuts for the common cases: run a batch of inputs through a pipeline
//! and collect what comes out, map a function over items in parallel, get a
//! node's own error back out of a `PipefitterError`, and look telemetry up by name.

use crate::{
    BudgetSnapshot, CacheSnapshot, IntoNodeSpec, NodeContext, NodeSnapshot, PipelineGraphBuilder,
    Pipefitter, PipefitterConfig, PipefitterError, PipefitterSnapshot, PoolSnapshot, TelemetryLogConfig, inline_node,
};
use std::fmt::{Debug, Display};
use std::thread;
use std::time::Duration;

impl<In, Out, E> Pipefitter<In, Out, E>
where
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    /// Sends every input, lets the pipeline drain, and returns every output
    /// in the order it arrived, then joins.
    ///
    /// Outputs are read on a second thread while this one sends, so a
    /// bounded output link cannot stall the sends. Use it for a finite batch
    /// of work; for a stream that never ends, use `sender()` and `receiver()`.
    ///
    /// Output order is arrival order. For outputs in input order, use
    /// [`crate::parallel_map`] or epoch mode.
    ///
    /// It takes the pipeline, so an external node's handle has to be taken
    /// ([`Pipefitter::take_external_node`]) before the call. If one was not, its
    /// input could never be worked off: nothing is sent, and the call returns
    /// [`PipefitterError::InvalidGraph`].
    pub fn run_all<I>(self, inputs: I) -> crate::Result<Vec<Out>, E>
    where
        I: IntoIterator<Item = In>,
    {
        let untaken = self.external_nodes.iter().flatten().count();
        if untaken > 0 {
            self.abort();
            self.join()?;
            return Err(PipefitterError::InvalidGraph {
                message: format!(
                    "run_all: {untaken} external node(s) have no loop. Take each handle with \
                     `take_external_node` and move it to the thread that runs its loop first"
                ),
            });
        }
        let receiver = self.receiver();
        let collector = thread::Builder::new()
            .name("pipe-collect".to_string())
            .spawn(move || {
                let mut outputs = Vec::new();
                while let Ok(output) = receiver.recv() {
                    outputs.push(output);
                }
                outputs
            })
            .map_err(|source| PipefitterError::SpawnFailed {
                worker: "pipe-collect".to_string(),
                source,
            })?;
        let sender = self.sender();
        for input in inputs {
            if sender.send(input).is_err() {
                // The pipeline has stopped; `join` says why.
                break;
            }
        }
        drop(sender);
        // Shutting down now would drain the queued work while the scaler
        // may only grow nodes, and not at all in epoch mode or for keyed
        // nodes. Wait until every node's input queue is empty first (or the
        // pipeline has stopped by itself), then shut down.
        self.wait_until_queues_empty(&collector);
        self.shutdown();
        // The collector ends when the last node's workers have finished and
        // the output link closes, also when the pipeline failed.
        let outputs = collector.join().map_err(|payload| PipefitterError::WorkerPanicked {
            worker: "pipe-collect".to_string(),
            message: crate::panic_payload_to_string(payload),
        })?;
        self.join()?;
        Ok(outputs)
    }

    fn wait_until_queues_empty<T>(&self, collector: &thread::JoinHandle<T>) {
        // The snapshot is refreshed once per sample interval, and is empty
        // before the first sample. Queues count as empty only when every
        // snapshot over several intervals says so.
        let settle = (self.sample_interval * 4).max(Duration::from_millis(20));
        let mut empty_since: Option<std::time::Instant> = None;
        while !collector.is_finished() {
            let snapshot = self.get_telemetry();
            if snapshot.abort_requested {
                return;
            }
            let queued: usize = snapshot
                .nodes
                .iter()
                // An external node's loop is the caller's; its queue may
                // never be read before shutdown.
                .filter(|node| !node.is_external)
                .filter_map(|node| snapshot.links.get(node.input_link))
                .map(|link| link.len)
                .sum();
            if queued > 0 {
                empty_since = None;
            } else if empty_since.get_or_insert_with(std::time::Instant::now).elapsed() >= settle {
                return;
            }
            thread::sleep((self.sample_interval / 2).clamp(Duration::from_millis(1), Duration::from_millis(10)));
        }
    }
}

/// Applies `f` to every input on up to `max_threads` workers and returns the
/// results **in input order**.
///
/// The worker count is scaled to the work: cheap items use few threads. The
/// first error stops the pipeline and is returned as
/// `PipefitterError::UserProcess`; [`PipefitterError::into_user_error`] gives back
/// `f`'s own error.
///
/// ```
/// let squares = pipefitter::parallel_map(0..1000u64, 8, |x| Ok::<_, String>(x * x)).unwrap();
/// assert_eq!(squares[999], 999 * 999);
/// ```
pub fn parallel_map<In, Out, E, F>(
    inputs: impl IntoIterator<Item = In>,
    max_threads: usize,
    f: F,
) -> crate::Result<Vec<Out>, E>
where
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
    F: Fn(In) -> Result<Out, E> + Send + Sync + 'static,
{
    let mut builder = PipelineGraphBuilder::<(usize, In), E>::new();
    builder.flow_scaling();
    let map = inline_node(
        "parallel_map",
        || -> Result<(), E> { Ok(()) },
        move |_: &mut (), (index, input): (usize, In), ctx: &mut NodeContext<(usize, Out), E>| {
            ctx.emit((index, f(input)?));
            Ok(())
        },
    )
    .into_node_spec()
    .scalable_threads(1, max_threads.max(1));
    let input = builder.input();
    let output = builder.add_node(input, map);
    let config = PipefitterConfig {
        global_worker_cap: Some(max_threads.max(1).saturating_add(1)),
        ..PipefitterConfig::default()
    };
    let pipefitter = Pipefitter::start(config, builder.finish(output))?;
    let mut indexed = pipefitter.run_all(inputs.into_iter().enumerate())?;
    indexed.sort_unstable_by_key(|(index, _)| *index);
    Ok(indexed.into_iter().map(|(_, output)| output).collect())
}

impl<E: Debug + Display> PipefitterError<E> {
    /// The error a node returned, when this error is one: from `init`,
    /// `process`, `cleanup`, a merge, `finalize` or an external node.
    pub fn user_error(&self) -> Option<&E> {
        match self {
            PipefitterError::UserInit { error, .. }
            | PipefitterError::UserProcess { error, .. }
            | PipefitterError::UserCleanup { error, .. }
            | PipefitterError::UserMerge { error, .. }
            | PipefitterError::UserFinalize { error, .. }
            | PipefitterError::ExternalNode { error, .. } => Some(error),
            _ => None,
        }
    }

    /// The error a node returned, or `Err(self)` when Pipefitter itself failed
    /// (an invalid graph, a panic, a budget deadlock, ...).
    ///
    /// ```
    /// # use pipefitter::PipefitterError;
    /// let error: PipefitterError<std::io::Error> = PipefitterError::UserProcess {
    ///     worker: "read-0".into(),
    ///     error: std::io::Error::other("disk gone"),
    /// };
    /// assert_eq!(error.into_user_error().unwrap().to_string(), "disk gone");
    /// ```
    pub fn into_user_error(self) -> Result<E, Self> {
        match self {
            PipefitterError::UserInit { error, .. }
            | PipefitterError::UserProcess { error, .. }
            | PipefitterError::UserCleanup { error, .. }
            | PipefitterError::UserMerge { error, .. }
            | PipefitterError::UserFinalize { error, .. }
            | PipefitterError::ExternalNode { error, .. } => Ok(error),
            other => Err(other),
        }
    }

    /// The node (or worker) the error came from, when it names one.
    pub fn source_name(&self) -> Option<&str> {
        match self {
            PipefitterError::UserInit { worker, .. }
            | PipefitterError::UserProcess { worker, .. }
            | PipefitterError::UserCleanup { worker, .. }
            | PipefitterError::UserMerge { worker, .. }
            | PipefitterError::UserFinalize { worker, .. }
            | PipefitterError::WorkerPanicked { worker, .. }
            | PipefitterError::SpawnFailed { worker, .. }
            | PipefitterError::Internal { worker, .. } => Some(worker),
            PipefitterError::ExternalNode { node, .. }
            | PipefitterError::NodePanicked { node, .. }
            | PipefitterError::NodeStuck { node, .. }
            | PipefitterError::Epoch { node, .. }
            | PipefitterError::MissingStateMerge { node } => Some(node),
            _ => None,
        }
    }
}

impl PipefitterSnapshot {
    /// The node with this name. With several nodes of one name, the first.
    pub fn node(&self, name: &str) -> Option<&NodeSnapshot> {
        self.nodes.iter().find(|node| node.name == name)
    }

    /// The budget with this name, among the budgets the pipeline reports on:
    /// those made or tracked through the builder, those a link is charged to
    /// or a node `requires`, and those behind a tracked pool or cache. `None`
    /// if the pipeline reports on no budget of that name; a budget it was
    /// never told about is not found. With several budgets of one name, the
    /// first.
    pub fn budget(&self, name: &str) -> Option<&BudgetSnapshot> {
        self.budgets.iter().find(|budget| budget.name == name)
    }

    /// The pool with this name, among the pools given to the builder's
    /// `track_pool`. `None` for any other pool. With several pools of one
    /// name, the first.
    pub fn pool(&self, name: &str) -> Option<&PoolSnapshot> {
        self.pools.iter().find(|pool| pool.name == name)
    }

    /// The cache with this name, among the caches given to the builder's
    /// `track_cache`. `None` for any other cache. With several caches of one
    /// name, the first.
    pub fn cache(&self, name: &str) -> Option<&CacheSnapshot> {
        self.caches.iter().find(|cache| cache.name == name)
    }
}

/// Builder-style setters, so a config can be written without naming every
/// field (a struct literal breaks when a field is added):
///
/// ```
/// use std::time::Duration;
/// let config = pipefitter::PipefitterConfig::default()
///     .sample_interval(Duration::from_millis(2))
///     .global_worker_cap(16);
/// assert_eq!(config.global_worker_cap, Some(16));
/// ```
impl PipefitterConfig {
    /// How often the supervisor samples queues and rescales (default 10 ms).
    /// Shorter reacts faster to bursts, at a little more overhead.
    pub fn sample_interval(mut self, interval: Duration) -> Self {
        self.sample_interval = interval;
        self
    }

    /// How long an idle worker waits for input before it checks for
    /// shutdown or rescaling (default 10 ms).
    pub fn poll_interval(mut self, interval: Duration) -> Self {
        self.poll_interval = interval;
        self
    }

    /// The most workers the whole pipeline may run at once.
    pub fn global_worker_cap(mut self, workers: usize) -> Self {
        self.global_worker_cap = Some(workers);
        self
    }

    /// Writes telemetry to a CSV file at the log's interval.
    pub fn csv_telemetry(mut self, log: TelemetryLogConfig) -> Self {
        self.csv_telemetry = Some(log);
        self
    }
}

/// The version of this crate, for run reports and logs.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
