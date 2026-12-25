//! Pipefitter runs a graph of processing stages on threads, and decides while it
//! runs how many workers each stage gets and how much memory each may hold.
//!
//! - **Scaling:** [`PipelineGraphBuilder::flow_scaling`] sizes every node from
//!   its measured cost; [`anchor`] scales around a known bottleneck;
//!   [`PipelineGraphBuilder::fixed_mode`] does not scale at all.
//! - **Memory budgets:** [`Budget`], charged links, [`Pool`] and [`Cache`]
//!   keep large items within a bound; [`testing`] checks it in a test.
//! - **Ordered results:** epoch mode ([`PipelineGraphBuilder::enable_epochs`],
//!   [`ordered_node`]) gives identical results at any worker count.
//! - **Per-key state:** [`keyed_node`] sends every item of a key to the same
//!   worker.
//! - **Pipelines from a description:** [`describe()`] and `describe!` build
//!   a chain of stages from what each does, with flow scaling and batching.
//! - **Profiles:** [`Pipefitter::profile`] keeps what a run measured, for the next
//!   run to start from.
//! - **Devices:** the `device` module (feature `device`) runs a GPU or other
//!   submit-and-poll device as a stage.
//! - **Telemetry:** [`Pipefitter::get_telemetry`] and a CSV log say where each
//!   node's time goes.
//!
//! More to read:
//!
//! - The [guide](https://github.com/alexipeck/pipefitter/blob/master/docs/guide.md)
//!   explains how the parts fit together, and which of them combine.
//! - [Tuning](https://github.com/alexipeck/pipefitter/blob/master/docs/tuning.md)
//!   is about finding what limits a run, and lists the traps.
//! - [Device nodes](https://github.com/alexipeck/pipefitter/blob/master/docs/device-nodes.md)
//!   is the guide to GPUs. Read it before you write one.
//! - The [examples](https://github.com/alexipeck/pipefitter/tree/master/examples)
//!   are complete programs, listed by job.
//!
//! # Example
//!
//! ```
//! use pipefitter::{IntoNodeSpec, NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig, inline_node};
//!
//! // A parallel map, results in input order.
//! let squares = pipefitter::parallel_map(0..100u64, 4, |x| Ok::<_, String>(x * x)).unwrap();
//! assert_eq!(squares[9], 81);
//!
//! // A two-stage pipeline, sized from measured cost.
//! let mut builder = PipelineGraphBuilder::<u64, String>::new();
//! builder.flow_scaling();
//! let double = inline_node(
//!     "double",
//!     || -> Result<(), String> { Ok(()) },
//!     |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
//!         ctx.emit(2 * x);
//!         Ok(())
//!     },
//! )
//! .into_node_spec()
//! .scalable_threads(1, 4);
//! let describe = inline_node(
//!     "describe",
//!     || -> Result<(), String> { Ok(()) },
//!     |_: &mut (), x: u64, ctx: &mut NodeContext<String, String>| {
//!         ctx.emit(format!("{x}"));
//!         Ok(())
//!     },
//! )
//! .into_node_spec();
//! let input = builder.input();
//! let doubled = builder.add_node(input, double);
//! let output = builder.add_node(doubled, describe);
//!
//! let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output)).unwrap();
//! let mut outputs = pipefitter.run_all(0..10u64).unwrap(); // arrival order
//! outputs.sort_by_key(|s| s.parse::<u64>().unwrap());
//! assert_eq!(outputs.first().map(String::as_str), Some("0"));
//! assert_eq!(outputs.last().map(String::as_str), Some("18"));
//! ```
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

/// Compiles and runs the examples in the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

#[cfg(not(any(feature = "channel-kanal", feature = "channel-crossbeam")))]
compile_error!("enable `channel-kanal` or `channel-crossbeam`");

use parking_lot::{Mutex, RwLock};
use serde::Serialize;
use std::any::Any;
#[cfg(feature = "flowline")]
use std::collections::HashMap;
use std::fmt::{Debug, Display};
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::marker::PhantomData;
#[cfg(feature = "flowline")]
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use thiserror::Error;

mod affinity;
mod cputime;
mod flow;
pub mod channel;
mod message;
use message::Message;
mod epoch;
mod budget;
mod cache;
mod keyed;
mod pool;
mod convenience;
#[cfg(feature = "epoch-data")]
mod epoch_data;
#[cfg(feature = "control")]
mod control;
#[cfg(feature = "error-policy")]
mod error_policy;
#[cfg(feature = "device")]
pub mod device;
mod resources;
pub mod testing;
pub mod telemetry_log;
pub mod profile;
pub mod describe;
pub use describe::{
    BacklogLimit, Batching, Description, Feed, Finished, Outputs, Run, Started, describe, map_stage,
    map_stage_with,
};
pub use profile::{LinkProfile, NodeProfile, Profile, ProfileError};
pub use convenience::{VERSION, parallel_map};
#[cfg(feature = "epoch-data")]
pub use epoch_data::EpochDataError;
#[cfg(feature = "control")]
pub use control::{ControlError, PipefitterControl};
#[cfg(feature = "error-policy")]
pub use error_policy::{ErrorCount, ErrorReceiver, NodeError, OnError, REPORT_QUEUE};
pub use resources::available_memory_bytes;
mod weight;
pub use budget::{
    Budget, BudgetError, BudgetSnapshot, Charge, Charged, Weighted, forward_input_charge,
    take_input_charge,
};
pub use cache::{Cache, CacheSnapshot};
pub use keyed::{KeyStep, KeyedNode};
pub use pool::{Pool, PoolError, PoolLease, PoolLimits, PoolSnapshot};
pub use epoch::{EpochEvent, EpochReceiver, EpochSendError, EpochSender, Tag};
use epoch::{EpochPort, EpochRuntime, TagAccess, Tagged};
pub use parking_lot;
/// Declares a pipeline as a chain of named stages, with the type each takes
/// and gives, and what is wanted from running it. The stages themselves are
/// given when the pipeline is made, as the fields of the struct the macro
/// generates, so they can hold whatever the calling code has built: paths,
/// settings, shared tables, thread limits worked out at run time.
///
/// ```
/// use pipefitter::{Node, NodeContext, map_stage};
///
/// pipefitter::describe! {
///     /// Counts the words of each line.
///     pub struct WordCounts {
///         type Error = String;          // optional; `String` when left out
///         split: String => Vec<String>, // stage: what it takes => what it gives
///         count: Vec<String> => usize,
///         ordered;                      // outputs in input order
///     }
/// }
///
/// /// A stage with a setting of its own.
/// struct Split { separator: char }
///
/// impl Node for Split {
///     type Input = String;
///     type Output = Vec<String>;
///     type Error = String;
///     type State = ();
///     fn init(&self) -> Result<(), String> { Ok(()) }
///     fn process(&self, _: &mut (), line: String,
///                ctx: &mut NodeContext<Vec<String>, String>) -> Result<(), String> {
///         ctx.emit(line.split(self.separator).map(str::to_string).collect());
///         Ok(())
///     }
/// }
///
/// # fn main() -> Result<(), pipefitter::PipefitterError<String>> {
/// let separator = ' ';                  // known only at run time
/// let counts = WordCounts {
///     split: Split { separator },
///     count: map_stage(|words: Vec<String>| Ok(words.len())),
/// }
/// .run(["a b c".to_string(), "d e".to_string()])?;
/// assert_eq!(counts, [3, 2]);
/// # Ok(()) }
/// ```
///
/// # What is declared
///
/// - **Stages**, in order: `name: Input => Output,`. The first stage's input
///   is the pipeline's input and the last stage's output its output. Each
///   stage must take what the one before it gives; a mismatch is a compile
///   error at the later stage.
/// - `type Error = T;`: the error type of every stage (default `String`).
/// - `ordered;`: outputs in input order ([`Description::ordered`]).
/// - `in_flight = n;`: at most `n` inputs in the pipeline at once
///   ([`Description::in_flight`]).
/// - `profile = "file.json";`: keep a profile in this file
///   ([`Description::profile`]).
/// - `batching = pipefitter::Batching::Off;`: whether inputs go through the
///   stages in batches and who chooses the size ([`Description::batching`]).
///   Left out, Pipefitter measures and decides; [`Batching`] says when to set it.
/// - `backlog_limit = pipefitter::BacklogLimit::Unbounded;`: how many inputs may
///   wait in the queues before the feed waits
///   ([`Description::backlog_limit`]). Left out, the feed waits at a
///   default count; [`BacklogLimit`] says when to set it.
///
/// The values after `in_flight`, `profile`, `batching` and `backlog_limit` are expressions evaluated when
/// the pipeline is made, but they cannot see the caller's variables. For a
/// limit or a path known only at run time, leave the line out and set it on
/// the description: `Thumbnails { .. }.describe().in_flight(n).run(inputs)`.
/// A limit by weight ([`Description::in_flight_bytes`]) takes a function and
/// is set the same way.
///
/// # What is generated
///
/// A struct with one public field per stage, generic over what each field
/// holds, and four methods:
///
/// | Method | Does |
/// |---|---|
/// | `run(inputs)` | Runs a finite batch and returns the outputs ([`Description::run`]) |
/// | `start()` | Starts the pipeline and returns its [`Feed`], [`Outputs`] and [`Run`] ([`Description::start`]) |
/// | `train(sample)` | A training run that returns the profile it measured ([`Description::train`]) |
/// | `describe()` | The [`Description`], to set more on before running |
///
/// A field takes anything [`PipelineGraphBuilder::add_node`] takes whose
/// input and output are the declared types: a [`Node`], `node(..)`,
/// `inline_node(..)`, `keyed_node(..)`, [`map_stage`], with any thread
/// setter (`map_stage(f).fixed_threads(64)`). The stage's node is named
/// after its field, whatever name the value came with, so telemetry, errors
/// and the profile use the names in the declaration.
///
/// Each of the struct's type parameters defaults to the stage as a
/// [`NodeSpec`], which is what `node(..)`, `keyed_node(..)` and
/// [`map_stage`] return, and what `inline_node(..)` becomes with a thread
/// setter or `.into_node_spec()`. So where a type has to be written, the
/// bare name is enough:
///
/// ```
/// pipefitter::describe! { struct Lengths { measure: String => usize } }
///
/// fn lengths(unit: usize) -> Lengths {
///     Lengths { measure: pipefitter::map_stage(move |line: String| Ok(line.len() / unit)) }
/// }
/// assert_eq!(lengths(2).run(["abcd".to_string()]).unwrap(), [2]);
/// ```
///
/// # What is checked at compile time
///
/// That every stage is given, that each value takes and gives the declared
/// types and fails with the declared error, and that the chain's types meet.
///
/// A stage that gives the wrong type does not compile:
///
/// ```compile_fail
/// pipefitter::describe! {
///     struct Lengths {
///         measure: String => usize,
///     }
/// }
/// // `measure` is declared to give `usize`; this gives a `String`.
/// let _ = Lengths { measure: pipefitter::map_stage(|line: String| Ok::<_, String>(line)) }.describe();
/// ```
///
/// Nor does a chain whose types do not meet:
///
/// ```compile_fail
/// pipefitter::describe! {
///     struct Broken {
///         first: u8 => u16,
///         second: u32 => u64,   // takes `u32`, but `first` gives `u16`
///     }
/// }
/// let _ = Broken {
///     first: pipefitter::map_stage(|x: u8| Ok::<_, String>(x as u16)),
///     second: pipefitter::map_stage(|x: u32| Ok::<_, String>(x as u64)),
/// }
/// .describe();
/// ```
///
/// # What it does not cover
///
/// Chains only. A graph that forks or joins, or has an external or device
/// node, is built with [`PipelineGraphBuilder`], where
/// profiles work too ([`PipelineGraphBuilder::seed_profile`]).
#[macro_export]
macro_rules! describe {
    ($($declaration:tt)*) => {
        $crate::__describe! { ($crate) $($declaration)* }
    };
}

#[doc(hidden)]
pub use pipefitter_macros::describe as __describe;

/// Counts the items waiting in a pipeline's links at the moment it is
/// called: those sent into a link and not yet taken from it, the output link
/// included. Items a worker has taken and not yet finished are in no link.
/// Called with a link number, it returns what waits on the input link, on
/// all the links numbered below it, and on all the others.
pub(crate) type BacklogFn = dyn Fn(usize) -> (usize, usize, usize) + Send + Sync;

/// What one item stands for at a pipeline's leading nodes, for a caller that
/// sends several of its own units as one item and may change how many while
/// the pipeline runs (a described pipeline that batches: inputs to a
/// message). Flow scaling judges a node against figures per item (a
/// profile's time per item, items a second before workers were added); when
/// `units` changes it puts those figures of the first `nodes` nodes into the
/// new unit ([`flow::State::unit_changed`]). All zero until the caller
/// tells; `start` is told once, before `units`.
#[derive(Default)]
pub(crate) struct UnitScale {
    /// The caller's units to an item when the pipeline started: the unit a
    /// seeding profile's figures were given in.
    pub(crate) start: AtomicUsize,
    /// The caller's units to an item now.
    pub(crate) units: AtomicUsize,
    /// The nodes that take such items: the first this many.
    pub(crate) nodes: AtomicUsize,
}
type BoxedAny = Box<dyn Any + Send>;
type DynAcquire = Arc<dyn Any + Send + Sync>;
type AcquireFn<Out> = dyn Fn() -> Out + Send + Sync + 'static;

/// The result type of Pipefitter's own calls: `Ok(T)` or a [`PipefitterError`]. `E` is
/// the error type of the pipeline's nodes (`String` by default), not the whole
/// error.
pub type Result<T, E = String> = std::result::Result<T, PipefitterError<E>>;

/// Every error Pipefitter returns: from [`Pipefitter::start`] when a graph is refused,
/// from [`Pipefitter::join`] when a run stopped on a failure, and from [`Pipe`].
///
/// `E` is the error type of the pipeline's nodes (`String` by default). The
/// variants that carry an `E` hold an error a node returned;
/// [`PipefitterError::user_error`] and [`PipefitterError::into_user_error`] give it
/// back, and [`PipefitterError::source_name`] names the node or worker it came
/// from. The enum is `#[non_exhaustive]`: a `match` on it needs a wildcard
/// arm.
///
/// In the variants below, `worker` is the name of the thread that failed. For
/// a pipeline node it reads `node/pipe-worker-N` (worker threads are pooled
/// and numbered, so the node's name is put in front); for [`Pipe`] it reads
/// `pipe-worker-N`; for Pipefitter's own threads it is `pipe-supervisor`,
/// `pipe-telemetry-log` or `pipe-collect` (the collecting thread of
/// [`Pipefitter::run_all`] and [`parallel_map`]). In a few places it is a bare
/// `pipe-worker-N` or the node's name alone.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PipefitterError<E: Debug + Display = String> {
    /// [`Pipe::new`] was asked for zero workers (`PipeConfig::num_workers`).
    /// Only `Pipe` returns this.
    #[error("worker count must be greater than 0")]
    ZeroWorkers,

    /// [`Pipefitter::start`] was given a graph with no nodes.
    #[error("Pipefitter requires at least one node")]
    NoNodes,

    /// The graph or its settings break one of Pipefitter's rules; `message` says
    /// which. Returned by [`Pipefitter::start`], which is where a graph is checked:
    /// a node naming a link outside the graph, a cycle, a bounded link of
    /// capacity 0, a byte bound or budget on a link with no weight, a keyed
    /// node that is not the only reader of its link, a budget smaller than one
    /// declared item, a feature that epoch mode does not support, and so on.
    /// [`Pipefitter::epoch_sender`] also returns it, when epoch mode is off or
    /// every epoch sender has been taken.
    #[error("Pipefitter graph is invalid: {message}")]
    InvalidGraph {
        /// Which rule was broken.
        message: String,
    },

    /// A node asked for zero threads where at least one is needed, as with
    /// `fixed_threads(0)`. Returned by [`Pipefitter::start`].
    #[error("node thread count must be greater than 0")]
    InvalidThreadCount,

    /// The settings of the weighted branch named `branch` are invalid;
    /// `message` says how (`target_queue_seconds` must be positive and finite,
    /// `ewma_half_life` must be above zero). Returned by [`Pipefitter::start`].
    #[error("invalid weighted branch `{branch}` config: {message}")]
    InvalidWeightedBranchConfig {
        /// The weighted branch's name.
        branch: String,
        /// Which setting is invalid.
        message: String,
    },

    /// An output link of the weighted branch named `branch` was made a flowline
    /// link (feature `flowline`), which a weighted branch cannot write to.
    /// `link` is 0 for the branch's left output and 1 for its right, not a
    /// graph link index. Returned by [`Pipefitter::start`].
    #[error("weighted branch `{branch}` output link {link} cannot use flowline")]
    UnsupportedWeightedBranchFlowlineOutput {
        /// The weighted branch's name.
        branch: String,
        /// 0 for the branch's left output, 1 for its right.
        link: usize,
    },

    /// The operating system refused to start a thread. Returned by
    /// [`Pipe::new`], by [`Pipefitter::start`] for the supervisor or the telemetry
    /// log thread, by [`Pipefitter::run_all`] and [`parallel_map`] for their
    /// collecting thread, and by [`Pipefitter::join`] when a worker could not be
    /// added while the pipeline ran. (A starting worker that cannot be started makes
    /// `start` fail with [`PipefitterError::Internal`].)
    #[error("failed to spawn worker thread `{worker}`")]
    SpawnFailed {
        /// The name the thread was to have, such as `pipe-supervisor` or
        /// `pipe-worker-3`.
        worker: String,
        /// The error from the operating system.
        #[source]
        source: std::io::Error,
    },

    /// A thread ended in a panic that was not caught as a node's: the
    /// supervisor, the telemetry log writer, or a worker outside node code.
    /// `message` is the panic's message. For [`Pipe`], whose closures run
    /// uncaught, a panic in `init`, `process` or `finalize` is reported this
    /// way by [`Pipe::join`]. A panic inside a pipeline node is
    /// [`PipefitterError::NodePanicked`] instead.
    #[error("worker thread `{worker}` panicked: {message}")]
    WorkerPanicked {
        /// The thread's name.
        worker: String,
        /// The panic's message.
        message: String,
    },

    /// [`Node::init`] (or the `init` closure of [`inline_node`] or
    /// [`Pipe::new`]) returned `error` in the thread `worker`. For a pipeline
    /// this comes from [`Pipefitter::join`], not from `start`, because `init` runs
    /// on the worker after `start` has returned; an [`ordered_node`] is the
    /// exception.
    #[error("init closure failed in worker `{worker}`: {error}")]
    UserInit {
        /// The thread the closure ran in.
        worker: String,
        /// The error the closure returned.
        error: E,
    },

    /// [`Node::process`] (or the `process` closure of [`inline_node`] or
    /// [`Pipe::new`]) returned `error` in the thread `worker`. The pipeline
    /// stops at the first such error unless the node has an error policy
    /// (feature `error-policy`).
    #[error("process closure failed in worker `{worker}`: {error}")]
    UserProcess {
        /// The thread the closure ran in.
        worker: String,
        /// The error the closure returned.
        error: E,
    },

    /// [`Node::cleanup`] (or the closure given to `with_cleanup`) returned
    /// `error` in the thread `worker`.
    #[error("cleanup closure failed in worker `{worker}`: {error}")]
    UserCleanup {
        /// The thread the closure ran in.
        worker: String,
        /// The error the closure returned.
        error: E,
    },

    /// The merge function of [`node_with_state_merge`] returned `error`, while
    /// a retired worker's state was merged in the thread `worker`, or in
    /// [`PipefitterWithState::join_merged`] (then `worker` is `pipe-supervisor`).
    #[error("merge closure failed in worker `{worker}`: {error}")]
    UserMerge {
        /// The thread the closure ran in.
        worker: String,
        /// The error the closure returned.
        error: E,
    },

    /// The `finalize` closure of [`Pipe::new`] returned `error` in the thread
    /// `worker`. Only `Pipe` returns this.
    #[error("finalize closure failed in worker `{worker}`: {error}")]
    UserFinalize {
        /// The thread the closure ran in.
        worker: String,
        /// The error the closure returned.
        error: E,
    },

    /// The graph was finished with `finish_with_merged_state`, but its last
    /// node, `node`, was not built with [`node_with_state_merge`]. Returned at
    /// start.
    #[error("node `{node}` does not provide a state merge function")]
    MissingStateMerge {
        /// The last node's name.
        node: String,
    },

    /// The loop of the external node `node` reported `error` through
    /// [`ExternalNode::fail`].
    #[error("external node `{node}` failed: {error}")]
    ExternalNode {
        /// The external node's name.
        node: String,
        /// The error the node's loop reported.
        error: E,
    },

    /// Pipefitter itself failed or was put in a state it cannot continue from;
    /// `message` says what and `worker` names the thread (often
    /// `pipe-supervisor`). Examples: a link closed while the pipeline was
    /// still running, the workers did not start within 10 s, or the `State`
    /// type given to `finish_with_state` is not the last node's state type.
    #[error("internal Pipefitter failure in worker `{worker}`: {message}")]
    Internal {
        /// The thread that found the failure.
        worker: String,
        /// What failed.
        message: String,
    },

    /// The CSV telemetry log could not be created (which includes a file that
    /// already exists at its path) or written; `message` has the path and the
    /// cause. Creating fails at [`Pipefitter::start`]; a failed write aborts the
    /// run and is returned by [`Pipefitter::join`].
    #[error("Pipefitter telemetry failure: {message}")]
    Telemetry {
        /// The path and the cause.
        message: String,
    },

    /// A node's `process`, `init`, `cleanup` or merge call panicked. `epoch`
    /// is the epoch of the item being processed, when it was tagged.
    #[error("node `{node}` panicked in worker `{worker}` (epoch {epoch:?}): {message}")]
    NodePanicked {
        /// The node's name.
        node: String,
        /// The worker thread, as `node/pipe-worker-N`. For an external node
        /// it repeats the node's name.
        worker: String,
        /// The epoch of the item being processed, when the item was tagged.
        epoch: Option<u64>,
        /// The panic's message, or `<non-string panic payload>` when the panic
        /// carried something other than a string.
        message: String,
    },

    /// An epoch-mode protocol error (for example a zip that did not get
    /// exactly one item per input in an epoch).
    #[error("epoch error in node `{node}` (epoch {epoch:?}): {message}")]
    Epoch {
        /// The node the error arose in.
        node: String,
        /// The epoch concerned, when it is known.
        epoch: Option<u64>,
        /// What went wrong.
        message: String,
    },

    /// Every worker was held up on budgets, pools or links for the deadlock
    /// timeout. `report` names the budgets, who holds them and who waits.
    #[error("budget deadlock: nothing can move\n{report}")]
    BudgetDeadlock {
        /// The budgets, who holds them and who waits.
        report: String,
    },

    /// An external node found its own work stuck past a time limit it was
    /// given, such as a device node's `submit_deadline`. Reported through
    /// [`ExternalNode::fail_stuck`].
    #[error("node `{node}` is stuck: {message}")]
    NodeStuck {
        /// The node's name.
        node: String,
        /// What was stuck, and the limit it passed.
        message: String,
    },
}

/// Settings for [`Pipe::new`]. There is no default: every field must be given.
#[derive(Clone)]
pub struct PipeConfig {
    /// How many worker threads to start. 0 is refused with
    /// [`PipefitterError::ZeroWorkers`].
    pub num_workers: usize,
    /// How long an idle worker waits for a message before it looks at `cancel`
    /// again. It bounds how quickly an idle worker notices a cancel.
    pub poll_interval: Duration,
    /// A flag the caller keeps a clone of. Once it is set to `true`, each
    /// worker stops at its next check: after the message it is processing, or
    /// within `poll_interval` when idle. Messages still queued are not
    /// processed, but `finalize` still runs and [`Pipe::join`] still returns
    /// each worker's output.
    pub cancel: Arc<AtomicBool>,
}

/// A fixed set of worker threads that fold messages into per-worker storage.
/// It is a smaller primitive than [`Pipefitter`] and separate from it: one stage,
/// no graph, no scaling, no telemetry.
///
/// All workers read one unbounded queue, so each message goes to exactly one
/// worker, whichever takes it first. Each worker calls `init` once to make its
/// storage, `process` for every message it takes, and `finalize` on the
/// storage when the queue closes; [`Pipe::join`] collects what `finalize`
/// returned, one output per worker. To count words on 4 threads, for example:
/// `init` makes an empty map, `process` adds one line's words to it,
/// `finalize` returns the map, and the caller adds the 4 maps up.
pub struct Pipe<Msg, Output, UserErr = String>
where
    UserErr: Debug + Display + Send + 'static,
{
    sender: channel::Sender<Msg>,
    workers: Vec<(
        String,
        JoinHandle<std::result::Result<Output, PipefitterError<UserErr>>>,
    )>,
}

impl<Msg, Output, UserErr> Pipe<Msg, Output, UserErr>
where
    Msg: Send + 'static,
    Output: Send + 'static,
    UserErr: Debug + Display + Send + 'static,
{
    /// Starts `config.num_workers` threads named `pipe-worker-N` and returns
    /// at once.
    ///
    /// - `init` runs once on each worker thread and makes that worker's
    ///   storage.
    /// - `process` runs for each message a worker takes, with that worker's
    ///   storage.
    /// - `finalize` turns a worker's storage into its output, when the queue
    ///   has closed or `config.cancel` was set.
    ///
    /// The closures are shared by all workers, hence `Fn + Send + Sync`. An
    /// error from `init` or `process` ends that worker only: the others carry
    /// on, and [`Pipe::join`] reports the error. Panics in the closures are
    /// not caught here; `join` reports them as [`PipefitterError::WorkerPanicked`].
    ///
    /// Fails with [`PipefitterError::ZeroWorkers`] for 0 workers and
    /// [`PipefitterError::SpawnFailed`] if a thread cannot be started.
    pub fn new<Storage, Init, Process, Finalize>(
        config: PipeConfig,
        init: Init,
        process: Process,
        finalize: Finalize,
    ) -> Result<Self, UserErr>
    where
        Storage: Send + 'static,
        Init: Fn() -> std::result::Result<Storage, UserErr> + Send + Sync + 'static,
        Process: Fn(&mut Storage, Msg) -> std::result::Result<(), UserErr> + Send + Sync + 'static,
        Finalize: Fn(Storage) -> std::result::Result<Output, UserErr> + Send + Sync + 'static,
    {
        if config.num_workers == 0 {
            return Err(PipefitterError::ZeroWorkers);
        }

        let (sender, receiver) = channel::unbounded::<Msg>();
        let init = Arc::new(init);
        let process = Arc::new(process);
        let finalize = Arc::new(finalize);
        let mut workers = Vec::with_capacity(config.num_workers);

        for worker_index in 0..config.num_workers {
            let name = format!("pipe-worker-{worker_index}");
            let receiver = receiver.clone();
            let cancel = Arc::clone(&config.cancel);
            let poll_interval = config.poll_interval;
            let init = Arc::clone(&init);
            let process = Arc::clone(&process);
            let finalize = Arc::clone(&finalize);
            let thread_name = name.clone();

            let worker = thread::Builder::new()
                .name(name.clone())
                .spawn(
                    move || -> std::result::Result<Output, PipefitterError<UserErr>> {
                        let mut storage = init().map_err(|error| PipefitterError::UserInit {
                            worker: thread_name.clone(),
                            error,
                        })?;
                        loop {
                            if cancel.load(Ordering::Acquire) {
                                break;
                            }
                            match receiver.recv_timeout(poll_interval) {
                                Ok(msg) => process(&mut storage, msg).map_err(|error| {
                                    PipefitterError::UserProcess {
                                        worker: thread_name.clone(),
                                        error,
                                    }
                                })?,
                                Err(channel::RecvTimeoutError::Timeout) => continue,
                                Err(channel::RecvTimeoutError::Closed) => break,
                            }
                        }
                        finalize(storage).map_err(|error| PipefitterError::UserFinalize {
                            worker: thread_name.clone(),
                            error,
                        })
                    },
                )
                .map_err(|source| PipefitterError::SpawnFailed {
                    worker: name.clone(),
                    source,
                })?;

            workers.push((name, worker));
        }

        drop(receiver);

        Ok(Pipe { sender, workers })
    }

    /// A sender for the pipe's queue. It can be cloned and used from any
    /// number of threads. The queue is unbounded, so `send` never waits and
    /// nothing holds a fast producer back; it fails once every worker has
    /// ended. The workers finish when every sender is gone or
    /// `PipeConfig::cancel` is set: without a cancel, drop each clone before
    /// (or while) calling [`Pipe::join`], or `join` waits for ever.
    pub fn sender(&self) -> channel::Sender<Msg> {
        self.sender.clone()
    }

    /// The number of worker threads the pipe started.
    pub fn num_workers(&self) -> usize {
        self.workers.len()
    }

    /// Drops the pipe's own sender, waits for every worker, and returns the
    /// outputs of `finalize`, one per worker in worker order.
    ///
    /// It blocks until the workers end: when the queue is empty and every
    /// clone from [`Pipe::sender`] has been dropped, or when
    /// `PipeConfig::cancel` is set. If a worker failed, the first failure in
    /// worker order is returned ([`PipefitterError::UserInit`],
    /// [`PipefitterError::UserProcess`], [`PipefitterError::UserFinalize`], or
    /// [`PipefitterError::WorkerPanicked`] for a panic) and the workers after it
    /// are not waited for.
    pub fn join(self) -> Result<Vec<Output>, UserErr> {
        drop(self.sender);
        let mut results = Vec::with_capacity(self.workers.len());
        for (name, worker) in self.workers {
            let inner_result = worker
                .join()
                .map_err(|payload| PipefitterError::WorkerPanicked {
                    worker: name.clone(),
                    message: panic_payload_to_string(payload),
                })?;
            let output = inner_result?;
            results.push(output);
        }
        Ok(results)
    }
}

/// Settings for [`Pipefitter::start`]. `PipefitterConfig::default()` suits most
/// pipelines. Each field has a builder-style setter of the same name, so
/// `PipefitterConfig::default().global_worker_cap(16)` needs no struct literal.
#[derive(Clone, Debug)]
pub struct PipefitterConfig {
    /// How often the supervisor samples queues and workers, makes one scaling
    /// decision and refreshes the telemetry snapshot. Default 10 ms. The
    /// supervisor sleeps this long between samples, so the real period is a
    /// little longer. Fixed mode does not sample: there the supervisor wakes
    /// on worker events and at least every 50 ms.
    pub sample_interval: Duration,
    /// How long an idle worker waits for input before it checks for shutdown,
    /// abort and requests from the scaler. Default 10 ms. It bounds how
    /// quickly an idle worker reacts to those; a worker that has input checks
    /// between items.
    pub poll_interval: Duration,
    /// The most workers the pipeline runs at once, over all nodes. `None` (the
    /// default) means 2 per available core, or 16 per core under flow scaling,
    /// where the cap is only a safety limit. Whatever is given is raised to
    /// the number of nodes and to the sum of the nodes' starting workers,
    /// except that `Some(0)` on a graph with no anchor is refused at start.
    /// Threads of external nodes are the caller's and do not count. Fixed mode
    /// starts every node's workers regardless.
    pub global_worker_cap: Option<usize>,
    /// `Some` writes the telemetry snapshot to a CSV file while the pipeline
    /// runs. `None` (the default) writes nothing.
    pub csv_telemetry: Option<TelemetryLogConfig>,
}

impl Default for PipefitterConfig {
    fn default() -> Self {
        Self {
            sample_interval: Duration::from_millis(10),
            poll_interval: Duration::from_millis(10),
            global_worker_cap: None,
            csv_telemetry: None,
        }
    }
}

/// Where and how often the CSV telemetry log is written
/// (`PipefitterConfig::csv_telemetry`). A thread named `pipe-telemetry-log`
/// appends one row per `interval` with the values of the latest
/// [`PipefitterSnapshot`], flushes it, and writes a last row when the pipeline
/// stops. If a write fails, the pipeline is aborted and [`Pipefitter::join`]
/// returns [`PipefitterError::Telemetry`].
#[derive(Clone, Debug)]
pub struct TelemetryLogConfig {
    /// The file to create. It must not exist yet: [`Pipefitter::start`] fails with
    /// [`PipefitterError::Telemetry`] rather than overwrite a log.
    pub path: PathBuf,
    /// Time between rows. A row repeats the last snapshot, so an interval
    /// shorter than `PipefitterConfig::sample_interval` adds no detail.
    pub interval: Duration,
}

impl TelemetryLogConfig {
    /// A log at `path` with a row every 250 ms.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            interval: Duration::from_millis(250),
        }
    }

    /// Sets the time between rows (250 ms unless changed).
    pub fn interval(mut self, interval: Duration) -> Self {
        self.interval = interval;
        self
    }
}

/// Which way a link's queue is heading, judged at each sample from the link's
/// smoothed rates. With `r` the net rate divided by the larger of the arrival
/// and drain rates (at least 1 item/s): below -0.12 the queue is draining,
/// above 0.12 it is growing, in between it is stable. Fixed mode does not
/// sample, so there every link reads `Starved`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum QueueTrend {
    /// The queue is empty and almost nothing passes through (arrivals plus
    /// drains under 0.01 items/s). Also the value before the first sample.
    Starved,
    /// `r` is -0.45 or below: readers take items much faster than they arrive.
    FastDraining,
    /// `r` is between -0.45 and -0.12.
    Draining,
    /// Arrivals and drains are in balance, or the queue was empty at this
    /// sample and the one before (items pass straight through).
    Stable,
    /// `r` is between 0.12 and 0.45, or the queue is more than 2 items longer
    /// than at the last sample.
    Growing,
    /// `r` is 0.45 or above.
    FastGrowing,
    /// `r` is 0.85 or above and the queue is longer than at the last sample:
    /// almost nothing that arrives is being taken.
    Runaway,
}

impl QueueTrend {
    /// The trend as a number, 0 (`Starved`) to 6 (`Runaway`) in the order the
    /// variants are declared. The CSV telemetry log writes this in its trend
    /// columns.
    pub fn code(self) -> u8 {
        self as u8
    }

    /// True for `Starved`, `FastDraining` and `Draining`: the queue is empty
    /// or shrinking.
    pub fn is_draining(self) -> bool {
        matches!(
            self,
            QueueTrend::Starved | QueueTrend::FastDraining | QueueTrend::Draining
        )
    }

    /// True for `Growing`, `FastGrowing` and `Runaway`: items arrive faster
    /// than they are taken.
    pub fn is_growing(self) -> bool {
        matches!(
            self,
            QueueTrend::Growing | QueueTrend::FastGrowing | QueueTrend::Runaway
        )
    }
}

/// One link's part of a [`PipefitterSnapshot`]. `len` and the byte counts are read
/// when the snapshot is made; the rates and the trend come from the
/// supervisor's samples and stay at zero and `Starved` in fixed mode.
#[derive(Clone, Debug)]
pub struct LinkSnapshot {
    /// The link's number: 0 is the pipeline input, and [`GraphLink::index`]
    /// gives it for any link. Also its position in [`PipefitterSnapshot::links`].
    pub index: usize,
    /// Items queued on the link now. For the input link of a keyed node it is
    /// the sum over the workers' queues. A flowline link cannot say and reads 0.
    pub len: usize,
    /// Sum of the weights of the queued items (weighted links; else 0).
    pub bytes: u64,
    /// The most `bytes` has been.
    pub peak_bytes: u64,
    /// Whether the queue is growing or draining, as of the last sample.
    pub trend: QueueTrend,
    /// Items per second sent into the link by all its writers, smoothed over
    /// samples (each new sample weighs 0.35).
    pub arrival_rate: f64,
    /// Items per second taken from the link by all its readers, smoothed the
    /// same way.
    pub drain_rate: f64,
    /// Arrivals minus drains per second, smoothed the same way. Positive while
    /// the queue grows.
    pub net_rate: f64,
    /// `len` smoothed over samples (each new sample weighs 0.25).
    pub smoothed_len: f64,
}

/// How a scalable node is scaled. Pass one to [`NodeSpec::with_scale_policy`];
/// a node given `scalable_threads`, `max_threads` or `initial_threads`, or
/// marked [`anchor`], gets the default policy with those thread counts filled
/// in.
///
/// The two thread counts apply under every scaler. The other four fields tune
/// anchor scaling (the default scaler). Flow scaling reads only
/// `low_queue_seconds` and `scale_down_after` of them, and fixed mode reads
/// none.
#[derive(Clone, Debug)]
pub struct NodeScalePolicy {
    /// Workers the node starts with. Default: half the machine's available
    /// parallelism, rounded up. 0 means half of `max_threads`, rounded up, and
    /// a value above `max_threads` is lowered to it. The scaler may go below
    /// it, down to 1. In fixed mode it is the node's worker count for the
    /// whole run.
    pub initial_threads: usize,
    /// The most workers the scaler gives the node. Default, and the meaning of
    /// 0: the machine's available parallelism
    /// (`std::thread::available_parallelism`). The pipeline's worker cap can
    /// hold the node below it.
    pub max_threads: usize,
    /// Anchor scaling: the backlog the node may have before it is grown, in
    /// seconds of work for one worker (see [`NodeSnapshot::backlog_seconds`]).
    /// The node is given a worker while its backlog is above this or its input
    /// link is growing, as long as it runs fewer workers than the scaler wants
    /// for it and neither its output link nor the pipeline's output link is
    /// growing. Default 1.0. Flow scaling does not use it.
    /// [`Pipefitter::start`] refuses a negative number and one that is none.
    pub target_queue_seconds: f64,
    /// Anchor scaling: the node counts as under-used while its backlog is at
    /// or below this many seconds and its busy ratio is below
    /// `underutilized_busy_ratio`. Flow scaling: the time in which the node is
    /// sized to work its queue off. Default 0.25. [`Pipefitter::start`] refuses
    /// a negative number and one that is none.
    pub low_queue_seconds: f64,
    /// How long the node must stay under-used (anchor scaling), or above its
    /// target worker count (flow scaling), before one worker is retired.
    /// Default 500 ms.
    pub scale_down_after: Duration,
    /// Anchor scaling: the [`NodeSnapshot::busy_ratio`] below which a node
    /// with a short backlog counts as under-used. Default 0.35. Flow scaling
    /// does not use it. [`Pipefitter::start`] refuses anything but 0 to 1; with 0
    /// anchor scaling never takes a worker from the node.
    pub underutilized_busy_ratio: f64,
}

impl Default for NodeScalePolicy {
    fn default() -> Self {
        let max_threads = thread::available_parallelism()
            .map(|value| value.get())
            .unwrap_or(1)
            .max(1);
        let initial_threads = max_threads.div_ceil(2).max(1);
        Self {
            initial_threads,
            max_threads,
            target_queue_seconds: 1.0,
            low_queue_seconds: 0.25,
            scale_down_after: Duration::from_millis(500),
            underutilized_busy_ratio: 0.35,
        }
    }
}

/// How a node's worker count is decided. It is worked out from the node's
/// thread setters when the pipeline starts and reported in
/// [`NodeSnapshot::thread_policy_kind`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NodeThreadPolicyKind {
    /// The node was given `fixed_threads(n)`: it runs exactly `n` workers
    /// under every scaler. `fixed_threads` wins over any other thread setter
    /// on the same node.
    Fixed,
    /// The node has a [`NodeScalePolicy`]: it was given `scalable_threads`,
    /// `max_threads`, `initial_threads` or `with_scale_policy`, or it is an
    /// [`anchor`] outside flow scaling. It starts with the policy's
    /// `initial_threads` and never runs more than its `max_threads`. Anchor
    /// scaling grows it while its backlog is above `target_queue_seconds` or
    /// its input link is growing (unless its output link or the pipeline's
    /// output link is growing too), and shrinks it once it has been under-used
    /// for `scale_down_after`. Flow scaling sizes it between 1 and
    /// `max_threads`. Fixed mode keeps it at `initial_threads`.
    Scalable,
    /// The node has no thread setter and is not an anchor (under flow scaling,
    /// a bare anchor counts as well). It starts with one worker and has no
    /// maximum of its own: only the pipeline's worker cap limits it. What
    /// happens next depends on the scaler.
    ///
    /// - Anchor scaling (the default): the node is a support node, scaled only
    ///   to keep work moving. It is given a worker when its input link is
    ///   growing and it runs fewer workers than its arrival rate calls for,
    ///   unless its own output link or the pipeline's output link is growing
    ///   too; and when it feeds an anchor that is busy and short of input. If
    ///   the pipeline is at its worker cap, that worker is taken from an
    ///   anchor that has more than one. It gives a worker back, with no hold
    ///   time, as soon as it runs more than it needs and neither its input
    ///   link, its output link nor the pipeline's output link is growing.
    /// - Flow scaling: it is sized like every other scalable node, between 1
    ///   worker and the pipeline's worker cap.
    /// - Fixed mode: it runs one worker for the whole run.
    ImplicitSupport,
}

/// One node's part of a [`PipefitterSnapshot`].
///
/// The measured fields (`busy_ratio`, `service_time`, `per_worker_throughput`,
/// `desired_workers`, `backlog_seconds` and the two external rates) come from
/// the supervisor's last sample. Fixed mode does not sample, so there they
/// keep their starting values and only `active_threads`, `processed_count`,
/// `time` and `keys` change.
///
/// Pipefitter runs no workers for an external node (or a device node, which is
/// built on one), so such a node reads 0 workers, 0 processed and an empty
/// `time`; its own loop keeps its counters, and its traffic shows in the two
/// external rates and in its links.
#[derive(Clone, Debug)]
pub struct NodeSnapshot {
    /// The node's position in [`PipefitterSnapshot::nodes`]: nodes are numbered in
    /// the order they were added to the builder.
    pub index: usize,
    /// The name the node was given.
    pub name: String,
    /// The link the node reads, as an index into [`PipefitterSnapshot::links`].
    pub input_link: usize,
    /// The link the node writes. For a weighted branch, its left output.
    pub output_link: usize,
    /// Every link the node writes: one, or two (left, right) for a weighted
    /// branch.
    pub output_links: Vec<usize>,
    /// Workers assigned to the node when the snapshot was made. It falls to 0
    /// once the node's work has drained at shutdown. Always 0 for an external
    /// node; a weighted branch always reads at least 1.
    pub active_threads: usize,
    /// Inputs the node's workers have finished since the pipeline started,
    /// including items an error policy skipped. Workers publish it in runs of
    /// up to 16 items and the supervisor adds it up once per sample, so it can
    /// trail the true count slightly. Always 0 for an external node; for a
    /// weighted branch, the items it routed.
    pub processed_count: u64,
    /// The share of the node's worker time in the last sample that was not
    /// spent waiting for input, from 0 to 1. Time inside `process` and time
    /// held up on a full output link, a budget or a pool all count as busy;
    /// only waiting for input (and for a key handoff) counts as idle. It
    /// covers one sample and is not smoothed, and it keeps its last value
    /// through a sample in which the workers reported no time. 0 for external
    /// nodes and weighted branches.
    pub busy_ratio: f64,
    /// Wall-clock time one item takes inside `process`, smoothed over samples
    /// (each sample's mean weighs 0.30). Time held up on a full output link, a
    /// budget or a pool is left out. It is updated only by samples in which
    /// the node finished items, and is zero until the first. Zero for external
    /// nodes and weighted branches.
    pub service_time: Duration,
    /// Items per second one worker would process if it never waited: the
    /// reciprocal of `service_time`. Zero until `service_time` is known.
    pub per_worker_throughput: f64,
    /// The worker count the scaler was aiming for at the last sample;
    /// `active_threads` follows it over the next samples. Anchor scaling works
    /// it out for this node from its input link's arrival rate and backlog;
    /// flow scaling takes it from its plan for the whole graph. 0 for an
    /// external node, 1 for a weighted branch, the fixed count for a node with
    /// `fixed_threads`. Fixed mode does not compute it: there it reads 1
    /// whatever the node runs.
    pub desired_workers: usize,
    /// Whether the scaler may change the node now, and if not, why.
    pub scaling_state: NodeScalingState,
    /// True if the node was built with [`anchor`], also under flow scaling and
    /// in fixed mode, where the marker does not change how the node is scaled.
    pub is_anchor: bool,
    /// How the node's worker count is decided.
    pub thread_policy_kind: NodeThreadPolicyKind,
    /// The worker count of a node with `fixed_threads`; `None` for the other
    /// kinds.
    pub fixed_thread_count: Option<usize>,
    /// The most workers a scalable node may have
    /// (`NodeScalePolicy::max_threads` after defaults); `None` for the other
    /// kinds.
    pub max_thread_count: Option<usize>,
    /// A scalable node's `NodeScalePolicy::target_queue_seconds`; `None` for
    /// the other kinds.
    pub target_queue_seconds: Option<f64>,
    /// A scalable node's `NodeScalePolicy::low_queue_seconds`; `None` for the
    /// other kinds.
    pub low_queue_seconds: Option<f64>,
    /// Scalable nodes only: how long one worker would need to work off the
    /// node's input queue, in seconds. It is the queue length (the larger of
    /// the current and the smoothed length, or 0 when the queue is empty)
    /// divided by `per_worker_throughput`. It is not divided by the number of
    /// workers, and when several nodes read the link, the whole queue counts
    /// for each. 0 for the other kinds of node and until `service_time` is
    /// known.
    pub backlog_seconds: f64,
    /// True for an external node (and so for a device node).
    pub is_external: bool,
    /// External nodes only: items per second taken from the node's input link,
    /// which is that link's [`LinkSnapshot::drain_rate`]. If other nodes read
    /// the same link, their share is included. 0 for other nodes.
    pub external_input_rate: f64,
    /// External nodes only: items per second sent into the node's output link,
    /// which is that link's [`LinkSnapshot::arrival_rate`]. If other nodes
    /// write the same link, their share is included. 0 for other nodes.
    pub external_output_rate: f64,
    /// Where the node's workers' time went since the start.
    pub time: NodeTimeSplit,
    /// Set for keyed nodes.
    pub keys: Option<KeySnapshot>,
}

/// A node's worker time since the pipeline started, by what the workers were
/// doing. Summed over the node's workers.
#[derive(Clone, Debug, Default)]
pub struct NodeTimeSplit {
    /// Wall-clock time inside `process`. It includes any time a worker sleeps,
    /// blocks on I/O or a lock, or is descheduled while in `process`, so it is
    /// not processor time. Time counted under `blocked_on_output`,
    /// `blocked_on_budget` and `blocked_on_pool` is left out.
    pub computing: Duration,
    /// Waiting for an item on an empty input link.
    pub waiting_for_input: Duration,
    /// Held up sending into a full output link.
    pub blocked_on_output: Duration,
    /// Waiting for room in a budget (all budgets; see `budgets` for each).
    pub blocked_on_budget: Duration,
    /// Waiting for a pool buffer (all pools; see `pools` for each).
    pub blocked_on_pool: Duration,
    /// Waiting for another worker to hand over the state of keys that moved.
    pub waiting_for_key_handoff: Duration,
    /// Wait per budget, by name; only budgets the node waited on.
    pub budgets: Vec<(String, Duration)>,
    /// Wait per pool, by name; only pools the node waited on.
    pub pools: Vec<(String, Duration)>,
}

/// Counters of a keyed node ([`keyed_node`]) since the pipeline started,
/// summed over its workers. Found in [`NodeSnapshot::keys`].
#[derive(Clone, Debug, Default)]
pub struct KeySnapshot {
    /// Keys that have state now: `keys_started` minus `keys_ended`.
    pub keys_open: u64,
    /// Keys the node has started (calls to `KeyedNode::start_key`).
    pub keys_started: u64,
    /// Keys the node has ended: by `KeyStep::End` from `process`, or at
    /// shutdown for keys still open.
    pub keys_ended: u64,
    /// Size of a key's state when it ended (`KeyedNode::state_bytes`).
    pub key_bytes_mean: f64,
    /// The largest state size seen when a key ended.
    pub key_bytes_max: u64,
    /// Key states handed from one worker to another by rebalancing.
    pub keys_moved: u64,
    /// Times the node's keys were shared out again because a worker joined or
    /// left it.
    pub rebalances: u64,
}

/// Whether the scaler may change a node's worker count right now, and if not,
/// why. Every node starts as `Eligible`. External nodes stay there; a node
/// with `fixed_threads` can still read `MemoryBound` while it is held up on a
/// tracked budget or pool.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NodeScalingState {
    /// The scaler may add or retire a worker.
    Eligible,
    /// A worker is being retired and its state merged into another worker's
    /// ([`node_with_state_merge`]). The node is not scaled again until the
    /// merge is done.
    Merging,
    /// A worker was just added or retired. The node is left alone until its
    /// measurements reflect the change: at least 2 samples, and until it has
    /// processed something (or 20 samples have passed with no work).
    Settling,
    /// Not set by the current scalers.
    BackingOff,
    /// Held up on a budget or pool, or the budgets have no room for what one
    /// more worker is expected to hold: the node is not grown.
    MemoryBound,
}

/// Why anchor scaling last moved a worker on an anchor's account
/// ([`AnchorSnapshot::last_pressure_reason`]). Flow scaling and fixed mode
/// never set one.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AnchorPressureReason {
    /// The anchor was busy (busy ratio above 0.6) while its input queue ran
    /// dry, so a node that writes to its input link was given a worker.
    InputUnderfed,
    /// Not set by the current scalers.
    OutputBackpressure,
    /// The pipeline was at its worker cap and another node needed a worker, so
    /// one was taken from this anchor. The budget meant here is the worker
    /// cap, not a memory [`Budget`].
    BudgetPressure,
}

/// One anchor node's part of a [`PipefitterSnapshot`]: a node built with
/// [`anchor`].
#[derive(Clone, Debug)]
pub struct AnchorSnapshot {
    /// The anchor's index in [`PipefitterSnapshot::nodes`].
    pub node_index: usize,
    /// The anchor's name.
    pub node_name: String,
    /// Workers assigned to the anchor when the snapshot was made.
    pub active_threads: usize,
    /// The last reason anchor scaling moved a worker for this anchor. `None`
    /// until that happens, and not cleared afterwards.
    pub last_pressure_reason: Option<AnchorPressureReason>,
}

/// The pipeline's telemetry at one moment. [`Pipefitter::get_telemetry`] returns a
/// copy of the latest one.
///
/// The supervisor rewrites it once per sample (`PipefitterConfig::sample_interval`,
/// 10 ms by default), so calls closer together than that return the same
/// values. In fixed mode it is rewritten on worker events and at least every
/// 50 ms, and the sampled rates stay at zero. [`PipefitterSnapshot::node`],
/// `budget`, `pool` and `cache` look entries up by name.
#[derive(Clone, Debug)]
pub struct PipefitterSnapshot {
    /// How many times the supervisor has written this snapshot.
    pub(crate) samples: u64,
    /// One entry per link, in link order: `links[i].index == i`, and 0 is the
    /// pipeline input.
    pub links: Vec<LinkSnapshot>,
    /// One entry per node, in the order the nodes were added to the builder.
    /// External nodes and weighted branches are nodes too.
    pub nodes: Vec<NodeSnapshot>,
    /// One entry per node built with [`anchor`].
    pub anchors: Vec<AnchorSnapshot>,
    /// Spare worker threads: started, but assigned to no node. Outside fixed
    /// mode the supervisor keeps some ready so that growing a node does not
    /// wait for a thread to start, and workers that leave a node (retired, or
    /// finished at shutdown) are parked here.
    pub parked_threads: usize,
    /// Workers assigned to nodes now, summed over the pipeline. Threads of
    /// external nodes are not counted.
    pub total_active_workers: usize,
    /// The worker cap in force: `PipefitterConfig::global_worker_cap` or its
    /// default, after the minimum is applied, or the last value set through
    /// the `control` feature.
    pub global_worker_cap: usize,
    /// True while `total_active_workers` has reached `global_worker_cap`: the
    /// scaler can add no worker without retiring another. Despite the name it
    /// is about the worker cap, not about memory budgets (for those see
    /// `budgets` and [`NodeScalingState::MemoryBound`]).
    pub budget_pressure: bool,
    /// What flow scaling is multiplying its processor budget by: 1 on a
    /// quiet machine, more (at most 4) while other work is holding the
    /// pipeline's workers off the processors and more threads have been
    /// found to help ([`PipelineGraphBuilder::fair_share`]). Above 1 it is
    /// the reason for more computing workers than the machine has cores.
    /// Always 1 outside flow scaling and with `fair_share`.
    pub processor_budget_factor: f64,
    /// True while the output link's trend is growing: outputs arrive faster
    /// than they are received. Anchor scaling changes no worker count while
    /// this is true. Always false in fixed mode, which computes no trends.
    pub output_backpressure: bool,
    /// True once [`Pipefitter::shutdown`] (or `join`) has been called.
    pub shutdown_requested: bool,
    /// True once the pipeline is aborting: [`Pipefitter::abort`] was called or a
    /// node failed.
    pub abort_requested: bool,
    /// True while the scaler waits for a worker it is adding or retiring to
    /// report back. It makes no other change until then.
    pub pending_scale_operation: bool,
    /// One entry per budget the pipeline knows of: those made or tracked
    /// through the builder, and those its charged links, pools and caches use.
    pub budgets: Vec<BudgetSnapshot>,
    /// One entry per pool given to `track_pool`.
    pub pools: Vec<PoolSnapshot>,
    /// One entry per cache given to `track_cache`.
    pub caches: Vec<CacheSnapshot>,
    /// Bytes charged across the budgets that have none above them.
    pub charged_bytes: u64,
    /// Resident memory of the process (Linux and Apple systems). The gap to
    /// `charged_bytes` is memory nothing was charged for.
    pub process_rss_bytes: Option<u64>,
    /// The most resident memory the process has had (unix). `None` where it
    /// cannot be read.
    pub process_peak_rss_bytes: Option<u64>,
}

/// The link is closed, so the item was not sent and has been dropped.
/// [`PipefitterSender::send`] returns it once `shutdown()` has been called or the
/// pipeline has stopped; [`ExternalNode::send`] returns it when the node's
/// output link has closed.
#[derive(Debug, Error)]
#[error("Pipefitter input channel is closed")]
pub struct SendInputError;

/// Why [`PipefitterSender::try_send`] or [`PipefitterSender::send_timeout`] gave the
/// input back.
#[derive(Debug, PartialEq, Eq, Error)]
pub enum TrySendInputError<T> {
    /// The input link (bounded by count, by bytes or by a budget) had no
    /// room, now or before the timeout.
    #[error("Pipefitter input is full")]
    Full(T),
    /// The pipeline has shut down or stopped.
    #[error("Pipefitter input channel is closed")]
    Closed(T),
}

impl<T> TrySendInputError<T> {
    /// The input that was not sent.
    pub fn into_inner(self) -> T {
        match self {
            Self::Full(value) | Self::Closed(value) => value,
        }
    }

    /// True for `Full`: the input was refused for lack of room and can be
    /// offered again later. False for `Closed`.
    pub fn is_full(&self) -> bool {
        matches!(self, Self::Full(_))
    }
}

/// Why a blocking receive returned no item. Returned by `recv` and
/// `recv_timeout` of [`PipefitterReceiver`] and [`ExternalNode`].
#[derive(Debug, Error)]
pub enum RecvOutputError {
    /// No more items will come: every writer of the link has finished and the
    /// queue is empty. For the pipeline's output that is after a shutdown has
    /// drained, or after an abort or a failure.
    #[error("Pipefitter output channel is closed")]
    Closed,
    /// Nothing arrived within the timeout. The link is still open.
    #[error("Pipefitter output channel timed out")]
    Timeout,
    /// The item taken from the link was not of the receiver's type, and has
    /// been dropped. The typed links of the builder rule this out for a graph
    /// built through it.
    #[error("Pipefitter output type mismatch")]
    TypeMismatch,
}

/// Why a `try_recv` returned no item. Returned by [`PipefitterReceiver::try_recv`]
/// and [`ExternalNode::try_recv`].
#[derive(Debug, Error)]
pub enum TryRecvOutputError {
    /// No more items will come: every writer of the link has finished and the
    /// queue is empty.
    #[error("Pipefitter output channel is closed")]
    Closed,
    /// Nothing is queued right now. The link is still open.
    #[error("Pipefitter output channel is empty")]
    Empty,
    /// The item taken from the link was not of the receiver's type, and has
    /// been dropped. The typed links of the builder rule this out for a graph
    /// built through it.
    #[error("Pipefitter output type mismatch")]
    TypeMismatch,
}

/// Names one external node of a graph and carries its input and output types.
/// `add_external_node` returns it while the graph is built; after the pipeline
/// has started, [`Pipefitter::take_external_node`] exchanges it for the
/// [`ExternalNode`] handle. It is `Copy`.
pub struct ExternalNodeToken<In, Out>
where
    In: Send + 'static,
    Out: Send + 'static,
{
    index: usize,
    _marker: PhantomData<fn(In) -> Out>,
}

impl<In, Out> Clone for ExternalNodeToken<In, Out>
where
    In: Send + 'static,
    Out: Send + 'static,
{
    fn clone(&self) -> Self {
        *self
    }
}

impl<In, Out> Copy for ExternalNodeToken<In, Out>
where
    In: Send + 'static,
    Out: Send + 'static,
{
}

impl<In, Out> ExternalNodeToken<In, Out>
where
    In: Send + 'static,
    Out: Send + 'static,
{
    /// The node's position among the graph's external nodes, in the order they
    /// were added (0 for the first). It is not the node's index in
    /// [`PipefitterSnapshot::nodes`].
    pub fn index(self) -> usize {
        self.index
    }
}

/// Counts live external-node handles so the supervisor (and so `join`)
/// waits for every external loop to finish, and reports a handle dropped
/// while its thread panics.
struct ExternalLive {
    count: Arc<AtomicUsize>,
    name: String,
    abort: Arc<AtomicBool>,
    internal_failure: channel::Sender<InternalFailure>,
}

impl ExternalLive {
    fn new(
        count: Arc<AtomicUsize>,
        name: String,
        abort: Arc<AtomicBool>,
        internal_failure: channel::Sender<InternalFailure>,
    ) -> Self {
        count.fetch_add(1, Ordering::AcqRel);
        Self {
            count,
            name,
            abort,
            internal_failure,
        }
    }
}

impl Clone for ExternalLive {
    fn clone(&self) -> Self {
        Self::new(
            Arc::clone(&self.count),
            self.name.clone(),
            Arc::clone(&self.abort),
            self.internal_failure.clone(),
        )
    }
}

impl Drop for ExternalLive {
    fn drop(&mut self) {
        if std::thread::panicking() {
            let _ = self.internal_failure.send(InternalFailure::ExternalPanic {
                node: self.name.clone(),
                message: "an external node's thread panicked".to_string(),
            });
            self.abort.store(true, Ordering::Release);
        }
        self.count.fetch_sub(1, Ordering::AcqRel);
    }
}

/// The handle to a stage whose loop the caller runs: on a thread of its own,
/// in an async runtime, behind a device driver. Pipefitter still owns the stage's
/// links, telemetry, cancellation and shutdown; the loop calls
/// [`ExternalNode::recv`] for its input, does its work, and calls
/// [`ExternalNode::send`] for each output.
///
/// The stage is declared with [`PipelineGraphBuilder::add_external_node`], and
/// the handle is taken with [`Pipefitter::take_external_node`] once the pipeline
/// runs. The handle can be cloned to run several loops; clones share the input
/// link, so each item goes to one of them.
///
/// - **Ending.** `recv` returns `Closed` when no more input can come; the loop
///   then finishes its work, sends what is left and drops the handle.
///   [`Pipefitter::join`] waits until every handle and clone has been dropped, so a
///   handle kept alive (by the thread that calls `join`, say) makes `join`
///   wait for ever.
/// - **Failing.** [`ExternalNode::fail`], [`ExternalNode::fail_panicked`] and
///   [`ExternalNode::fail_stuck`] stop the pipeline with the matching error. A
///   handle dropped while its thread panics reports the panic itself.
/// - **Telemetry.** Pipefitter does not run or count the loop's work: the node's
///   [`NodeSnapshot`] has `is_external` set, 0 workers, 0 processed and an
///   empty time split. Its traffic shows in `external_input_rate`,
///   `external_output_rate` and its links.
/// - **Limits.** Pipefitter does not scale the stage, and epoch mode refuses
///   external nodes at start. A budget charge on an input item ends when the
///   item is received, not when the loop is done with it.
pub struct ExternalNode<In, Out, E = String>
where
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    name: String,
    /// Reads the pipeline's input link: stops on shutdown once it is empty,
    /// as a node reading that link does.
    is_input_stage: bool,
    live: ExternalLive,
    input: LinkReceiver,
    input_stats: LinkCounters,
    output: LinkSender,
    output_stats: LinkCounters,
    shutdown: Arc<AtomicBool>,
    abort: Arc<AtomicBool>,
    internal_failure: channel::Sender<InternalFailure>,
    output_acquire: Option<Arc<AcquireFn<Out>>>,
    /// Busy guards held across every external node; the budget deadlock
    /// watch counts a held guard as a worker computing.
    busy: Arc<AtomicUsize>,
    _marker: PhantomData<fn(In, Out, E)>,
}

impl<In, Out, E> Clone for ExternalNode<In, Out, E>
where
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            is_input_stage: self.is_input_stage,
            live: self.live.clone(),
            input: self.input.clone_for_external(),
            input_stats: self.input_stats.clone(),
            output: self.output.clone(),
            output_stats: self.output_stats.clone(),
            shutdown: Arc::clone(&self.shutdown),
            abort: Arc::clone(&self.abort),
            internal_failure: self.internal_failure.clone(),
            output_acquire: self.output_acquire.clone(),
            busy: Arc::clone(&self.busy),
            _marker: PhantomData,
        }
    }
}

impl<In, Out, E> ExternalNode<In, Out, E>
where
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    /// Takes a reusable output buffer from the node's free list, or makes one
    /// with the factory when the list is empty. It never waits. Only a node
    /// added with `add_external_node_with_reusable_output` (or its `_to_`
    /// form) has a factory: on any other node this panics.
    pub fn acquire_output(&self) -> Out {
        let acquire = self.output_acquire.as_ref().unwrap_or_else(|| {
            panic!(
                "external_node.acquire_output() was called for an external node without a reusable output factory"
            )
        });
        acquire()
    }

    /// Waits for the next input. `Closed` once no more can come: the
    /// upstream nodes have finished, or, for a stage reading the pipeline's
    /// input, `shutdown()` was called and the input is empty, or the pipeline
    /// aborts (what is still queued there is then discarded).
    pub fn recv(&self) -> std::result::Result<In, RecvOutputError> {
        budget::adopt_pipeline(&self.abort);
        if self.is_input_stage {
            loop {
                match self.recv_timeout(Duration::MAX) {
                    Err(RecvOutputError::Timeout) => continue,
                    other => return other,
                }
            }
        }
        let input = self.input.recv().map_err(|_| RecvOutputError::Closed)?;
        self.input_stats.drain();
        epoch::unpack::<In>(input)
            .map(|(value, _)| value)
            .map_err(|_| RecvOutputError::TypeMismatch)
    }

    /// `recv_timeout` on the pipeline's input link. Senders outside the
    /// pipeline keep that link open, so neither a shutdown nor an abort closes
    /// it: both flags are looked at between short waits.
    fn recv_pipeline_input(&self, duration: Duration) -> std::result::Result<Message, RecvOutputError> {
        let end = wait_end(duration);
        loop {
            if self.abort.load(Ordering::Acquire) {
                return Err(RecvOutputError::Closed);
            }
            let left = end.saturating_duration_since(Instant::now());
            match self.input.recv_timeout(left.min(EXTERNAL_SHUTDOWN_POLL)) {
                Ok(input) => return Ok(input),
                Err(LinkRecvError::Closed) => return Err(RecvOutputError::Closed),
                Err(LinkRecvError::Timeout) if self.input_finished_by_shutdown() => {
                    return Err(RecvOutputError::Closed);
                }
                Err(LinkRecvError::Timeout) if left <= EXTERNAL_SHUTDOWN_POLL => {
                    return Err(RecvOutputError::Timeout);
                }
                Err(LinkRecvError::Timeout) => {}
            }
        }
    }

    /// True when a stage reading the pipeline's input should treat it as
    /// closed: shutdown was called and nothing is queued.
    fn input_finished_by_shutdown(&self) -> bool {
        self.is_input_stage
            && self.input.ends_when_empty()
            && self.input_stats.input_over(&self.shutdown)
            && !self.input.has_queued()
    }

    /// Like [`ExternalNode::recv`], but waits at most `duration`. Returns
    /// `Timeout` when nothing arrived in time and more input can still come,
    /// `Closed` when it cannot.
    pub fn recv_timeout(&self, duration: Duration) -> std::result::Result<In, RecvOutputError> {
        budget::adopt_pipeline(&self.abort);
        let input = if self.is_input_stage {
            self.recv_pipeline_input(duration)?
        } else {
            self.input.recv_timeout(duration).map_err(|error| match error {
                LinkRecvError::Closed => RecvOutputError::Closed,
                LinkRecvError::Timeout => RecvOutputError::Timeout,
            })?
        };
        self.input_stats.drain();
        epoch::unpack::<In>(input)
            .map(|(value, _)| value)
            .map_err(|_| RecvOutputError::TypeMismatch)
    }

    /// Takes an input if one is queued, without waiting. Returns `Empty` when
    /// none is queued and more can still come, `Closed` when it cannot.
    pub fn try_recv(&self) -> std::result::Result<In, TryRecvOutputError> {
        budget::adopt_pipeline(&self.abort);
        if self.is_input_stage && self.abort.load(Ordering::Acquire) {
            return Err(TryRecvOutputError::Closed);
        }
        let input = match self.input.try_recv() {
            Ok(input) => input,
            Err(LinkTryRecvError::Empty) => {
                return Err(if self.input_finished_by_shutdown() {
                    TryRecvOutputError::Closed
                } else {
                    TryRecvOutputError::Empty
                });
            }
            Err(LinkTryRecvError::Closed) => return Err(TryRecvOutputError::Closed),
        };
        self.input_stats.drain();
        epoch::unpack::<In>(input)
            .map(|(value, _)| value)
            .map_err(|_| TryRecvOutputError::TypeMismatch)
    }

    /// Sends one output downstream. It waits while the output link is bounded
    /// and full; the wait ends when there is room, or with an error when the
    /// pipeline aborts. It fails when the link has closed, and the output is
    /// then dropped. If that happens while the pipeline is neither shutting
    /// down nor aborting, the pipeline is failed and `join` returns
    /// [`PipefitterError::Internal`].
    pub fn send(&self, output: Out) -> std::result::Result<(), SendInputError> {
        match self.output.send(Message::new(output)) {
            Ok(()) => {
                self.output_stats.arrival();
                Ok(())
            }
            Err(_) => {
                if !self.shutdown.load(Ordering::Acquire) && !self.abort.load(Ordering::Acquire) {
                    let _ = self
                        .internal_failure
                        .send(InternalFailure::internal(format!(
                            "external node `{}` output channel closed unexpectedly",
                            self.name
                        )));
                    self.abort.store(true, Ordering::Release);
                }
                Err(SendInputError)
            }
        }
    }

    /// True once [`Pipefitter::shutdown`] (or `join`) has been called. The loop
    /// need not watch it: the end of input arrives through `recv`.
    pub fn is_shutting_down(&self) -> bool {
        self.shutdown.load(Ordering::Acquire)
    }

    /// True once the pipeline is aborting: `abort()` was called or a node
    /// failed. The loop should stop soon and drop its handle; what it has not
    /// sent is no longer wanted.
    pub fn is_aborting(&self) -> bool {
        self.abort.load(Ordering::Acquire)
    }

    /// Aborts the whole pipeline, as [`Pipefitter::abort`] does. No error is
    /// recorded: `join` returns `Ok(())` unless a node failed.
    pub fn abort(&self) {
        self.abort.store(true, Ordering::Release);
    }

    /// Fails the pipeline with the loop's own error: the pipeline aborts and
    /// [`Pipefitter::join`] returns [`PipefitterError::ExternalNode`] with this node's
    /// name and `error`.
    pub fn fail(&self, error: E) {
        let _ = self
            .internal_failure
            .send(InternalFailure::external(self.name.clone(), error));
        self.abort.store(true, Ordering::Release);
    }

    /// Fails the pipeline with [`PipefitterError::NodePanicked`], for an external
    /// loop that caught a panic (the message is the panic's). A handle
    /// dropped while its thread panics reports this by itself, without the
    /// message. That includes a clone of the handle dropped while a panic
    /// unwinds through it, even if a `catch_unwind` further out catches the
    /// panic and the loop carries on: keep handles outside the code you
    /// catch panics in, as with a mutex that would be poisoned.
    pub fn fail_panicked(&self, message: impl Into<String>) {
        let _ = self.internal_failure.send(InternalFailure::ExternalPanic {
            node: self.name.clone(),
            message: message.into(),
        });
        self.abort.store(true, Ordering::Release);
    }

    /// Fails the pipeline with [`PipefitterError::NodeStuck`], for an external
    /// loop that gave up on work past a time limit (a device whose slot is
    /// busy past `submit_deadline`, a call that never returns).
    pub fn fail_stuck(&self, message: impl Into<String>) {
        let _ = self.internal_failure.send(InternalFailure::ExternalStuck {
            node: self.name.clone(),
            message: message.into(),
        });
        self.abort.store(true, Ordering::Release);
    }

    /// Marks this node as computing until the guard is dropped. The budget
    /// deadlock watch fails a run when requests wait on a budget and nothing
    /// moves for `budget_deadlock_timeout`; a pipeline worker inside
    /// `process` counts as moving, and so does an external node while it
    /// holds this guard. Hold it around long work that sends nothing, such
    /// as a GPU kernel, so the watch does not take a busy loop for a stuck
    /// one. A loop that holds it forever turns the watch off: bound the work
    /// some other way (a device node's `submit_deadline` does).
    pub fn busy(&self) -> BusyGuard {
        self.busy.fetch_add(1, Ordering::AcqRel);
        BusyGuard {
            busy: Arc::clone(&self.busy),
        }
    }
}

/// Returned by [`ExternalNode::busy`]; the node counts as computing until it
/// is dropped.
#[must_use = "the node counts as busy only while the guard is held"]
pub struct BusyGuard {
    busy: Arc<AtomicUsize>,
}

impl Drop for BusyGuard {
    fn drop(&mut self) {
        self.busy.fetch_sub(1, Ordering::AcqRel);
    }
}

const EXTERNAL_SHUTDOWN_POLL: Duration = Duration::from_millis(20);

/// The way items get into a pipeline: it sends onto the pipeline's input link.
/// [`Pipefitter::sender`] returns one. It is cheap to clone, and clones can be used
/// from several threads at once; they all feed the same link.
///
/// The input link is unbounded unless the builder bounded it, so by default
/// `send` returns at once and nothing holds a fast producer back: items it
/// sends faster than the pipeline works queue up in memory. For backpressure,
/// bound the link with `bounded_link`, `byte_bounded_link` or `charge_link` on
/// `builder.input()`.
///
/// Dropping every sender does not end the pipeline. Only [`Pipefitter::shutdown`],
/// [`Pipefitter::join`] or [`Pipefitter::abort`] does.
pub struct PipefitterSender<In> {
    inner: LinkSender,
    stats: LinkCounters,
    shutdown: Arc<AtomicBool>,
    /// Nanoseconds senders have waited for room since the last sample.
    held: Arc<AtomicU64>,
    _marker: PhantomData<fn(In)>,
}

impl<In> Clone for PipefitterSender<In> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            stats: self.stats.clone(),
            shutdown: Arc::clone(&self.shutdown),
            held: Arc::clone(&self.held),
            _marker: PhantomData,
        }
    }
}

impl<In> PipefitterSender<In>
where
    In: Send + 'static,
{
    /// Queues `input` for the node or nodes that read the input link.
    ///
    /// On an unbounded input link (the default) it returns at once. On a
    /// bounded one it waits while the link is full; the wait ends when a node
    /// makes room, or with an error when the pipeline aborts.
    ///
    /// It fails once `shutdown()` has been called, and once the pipeline has
    /// stopped after an abort or a failure; the input is then dropped
    /// (`try_send` gives it back instead). An input that was accepted before
    /// or during a shutdown is always processed. A send that is waiting when
    /// `shutdown()` is called still goes in if it waits for room on the link,
    /// which the nodes make as they empty it; one that waits for room in the
    /// link's budget fails. A send made just as the pipeline
    /// aborts may still be accepted, and its item is then discarded with the
    /// rest of the queue.
    pub fn send(&self, input: In) -> std::result::Result<(), SendInputError> {
        let Some(sending) = self.stats.begin_send(&self.shutdown) else {
            return Err(SendInputError);
        };
        if self.inner.can_block() {
            // A wait for room is demand the pipeline does not see arrive:
            // flow scaling is told how long senders were held back. It is
            // told when the send returns, so a wait longer than a sample is
            // seen at its end; and clones of a sender add their waits
            // together, so several held at once read as one held for longer
            // (the share is capped, see `flow::offered_factor`).
            let started = Instant::now();
            let sent = self.inner.send(Message::new(input));
            let waited = started.elapsed();
            if waited >= SOURCE_HELD_LEAST {
                self.held.fetch_add(duration_nanos_u64(waited), Ordering::Relaxed);
            }
            sent.map_err(|_| SendInputError)?;
        } else {
            self.inner
                .send(Message::new(input))
                .map_err(|_| SendInputError)?;
        }
        sending.sent();
        Ok(())
    }

    /// Sends `input` only if the input link has room now; otherwise gives
    /// it back at once. Use it for a source that must not stall, such as a
    /// live sensor that would rather drop or coalesce a reading than fall
    /// behind. Only a bounded input (`bounded_link`, `byte_bounded_link` or
    /// `charge_link` on `builder.input()`) can be full.
    pub fn try_send(&self, input: In) -> std::result::Result<(), TrySendInputError<In>> {
        self.send_until(input, Some(Instant::now()))
    }

    /// Sends `input`, waiting at most `timeout` for room on the input link.
    pub fn send_timeout(
        &self,
        input: In,
        timeout: Duration,
    ) -> std::result::Result<(), TrySendInputError<In>> {
        let started = Instant::now();
        let sent = self.send_until(input, started.checked_add(timeout));
        // As `send`: the wait is demand flow scaling did not see arrive,
        // whether or not room came in time.
        if self.inner.can_block() && !matches!(sent, Err(TrySendInputError::Closed(_))) {
            let waited = started.elapsed();
            if waited >= SOURCE_HELD_LEAST {
                self.held.fetch_add(duration_nanos_u64(waited), Ordering::Relaxed);
            }
        }
        sent
    }

    /// `deadline`: `None` for one too far off to ever come.
    fn send_until(
        &self,
        input: In,
        deadline: Option<Instant>,
    ) -> std::result::Result<(), TrySendInputError<In>> {
        let Some(sending) = self.stats.begin_send(&self.shutdown) else {
            return Err(TrySendInputError::Closed(input));
        };
        let deadline = deadline.unwrap_or_else(far_off);
        match self.inner.send_until(Message::new(input), deadline) {
            Ok(()) => {
                sending.sent();
                Ok(())
            }
            Err(channel::SendDeadlineError::Full(message)) => Err(TrySendInputError::Full(
                message.downcast::<In>().ok().expect("a refused input comes back as itself"),
            )),
            Err(channel::SendDeadlineError::Closed(message)) => Err(TrySendInputError::Closed(
                message.downcast::<In>().ok().expect("a refused input comes back as itself"),
            )),
        }
    }

    /// True once `shutdown()` has been called, or once the pipeline has
    /// stopped and nothing reads the input link any more: a `send` would fail.
    /// When the input link feeds a keyed node or is a flowline link, only the
    /// shutdown is seen.
    pub fn is_closed(&self) -> bool {
        self.shutdown.load(Ordering::Acquire) || self.inner.is_closed()
    }
}

/// A moment that a wait set to `Duration::MAX` ends at: a year from now.
fn far_off() -> Instant {
    Instant::now() + Duration::from_secs(365 * 24 * 3600)
}

/// When a wait of `duration` from now ends.
pub(crate) fn wait_end(duration: Duration) -> Instant {
    Instant::now().checked_add(duration).unwrap_or_else(far_off)
}

/// The way results leave a pipeline: it receives from the pipeline's output
/// link. [`Pipefitter::receiver`] returns one. It is cheap to clone, and clones can
/// be used from several threads; each output goes to exactly one of them, not
/// to all.
///
/// Outputs come in the order they reach the output link, which with more than
/// one worker is not the order of the inputs. For results in input order use
/// [`parallel_map`] or epoch mode ([`Pipefitter::epoch_receiver`]).
///
/// The output link is unbounded unless the builder bounded it, so outputs
/// nobody receives queue up in memory. If it is bounded, the last node waits
/// while it is full, and something must keep receiving for the pipeline to
/// move.
pub struct PipefitterReceiver<Out> {
    inner: LinkReceiver,
    stats: LinkCounters,
    _marker: PhantomData<fn() -> Out>,
}

impl<Out> Clone for PipefitterReceiver<Out> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            stats: self.stats.clone(),
            _marker: PhantomData,
        }
    }
}

impl<Out> PipefitterReceiver<Out>
where
    Out: Send + 'static,
{
    /// Waits for the next output. Returns `Closed` once no more can come:
    /// after `shutdown()`, when all queued work has been processed and every
    /// output has been taken, or when the pipeline has stopped after an abort
    /// or a failure. An idle pipeline is not a closed one: until one of those
    /// happens, this waits.
    pub fn recv(&self) -> std::result::Result<Out, RecvOutputError> {
        loop {
            let output = self.inner.recv().map_err(|_| RecvOutputError::Closed)?;
            if epoch::is_marker(&output) {
                continue;
            }
            self.stats.drain();
            return epoch::unpack::<Out>(output)
                .map(|(value, _)| value)
                .map_err(|_| RecvOutputError::TypeMismatch);
        }
    }

    /// Like [`PipefitterReceiver::recv`], but waits at most `duration` in all.
    /// Returns `Timeout` when no output arrived in time and the output link is
    /// still open.
    pub fn recv_timeout(&self, duration: Duration) -> std::result::Result<Out, RecvOutputError> {
        let deadline = wait_end(duration);
        loop {
            let output = self
                .inner
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .map_err(|error| match error {
                    LinkRecvError::Timeout => RecvOutputError::Timeout,
                    LinkRecvError::Closed => RecvOutputError::Closed,
                })?;
            if epoch::is_marker(&output) {
                continue;
            }
            self.stats.drain();
            return epoch::unpack::<Out>(output)
                .map(|(value, _)| value)
                .map_err(|_| RecvOutputError::TypeMismatch);
        }
    }

    /// Takes an output if one is queued, without waiting. Returns `Empty` when
    /// none is queued and the output link is still open, `Closed` when no more
    /// can come.
    pub fn try_recv(&self) -> std::result::Result<Out, TryRecvOutputError> {
        loop {
            let output = match self.inner.try_recv() {
                Ok(output) => output,
                Err(LinkTryRecvError::Empty) => return Err(TryRecvOutputError::Empty),
                Err(LinkTryRecvError::Closed) => return Err(TryRecvOutputError::Closed),
            };
            if epoch::is_marker(&output) {
                continue;
            }
            self.stats.drain();
            return epoch::unpack::<Out>(output)
                .map(|(value, _)| value)
                .map_err(|_| TryRecvOutputError::TypeMismatch);
        }
    }
}

/// A buffer that can be emptied for reuse. Reusable outputs need it
/// (`with_reusable_output`, [`BufferLease`]). It is implemented for `Vec<T>`,
/// which is cleared and keeps its capacity.
pub trait Recycle {
    /// Returns the value to its empty state, keeping its allocation. Called
    /// when a [`BufferLease`] is dropped, before the buffer goes back to the
    /// free list.
    fn recycle(&mut self);
}

impl<T> Recycle for Vec<T> {
    fn recycle(&mut self) {
        self.clear();
    }
}

#[derive(Clone)]
struct LeaseRuntime {
    shutdown: Arc<AtomicBool>,
    abort: Arc<AtomicBool>,
    internal_failure: channel::Sender<InternalFailure>,
}

/// A reusable output buffer on loan from a node's free list. A node set up
/// with `with_reusable_output` has `BufferLease<T>` as its output type, and
/// [`NodeContext::acquire_output`] (or [`ExternalNode::acquire_output`]) hands
/// one out. It dereferences to the `T` inside.
///
/// The lease travels downstream as the node's output. When whoever holds it
/// last drops it, the buffer is emptied with [`Recycle::recycle`] and put back
/// on the list for the next `acquire_output`. The list never waits and has no
/// bound: when it is empty a new buffer is made. For a bounded set of buffers
/// use a [`Pool`].
pub struct BufferLease<T>
where
    T: Recycle + Send + 'static,
{
    value: Option<T>,
    recycle_sender: channel::Sender<T>,
    runtime: LeaseRuntime,
}

impl<T> BufferLease<T>
where
    T: Recycle + Send + 'static,
{
    fn new(value: T, recycle_sender: channel::Sender<T>, runtime: LeaseRuntime) -> Self {
        Self {
            value: Some(value),
            recycle_sender,
            runtime,
        }
    }

    /// Takes the buffer out of the lease for good. It is not recycled and does
    /// not go back to the free list.
    pub fn into_inner(mut self) -> T {
        self.value
            .take()
            .expect("BufferLease value was already taken")
    }
}

impl<T> std::ops::Deref for BufferLease<T>
where
    T: Recycle + Send + 'static,
{
    type Target = T;

    fn deref(&self) -> &Self::Target {
        self.value
            .as_ref()
            .expect("BufferLease value was already taken")
    }
}

impl<T> std::ops::DerefMut for BufferLease<T>
where
    T: Recycle + Send + 'static,
{
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.value
            .as_mut()
            .expect("BufferLease value was already taken")
    }
}

impl<T> Drop for BufferLease<T>
where
    T: Recycle + Send + 'static,
{
    fn drop(&mut self) {
        let Some(mut value) = self.value.take() else {
            return;
        };
        value.recycle();
        if self.recycle_sender.send(value).is_err()
            && !self.runtime.shutdown.load(Ordering::Acquire)
            && !self.runtime.abort.load(Ordering::Acquire)
        {
            self.runtime.abort.store(true, Ordering::Release);
            let _ = self.internal_failure("recycle channel closed while returning BufferLease");
        }
    }
}

impl<T> BufferLease<T>
where
    T: Recycle + Send + 'static,
{
    fn internal_failure(&self, message: impl Into<String>) -> std::result::Result<(), ()> {
        self.runtime
            .internal_failure
            .send(InternalFailure::internal(message))
            .map_err(|_| ())
    }
}

/// What [`Node::process`] uses to talk to the pipeline about the item at hand:
/// it emits outputs, hands out reusable output buffers, tells the item's epoch
/// tag, and says whether the pipeline is stopping. `Out` and `E` are the
/// node's output and error types. Each worker has one context, which it passes
/// to every `process` call.
///
/// A `process` call may `emit` no output, one or many; each goes onto the
/// node's one output link. `emit` returns nothing and does not fail. When the
/// output link is bounded and full, or charged to a budget with no room, it
/// waits: that wait is the pipeline's backpressure, and telemetry counts it as
/// blocked, not as computing. When the pipeline aborts, a waiting `emit`
/// returns and the output is dropped. In epoch mode, emitting more than the
/// node's `max_outputs_per_item` for one tagged input fails the pipeline with
/// [`PipefitterError::Epoch`] once `process` returns.
pub struct NodeContext<Out, E = String>
where
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    output: LinkSender,
    output_stats: LinkCounters,
    output_acquire: Option<Arc<AcquireFn<Out>>>,
    shutdown: Arc<AtomicBool>,
    abort: Arc<AtomicBool>,
    internal_failure: channel::Sender<InternalFailure>,
    epoch: Option<EpochPort>,
    input_meta: epoch::ItemMeta,
    emit_index: u64,
    seq_base: Option<u64>,
    failure: Option<String>,
    _marker: PhantomData<fn(E)>,
}

impl<Out, E> NodeContext<Out, E>
where
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    /// Sends `output` downstream. In epoch mode the output inherits the input
    /// item's epoch, and its seq is derived from the input's seq and this
    /// call's index within the `process` call (see `max_outputs_per_item`).
    #[inline]
    pub fn emit(&mut self, output: Out) {
        match self.input_meta {
            None => self.send_message(Message::new(output)),
            Some((tag, src)) => self.emit_for_tagged(output, tag, src),
        }
    }

    /// `emit` for an output of a tagged input: derives its tag.
    #[inline(never)]
    fn emit_for_tagged(&mut self, output: Out, tag: Tag, src: u32) {
        let k = self.emit_index;
        self.emit_index += 1;
        if let Some(base) = self.seq_base {
            self.emit_tagged(
                output,
                Tag {
                    epoch: tag.epoch,
                    seq: base.saturating_add(k),
                },
            );
            return;
        }
        let Some(port) = self.epoch.as_ref() else {
            self.failure = Some("tagged item reached a node outside epoch mode".to_string());
            return;
        };
        if k >= port.fanout {
            self.failure = Some(format!(
                "node emitted more than {} outputs for one tagged input; raise max_outputs_per_item",
                port.fanout
            ));
            return;
        }
        let Some(seq) = epoch::derive_seq(tag.seq, k, port.fanout, port.in_producers, src) else {
            self.failure = Some(
                "derived seq overflowed u64; resequence with epoch_join or use emit_with_seq"
                    .to_string(),
            );
            return;
        };
        self.emit_tagged(
            output,
            Tag {
                epoch: tag.epoch,
                seq,
            },
        );
    }

    /// Like `emit`, but with an explicit seq (the epoch is still inherited).
    /// Untagged inputs emit an untagged output.
    pub fn emit_with_seq(&mut self, output: Out, seq: u64) {
        match self.input_meta {
            None => self.send_message(Message::new(output)),
            Some((tag, _)) => {
                self.emit_index += 1;
                self.emit_tagged(
                    output,
                    Tag {
                        epoch: tag.epoch,
                        seq,
                    },
                )
            }
        }
    }

    /// The tag of the item being processed (`None` for untagged items).
    pub fn tag(&self) -> Option<Tag> {
        self.input_meta.map(|(tag, _)| tag)
    }

    /// The epoch of the item being processed (`None` for untagged items).
    pub fn epoch(&self) -> Option<u64> {
        self.input_meta.map(|(tag, _)| tag.epoch)
    }

    #[inline]
    pub(crate) fn begin_item(&mut self, meta: epoch::ItemMeta) {
        self.input_meta = meta;
        self.emit_index = 0;
        self.seq_base = None;
    }

    /// `last`: the highest seq given to a per-item output of the epoch.
    pub(crate) fn begin_end_epoch(&mut self, epoch: u64, last: Option<u64>) {
        self.input_meta = Some((Tag { epoch, seq: 0 }, 0));
        self.emit_index = 0;
        let after = last.map_or(0, |seq| seq.saturating_add(1));
        self.seq_base = Some(END_EPOCH_SEQ_BASE.max(after));
    }

    /// The highest seq an output of the item being processed can get.
    pub(crate) fn last_seq_of_item(&self) -> Option<u64> {
        let (tag, src) = self.input_meta?;
        let port = self.epoch.as_ref()?;
        epoch::derive_seq(tag.seq, port.fanout - 1, port.fanout, port.in_producers, src)
    }

    #[inline]
    pub(crate) fn emit_tagged(&mut self, output: Out, tag: Tag) {
        let Some(port) = self.epoch.as_ref() else {
            self.failure = Some("tagged item reached a node outside epoch mode".to_string());
            return;
        };
        port.rt.add_item(port.out_link, tag.epoch);
        let src = port.out_src;
        self.send_message(Message::new(Tagged {
            tag,
            src,
            value: output,
        }));
    }

    #[inline]
    fn send_message(&mut self, message: Message) {
        match self.output.send(message) {
            Ok(()) => self.output_stats.arrival(),
            Err(()) => self.output_closed(),
        }
    }

    #[cold]
    #[inline(never)]
    fn output_closed(&self) {
        if !self.shutdown.load(Ordering::Acquire) && !self.abort.load(Ordering::Acquire) {
            let _ = self.internal_failure.send(InternalFailure::internal(
                "node output channel closed unexpectedly",
            ));
            self.abort.store(true, Ordering::Release);
        }
    }

    /// Takes a reusable output buffer from the node's free list, or makes one
    /// with the factory when the list is empty. It never waits. Fill the
    /// buffer and pass it to `emit`. Only a node built with
    /// `with_reusable_output` has a factory: on any other node this panics,
    /// and the panic fails the pipeline with [`PipefitterError::NodePanicked`].
    pub fn acquire_output(&self) -> Out {
        let acquire = self.output_acquire.as_ref().unwrap_or_else(|| {
            panic!("ctx.acquire_output() was called for a node without a reusable output factory")
        });
        acquire()
    }

    /// True once the pipeline is aborting: `abort()` was called or a node
    /// failed. A `process` call is never interrupted, so one that runs long
    /// should check this now and then and return early; what it emits from
    /// then on is not delivered.
    pub fn is_aborting(&self) -> bool {
        self.abort.load(Ordering::Acquire)
    }

    /// True once `shutdown()` (or `join`) has been called. Items already
    /// queued are still processed after that, so a node normally carries on;
    /// check it only to cut short work that is not worth finishing.
    pub fn is_shutting_down(&self) -> bool {
        self.shutdown.load(Ordering::Acquire)
    }
}

/// One stage of a pipeline: it takes items of type `Input` and emits items of
/// type `Output`.
///
/// Pipefitter runs a node on one or more worker threads at once, as many as the
/// scaler gives it. The node value itself is shared by all of them, which is
/// why the methods take `&self` and the trait needs `Sync`: what is in `self`
/// is configuration, read by every worker. What one worker changes from item
/// to item goes in `State`. Each worker has its own, so `process` gets it as
/// `&mut` and needs no lock.
///
/// A worker's life on a node:
///
/// - [`Node::init`] once, when the worker is assigned to the node: at start,
///   and again whenever scaling adds a worker;
/// - [`Node::process`] for each item the worker takes from the node's input
///   link;
/// - [`Node::cleanup`] once, when the worker leaves the node gracefully.
///
/// [`node`] gives a `Node` a name and makes the [`NodeSpec`] a graph takes;
/// [`inline_node`] builds one from closures instead of an `impl`. A `Node` can
/// also be passed to `add_node` directly, and is then named after its type.
///
/// An `Err` from any method stops the whole pipeline, and [`Pipefitter::join`]
/// returns it. A panic in any method is caught and does the same, as
/// [`PipefitterError::NodePanicked`].
pub trait Node: Send + Sync + 'static {
    /// The items the node takes from its input link.
    type Input: Send + 'static;
    /// The items the node emits. A `process` call may emit any number of them,
    /// but all of this one type.
    type Output: Send + 'static;
    /// The error the node's methods return. It must be the pipeline's error
    /// type: the `E` of `PipelineGraphBuilder<In, E>`, shared by every node of
    /// the graph.
    type Error: Debug + Display + Send + 'static;
    /// What one worker keeps between items: scratch buffers, counters, an open
    /// connection. There is one per worker, made by [`Node::init`]; use `()`
    /// when the node needs none. It ends with its worker unless it is merged
    /// ([`node_with_state_merge`]) or returned (`finish_with_state`).
    type State: Send + 'static;

    /// Makes the state for one worker.
    ///
    /// It runs on the worker's own thread, once each time a worker is assigned
    /// to the node: for every starting worker when the pipeline starts, and
    /// again each time scaling adds a worker. A node with several workers
    /// therefore has several states, and a worker added later starts from a
    /// fresh one, not from a copy.
    ///
    /// [`Pipefitter::start`] does not wait for it. An `Err` from here
    /// ([`PipefitterError::UserInit`]) or a panic stops the pipeline and is
    /// returned by [`Pipefitter::join`], not by `start`. An [`ordered_node`] is the
    /// exception: it has one state for all its workers, made by one call
    /// inside `start`.
    ///
    /// Not every state made here reaches [`Node::cleanup`]: see there for when
    /// it is called.
    fn init(&self) -> std::result::Result<Self::State, Self::Error>;

    /// Handles one input.
    ///
    /// It runs on a worker thread, once per item, with that worker's state.
    /// Emit outputs with `ctx.emit(..)`: none, one or many. One worker
    /// processes its items one at a time, but the node's workers call this at
    /// the same time, each with its own state and in no fixed order between
    /// them, so outputs do not come out in input order (epoch mode restores
    /// it).
    ///
    /// Returning `Err` stops the pipeline, and [`Pipefitter::join`] returns it as
    /// [`PipefitterError::UserProcess`], unless the node has an error policy
    /// (feature `error-policy`) that skips the item. A panic is caught and
    /// stops the pipeline as [`PipefitterError::NodePanicked`]. An abort does not
    /// interrupt the call: a long one should check `ctx.is_aborting()`.
    ///
    /// The wall-clock time spent in here is what telemetry reports as the
    /// node's service time and computing time, and what the scalers size the
    /// node from.
    fn process(
        &self,
        state: &mut Self::State,
        input: Self::Input,
        ctx: &mut NodeContext<Self::Output, Self::Error>,
    ) -> std::result::Result<(), Self::Error>;

    /// Takes over a worker's state when the worker leaves the node gracefully.
    /// The default does nothing. It runs on the worker's thread, except for an
    /// [`ordered_node`] and for a retirement overtaken by shutdown, where the
    /// supervisor's thread calls it. An `Err` stops the pipeline with
    /// [`PipefitterError::UserCleanup`].
    ///
    /// It is called:
    ///
    /// - at a graceful end: after `shutdown()`, when the worker's input has
    ///   ended and it has finished the items that were queued;
    /// - when scaling retires the worker while the pipeline runs, if the node
    ///   has no state merge.
    ///
    /// It is not called, and the state is dropped or handed on instead:
    ///
    /// - after an abort or a failure: workers stop without cleaning up, and
    ///   their states are dropped;
    /// - when the node was built with [`node_with_state_merge`] and scaling
    ///   retires the worker: the state is merged into another worker's;
    /// - at a graceful end of the last node of a graph finished with
    ///   `finish_with_state` or `finish_with_merged_state`: the state is
    ///   returned by `join` instead.
    ///
    /// So do not rely on `cleanup` alone for something that must happen on
    /// every path (use `Drop` on the state for that). An [`ordered_node`] has
    /// one state, cleaned up once after the pipeline has drained.
    fn cleanup(&self, _state: Self::State) -> std::result::Result<(), Self::Error> {
        Ok(())
    }

    /// Epoch mode, `ordered_node` only: called once per epoch, in epoch
    /// order, after the node applied the epoch's last item (also for an epoch
    /// with no items). Outputs emitted here carry the epoch and a seq from
    /// [`END_EPOCH_SEQ_BASE`] up, so they sort after the epoch's per-item
    /// outputs.
    fn end_epoch(
        &self,
        _state: &mut Self::State,
        _epoch: u64,
        _ctx: &mut NodeContext<Self::Output, Self::Error>,
    ) -> std::result::Result<(), Self::Error> {
        Ok(())
    }
}

/// The least seq of an output emitted from `Node::end_epoch`. The first one
/// of an epoch gets this, or the number after the node's last per-item output
/// where that is higher (an ordered node behind another one's totals). It
/// leaves room for the nodes after to emit several outputs per item: each
/// multiplies the seq by its `max_outputs_per_item`, and all of them together
/// may multiply it by up to 65,535.
pub const END_EPOCH_SEQ_BASE: u64 = 1 << 48;

/// Takes a failure a node's error policy covers; hands back one that stops the
/// pipeline.
type OnFailure<'a, E> = dyn FnMut(NodeFailure<E>) -> std::result::Result<(), NodeFailure<E>> + 'a;

trait DynNode<E>: Send + Sync
where
    E: Debug + Display + Send + 'static,
{
    fn init_box(&self) -> std::result::Result<Box<dyn Any + Send>, NodeFailure<E>>;

    /// Builds the typed `NodeContext` a worker reuses for every item.
    fn make_context(
        &self,
        ctx: RuntimeNodeContext,
    ) -> std::result::Result<Box<dyn Any + Send>, NodeFailure<E>>;

    /// Processes one item. Returns the item's epoch when it was tagged, so the
    /// worker can mark it finished on the input link.
    fn process_box(
        &self,
        state: &mut dyn Any,
        input: Message,
        ctx: &mut dyn Any,
    ) -> std::result::Result<Option<u64>, NodeFailure<E>>;

    fn cleanup_box(&self, state: Box<dyn Any + Send>) -> std::result::Result<(), NodeFailure<E>>;

    fn merge_box(
        &self,
        _target: &mut dyn Any,
        _source: Box<dyn Any + Send>,
    ) -> std::result::Result<(), NodeFailure<E>> {
        Err(NodeFailure::Internal(
            "node does not provide a state merge function".to_string(),
        ))
    }

    fn can_merge_state(&self) -> bool {
        false
    }

    /// Buffering nodes (ordered state, epoch join, zip) release whole epochs.
    fn epoch_hook(&self) -> Option<Arc<dyn epoch::EpochHook>> {
        None
    }

    /// Gives a buffering node the context it emits released epochs through.
    fn bind_epoch(
        &self,
        _ctx: RuntimeNodeContext,
        _node_index: usize,
        _commutative: bool,
    ) -> std::result::Result<(), NodeFailure<E>> {
        Ok(())
    }

    /// True when the node keeps one state shared by all workers.
    fn has_shared_state(&self) -> bool {
        false
    }

    fn take_shared_state(&self) -> Option<Box<dyn Any + Send>> {
        None
    }

    /// Called once when a worker leaves because its input ended, before its
    /// context is dropped (keyed nodes end their open keys here).
    fn finish_box(
        &self,
        _state: &mut dyn Any,
        _ctx: &mut dyn Any,
        _on_failure: &mut OnFailure<'_, E>,
    ) -> std::result::Result<(), NodeFailure<E>> {
        Ok(())
    }

    /// Keyed nodes: takes the state of the keys in `buckets` out of `state`.
    fn extract_keys(&self, _state: &mut dyn Any, _buckets: &[u16]) -> Option<BoxedAny> {
        None
    }

    /// Keyed nodes: takes in key states another worker gave up.
    fn absorb_keys(
        &self,
        _state: &mut dyn Any,
        _moved: BoxedAny,
    ) -> std::result::Result<(), NodeFailure<E>> {
        Ok(())
    }

    fn key_stats(&self) -> Option<Arc<keyed::KeyStats>> {
        None
    }
}

struct RuntimeNodeContext {
    output: LinkSender,
    output_stats: LinkCounters,
    output_acquire: Option<DynAcquire>,
    shutdown: Arc<AtomicBool>,
    abort: Arc<AtomicBool>,
    internal_failure: channel::Sender<InternalFailure>,
    epoch: Option<EpochPort>,
}

fn build_context<Out, E>(
    ctx: RuntimeNodeContext,
) -> std::result::Result<NodeContext<Out, E>, NodeFailure<E>>
where
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    let output_acquire = match ctx.output_acquire {
        Some(acquire) => Some(
            Arc::downcast::<Arc<AcquireFn<Out>>>(acquire)
                .map_err(|_| NodeFailure::Internal("node output factory type mismatch".to_string()))?
                .as_ref()
                .clone(),
        ),
        None => None,
    };
    Ok(NodeContext {
        output: ctx.output,
        output_stats: ctx.output_stats,
        output_acquire,
        shutdown: ctx.shutdown,
        abort: ctx.abort,
        internal_failure: ctx.internal_failure,
        epoch: ctx.epoch,
        input_meta: None,
        emit_index: 0,
        seq_base: None,
        failure: None,
        _marker: PhantomData,
    })
}

#[inline]
fn process_typed<S>(
    stage: &S,
    state: &mut dyn Any,
    input: Message,
    ctx: &mut dyn Any,
) -> std::result::Result<Option<u64>, NodeFailure<S::Error>>
where
    S: Node,
{
    let state = state
        .downcast_mut::<S::State>()
        .ok_or_else(|| NodeFailure::Internal("node state type mismatch".to_string()))?;
    let ctx = ctx
        .downcast_mut::<NodeContext<S::Output, S::Error>>()
        .ok_or_else(|| NodeFailure::Internal("node context type mismatch".to_string()))?;
    let (input, meta) = epoch::unpack::<S::Input>(input)
        .map_err(|_| NodeFailure::Internal("node input type mismatch".to_string()))?;
    ctx.begin_item(meta);
    let epoch = meta.map(|(tag, _)| tag.epoch);
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        stage.process(state, input, ctx)
    })) {
        Ok(Ok(())) => {}
        Ok(Err(error)) => {
            // An error policy may skip this item: nothing it set up for the
            // item may leak into the next one.
            ctx.failure = None;
            return Err(NodeFailure::Process(error, epoch));
        }
        Err(payload) => {
            return Err(NodeFailure::Panic {
                message: panic_payload_to_string(payload),
                epoch,
            });
        }
    }
    if let Some(message) = ctx.failure.take() {
        return Err(NodeFailure::Epoch { epoch, message });
    }
    Ok(epoch)
}

fn init_typed<S>(stage: &S) -> std::result::Result<Box<dyn Any + Send>, NodeFailure<S::Error>>
where
    S: Node,
{
    epoch::guard_user(None, || stage.init())?
        .map(|state| Box::new(state) as Box<dyn Any + Send>)
        .map_err(NodeFailure::Init)
}

fn cleanup_typed<S>(
    stage: &S,
    state: Box<dyn Any + Send>,
) -> std::result::Result<(), NodeFailure<S::Error>>
where
    S: Node,
{
    let state = state
        .downcast::<S::State>()
        .map(|state| *state)
        .map_err(|_| NodeFailure::Internal("node cleanup state type mismatch".to_string()))?;
    epoch::guard_user(None, || stage.cleanup(state))?.map_err(NodeFailure::Cleanup)
}

struct NodeAdapter<S>
where
    S: Node,
{
    stage: S,
}

impl<S> DynNode<S::Error> for NodeAdapter<S>
where
    S: Node,
{
    fn init_box(&self) -> std::result::Result<Box<dyn Any + Send>, NodeFailure<S::Error>> {
        init_typed(&self.stage)
    }

    fn make_context(
        &self,
        ctx: RuntimeNodeContext,
    ) -> std::result::Result<Box<dyn Any + Send>, NodeFailure<S::Error>> {
        Ok(Box::new(build_context::<S::Output, S::Error>(ctx)?))
    }

    fn process_box(
        &self,
        state: &mut dyn Any,
        input: Message,
        ctx: &mut dyn Any,
    ) -> std::result::Result<Option<u64>, NodeFailure<S::Error>> {
        process_typed(&self.stage, state, input, ctx)
    }

    fn cleanup_box(
        &self,
        state: Box<dyn Any + Send>,
    ) -> std::result::Result<(), NodeFailure<S::Error>> {
        cleanup_typed(&self.stage, state)
    }
}

struct MergeNodeAdapter<S, Merge>
where
    S: Node,
    Merge: Fn(&mut S::State, S::State) -> std::result::Result<(), S::Error>
        + Send
        + Sync
        + 'static,
{
    stage: S,
    merge: Merge,
}

impl<S, Merge> DynNode<S::Error> for MergeNodeAdapter<S, Merge>
where
    S: Node,
    Merge: Fn(&mut S::State, S::State) -> std::result::Result<(), S::Error>
        + Send
        + Sync
        + 'static,
{
    fn init_box(&self) -> std::result::Result<Box<dyn Any + Send>, NodeFailure<S::Error>> {
        init_typed(&self.stage)
    }

    fn make_context(
        &self,
        ctx: RuntimeNodeContext,
    ) -> std::result::Result<Box<dyn Any + Send>, NodeFailure<S::Error>> {
        Ok(Box::new(build_context::<S::Output, S::Error>(ctx)?))
    }

    fn process_box(
        &self,
        state: &mut dyn Any,
        input: Message,
        ctx: &mut dyn Any,
    ) -> std::result::Result<Option<u64>, NodeFailure<S::Error>> {
        process_typed(&self.stage, state, input, ctx)
    }

    fn cleanup_box(
        &self,
        state: Box<dyn Any + Send>,
    ) -> std::result::Result<(), NodeFailure<S::Error>> {
        cleanup_typed(&self.stage, state)
    }

    fn merge_box(
        &self,
        target: &mut dyn Any,
        source: Box<dyn Any + Send>,
    ) -> std::result::Result<(), NodeFailure<S::Error>> {
        let target = target
            .downcast_mut::<S::State>()
            .ok_or_else(|| NodeFailure::Internal("node merge target state type mismatch".to_string()))?;
        let source = source
            .downcast::<S::State>()
            .map(|source| *source)
            .map_err(|_| NodeFailure::Internal("node merge source state type mismatch".to_string()))?;
        epoch::guard_user(None, || (self.merge)(target, source))?.map_err(NodeFailure::Merge)
    }

    fn can_merge_state(&self) -> bool {
        true
    }
}

struct InlineNode<Init, Process, Cleanup, State, In, Out, E>
where
    Init: Fn() -> std::result::Result<State, E> + Send + Sync + 'static,
    Process: Fn(&mut State, In, &mut NodeContext<Out, E>) -> std::result::Result<(), E>
        + Send
        + Sync
        + 'static,
    Cleanup: Fn(State) -> std::result::Result<(), E> + Send + Sync + 'static,
    State: Send + 'static,
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    init: Init,
    process: Process,
    cleanup: Cleanup,
    _marker: PhantomData<fn(State, In, Out, E)>,
}

impl<Init, Process, Cleanup, State, In, Out, E> Node
    for InlineNode<Init, Process, Cleanup, State, In, Out, E>
where
    Init: Fn() -> std::result::Result<State, E> + Send + Sync + 'static,
    Process: Fn(&mut State, In, &mut NodeContext<Out, E>) -> std::result::Result<(), E>
        + Send
        + Sync
        + 'static,
    Cleanup: Fn(State) -> std::result::Result<(), E> + Send + Sync + 'static,
    State: Send + 'static,
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    type Input = In;
    type Output = Out;
    type Error = E;
    type State = State;

    fn init(&self) -> std::result::Result<Self::State, Self::Error> {
        (self.init)()
    }

    fn process(
        &self,
        state: &mut Self::State,
        input: Self::Input,
        ctx: &mut NodeContext<Self::Output, Self::Error>,
    ) -> std::result::Result<(), Self::Error> {
        (self.process)(state, input, ctx)
    }

    fn cleanup(&self, state: Self::State) -> std::result::Result<(), Self::Error> {
        (self.cleanup)(state)
    }
}

#[derive(Clone, Debug, Default)]
struct ThreadPolicyHints {
    fixed_threads: Option<usize>,
    max_threads: Option<usize>,
    initial_threads: Option<usize>,
    scale_policy: Option<NodeScalePolicy>,
}

/// A node ready to be added to a graph: the node itself, its name, how many
/// threads it may have, and its other options. [`node`], [`inline_node`]
/// (through a thread setter or `into_node_spec`), [`ordered_node`],
/// [`keyed_node`], [`node_with_state_merge`], [`anchor`] and [`epoch_join`]
/// make one; [`PipelineGraphBuilder::add_node`] takes it. Its methods are
/// builder-style: each takes the spec and returns it.
///
/// The name shows in telemetry and error messages, and is what lookups by name
/// use ([`PipefitterSnapshot::node`]). Names need not be unique, but a lookup finds
/// only the first node of a name.
///
/// The thread setters decide how the node is scaled (see
/// [`NodeThreadPolicyKind`]):
///
/// - `fixed_threads(n)`: exactly `n` workers, never scaled;
/// - `scalable_threads(initial, max)`, `max_threads(n)`, `initial_threads(n)`,
///   `with_scale_policy(..)`, or [`anchor`]: scalable within a maximum;
/// - none of them: an implicit support node, which starts with one worker and,
///   depending on the scaler, is grown only to keep work moving (anchor
///   scaling), is sized like any other node (flow scaling), or stays at one
///   worker (fixed mode).
pub struct NodeSpec<In, Out, E>
where
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    name: String,
    stage: Arc<dyn DynNode<E>>,
    /// The same stage in its two forms over batches, for a stage that is a
    /// function of one item ([`map_stage`]): as a node from `Batch<In>` to
    /// `Batch<Out>`, and as one from `Batch<In>` to single `Out`s. A
    /// described pipeline sends its items in batches through its leading
    /// stages that have them; the last of those runs in the second form.
    batched: Option<(Arc<dyn DynNode<E>>, Arc<dyn DynNode<E>>)>,
    output_acquire_builder: Option<Arc<dyn OutputAcquireBuilder + Send + Sync>>,
    is_anchor: bool,
    thread_hints: ThreadPolicyHints,
    options: NodeOptions,
    _marker: PhantomData<fn(In) -> Out>,
}

/// Items as a described pipeline that batches sends them: one, or several in
/// input order. One item travels without a `Vec`, so a pipeline that could
/// batch and does not pays for no allocation.
pub(crate) enum Batch<T> {
    One(T),
    Many(Vec<T>),
}

/// Per-node options that are not thread policy.
#[derive(Clone, Debug)]
struct NodeOptions {
    core_affinity: Option<Arc<[usize]>>,
    fanout: u64,
    commutative: bool,
    /// Keyed nodes: maps an item to its partition.
    partition: Option<PartitionFn>,
    /// What one item's worth of work needs of each budget, as declared.
    requires: Vec<(Budget, u64)>,
    #[cfg(feature = "error-policy")]
    on_error: error_policy::OnError,
    #[cfg(feature = "error-policy")]
    error_limit: Option<u64>,
}

#[derive(Clone)]
struct PartitionFn(keyed::KeyHashFn);

impl Debug for PartitionFn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PartitionFn")
    }
}

#[derive(Clone)]
struct LinkWeigh(weight::WeighFn);

impl Debug for LinkWeigh {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LinkWeigh")
    }
}

impl Default for NodeOptions {
    fn default() -> Self {
        Self {
            core_affinity: None,
            fanout: 1,
            commutative: false,
            partition: None,
            requires: Vec::new(),
            #[cfg(feature = "error-policy")]
            on_error: error_policy::OnError::Stop,
            #[cfg(feature = "error-policy")]
            error_limit: None,
        }
    }
}

impl<In, Out, E> NodeSpec<In, Out, E>
where
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    /// Gives the spec the same stage in its two forms over batches: batches
    /// in and batches out, and batches in and single items out.
    pub(crate) fn with_batched(
        mut self,
        batched: NodeSpec<Batch<In>, Batch<Out>, E>,
        unbatching: NodeSpec<Batch<In>, Out, E>,
    ) -> Self {
        self.batched = Some((batched.stage, unbatching.stage));
        self
    }

    /// The stage's two forms over batches, or why it cannot run on batches:
    /// it is not a function of one item, or a setting on it is counted per
    /// item (an error policy that skips, a budget need, a free list of
    /// outputs).
    fn batch_forms(&self) -> std::result::Result<&(Arc<dyn DynNode<E>>, Arc<dyn DynNode<E>>), &'static str> {
        let Some(forms) = &self.batched else {
            return Err("is not a function of one item (`map`, `map_stage`, `map_stage_with`)");
        };
        if self.output_acquire_builder.is_some() {
            return Err("has reusable outputs");
        }
        if self.options.fanout != 1 || self.options.partition.is_some() {
            return Err("emits several outputs per input or is keyed");
        }
        if !self.options.requires.is_empty() {
            return Err("declares a budget need per item");
        }
        #[cfg(feature = "error-policy")]
        if self.options.on_error != error_policy::OnError::Stop || self.options.error_limit.is_some() {
            return Err("has an error policy that skips single items");
        }
        Ok(forms)
    }

    /// The node as it runs on batches, with this spec's name, thread setters
    /// and options, or why it cannot ([`NodeSpec::batch_forms`]).
    pub(crate) fn batched(&self) -> std::result::Result<NodeSpec<Batch<In>, Batch<Out>, E>, &'static str> {
        let (stage, _) = self.batch_forms()?;
        Ok(NodeSpec {
            name: self.name.clone(),
            stage: Arc::clone(stage),
            batched: None,
            output_acquire_builder: None,
            is_anchor: self.is_anchor,
            thread_hints: self.thread_hints.clone(),
            options: self.options.clone(),
            _marker: PhantomData,
        })
    }

    /// The node as it takes batches and emits single items, with this spec's
    /// name, thread setters and options, or why it cannot
    /// ([`NodeSpec::batch_forms`]). In epoch mode a batch is one tagged
    /// input, so the node may emit up to `most` outputs for one.
    pub(crate) fn unbatching(&self, most: u64) -> std::result::Result<NodeSpec<Batch<In>, Out, E>, &'static str> {
        let (_, stage) = self.batch_forms()?;
        let mut options = self.options.clone();
        options.fanout = most.max(1);
        Ok(NodeSpec {
            name: self.name.clone(),
            stage: Arc::clone(stage),
            batched: None,
            output_acquire_builder: None,
            is_anchor: self.is_anchor,
            thread_hints: self.thread_hints.clone(),
            options,
            _marker: PhantomData,
        })
    }

    /// The same spec again, sharing the stage: a described pipeline adds a
    /// stage to each of the graphs it may start, and starts one.
    pub(crate) fn duplicate(&self) -> Self {
        NodeSpec {
            name: self.name.clone(),
            stage: Arc::clone(&self.stage),
            batched: self.batched.clone(),
            output_acquire_builder: self.output_acquire_builder.clone(),
            is_anchor: self.is_anchor,
            thread_hints: self.thread_hints.clone(),
            options: self.options.clone(),
            _marker: PhantomData,
        }
    }

    /// Whether the stage works by whole epochs (an `ordered_node`, an epoch
    /// join): what it does depends on where one epoch ends and the next
    /// begins.
    pub(crate) fn works_by_epochs(&self) -> bool {
        self.stage.epoch_hook().is_some()
    }

    /// Renames the node. The name shows in telemetry and errors, and is part
    /// of a [`Profile`]'s fingerprint of its graph.
    pub fn named(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Gives the node a free list of output buffers, so that it does not
    /// allocate one per item. The node's output type must be `BufferLease<T>`.
    /// `ctx.acquire_output()` then takes a buffer from the list, or calls
    /// `factory` when the list is empty, and the buffer returns to the list
    /// when the lease is dropped downstream (see [`BufferLease`]). The list is
    /// shared by the node's workers, has no bound and never waits.
    pub fn with_reusable_output<T, Factory>(mut self, factory: Factory) -> Self
    where
        Out: BufferLeaseOutput<T>,
        T: Recycle + Send + 'static,
        Factory: Fn() -> T + Send + Sync + 'static,
    {
        self.output_acquire_builder = Some(reusable_output_acquire_builder(factory));
        self
    }

    /// Makes the node scalable under `policy` instead of the default
    /// [`NodeScalePolicy`]. Thread counts given with `scalable_threads`,
    /// `max_threads` or `initial_threads` replace the policy's, whichever is
    /// called first, and `fixed_threads` overrides the policy altogether.
    pub fn with_scale_policy(mut self, policy: NodeScalePolicy) -> Self {
        self.thread_hints.scale_policy = Some(policy);
        self
    }

    /// Makes the node scalable: it starts with `initial_threads` workers, and
    /// the scaler may then run it on anything from 1 to `max_threads`. The
    /// first number is where the node starts, not a minimum. 0 for
    /// `max_threads` means the machine's available parallelism; 0 for
    /// `initial_threads` means half of the maximum, rounded up; an initial
    /// count above the maximum is lowered to it.
    ///
    /// Anchor scaling (the default) grows the node while its backlog is above
    /// the policy's `target_queue_seconds` or its input link is growing, and
    /// shrinks it when it is under-used. Flow scaling sizes it from its
    /// measured cost, within the same maximum. In fixed mode it runs
    /// `initial_threads` workers throughout.
    ///
    /// A node with no thread setter at all is not scalable in this sense: it
    /// is an implicit support node
    /// ([`NodeThreadPolicyKind::ImplicitSupport`]).
    pub fn scalable_threads(mut self, initial_threads: usize, max_threads: usize) -> Self {
        self.thread_hints.initial_threads = Some(initial_threads);
        self.thread_hints.max_threads = Some(max_threads);
        self
    }

    /// Makes the node scalable with at most `max_threads` workers (0 means the
    /// machine's available parallelism).
    ///
    /// It sets only the maximum. The starting count stays the policy's
    /// `initial_threads`, by default half the machine's available parallelism
    /// rounded up, lowered to the maximum if it is above it. So
    /// `.max_threads(4)` on a 16-core machine starts with 4 workers, not 1;
    /// `scalable_threads(1, 4)` starts with one. In fixed mode the node runs
    /// that starting count throughout.
    ///
    /// Without this or another thread setter the node is an implicit support
    /// node ([`NodeThreadPolicyKind::ImplicitSupport`]), whose only maximum is
    /// the pipeline's worker cap.
    pub fn max_threads(mut self, max_threads: usize) -> Self {
        self.thread_hints.max_threads = Some(max_threads);
        self
    }

    /// Makes the node scalable, starting with `initial_threads` workers (0
    /// means half of the maximum, rounded up).
    ///
    /// It sets only the starting count. The maximum stays the policy's
    /// `max_threads`, by default the machine's available parallelism, and a
    /// starting count above it is lowered to it. In fixed mode the node runs
    /// the starting count throughout.
    ///
    /// Without this or another thread setter the node is an implicit support
    /// node ([`NodeThreadPolicyKind::ImplicitSupport`]), which starts with one
    /// worker.
    pub fn initial_threads(mut self, initial_threads: usize) -> Self {
        self.thread_hints.initial_threads = Some(initial_threads);
        self
    }

    /// Runs the node on exactly `fixed_threads` workers for the whole run. No
    /// scaler changes the count (only run-time limits set through the
    /// `control` feature can), and this setter wins over every other thread
    /// setter on the same spec, in whatever order they are called.
    /// `fixed_threads(1)` is the way to keep a node from running on two
    /// threads at once. 0 makes [`Pipefitter::start`] fail with
    /// [`PipefitterError::InvalidThreadCount`].
    ///
    /// Without this or another thread setter the node is an implicit support
    /// node ([`NodeThreadPolicyKind::ImplicitSupport`]), which is not fixed:
    /// outside fixed mode the scaler may give it more than its one starting
    /// worker.
    pub fn fixed_threads(mut self, fixed_threads: usize) -> Self {
        self.thread_hints.fixed_threads = Some(fixed_threads);
        self
    }

    /// Pins every worker thread that runs this node to these CPU ids (Linux,
    /// `sched_setaffinity`; a no-op on other systems). Workers are pooled, so
    /// a worker pins itself each time it is assigned to this node and clears
    /// the pin when it moves to a node without affinity.
    pub fn core_affinity(mut self, cpus: impl IntoIterator<Item = usize>) -> Self {
        let cpus: Vec<usize> = cpus.into_iter().collect();
        self.options.core_affinity = if cpus.is_empty() {
            None
        } else {
            Some(cpus.into())
        };
        self
    }

    /// Epoch mode: the most outputs one tagged input may emit (default 1).
    /// The k-th output of an input with seq `s` gets seq `s * n + k` (then
    /// folded with the producer index when the input link is a join).
    pub fn max_outputs_per_item(mut self, n: u64) -> Self {
        self.options.fanout = n.max(1);
        self
    }

    /// Epoch mode, ordered nodes: items within an epoch may be applied in
    /// arrival order (epochs are still applied in increasing order).
    ///
    /// Epoch mode, keyed nodes: the node's results do not depend on the
    /// order a key's items arrive in, so it may be fed by several workers.
    pub fn commutative(mut self) -> Self {
        self.options.commutative = true;
        self
    }

    /// Declares that working on one item needs `bytes` of `budget` (a
    /// reservation the node makes, for example). The pipeline refuses to
    /// start if the budget, or one above it, is smaller than that.
    pub fn requires(mut self, budget: &Budget, bytes: u64) -> Self {
        self.options.requires.push((budget.clone(), bytes));
        self
    }

    /// What to do when `process` returns an error (feature `error-policy`):
    /// stop the pipeline (the default), skip the item, or skip it and report
    /// the error on [`Pipefitter::errors`].
    #[cfg(feature = "error-policy")]
    pub fn on_error(mut self, policy: error_policy::OnError) -> Self {
        self.options.on_error = policy;
        self
    }

    /// With `on_error(Skip | Report)`: the error after the first `limit`
    /// skipped ones stops the pipeline (feature `error-policy`).
    #[cfg(feature = "error-policy")]
    pub fn error_limit(mut self, limit: u64) -> Self {
        self.options.error_limit = Some(limit);
        self
    }
}

/// A node with state per key, fed by a partitioned link: its input link
/// routes every item with the same key to the same worker. See
/// [`KeyedNode`]. The node must be the only reader of its input link.
pub fn keyed_node<N>(name: impl Into<String>, node: N) -> NodeSpec<N::Input, N::Output, N::Error>
where
    N: KeyedNode,
{
    let node = Arc::new(node);
    let options = NodeOptions {
        partition: Some(PartitionFn(keyed::key_hash_fn(&node))),
        ..NodeOptions::default()
    };
    NodeSpec {
        name: name.into(),
        stage: Arc::new(keyed::KeyedAdapter {
            node,
            stats: Arc::new(keyed::KeyStats::default()),
        }),
        output_acquire_builder: None,
        batched: None,
        is_anchor: false,
        thread_hints: ThreadPolicyHints::default(),
        options,
        _marker: PhantomData,
    }
}

/// Marks an output type that is a `BufferLease<T>`. It is the bound that ties
/// a node's output type to the buffer type its `with_reusable_output` factory
/// makes. [`BufferLease`] is its only implementation, and it is not meant to
/// be implemented elsewhere.
pub trait BufferLeaseOutput<T> {}

impl<T> BufferLeaseOutput<T> for BufferLease<T> where T: Recycle + Send + 'static {}

/// Anything `add_node` accepts as a node: a [`NodeSpec`] (which converts to
/// itself), any [`Node`] value (named after its type, without the module
/// path), and the [`InlineNodeBuilder`] that [`inline_node`] returns. `E` is
/// the pipeline's error type.
pub trait IntoNodeSpec<E>
where
    E: Debug + Display + Send + 'static,
{
    /// The items the resulting node takes: the type of the link it reads.
    type Input: Send + 'static;
    /// The items the resulting node emits: the type of the link it writes.
    type Output: Send + 'static;

    /// Converts into a [`NodeSpec`] with no thread setter and default options.
    /// Call it to reach the `NodeSpec` setters that the value does not offer
    /// itself, as in `inline_node(..).into_node_spec().core_affinity([0])`.
    fn into_node_spec(self) -> NodeSpec<Self::Input, Self::Output, E>;
}

impl<In, Out, E> IntoNodeSpec<E> for NodeSpec<In, Out, E>
where
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    type Input = In;
    type Output = Out;

    fn into_node_spec(self) -> NodeSpec<In, Out, E> {
        self
    }
}

impl<S> IntoNodeSpec<S::Error> for S
where
    S: Node,
{
    type Input = S::Input;
    type Output = S::Output;

    fn into_node_spec(self) -> NodeSpec<S::Input, S::Output, S::Error> {
        node(default_node_name::<S>(), self)
    }
}

/// Lets a [`Node`] be given reusable outputs without naming it first.
/// Implemented for every `Node`.
pub trait NodeExt: Node + Sized {
    /// `self.with_reusable_output(factory)` is `node(name,
    /// self).with_reusable_output(factory)` with the node named after its
    /// type. See [`NodeSpec::with_reusable_output`].
    fn with_reusable_output<T, Factory>(
        self,
        factory: Factory,
    ) -> NodeSpec<Self::Input, Self::Output, Self::Error>
    where
        Self::Output: BufferLeaseOutput<T>,
        T: Recycle + Send + 'static,
        Factory: Fn() -> T + Send + Sync + 'static,
    {
        node(default_node_name::<Self>(), self).with_reusable_output(factory)
    }
}

impl<S> NodeExt for S where S: Node {}

/// Gives a [`Node`] a name and makes its [`NodeSpec`]: the usual way to put a
/// hand-written node in a graph.
///
/// Each worker of the node has its own state, made by [`Node::init`], and that
/// state ends with its worker ([`Node::cleanup`]). The name shows in telemetry
/// and errors. The spec has no thread setter yet, which makes it an implicit
/// support node ([`NodeThreadPolicyKind::ImplicitSupport`]); chain
/// `.scalable_threads(..)`, `.fixed_threads(..)` or another setter to choose
/// otherwise.
///
/// The other constructors change what happens to state:
/// [`node_with_state_merge`] keeps the state of a worker retired by scaling,
/// [`ordered_node`] has one state shared by all workers, and [`keyed_node`]
/// has a state per key. [`inline_node`] builds a node from closures.
pub fn node<S>(name: impl Into<String>, stage_impl: S) -> NodeSpec<S::Input, S::Output, S::Error>
where
    S: Node,
{
    NodeSpec {
        name: name.into(),
        stage: Arc::new(NodeAdapter { stage: stage_impl }),
        output_acquire_builder: None,
        batched: None,
        is_anchor: false,
        thread_hints: ThreadPolicyHints::default(),
        options: NodeOptions::default(),
        _marker: PhantomData,
    }
}

/// Epoch mode: a stateful node with one state shared by all its workers.
/// Workers only buffer tagged items; once an epoch is complete on the input,
/// its items are applied in `(seq, producer)` order, epochs in increasing
/// order (`.commutative()` relaxes the order within an epoch). Untagged items
/// are applied on arrival. With `return_state`, `join()` returns the one state.
pub fn ordered_node<S>(name: impl Into<String>, stage_impl: S) -> NodeSpec<S::Input, S::Output, S::Error>
where
    S: Node,
{
    let name = name.into();
    NodeSpec {
        stage: Arc::new(epoch::OrderedAdapter {
            core: Arc::new(epoch::OrderedNode::new(name.clone(), stage_impl)),
        }),
        name,
        output_acquire_builder: None,
        batched: None,
        is_anchor: false,
        thread_hints: ThreadPolicyHints::default(),
        options: NodeOptions::default(),
        _marker: PhantomData,
    }
}

/// Epoch mode: a same-type join. Put it after a join link (`[a, b] -> j`).
/// It releases epoch k once every producer closed k, sorted by
/// `(seq, producer index)`, renumbered `seq = 0..n`, epochs in order.
/// Sorting by seq first keeps the order independent of fork routing.
/// Untagged items pass straight through.
pub fn epoch_join<T, E>(name: impl Into<String>) -> NodeSpec<T, T, E>
where
    T: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    epoch_join_impl(name.into(), false)
}

/// Like [`epoch_join`], but sorted by `(producer index, seq)`: all items of
/// input 0, then input 1, ... Use it when the inputs are different streams,
/// not branches of a work-sharing fork.
pub fn epoch_join_by_input<T, E>(name: impl Into<String>) -> NodeSpec<T, T, E>
where
    T: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    epoch_join_impl(name.into(), true)
}

fn epoch_join_impl<T, E>(name: String, by_input: bool) -> NodeSpec<T, T, E>
where
    T: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    NodeSpec {
        stage: Arc::new(epoch::EpochJoinAdapter {
            core: Arc::new(epoch::EpochJoinNode::<T, E>::new(name.clone(), by_input)),
        }),
        name,
        output_acquire_builder: None,
        batched: None,
        is_anchor: false,
        thread_hints: ThreadPolicyHints::default(),
        options: NodeOptions::default(),
        _marker: PhantomData,
    }
}

/// Like [`node`], with a function that folds one worker's state into
/// another's, for states that can be added up: counters, histograms, sets.
///
/// When scaling retires a worker of this node, the worker's state is not
/// passed to [`Node::cleanup`]. It is handed to a worker that stays, which
/// calls `merge(into, from)` on its own thread between two items, with its own
/// state as `into`. With plain [`node`] a retired worker's state goes to
/// `cleanup` and is gone.
///
/// `finish_with_merged_state` and [`PipefitterWithState::join_merged`] need the
/// last node of the graph to be built this way: `join_merged` uses the same
/// function to fold the states of the workers that remained into one.
///
/// Which state is merged into which is up to the scaler, so write a merge
/// whose result does not depend on it. An `Err` from `merge` stops the
/// pipeline with [`PipefitterError::UserMerge`]. At a graceful end, each remaining
/// worker's state still goes to `cleanup` unless the graph returns it; after
/// an abort or a failure neither `merge` nor `cleanup` is called.
pub fn node_with_state_merge<S, Merge>(
    name: impl Into<String>,
    stage_impl: S,
    merge: Merge,
) -> NodeSpec<S::Input, S::Output, S::Error>
where
    S: Node,
    Merge: Fn(&mut S::State, S::State) -> std::result::Result<(), S::Error>
        + Send
        + Sync
        + 'static,
{
    NodeSpec {
        name: name.into(),
        stage: Arc::new(MergeNodeAdapter {
            stage: stage_impl,
            merge,
        }),
        output_acquire_builder: None,
        batched: None,
        is_anchor: false,
        thread_hints: ThreadPolicyHints::default(),
        options: NodeOptions::default(),
        _marker: PhantomData,
    }
}

/// Marks a node as an anchor for anchor scaling (the default scaler): a known
/// bottleneck that the nodes around it are scaled to keep fed. It takes
/// anything `add_node` takes and returns a [`NodeSpec`], so setters can
/// follow: `anchor(node("resize", Resize)).scalable_threads(1, 16)`.
///
/// Under anchor scaling the marker does this:
///
/// - the node is scalable even with no thread setter, under the default
///   [`NodeScalePolicy`] (it starts with half the machine's available
///   parallelism and may use all of it);
/// - when the anchor is busy and its input queue runs dry, a node that writes
///   to its input link is given a worker (nodes with `fixed_threads`
///   excepted);
/// - when the pipeline is at its worker cap and a support node needs a worker,
///   one is taken from an anchor that has more than one;
/// - the node is listed in [`PipefitterSnapshot::anchors`].
///
/// Under flow scaling the marker changes nothing about scaling: a bare anchor
/// is sized like any other node. In fixed mode a bare anchor runs the default
/// policy's starting count (half the available parallelism, rounded up), not
/// one worker.
pub fn anchor<S, E>(node_like: S) -> NodeSpec<S::Input, S::Output, E>
where
    S: IntoNodeSpec<E>,
    E: Debug + Display + Send + 'static,
{
    let mut spec = node_like.into_node_spec();
    spec.is_anchor = true;
    spec
}

fn default_node_name<S>() -> String {
    without_paths(std::any::type_name::<S>())
}

/// A type's name with every path in it cut to its last part, those of its
/// parameters too: `app::Decode<alloc::vec::Vec<u8>>` is `Decode<Vec<u8>>`.
fn without_paths(type_name: &str) -> String {
    let mut name = String::with_capacity(type_name.len());
    // Where the path being read starts in `name`.
    let mut path = 0;
    let mut rest = type_name;
    while let Some(next) = rest.chars().next() {
        if let Some(after) = rest.strip_prefix("::") {
            name.truncate(path);
            rest = after;
            continue;
        }
        name.push(next);
        if !(next.is_alphanumeric() || matches!(next, '_' | '{' | '}' | '#')) {
            path = name.len();
        }
        rest = &rest[next.len_utf8()..];
    }
    name
}

/// A node made from closures by [`inline_node`], before it becomes a
/// [`NodeSpec`]. Pass it to `add_node` as it is, add a cleanup with
/// [`InlineNodeBuilder::with_cleanup`], or call a thread setter or
/// `into_node_spec()` to get a `NodeSpec`. The setters here are shortcuts that
/// return a `NodeSpec`, so `with_cleanup` has to come before them.
pub struct InlineNodeBuilder<Init, Process, Cleanup, State, In, Out, E>
where
    Init: Fn() -> std::result::Result<State, E> + Send + Sync + 'static,
    Process: Fn(&mut State, In, &mut NodeContext<Out, E>) -> std::result::Result<(), E>
        + Send
        + Sync
        + 'static,
    Cleanup: Fn(State) -> std::result::Result<(), E> + Send + Sync + 'static,
    State: Send + 'static,
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    name: String,
    init: Init,
    process: Process,
    cleanup: Cleanup,
    _marker: PhantomData<fn(State, In, Out, E)>,
}

impl<Init, Process, Cleanup, State, In, Out, E>
    InlineNodeBuilder<Init, Process, Cleanup, State, In, Out, E>
where
    Init: Fn() -> std::result::Result<State, E> + Send + Sync + 'static,
    Process: Fn(&mut State, In, &mut NodeContext<Out, E>) -> std::result::Result<(), E>
        + Send
        + Sync
        + 'static,
    Cleanup: Fn(State) -> std::result::Result<(), E> + Send + Sync + 'static,
    State: Send + 'static,
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    /// Sets the closure that does the job of [`Node::cleanup`]: it takes a
    /// worker's state when the worker leaves the node gracefully, under the
    /// same rules (not after an abort or a failure, and not for a state that
    /// is merged or returned). Without it, the state is dropped. It returns
    /// the builder, so call it before any thread setter.
    pub fn with_cleanup<NextCleanup>(
        self,
        cleanup: NextCleanup,
    ) -> InlineNodeBuilder<Init, Process, NextCleanup, State, In, Out, E>
    where
        NextCleanup: Fn(State) -> std::result::Result<(), E> + Send + Sync + 'static,
    {
        InlineNodeBuilder {
            name: self.name,
            init: self.init,
            process: self.process,
            cleanup,
            _marker: PhantomData,
        }
    }

    /// Shortcut for `.into_node_spec().with_reusable_output(factory)`. See
    /// [`NodeSpec::with_reusable_output`].
    pub fn with_reusable_output<T, Factory>(self, factory: Factory) -> NodeSpec<In, Out, E>
    where
        Out: BufferLeaseOutput<T>,
        T: Recycle + Send + 'static,
        Factory: Fn() -> T + Send + Sync + 'static,
    {
        self.into_node_spec().with_reusable_output(factory)
    }

    /// Shortcut for `.into_node_spec().scalable_threads(initial, max)`.
    pub fn scalable_threads(self, initial_threads: usize, max_threads: usize) -> NodeSpec<In, Out, E> {
        self.into_node_spec().scalable_threads(initial_threads, max_threads)
    }

    /// Shortcut for `.into_node_spec().fixed_threads(n)`.
    pub fn fixed_threads(self, fixed_threads: usize) -> NodeSpec<In, Out, E> {
        self.into_node_spec().fixed_threads(fixed_threads)
    }

    /// Shortcut for `.into_node_spec().max_threads(n)`.
    pub fn max_threads(self, max_threads: usize) -> NodeSpec<In, Out, E> {
        self.into_node_spec().max_threads(max_threads)
    }

    /// Shortcut for `.into_node_spec().requires(budget, bytes)`.
    pub fn requires(self, budget: &Budget, bytes: u64) -> NodeSpec<In, Out, E> {
        self.into_node_spec().requires(budget, bytes)
    }

    /// Shortcut for `.into_node_spec().on_error(policy)` (feature
    /// `error-policy`).
    #[cfg(feature = "error-policy")]
    pub fn on_error(self, policy: error_policy::OnError) -> NodeSpec<In, Out, E> {
        self.into_node_spec().on_error(policy)
    }
}

impl<Init, Process, Cleanup, State, In, Out, E> IntoNodeSpec<E>
    for InlineNodeBuilder<Init, Process, Cleanup, State, In, Out, E>
where
    Init: Fn() -> std::result::Result<State, E> + Send + Sync + 'static,
    Process: Fn(&mut State, In, &mut NodeContext<Out, E>) -> std::result::Result<(), E>
        + Send
        + Sync
        + 'static,
    Cleanup: Fn(State) -> std::result::Result<(), E> + Send + Sync + 'static,
    State: Send + 'static,
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    type Input = In;
    type Output = Out;

    fn into_node_spec(self) -> NodeSpec<In, Out, E> {
        node(
            self.name,
            InlineNode {
                init: self.init,
                process: self.process,
                cleanup: self.cleanup,
                _marker: PhantomData::<fn(State, In, Out, E)>,
            },
        )
    }
}

fn default_inline_cleanup<State, E>(_state: State) -> std::result::Result<(), E> {
    Ok(())
}

/// Makes a node from two closures instead of an `impl Node`.
///
/// - `init` makes one worker's state, as [`Node::init`] does: once per worker,
///   on the worker's thread.
/// - `process(&mut state, input, ctx)` handles one item, as [`Node::process`]
///   does, and emits outputs with `ctx.emit(..)`.
///
/// Both closures are shared by all the node's workers (hence `Fn + Send +
/// Sync`), so what a worker changes belongs in the state. A node with no state
/// returns `Ok(())` from `init` and takes `_: &mut ()`.
///
/// Write the types of the closure's parameters out, as in `|_: &mut (), x:
/// u64, ctx: &mut NodeContext<String, MyError>|`: they are what fixes the
/// node's input, output and error types.
///
/// The result is an [`InlineNodeBuilder`]. `add_node` takes it directly;
/// `.with_cleanup(..)` adds a cleanup; a thread setter such as
/// `.scalable_threads(1, 4)`, or `.into_node_spec()`, turns it into a
/// [`NodeSpec`].
pub fn inline_node<Init, Process, State, In, Out, E>(
    name: impl Into<String>,
    init: Init,
    process: Process,
) -> InlineNodeBuilder<Init, Process, fn(State) -> std::result::Result<(), E>, State, In, Out, E>
where
    Init: Fn() -> std::result::Result<State, E> + Send + Sync + 'static,
    Process: Fn(&mut State, In, &mut NodeContext<Out, E>) -> std::result::Result<(), E>
        + Send
        + Sync
        + 'static,
    State: Send + 'static,
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    InlineNodeBuilder {
        name: name.into(),
        init,
        process,
        cleanup: default_inline_cleanup::<State, E>,
        _marker: PhantomData,
    }
}

trait OutputAcquireBuilder {
    fn build(&self, runtime: LeaseRuntime) -> DynAcquire;
}

fn reusable_output_acquire_builder<T, Factory>(
    factory: Factory,
) -> Arc<dyn OutputAcquireBuilder + Send + Sync>
where
    T: Recycle + Send + 'static,
    Factory: Fn() -> T + Send + Sync + 'static,
{
    Arc::new(RecycleAcquireBuilder {
        factory: Arc::new(factory),
        _marker: PhantomData::<fn() -> T>,
    })
}

struct RecycleAcquireBuilder<T>
where
    T: Recycle + Send + 'static,
{
    factory: Arc<dyn Fn() -> T + Send + Sync>,
    _marker: PhantomData<fn() -> T>,
}

impl<T> OutputAcquireBuilder for RecycleAcquireBuilder<T>
where
    T: Recycle + Send + 'static,
{
    fn build(&self, runtime: LeaseRuntime) -> DynAcquire {
        let (recycle_sender, recycle_receiver) = channel::unbounded::<T>();
        let factory = Arc::clone(&self.factory);
        let acquire: Arc<AcquireFn<BufferLease<T>>> = Arc::new(move || {
            let value = match recycle_receiver.try_recv() {
                Ok(value) => value,
                Err(_) => factory(),
            };
            BufferLease::new(value, recycle_sender.clone(), runtime.clone())
        });
        Arc::new(acquire)
    }
}

#[derive(Debug)]
enum NodeFailure<E> {
    Init(E),
    /// The error and the epoch of the item (in epoch mode).
    Process(E, #[cfg_attr(not(feature = "error-policy"), allow(dead_code))] Option<u64>),
    Cleanup(E),
    Merge(E),
    Internal(String),
    Panic {
        message: String,
        epoch: Option<u64>,
    },
    Epoch {
        epoch: Option<u64>,
        message: String,
    },
}

enum InternalFailure {
    Internal { message: String },
    Telemetry { message: String },
    External { node: String, error: BoxedAny },
    ExternalPanic { node: String, message: String },
    ExternalStuck { node: String, message: String },
    /// A failure in code run outside the worker loop (epoch hooks); `failure`
    /// is a boxed `NodeFailure<E>`.
    Node { node: String, failure: BoxedAny },
}

impl InternalFailure {
    fn internal(message: impl Into<String>) -> Self {
        InternalFailure::Internal {
            message: message.into(),
        }
    }

    fn telemetry(message: impl Into<String>) -> Self {
        InternalFailure::Telemetry {
            message: message.into(),
        }
    }

    fn external<E>(node: String, error: E) -> Self
    where
        E: Debug + Display + Send + 'static,
    {
        InternalFailure::External {
            node,
            error: Box::new(error),
        }
    }
}

struct UntypedExternalNode {
    name: String,
    is_input_stage: bool,
    live: ExternalLive,
    input: LinkReceiver,
    input_stats: LinkCounters,
    output: LinkSender,
    output_stats: LinkCounters,
    shutdown: Arc<AtomicBool>,
    abort: Arc<AtomicBool>,
    internal_failure: channel::Sender<InternalFailure>,
    output_acquire: Option<DynAcquire>,
    busy: Arc<AtomicUsize>,
}

impl UntypedExternalNode {
    fn into_typed<In, Out, E>(self) -> ExternalNode<In, Out, E>
    where
        In: Send + 'static,
        Out: Send + 'static,
        E: Debug + Display + Send + 'static,
    {
        let output_acquire = self.output_acquire.map(|acquire| Arc::downcast::<Arc<AcquireFn<Out>>>(acquire)
                    .unwrap_or_else(|_| panic!("external node output factory type mismatch"))
                    .as_ref()
                    .clone());
        ExternalNode {
            name: self.name,
            is_input_stage: self.is_input_stage,
            live: self.live,
            input: self.input,
            input_stats: self.input_stats,
            output: self.output,
            output_stats: self.output_stats,
            shutdown: self.shutdown,
            abort: self.abort,
            internal_failure: self.internal_failure,
            output_acquire,
            busy: self.busy,
            _marker: PhantomData,
        }
    }
}

/// Settings for a flowline link (feature `flowline`): a link that uses a queue
/// from the `flowline` crate in place of a channel. Pass it to
/// `PipelineGraphBuilder::flowline_link`. The fields are handed to that crate as
/// they are. The default is water marks of 16 and 64.
#[cfg(feature = "flowline")]
#[derive(Debug, Clone)]
pub struct FlowlineLinkConfig {
    /// A worker fetches more items for itself when it holds fewer than this
    /// many. It must be below `water_high`. Otherwise the flowline refuses to
    /// make a reader for the link, and [`Pipefitter::start`] panics or fails with
    /// [`PipefitterError::Internal`].
    pub water_low: NonZeroUsize,
    /// The most items a worker holds. What a busy worker holds is taken over
    /// by one that finds nothing else to do.
    pub water_high: NonZeroUsize,
}

#[cfg(feature = "flowline")]
impl FlowlineLinkConfig {
    /// A config with these two values, in the order of the fields. It does
    /// not check that `water_low` is below `water_high`.
    pub fn new(water_low: NonZeroUsize, water_high: NonZeroUsize) -> Self {
        Self {
            water_low,
            water_high,
        }
    }
}

#[cfg(feature = "flowline")]
impl Default for FlowlineLinkConfig {
    fn default() -> Self {
        Self {
            water_low: NonZeroUsize::new(16).unwrap(),
            water_high: NonZeroUsize::new(64).unwrap(),
        }
    }
}

enum RecvPoll {
    Item(Message),
    Timeout,
    Disconnected,
}

enum LinkRecvError {
    Timeout,
    Closed,
}

enum LinkTryRecvError {
    Empty,
    Closed,
}

#[derive(Clone)]
struct LinkSender {
    inner: LinkSenderInner,
}

#[derive(Clone)]
enum LinkSenderInner {
    Standard(channel::Sender<Message>),
    /// A bounded link: sends block while full and give up on abort.
    Bounded {
        sender: channel::Sender<Message>,
        cancel: Arc<AtomicBool>,
    },
    /// A link with weights, a byte bound, a budget or keyed routing.
    Special(Arc<SpecialSender>),
    #[cfg(feature = "flowline")]
    Flowline {
        tx: flowline::FlowlineTx<Message>,
        /// Closes the link once every sender's copy and the supervisor's
        /// are gone.
        _lease: Arc<FlowlineLease>,
    },
}

/// Closes a flowline link when the last copy is dropped, as a channel closes
/// when its last sender is. The flowline crate has no such rule: its shutdown
/// refuses sends at once, so it must not come before the last writer has
/// finished. What is in the link then is still handed to its readers.
#[cfg(feature = "flowline")]
struct FlowlineLease(Arc<flowline::Flowline<Message>>);

#[cfg(feature = "flowline")]
impl Drop for FlowlineLease {
    fn drop(&mut self) {
        self.0.graceful_shutdown();
    }
}

struct SpecialSender {
    policy: Option<Arc<weight::LinkPolicy>>,
    router: Option<Arc<keyed::RouterLease>>,
    sender: Option<channel::Sender<Message>>,
}

impl SpecialSender {
    #[cold]
    #[inline(never)]
    fn send(&self, message: Message) -> std::result::Result<(), ()> {
        // The key is read before the item is put in its envelope.
        let partition = self.router.as_ref().map(|router| router.0.partition(&message));
        let message = match &self.policy {
            Some(policy) => policy.seal(message)?,
            None => message,
        };
        self.deliver(partition, message).map_err(drop)
    }

    /// Hands over a sealed item; gives it back, as it was before, if the link
    /// has closed.
    fn deliver(&self, partition: Option<u64>, message: Message) -> std::result::Result<(), Message> {
        let delivered = match (&self.router, partition) {
            (Some(router), Some(partition)) => router.0.deliver(partition, message),
            _ => match &self.sender {
                Some(sender) => sender.send_or_return(message),
                None => Err(message),
            },
        };
        delivered.map_err(|message| match &self.policy {
            Some(policy) => policy.unseal(message),
            None => message,
        })
    }

    fn send_until(
        &self,
        message: Message,
        deadline: Instant,
    ) -> std::result::Result<(), channel::SendDeadlineError<Message>> {
        use channel::SendDeadlineError as Fail;
        let partition = self.router.as_ref().map(|router| router.0.partition(&message));
        let message = match &self.policy {
            Some(policy) => match policy.seal_until(message, deadline) {
                Ok(message) => message,
                Err((message, true)) => return Err(Fail::Full(message)),
                Err((message, false)) => return Err(Fail::Closed(message)),
            },
            None => message,
        };
        // Admitted: the queues behind the gate are unbounded, so delivery
        // does not wait. It fails only when the link has closed meanwhile.
        self.deliver(partition, message).map_err(Fail::Closed)
    }
}

impl LinkSender {
    /// The policy of a link that charges a budget for what it carries.
    fn charged_policy(&self) -> Option<Arc<weight::LinkPolicy>> {
        match &self.inner {
            LinkSenderInner::Special(special) => special
                .policy
                .as_ref()
                .filter(|policy| policy.charges())
                .cloned(),
            _ => None,
        }
    }

    /// Whether a send can be held up by a full link.
    fn can_block(&self) -> bool {
        match &self.inner {
            LinkSenderInner::Standard(_) => false,
            LinkSenderInner::Special(special) => special
                .policy
                .as_ref()
                .is_some_and(|policy| policy.can_block()),
            _ => true,
        }
    }

    #[inline]
    fn send(&self, message: Message) -> std::result::Result<(), ()> {
        match &self.inner {
            LinkSenderInner::Standard(sender) => sender.send(message).map_err(|_| ()),
            LinkSenderInner::Bounded { sender, cancel } => sender
                .send_cancellable(message, cancel, BOUNDED_SEND_POLL)
                .map_err(|_| ()),
            LinkSenderInner::Special(special) => special.send(message),
            #[cfg(feature = "flowline")]
            LinkSenderInner::Flowline { tx, .. } => tx.send(message).map_err(|_| ()),
        }
    }

    /// A send that gives the message back if the link has no room by
    /// `deadline` (a deadline already past: one try). Unbounded links never
    /// refuse for lack of room.
    fn send_until(
        &self,
        message: Message,
        deadline: Instant,
    ) -> std::result::Result<(), channel::SendDeadlineError<Message>> {
        match &self.inner {
            LinkSenderInner::Standard(sender) => sender.send_deadline(message, deadline),
            LinkSenderInner::Bounded { sender, .. } => sender.send_deadline(message, deadline),
            LinkSenderInner::Special(special) => special.send_until(message, deadline),
            #[cfg(feature = "flowline")]
            LinkSenderInner::Flowline { tx, .. } => tx.send(message).map_err(|error| {
                channel::SendDeadlineError::Closed(error.into_inner())
            }),
        }
    }

    fn is_closed(&self) -> bool {
        match &self.inner {
            LinkSenderInner::Standard(sender) => sender.is_closed(),
            LinkSenderInner::Bounded { sender, .. } => sender.is_closed(),
            LinkSenderInner::Special(special) => special
                .sender
                .as_ref()
                .is_some_and(|sender| special.router.is_none() && sender.is_closed()),
            #[cfg(feature = "flowline")]
            LinkSenderInner::Flowline { .. } => false,
        }
    }
}

#[cfg(feature = "flowline")]
struct FlowlineLinkReceiver {
    flowline: Arc<flowline::Flowline<Message>>,
    low: NonZeroUsize,
    high: NonZeroUsize,
    rx: Arc<flowline::FlowlineRx<Message>>,
    closed: Arc<AtomicBool>,
}

#[cfg(feature = "flowline")]
impl FlowlineLinkReceiver {
    fn new(flowline: Arc<flowline::Flowline<Message>>, low: NonZeroUsize, high: NonZeroUsize) -> Self {
        let rx = flowline
            .rx(low, high)
            .expect("flowline consumer handle unavailable");
        Self::with_rx(flowline, low, high, rx)
    }

    fn with_rx(
        flowline: Arc<flowline::Flowline<Message>>,
        low: NonZeroUsize,
        high: NonZeroUsize,
        rx: flowline::FlowlineRx<Message>,
    ) -> Self {
        Self {
            flowline,
            low,
            high,
            rx: Arc::new(rx),
            closed: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Another reader of the link. A flowline that is ending makes no new
    /// ones: the copy then shares this reader, and sees the end with it.
    fn fork(&self) -> Self {
        match self.flowline.rx(self.low, self.high) {
            Ok(rx) => Self::with_rx(Arc::clone(&self.flowline), self.low, self.high, rx),
            Err(_) => self.clone_shared(),
        }
    }

    fn clone_shared(&self) -> Self {
        Self {
            flowline: Arc::clone(&self.flowline),
            low: self.low,
            high: self.high,
            rx: Arc::clone(&self.rx),
            closed: Arc::clone(&self.closed),
        }
    }

    fn mark_closed(&self) {
        self.closed.store(true, Ordering::Release);
    }

    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    fn poll_try_get_one(&self) -> flowline::TryGetOne<Message> {
        let result = self.rx.try_get_one();
        if matches!(
            result,
            flowline::TryGetOne::NoMoreWork | flowline::TryGetOne::Cancelled
        ) {
            self.mark_closed();
        }
        result
    }
}

struct LinkReceiver {
    inner: LinkReceiverInner,
}

impl Clone for LinkReceiver {
    fn clone(&self) -> Self {
        match &self.inner {
            LinkReceiverInner::Standard(receiver) => LinkReceiver {
                inner: LinkReceiverInner::Standard(receiver.clone()),
            },
            LinkReceiverInner::Policy {
                receiver,
                policy,
                hold,
            } => LinkReceiver {
                inner: LinkReceiverInner::Policy {
                    receiver: receiver.clone(),
                    policy: Arc::clone(policy),
                    hold: *hold,
                },
            },
            #[cfg(feature = "flowline")]
            LinkReceiverInner::Flowline(input) => LinkReceiver {
                inner: LinkReceiverInner::Flowline(input.clone_shared()),
            },
        }
    }
}

enum LinkReceiverInner {
    Standard(channel::Receiver<Message>),
    /// A link that weighs or bounds what it carries. `hold`: an item's charge
    /// is kept for the receiving thread until the item has been processed.
    Policy {
        receiver: channel::Receiver<Message>,
        policy: Arc<weight::LinkPolicy>,
        hold: bool,
    },
    #[cfg(feature = "flowline")]
    Flowline(FlowlineLinkReceiver),
}

impl LinkReceiver {
    fn clone_for_external(&self) -> Self {
        match &self.inner {
            #[cfg(feature = "flowline")]
            LinkReceiverInner::Flowline(input) => LinkReceiver {
                inner: LinkReceiverInner::Flowline(input.fork()),
            },
            _ => self.clone(),
        }
    }

    /// The receiver of a worker: an item's charge is held until the worker
    /// has processed the item.
    fn holding(mut self) -> Self {
        if let LinkReceiverInner::Policy { hold, .. } = &mut self.inner {
            *hold = true;
        }
        self
    }

    #[inline]
    fn recv(&self) -> std::result::Result<Message, LinkRecvError> {
        match &self.inner {
            LinkReceiverInner::Standard(receiver) => {
                receiver.recv().map_err(|_| LinkRecvError::Closed)
            }
            LinkReceiverInner::Policy {
                receiver,
                policy,
                hold,
            } => receiver
                .recv()
                .map(|message| policy.open(message, *hold))
                .map_err(|_| LinkRecvError::Closed),
            #[cfg(feature = "flowline")]
            LinkReceiverInner::Flowline(input) => input.rx.get_one().map_err(|_| {
                input.mark_closed();
                LinkRecvError::Closed
            }),
        }
    }

    fn recv_timeout(&self, duration: Duration) -> std::result::Result<Message, LinkRecvError> {
        match &self.inner {
            LinkReceiverInner::Standard(receiver) => match receiver.recv_timeout(duration) {
                Ok(message) => Ok(message),
                Err(channel::RecvTimeoutError::Timeout) => Err(LinkRecvError::Timeout),
                Err(channel::RecvTimeoutError::Closed) => Err(LinkRecvError::Closed),
            },
            LinkReceiverInner::Policy {
                receiver,
                policy,
                hold,
            } => match receiver.recv_timeout(duration) {
                Ok(message) => Ok(policy.open(message, *hold)),
                Err(channel::RecvTimeoutError::Timeout) => Err(LinkRecvError::Timeout),
                Err(channel::RecvTimeoutError::Closed) => Err(LinkRecvError::Closed),
            },
            #[cfg(feature = "flowline")]
            LinkReceiverInner::Flowline(input) => {
                if input.is_closed() {
                    return Err(LinkRecvError::Closed);
                }
                input.rx.get_one_timeout(duration).map_err(|error| match error {
                    flowline::GetTimeoutError::Timeout => LinkRecvError::Timeout,
                    _ => {
                        input.mark_closed();
                        LinkRecvError::Closed
                    }
                })
            }
        }
    }

    #[inline]
    fn try_recv(&self) -> std::result::Result<Message, LinkTryRecvError> {
        match &self.inner {
            LinkReceiverInner::Standard(receiver) => match receiver.try_recv() {
                Ok(message) => Ok(message),
                Err(channel::TryRecvError::Empty) => Err(LinkTryRecvError::Empty),
                Err(channel::TryRecvError::Closed) => Err(LinkTryRecvError::Closed),
            },
            LinkReceiverInner::Policy {
                receiver,
                policy,
                hold,
            } => match receiver.try_recv() {
                Ok(message) => Ok(policy.open(message, *hold)),
                Err(channel::TryRecvError::Empty) => Err(LinkTryRecvError::Empty),
                Err(channel::TryRecvError::Closed) => Err(LinkTryRecvError::Closed),
            },
            #[cfg(feature = "flowline")]
            LinkReceiverInner::Flowline(input) => match input.poll_try_get_one() {
                flowline::TryGetOne::Item(item) => Ok(item),
                flowline::TryGetOne::Empty | flowline::TryGetOne::InShutdown => {
                    Err(LinkTryRecvError::Empty)
                }
                flowline::TryGetOne::NoMoreWork | flowline::TryGetOne::Cancelled => {
                    Err(LinkTryRecvError::Closed)
                }
            },
        }
    }

    fn recv_poll(&self, timeout: Duration) -> RecvPoll {
        match self.recv_timeout(timeout) {
            Ok(message) => RecvPoll::Item(message),
            Err(LinkRecvError::Timeout) => RecvPoll::Timeout,
            Err(LinkRecvError::Closed) => RecvPoll::Disconnected,
        }
    }

    /// Whether an item is waiting to be received right now.
    fn has_queued(&self) -> bool {
        match &self.inner {
            LinkReceiverInner::Standard(receiver)
            | LinkReceiverInner::Policy { receiver, .. } => !receiver.is_empty(),
            #[cfg(feature = "flowline")]
            LinkReceiverInner::Flowline(_) => false,
        }
    }

    fn is_terminated(&self) -> bool {
        match &self.inner {
            LinkReceiverInner::Standard(receiver)
            | LinkReceiverInner::Policy { receiver, .. } => receiver.is_terminated(),
            #[cfg(feature = "flowline")]
            LinkReceiverInner::Flowline(input) => input.is_closed(),
        }
    }

    /// Whether a reader of the pipeline's input that finds it empty is done
    /// once nothing more can come in. A flowline link says itself when nothing
    /// more can come from it, and finding it empty does not mean that: an
    /// item may be on its way inside it.
    fn ends_when_empty(&self) -> bool {
        match &self.inner {
            LinkReceiverInner::Standard(_) | LinkReceiverInner::Policy { .. } => true,
            #[cfg(feature = "flowline")]
            LinkReceiverInner::Flowline(_) => false,
        }
    }
}

const BOUNDED_SEND_POLL: Duration = Duration::from_millis(5);

enum LinkKind {
    Standard {
        sender: Option<channel::Sender<Message>>,
        receiver: channel::Receiver<Message>,
    },
    Bounded {
        sender: Option<channel::Sender<Message>>,
        receiver: channel::Receiver<Message>,
        cancel: Arc<AtomicBool>,
    },
    #[cfg(feature = "flowline")]
    Flowline {
        flowline: Arc<flowline::Flowline<Message>>,
        lease: Option<Arc<FlowlineLease>>,
        low: NonZeroUsize,
        high: NonZeroUsize,
    },
}

struct Link {
    stats: Arc<LinkStats>,
    /// The most items it holds, for a link bounded by items.
    capacity: Option<usize>,
    kind: LinkKind,
    policy: Option<Arc<weight::LinkPolicy>>,
    router: Option<Arc<keyed::Router>>,
    /// Closes the router once this and every sender's copy are gone.
    router_lease: Option<Arc<keyed::RouterLease>>,
}

impl Link {
    fn make_output(&self) -> LinkSender {
        if self.policy.is_some() || self.router.is_some() {
            let sender = match &self.kind {
                LinkKind::Standard { sender, .. } | LinkKind::Bounded { sender, .. } => {
                    sender.clone()
                }
                #[cfg(feature = "flowline")]
                LinkKind::Flowline { .. } => None,
            };
            return LinkSender {
                inner: LinkSenderInner::Special(Arc::new(SpecialSender {
                    policy: self.policy.clone(),
                    router: self.router_lease.clone(),
                    sender,
                })),
            };
        }
        match &self.kind {
            LinkKind::Standard { sender, .. } => LinkSender {
                inner: LinkSenderInner::Standard(
                    sender.as_ref().expect("standard sender exists").clone(),
                ),
            },
            LinkKind::Bounded { sender, cancel, .. } => LinkSender {
                inner: LinkSenderInner::Bounded {
                    sender: sender.as_ref().expect("bounded sender exists").clone(),
                    cancel: Arc::clone(cancel),
                },
            },
            #[cfg(feature = "flowline")]
            LinkKind::Flowline { flowline, lease, .. } => LinkSender {
                inner: LinkSenderInner::Flowline {
                    tx: flowline.tx().expect("flowline producer handle unavailable"),
                    _lease: Arc::clone(lease.as_ref().expect("flowline lease exists")),
                },
            },
        }
    }

    fn make_input(&self) -> LinkReceiver {
        match &self.kind {
            LinkKind::Standard { receiver, .. } | LinkKind::Bounded { receiver, .. } => {
                self.receiver_for(receiver.clone(), false)
            }
            #[cfg(feature = "flowline")]
            LinkKind::Flowline {
                flowline, low, high, ..
            } => LinkReceiver {
                inner: LinkReceiverInner::Flowline(FlowlineLinkReceiver::new(
                    Arc::clone(flowline),
                    *low,
                    *high,
                )),
            },
        }
    }

    fn receiver_for(&self, receiver: channel::Receiver<Message>, hold: bool) -> LinkReceiver {
        LinkReceiver {
            inner: match &self.policy {
                Some(policy) => LinkReceiverInner::Policy {
                    receiver,
                    policy: Arc::clone(policy),
                    hold,
                },
                None => LinkReceiverInner::Standard(receiver),
            },
        }
    }

    /// The input of one worker of the keyed node that reads this link.
    fn make_slot_input(&self, queue: channel::Receiver<Message>) -> LinkReceiver {
        self.receiver_for(queue, true)
    }

    fn queued_bytes(&self) -> (u64, u64) {
        self.policy
            .as_ref()
            .map(|policy| (policy.gate.bytes(), policy.gate.peak_bytes()))
            .unwrap_or((0, 0))
    }

    /// Whether the supervisor still holds a sender a new worker can clone.
    fn can_send(&self) -> bool {
        match &self.kind {
            LinkKind::Standard { sender, .. } | LinkKind::Bounded { sender, .. } => {
                sender.is_some()
            }
            #[cfg(feature = "flowline")]
            LinkKind::Flowline { lease, .. } => lease.is_some(),
        }
    }

    /// Lets the link end once its other senders are gone. The pipeline's
    /// input (`is_input`) takes nothing more from now on, whoever still
    /// holds a sender for it.
    fn close(&mut self, is_input: bool) {
        #[cfg(not(feature = "flowline"))]
        let _ = is_input;
        self.router_lease.take();
        match &mut self.kind {
            LinkKind::Standard { sender, .. } | LinkKind::Bounded { sender, .. } => {
                sender.take();
            }
            #[cfg(feature = "flowline")]
            LinkKind::Flowline { flowline, lease, .. } => {
                if is_input {
                    flowline.graceful_shutdown();
                }
                lease.take();
            }
        }
    }

    fn abort(&mut self) {
        self.router_lease.take();
        if let Some(router) = &self.router {
            router.close();
        }
        match &mut self.kind {
            LinkKind::Standard { sender, .. } | LinkKind::Bounded { sender, .. } => {
                sender.take();
            }
            #[cfg(feature = "flowline")]
            LinkKind::Flowline { flowline, lease, .. } => {
                flowline.cancel();
                lease.take();
            }
        }
    }

    fn queue_len(&self) -> Option<usize> {
        if let Some(router) = &self.router {
            return Some(router.queue_len());
        }
        match &self.kind {
            LinkKind::Standard { receiver, .. } | LinkKind::Bounded { receiver, .. } => {
                Some(receiver.len())
            }
            #[cfg(feature = "flowline")]
            LinkKind::Flowline { .. } => None,
        }
    }

    /// How near the link is to its bound, 1 at it; 0 without one.
    fn fill(&self, len: usize) -> f64 {
        match (&self.policy, self.capacity) {
            (Some(policy), _) => policy.gate.fill(),
            (None, Some(capacity)) => len as f64 / capacity.max(1) as f64,
            (None, None) => 0.0,
        }
    }
}

/// A counter on its own cache line, so the thread that owns it never contends
/// with (or false-shares against) any other thread's counter.
#[derive(Default)]
#[repr(align(128))]
struct CounterCell(AtomicU64);

/// What one thread's senders have put on a link. Both numbers are written by
/// that thread's endpoints only, so they share a cache line.
#[derive(Default)]
#[repr(align(128))]
struct ArrivalCell {
    count: AtomicU64,
    /// On the pipeline's input link: sends begun. Those not in `count` yet
    /// are in progress (see [`LinkCounters::begin_send`]).
    begun: AtomicU64,
}

/// The counters one thread's endpoints keep for a link.
struct EndpointCells {
    arrivals: ArrivalCell,
    drains: CounterCell,
    /// The thread that created the cells (see [`thread_key`]).
    owner: usize,
}

/// A value that differs between threads that are alive at the same time.
fn thread_key() -> usize {
    thread_local! {
        static KEY: u8 = const { 0 };
    }
    KEY.with(|key| key as *const u8 as usize)
}

/// A link's arrival and drain totals, kept as one set of cells per counting
/// thread. Counting an item touches only the endpoint's own cells; reading a
/// total sums them.
#[derive(Default)]
struct LinkStats {
    cells: Mutex<LinkCells>,
}

struct LinkCells {
    live: Vec<Arc<EndpointCells>>,
    /// Totals of the cells whose endpoints are gone.
    retired_arrivals: u64,
    retired_drains: u64,
    /// `live` is swept for dropped endpoints when it grows to this length.
    sweep_at: usize,
}

impl Default for LinkCells {
    fn default() -> Self {
        Self {
            live: Vec::new(),
            retired_arrivals: 0,
            retired_drains: 0,
            sweep_at: 64,
        }
    }
}

impl LinkCells {
    /// Folds the cells of dropped endpoints into the retired totals and
    /// returns the totals `(arrivals, drains)`.
    fn sweep(&mut self) -> (u64, u64) {
        let (mut retired_arrivals, mut retired_drains) =
            (self.retired_arrivals, self.retired_drains);
        let (mut arrivals, mut drains) = (0_u64, 0_u64);
        self.live.retain(|cells| {
            // Check for the endpoints first: once nobody else holds the cells,
            // the counts read afterwards are final.
            let endpoints_gone = Arc::strong_count(cells) == 1;
            let cell_arrivals = cells.arrivals.count.load(Ordering::Relaxed);
            let cell_drains = cells.drains.0.load(Ordering::Relaxed);
            if endpoints_gone {
                retired_arrivals += cell_arrivals;
                retired_drains += cell_drains;
            } else {
                arrivals += cell_arrivals;
                drains += cell_drains;
            }
            !endpoints_gone
        });
        self.retired_arrivals = retired_arrivals;
        self.retired_drains = retired_drains;
        (retired_arrivals + arrivals, retired_drains + drains)
    }
}

impl LinkStats {
    fn arrivals(&self) -> u64 {
        self.cells.lock().sweep().0
    }

    fn drains(&self) -> u64 {
        self.cells.lock().sweep().1
    }

    /// Whether some thread is between `begin_send` and the end of its send.
    /// Once `shutdown` was seen set, a `false` is final, and everything that
    /// was sent is in the queue.
    fn sends_in_progress(&self) -> bool {
        self.cells.lock().live.iter().any(|cells| {
            let begun = cells.arrivals.begun.load(Ordering::SeqCst);
            begun != cells.arrivals.count.load(Ordering::Acquire)
        })
    }

    fn counters(self: &Arc<Self>) -> LinkCounters {
        LinkCounters {
            shared: Arc::clone(self),
            cells: std::sync::OnceLock::new(),
            parent: None,
        }
    }

    fn new_cells(&self) -> Arc<EndpointCells> {
        let cells = Arc::new(EndpointCells {
            arrivals: ArrivalCell::default(),
            drains: CounterCell::default(),
            owner: thread_key(),
        });
        let mut registered = self.cells.lock();
        if registered.live.len() >= registered.sweep_at {
            registered.sweep();
            registered.sweep_at = (registered.live.len() * 2).max(64);
        }
        registered.live.push(Arc::clone(&cells));
        cells
    }
}

/// One endpoint's counters for a link.
///
/// The cells are chosen the first time the endpoint counts an item or is
/// cloned, not when it is created. A clone that first counts on the thread
/// whose cells its original uses shares those cells, so cloning an endpoint
/// and using the clone on the same thread allocates nothing. On any other
/// thread the clone gets its own cells, so endpoints on different threads
/// never write the same cache line.
struct LinkCounters {
    shared: Arc<LinkStats>,
    cells: std::sync::OnceLock<Arc<EndpointCells>>,
    /// The cells of the endpoint this one was cloned from, if it had any.
    parent: Option<Arc<EndpointCells>>,
}

impl Clone for LinkCounters {
    fn clone(&self) -> Self {
        Self {
            shared: Arc::clone(&self.shared),
            cells: std::sync::OnceLock::new(),
            // Settle this endpoint's cells now if it has none, so that every
            // clone made on this thread has cells to share even when the
            // original never counts anything itself.
            parent: Some(Arc::clone(self.chosen_cells())),
        }
    }
}

impl LinkCounters {
    #[inline]
    fn cells(&self) -> &EndpointCells {
        self.chosen_cells()
    }

    #[inline]
    fn chosen_cells(&self) -> &Arc<EndpointCells> {
        match self.cells.get() {
            Some(cells) => cells,
            None => self.choose_cells(),
        }
    }

    #[cold]
    fn choose_cells(&self) -> &Arc<EndpointCells> {
        self.cells.get_or_init(|| match &self.parent {
            Some(parent) if parent.owner == thread_key() => Arc::clone(parent),
            _ => self.shared.new_cells(),
        })
    }

    #[inline]
    fn arrival(&self) {
        self.cells().arrivals.count.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn drain(&self) {
        self.cells().drains.0.fetch_add(1, Ordering::Relaxed);
    }
}

impl LinkCounters {
    /// The start of a send into the pipeline, or `None` once it is shut down.
    ///
    /// A worker that finds the input empty after `shutdown()` may leave only
    /// when nobody can still put something there. The sender says that it is
    /// sending and then looks at the flag; the worker looks at the flag and
    /// then for senders. Whichever comes second sees the other.
    #[inline]
    fn begin_send(&self, shutdown: &AtomicBool) -> Option<Sending<'_>> {
        let sending = Sending(&self.cells().arrivals);
        sending.0.begun.fetch_add(1, Ordering::SeqCst);
        (!shutdown.load(Ordering::SeqCst)).then_some(sending)
    }

    /// Whether nothing more can come into the pipeline: it was shut down and
    /// every send that got in before has ended.
    fn input_over(&self, shutdown: &AtomicBool) -> bool {
        shutdown.load(Ordering::SeqCst) && !self.shared.sends_in_progress()
    }
}

/// A send into the pipeline in progress. Dropped without [`Sending::sent`] it
/// takes itself back: the send failed.
struct Sending<'a>(&'a ArrivalCell);

impl Sending<'_> {
    #[inline]
    fn sent(self) {
        self.0.count.fetch_add(1, Ordering::Release);
        std::mem::forget(self);
    }
}

impl Drop for Sending<'_> {
    fn drop(&mut self) {
        self.0.begun.fetch_sub(1, Ordering::Release);
    }
}

/// Settings for a weighted branch
/// ([`PipelineGraphBuilder::add_single_thread_weighted_branch`]).
///
/// The branch gives each of its two outputs a virtual capacity: the rate at
/// which that output's queue is drained (smoothed) times
/// `target_queue_seconds`, at least one item. An item goes to the output whose
/// queue is the smaller share of its capacity, and the two alternate when they
/// are level.
#[derive(Clone, Copy, Debug)]
pub struct SingleThreadWeightedBranchConfig {
    /// How many seconds of an output's drain rate count as a full queue.
    /// Default 4.0. It must be positive and finite, or [`Pipefitter::start`] fails
    /// with [`PipefitterError::InvalidWeightedBranchConfig`].
    pub target_queue_seconds: f64,
    /// The half-life of the smoothing applied to each output's drain rate and
    /// queue length. Default 1 s. It must be above zero, or [`Pipefitter::start`]
    /// fails with [`PipefitterError::InvalidWeightedBranchConfig`].
    pub ewma_half_life: Duration,
}

impl Default for SingleThreadWeightedBranchConfig {
    fn default() -> Self {
        Self {
            target_queue_seconds: 4.0,
            ewma_half_life: Duration::from_secs(1),
        }
    }
}

/// The two output links of a weighted branch, returned by
/// [`PipelineGraphBuilder::add_single_thread_weighted_branch`]. Attach one
/// alternative to each, for example an external GPU node to one and scalable
/// CPU workers to the other. The two are treated alike: only the names differ.
pub struct WeightedBranchLinks<T>
where
    T: Send + 'static,
{
    /// The branch's first output link.
    pub left: GraphLink<T>,
    /// The branch's second output link.
    pub right: GraphLink<T>,
}

/// A handle to one link of a graph being built. A link is a queue of items of
/// type `T` between nodes; the handle is `Copy`.
/// [`PipelineGraphBuilder::input`], [`PipelineGraphBuilder::link`] and
/// [`PipelineGraphBuilder::add_node`] return one.
///
/// Nodes that are given the same link as input share its items: each item goes
/// to one of them. Nodes that are given the same link as output all write into
/// it. The handle is only a typed index, so one used with a builder other than
/// the one that made it is not caught at compile time.
pub struct GraphLink<T>
where
    T: Send + 'static,
{
    index: usize,
    _marker: PhantomData<fn() -> T>,
}

impl<T> Clone for GraphLink<T>
where
    T: Send + 'static,
{
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for GraphLink<T> where T: Send + 'static {}

impl<T> GraphLink<T>
where
    T: Send + 'static,
{
    /// The link's number in its graph: 0 is the pipeline input, and the others
    /// are numbered in the order they were made. It is the index into
    /// [`PipefitterSnapshot::links`] and the `N` of the `linkN_` columns of the CSV
    /// telemetry log.
    pub fn index(self) -> usize {
        self.index
    }
}

/// A finished description of a pipeline, made by
/// [`PipelineGraphBuilder::finish`] and taken by [`Pipefitter::start`]. `In` is
/// what the pipeline is sent, `Out` what it gives back, `E` its nodes' error
/// type. It is only a description: nothing runs, and nothing has been checked,
/// until `start`.
pub struct PipelineGraph<In, Out, E = String>
where
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    input_link: usize,
    output_link: usize,
    link_count: usize,
    nodes: Vec<GraphNodeSpec<E>>,
    external_count: usize,
    state_return: Option<StateReturnConfig>,
    #[cfg(feature = "flowline")]
    flowline_links: HashMap<usize, FlowlineLinkConfig>,
    extras: GraphExtras,
    _marker: PhantomData<fn(In) -> Out>,
}

/// Opt-in graph settings beyond the original builder.
#[derive(Clone, Debug, Default)]
struct GraphExtras {
    bounded_links: Vec<(usize, usize)>,
    fixed_mode: bool,
    flow_scaling: bool,
    /// Flow scaling keeps to its threads' share of a busy machine
    /// (`fair_share`).
    fair_share: bool,
    epochs: bool,
    epoch_window: Option<usize>,
    /// A profile to start from (`seed_profile`).
    seed_profile: Option<profile::Profile>,
    /// Epoch senders the pipeline takes (`epoch_sources`); `None` is one.
    epoch_sources: Option<usize>,
    /// `(from_link, zip_link, input index)`: the producer of `from_link`
    /// writes into `zip_link` as producer `input index`.
    zip_aliases: Vec<(usize, usize, u32)>,
    link_weights: Vec<(usize, LinkWeigh)>,
    byte_bounds: Vec<(usize, u64)>,
    link_budgets: Vec<(usize, Budget)>,
    /// Declared largest item per link, for the start-up check.
    item_bytes: Vec<(usize, u64)>,
    resources: resources::ResourceSet,
    deadlock_timeout: Option<Duration>,
}

/// A finished description of a pipeline that returns its last node's state at
/// the end. [`PipelineGraphBuilder::finish_with_state`] makes one with `MERGE
/// = false` and [`PipelineGraphBuilder::finish_with_merged_state`] one with
/// `MERGE = true`; [`PipefitterWithState::start`] takes it. `State` has to be the
/// last node's [`Node::State`], which is not checked at compile time.
pub struct PipelineGraphWithState<In, Out, State, E = String, const MERGE: bool = false>
where
    In: Send + 'static,
    Out: Send + 'static,
    State: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    graph: PipelineGraph<In, Out, E>,
    _marker: PhantomData<fn() -> State>,
}

#[derive(Clone, Copy)]
struct StateReturnConfig {
    require_merge: bool,
}

/// Builds the graph of a pipeline: links joined by nodes. `In` is the type of
/// the items sent into the pipeline, and `E` the error type every node of the
/// graph shares.
///
/// - A link ([`GraphLink`]) is a queue of items of one type. [`Self::input`]
///   is the link the pipeline's senders write to.
/// - A node reads one link and writes one link. [`Self::add_node`] makes a new
///   link for the node's output and returns it, so chaining calls builds a
///   line of stages.
/// - A fork is several nodes reading the same link. They share the work: each
///   item goes to exactly one of them, whichever takes it first. A link does
///   not broadcast, and it cannot route by content.
/// - A join is several nodes writing to the same link: make it with
///   [`Self::link`] and pass it to [`Self::add_node_to`] for each of them.
/// - [`Self::finish`] names the link whose items the pipeline's receivers get.
///
/// The graph must have no cycles. Links are unbounded unless bounded here
/// ([`Self::bounded_link`], [`Self::byte_bounded_link`],
/// [`Self::charge_link`]). The scaler is anchor scaling unless
/// [`Self::flow_scaling`] or [`Self::fixed_mode`] is called. Nothing is
/// checked while building: [`Pipefitter::start`] validates the whole graph and
/// reports what is wrong as [`PipefitterError::InvalidGraph`].
pub struct PipelineGraphBuilder<In, E = String>
where
    In: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    link_count: usize,
    nodes: Vec<GraphNodeSpec<E>>,
    external_count: usize,
    #[cfg(feature = "flowline")]
    flowline_links: HashMap<usize, FlowlineLinkConfig>,
    extras: GraphExtras,
    _marker: PhantomData<fn(In)>,
}

impl<In, E> PipelineGraphBuilder<In, E>
where
    In: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    /// An empty graph: just the input link, with anchor scaling, unbounded
    /// links and no epoch mode. The type parameters usually have to be written
    /// out, as in `PipelineGraphBuilder::<u64, String>::new()`.
    pub fn new() -> Self {
        Self {
            link_count: 1,
            nodes: Vec::new(),
            external_count: 0,
            #[cfg(feature = "flowline")]
            flowline_links: HashMap::new(),
            extras: GraphExtras::default(),
            _marker: PhantomData,
        }
    }

    /// The pipeline's input link: what [`PipefitterSender::send`] writes to. Pass
    /// it to [`Self::add_node`] for the first node; several nodes may read it
    /// and then share its items. It is unbounded unless bounded, as with
    /// `builder.bounded_link(builder.input(), 64)`.
    pub fn input(&self) -> GraphLink<In> {
        GraphLink {
            index: 0,
            _marker: PhantomData,
        }
    }

    /// Makes a new link with no node attached yet, for forks and joins: pass
    /// it to [`Self::add_node_to`] as the output of each node that writes to
    /// it, and to `add_node` as the input of each node that reads it. `T` is
    /// the type of its items.
    pub fn link<T>(&mut self) -> GraphLink<T>
    where
        T: Send + 'static,
    {
        let index = self.link_count;
        self.link_count += 1;
        GraphLink {
            index,
            _marker: PhantomData,
        }
    }

    /// Adds a node that reads `input`, makes a new link for its output, and
    /// returns that link.
    ///
    /// `stage_like` is anything [`IntoNodeSpec`] covers: a [`NodeSpec`], a
    /// [`Node`] value, or what [`inline_node`] returns. The node's input type
    /// must be the link's type, which the compiler checks. Calling this twice
    /// with the same `input` makes a fork: the two nodes share the link's
    /// items, each item going to one of them.
    ///
    /// Pass the returned link to the next `add_node`, or to [`Self::finish`]
    /// as the pipeline's output.
    pub fn add_node<S>(
        &mut self,
        input: GraphLink<S::Input>,
        stage_like: S,
    ) -> GraphLink<S::Output>
    where
        S: IntoNodeSpec<E>,
    {
        let output = self.link();
        self.add_node_to(input, stage_like, output);
        output
    }

    /// Adds a node that reads `input` and writes to an existing link,
    /// `output`. Use it to join: several nodes given the same `output` all
    /// write into it, and its readers get their items in the order they
    /// arrive. See [`Self::add_node`] for the rest.
    pub fn add_node_to<S>(
        &mut self,
        input: GraphLink<S::Input>,
        stage_like: S,
        output: GraphLink<S::Output>,
    ) where
        S: IntoNodeSpec<E>,
    {
        let stage = stage_like.into_node_spec();
        self.nodes.push(GraphNodeSpec {
            name: stage.name,
            stage: Some(stage.stage),
            output_acquire_builder: stage.output_acquire_builder,
            is_anchor: stage.is_anchor,
            thread_hints: stage.thread_hints,
            input_link: input.index,
            output_links: vec![output.index],
            weighted_branch_config: None,
            external_index: None,
            options: stage.options,
            tag_access: None,
        });
    }

    /// Adds a router that splits `input` between two new links by load, and
    /// returns the two links.
    ///
    /// Each item goes to the output whose queue is least full relative to how
    /// fast it is drained ([`SingleThreadWeightedBranchConfig`]); until both
    /// outputs have had a queue, items alternate. The items are passed on
    /// unchanged. A typical use puts an external GPU node on one output and
    /// scalable CPU workers on the other.
    ///
    /// The branch runs on one worker thread of its own and is not scaled. In
    /// telemetry it is a node named `name` with two output links. The queue
    /// lengths it compares are the ones the supervisor read at its last
    /// sample; fixed mode does not sample, so there the branch alternates
    /// between its outputs. Neither output may be a flowline link.
    pub fn add_single_thread_weighted_branch<T>(
        &mut self,
        input: GraphLink<T>,
        name: impl Into<String>,
        config: SingleThreadWeightedBranchConfig,
    ) -> WeightedBranchLinks<T>
    where
        T: Send + 'static,
    {
        let left = self.link();
        let right = self.link();
        self.add_single_thread_weighted_branch_to(input, name, left, right, config);
        WeightedBranchLinks { left, right }
    }

    /// [`Self::add_single_thread_weighted_branch`] with two existing links,
    /// `left` and `right`, as the outputs.
    pub fn add_single_thread_weighted_branch_to<T>(
        &mut self,
        input: GraphLink<T>,
        name: impl Into<String>,
        left: GraphLink<T>,
        right: GraphLink<T>,
        config: SingleThreadWeightedBranchConfig,
    ) where
        T: Send + 'static,
    {
        self.nodes.push(GraphNodeSpec {
            name: name.into(),
            stage: None,
            output_acquire_builder: None,
            is_anchor: false,
            thread_hints: ThreadPolicyHints::default(),
            input_link: input.index,
            output_links: vec![left.index, right.index],
            weighted_branch_config: Some(config),
            external_index: None,
            options: NodeOptions::default(),
            tag_access: Some(TagAccess::of::<T>()),
        });
    }

    /// Adds a stage whose loop the caller runs (see [`ExternalNode`]), makes a
    /// new link for its output, and returns that link with a token.
    ///
    /// After the pipeline has started, [`Pipefitter::take_external_node`] exchanges
    /// the token for the handle the loop uses. Pipefitter starts no workers for the
    /// stage and does not scale it. `ExtIn` is the type of `input`; `ExtOut`
    /// usually has to be written out, as in `add_external_node::<Frame,
    /// Detection>(input, "gpu")`. Epoch mode refuses external nodes when the
    /// pipeline starts.
    pub fn add_external_node<ExtIn, ExtOut>(
        &mut self,
        input: GraphLink<ExtIn>,
        name: impl Into<String>,
    ) -> (GraphLink<ExtOut>, ExternalNodeToken<ExtIn, ExtOut>)
    where
        ExtIn: Send + 'static,
        ExtOut: Send + 'static,
    {
        let output = self.link();
        let token = self.add_external_node_to(input, name, output);
        (output, token)
    }

    /// [`Self::add_external_node`] writing to an existing link, `output`.
    /// Returns the token.
    pub fn add_external_node_to<ExtIn, ExtOut>(
        &mut self,
        input: GraphLink<ExtIn>,
        name: impl Into<String>,
        output: GraphLink<ExtOut>,
    ) -> ExternalNodeToken<ExtIn, ExtOut>
    where
        ExtIn: Send + 'static,
        ExtOut: Send + 'static,
    {
        let token = ExternalNodeToken {
            index: self.external_count,
            _marker: PhantomData,
        };
        self.external_count += 1;
        self.nodes.push(GraphNodeSpec {
            name: name.into(),
            stage: None,
            output_acquire_builder: None,
            is_anchor: false,
            thread_hints: ThreadPolicyHints::default(),
            input_link: input.index,
            output_links: vec![output.index],
            weighted_branch_config: None,
            external_index: Some(token.index),
            options: NodeOptions::default(),
            tag_access: None,
        });
        token
    }

    /// [`Self::add_external_node`] with a free list of output buffers, so that
    /// [`ExternalNode::acquire_output`] works. `ExtOut` must be
    /// `BufferLease<T>`; `factory` makes a buffer when the list is empty (see
    /// [`BufferLease`]).
    pub fn add_external_node_with_reusable_output<ExtIn, ExtOut, T, Factory>(
        &mut self,
        input: GraphLink<ExtIn>,
        name: impl Into<String>,
        factory: Factory,
    ) -> (GraphLink<ExtOut>, ExternalNodeToken<ExtIn, ExtOut>)
    where
        ExtIn: Send + 'static,
        ExtOut: Send + BufferLeaseOutput<T> + 'static,
        T: Recycle + Send + 'static,
        Factory: Fn() -> T + Send + Sync + 'static,
    {
        let output = self.link();
        let token =
            self.add_external_node_to_with_reusable_output(input, name, output, factory);
        (output, token)
    }

    /// [`Self::add_external_node_with_reusable_output`] writing to an existing
    /// link, `output`. Returns the token.
    pub fn add_external_node_to_with_reusable_output<ExtIn, ExtOut, T, Factory>(
        &mut self,
        input: GraphLink<ExtIn>,
        name: impl Into<String>,
        output: GraphLink<ExtOut>,
        factory: Factory,
    ) -> ExternalNodeToken<ExtIn, ExtOut>
    where
        ExtIn: Send + 'static,
        ExtOut: Send + BufferLeaseOutput<T> + 'static,
        T: Recycle + Send + 'static,
        Factory: Fn() -> T + Send + Sync + 'static,
    {
        let token = ExternalNodeToken {
            index: self.external_count,
            _marker: PhantomData,
        };
        self.external_count += 1;
        self.nodes.push(GraphNodeSpec {
            name: name.into(),
            stage: None,
            output_acquire_builder: Some(reusable_output_acquire_builder(factory)),
            is_anchor: false,
            thread_hints: ThreadPolicyHints::default(),
            input_link: input.index,
            output_links: vec![output.index],
            weighted_branch_config: None,
            external_index: Some(token.index),
            options: NodeOptions::default(),
            tag_access: None,
        });
        token
    }

    /// Makes `link` a flowline link (feature `flowline`): it uses a queue from the
    /// `flowline` crate, set up by `config`, in place of a channel. Calling it
    /// again for the same link replaces the config.
    ///
    /// A flowline link cannot also be bounded, weighted, byte-bounded or
    /// charged, cannot feed a keyed node, cannot be an output of a weighted
    /// branch, and cannot be used in epoch mode: [`Pipefitter::start`] refuses
    /// each. Telemetry cannot read its length, so `LinkSnapshot::len` is 0 for
    /// it.
    ///
    /// At `shutdown()` a flowline link behaves as any other: it takes items
    /// until the last node that writes to it has finished, and its readers
    /// stop once everything in it has been handed out. While the pipeline
    /// drains, a node that reads one is given no more workers once the
    /// link's writers have finished.
    #[cfg(feature = "flowline")]
    pub fn flowline_link<T>(&mut self, link: GraphLink<T>, config: FlowlineLinkConfig)
    where
        T: Send + 'static,
    {
        self.flowline_links.insert(link.index(), config);
    }

    /// Gives `link` a capacity: producers block while it is full
    /// (backpressure) and give up on abort. Links are unbounded by default.
    pub fn bounded_link<T>(&mut self, link: GraphLink<T>, capacity: usize)
    where
        T: Send + 'static,
    {
        self.extras.bounded_links.retain(|(index, _)| *index != link.index);
        self.extras.bounded_links.push((link.index, capacity));
    }

    /// Gives each item on `link` a weight (its size in bytes, say). The link
    /// then reports the bytes it has queued, and can be bounded by them
    /// ([`Self::byte_bounded_link`]) or charged to a budget
    /// ([`Self::charge_link`]). `weigh` is called once per item, as it is
    /// sent.
    pub fn weigh_link<T>(
        &mut self,
        link: GraphLink<T>,
        weigh: impl Fn(&T) -> u64 + Send + Sync + 'static,
    ) where
        T: Send + 'static,
    {
        let erased: weight::WeighFn = Arc::new(move |message: &Message| {
            epoch::peek::<T>(message).map(&weigh).unwrap_or(0)
        });
        self.extras.link_weights.retain(|(index, _)| *index != link.index);
        self.extras.link_weights.push((link.index, LinkWeigh(erased)));
    }

    /// [`Self::weigh_link`] with the item type's own [`Weighted`] size.
    pub fn weighted_link<T>(&mut self, link: GraphLink<T>)
    where
        T: Weighted + Send + 'static,
    {
        self.weigh_link(link, T::resident_bytes);
    }

    /// Bounds the weight queued on a weighted `link`: producers block while
    /// it is over `max_bytes` and give up on abort. An item heavier than the
    /// whole bound is let in when the link is empty.
    pub fn byte_bounded_link<T>(&mut self, link: GraphLink<T>, max_bytes: u64)
    where
        T: Send + 'static,
    {
        self.extras.byte_bounds.retain(|(index, _)| *index != link.index);
        self.extras.byte_bounds.push((link.index, max_bytes));
    }

    /// Charges each item on a weighted `link` to `budget` from the moment it
    /// is emitted until the node that takes it has processed it. An emit
    /// waits while the budget has no room. A node that keeps the item uses
    /// [`take_input_charge`]; one that re-emits it uses
    /// [`forward_input_charge`].
    pub fn charge_link<T>(&mut self, link: GraphLink<T>, budget: &Budget)
    where
        T: Send + 'static,
    {
        self.extras.resources.add_budget(budget);
        self.extras.link_budgets.retain(|(index, _)| *index != link.index);
        self.extras.link_budgets.push((link.index, budget.clone()));
    }

    /// Declares the largest item `link` carries. The pipeline refuses to
    /// start if a budget the link is charged to is smaller than that.
    pub fn max_item_bytes<T>(&mut self, link: GraphLink<T>, bytes: u64)
    where
        T: Send + 'static,
    {
        self.extras.item_bytes.retain(|(index, _)| *index != link.index);
        self.extras.item_bytes.push((link.index, bytes));
    }

    /// A named budget of `capacity` that this pipeline reports on, and whose
    /// waits end when the pipeline aborts.
    pub fn budget(&mut self, name: impl Into<String>, capacity: u64) -> Budget {
        let budget = Budget::new(name, capacity);
        self.extras.resources.add_budget(&budget);
        budget
    }

    /// A budget inside `parent`: a charge to it counts in both.
    pub fn budget_within(
        &mut self,
        parent: &Budget,
        name: impl Into<String>,
        capacity: u64,
    ) -> Budget {
        let budget = parent.child(name, capacity);
        self.extras.resources.add_budget(parent);
        self.extras.resources.add_budget(&budget);
        budget
    }

    /// Reports on a budget made elsewhere and ends its waits on abort.
    pub fn track_budget(&mut self, budget: &Budget) {
        self.extras.resources.add_budget(budget);
    }

    /// Reports on `pool` and ends its waits when the pipeline aborts.
    pub fn track_pool<T>(&mut self, pool: &Pool<T>)
    where
        T: Send + 'static,
    {
        if let Some(budget) = pool.budget() {
            self.extras.resources.add_budget(budget);
        }
        let handle = pool.clone();
        self.extras.resources.add_pool(
            pool.shared(),
            Arc::new(move |abort: &Arc<AtomicBool>| handle.attach_abort(abort)),
        );
    }

    /// Reports on `cache`.
    pub fn track_cache<K, V>(&mut self, cache: &Cache<K, V>)
    where
        K: std::hash::Hash + Eq + Clone + Send + 'static,
        V: Send + Sync + 'static,
    {
        self.extras.resources.add_budget(cache.budget());
        self.extras.resources.add_cache(cache.shared());
    }

    /// How long every worker must be held up on budgets, pools or links
    /// before the pipeline fails with [`PipefitterError::BudgetDeadlock`]
    /// (default 10 s).
    pub fn budget_deadlock_timeout(&mut self, timeout: Duration) -> &mut Self {
        self.extras.deadlock_timeout = Some(timeout);
        self
    }

    /// Fixed mode: no auto-scaling, no parked spare workers, and no periodic
    /// sampling; the supervisor only wakes for worker events and shutdown.
    /// Every node runs its starting worker count: `fixed_threads(n)`,
    /// the initial count of `scalable_threads(initial, _)` or
    /// `initial_threads(n)`, half the machine's cores (at most the maximum)
    /// for a node given only `max_threads(n)` or marked `anchor`, and 1 for
    /// a node with no thread setter.
    pub fn fixed_mode(&mut self) -> &mut Self {
        self.extras.fixed_mode = true;
        self
    }

    /// Flow scaling (opt-in; the scaler to start with): no anchors are needed. Every node
    /// without `fixed_threads` scales, and worker counts for the whole graph
    /// are worked out together from each node's measured rate per worker and
    /// outputs per input. The budget is processor time (one core's worth per
    /// core), so a node that mostly waits can be given many threads; the
    /// worker cap (`PipefitterConfig::global_worker_cap`, by default 16 per core
    /// in this mode) is only a safety limit. Beside other work on the
    /// machine the budget grows, so that the pipeline takes more than its
    /// threads' share; [`Self::fair_share`] says how and turns it off.
    ///
    /// `fixed_threads`, `max_threads` and `initial_threads` are kept. An
    /// `anchor(..)` marker has no effect in this mode. Processor time is
    /// measured on unix; elsewhere every node is treated as computing all of
    /// its time, so a waiting node gets no more threads than there are cores.
    pub fn flow_scaling(&mut self) -> &mut Self {
        self.extras.flow_scaling = true;
        self
    }

    /// Under flow scaling, keeps the pipeline to its threads' share of a
    /// busy machine.
    ///
    /// Flow scaling budgets one core's worth of processor time per core.
    /// When other work is running, the pipeline's threads get only their
    /// share of the cores, and by default flow scaling then asks for more
    /// threads, because more threads get a larger share: it multiplies the
    /// budget by how far short of a processor each its computing workers
    /// fall (at most fourfold), tries that for 0.6 s, and
    /// keeps it only if the pipeline then processes at least 5 % more. It
    /// goes back when the workers get their processors again. What it gains
    /// it takes from the other work.
    ///
    /// Call this when that other work matters more than the pipeline: your
    /// own threads in the same process (a device thread, a renderer, a
    /// second pipeline), or a machine shared with other people. It has no
    /// effect outside flow scaling.
    pub fn fair_share(&mut self) -> &mut Self {
        self.extras.fair_share = true;
        self
    }

    /// Starts the pipeline from a profile of an earlier run of the same
    /// graph ([`Pipefitter::profile`]), under flow scaling. Each node begins with
    /// the time per item, the processor time and the outputs per input the
    /// profile recorded, in place of no measurements at all. Worker counts
    /// are still planned from the work that arrives, on this machine: a
    /// seeded node starts with the workers it would start with anyway, and
    /// takes its planned count in one step once there is input, where a node
    /// with no history grows by judged steps. The node's own measurements
    /// replace the profile's within a sample or two, so a profile that no
    /// longer fits is corrected while the pipeline runs.
    ///
    /// The profile is ignored, and the pipeline starts as it would without
    /// one, when it was measured on a graph with other node names or links,
    /// when it has no measurements, and outside flow scaling;
    /// [`Pipefitter::seeded`] says which happened. A profile changes no limit:
    /// `fixed_threads`, a node's maximum, the worker cap and budgets hold as
    /// they do without one.
    pub fn seed_profile(&mut self, profile: &Profile) -> &mut Self {
        self.extras.seed_profile = Some(profile.clone());
        self
    }

    /// Enables epoch mode (tags, stoppers, ordered release). Using an epoch
    /// node (`ordered_node`, `epoch_join`, a zip) enables it too.
    pub fn enable_epochs(&mut self) -> &mut Self {
        self.extras.epochs = true;
        self
    }

    /// How many epochs may be in flight at once (default 64, at least 1, at
    /// most 1,048,576: a higher number is taken as that). The
    /// source waits when it would exceed it. When the links into ordered
    /// nodes, epoch joins or the output are weighted and charged, the source
    /// also waits while the items held back to be put in order would leave
    /// no room in that budget for another epoch of the size seen lately; the
    /// oldest epoch always opens.
    pub fn epoch_window(&mut self, epochs: usize) -> &mut Self {
        self.extras.epoch_window = Some(epochs);
        self
    }

    /// Epoch mode with `sources` epoch senders (default 1), for example one
    /// per sensor thread. Take them with [`Pipefitter::epoch_sender`], once each.
    /// Each numbers its own items, and an epoch closes once every sender has
    /// closed it, so every sender must close every epoch, in order, even
    /// one it sent nothing to. A sender that is dropped counts as having
    /// closed every epoch it had not; the epoch it was in the middle of is
    /// then marked ([`EpochReceiver::was_cut_short`]). Outputs are ordered by seq, then by sender,
    /// so results stay identical at any worker count.
    pub fn epoch_sources(&mut self, sources: usize) -> &mut Self {
        self.extras.epochs = true;
        self.extras.epoch_sources = Some(sources);
        self
    }

    /// Epoch mode: pairs one item of `a` with one item of `b` per epoch and
    /// emits `(A, B)` once both inputs closed the epoch. `a` and `b` must each
    /// be the output of exactly one managed node and feed nothing else.
    pub fn add_epoch_zip2<A, B>(
        &mut self,
        a: GraphLink<A>,
        b: GraphLink<B>,
        name: impl Into<String>,
    ) -> GraphLink<(A, B)>
    where
        A: Send + 'static,
        B: Send + 'static,
    {
        let name = name.into();
        let core = epoch::EpochZipNode::<(A, B), E>::new(
            name.clone(),
            2,
            epoch::read2::<A, B>,
            epoch::assemble2::<A, B>,
        );
        self.add_zip_node(name, Arc::new(epoch::EpochZipAdapter { core: Arc::new(core) }), &[a.index, b.index])
    }

    /// Epoch mode: like [`Self::add_epoch_zip2`] for three inputs.
    pub fn add_epoch_zip3<A, B, C>(
        &mut self,
        a: GraphLink<A>,
        b: GraphLink<B>,
        c: GraphLink<C>,
        name: impl Into<String>,
    ) -> GraphLink<(A, B, C)>
    where
        A: Send + 'static,
        B: Send + 'static,
        C: Send + 'static,
    {
        let name = name.into();
        let core = epoch::EpochZipNode::<(A, B, C), E>::new(
            name.clone(),
            3,
            epoch::read3::<A, B, C>,
            epoch::assemble3::<A, B, C>,
        );
        self.add_zip_node(
            name,
            Arc::new(epoch::EpochZipAdapter { core: Arc::new(core) }),
            &[a.index, b.index, c.index],
        )
    }

    fn add_zip_node<Out>(
        &mut self,
        name: String,
        stage: Arc<dyn DynNode<E>>,
        inputs: &[usize],
    ) -> GraphLink<Out>
    where
        Out: Send + 'static,
    {
        let zip_input = self.link::<()>().index;
        let output = self.link::<Out>();
        for (side, &input) in inputs.iter().enumerate() {
            self.extras.zip_aliases.push((input, zip_input, side as u32));
        }
        self.extras.epochs = true;
        self.nodes.push(GraphNodeSpec {
            name,
            stage: Some(stage),
            output_acquire_builder: None,
            is_anchor: false,
            thread_hints: ThreadPolicyHints {
                fixed_threads: Some(1),
                ..ThreadPolicyHints::default()
            },
            input_link: zip_input,
            output_links: vec![output.index],
            weighted_branch_config: None,
            external_index: None,
            options: NodeOptions::default(),
            tag_access: None,
        });
        output
    }

    /// Ends the build. `output` becomes the link whose items the pipeline's
    /// receivers get, usually the last node's output link, and the builder is
    /// used up. Pass the result to [`Pipefitter::start`], which is where the graph
    /// is checked: this call accepts anything.
    pub fn finish<Out>(self, output: GraphLink<Out>) -> PipelineGraph<In, Out, E>
    where
        Out: Send + 'static,
    {
        PipelineGraph {
            input_link: 0,
            output_link: output.index,
            link_count: self.link_count.max(output.index + 1),
            nodes: self.nodes,
            external_count: self.external_count,
            state_return: None,
            #[cfg(feature = "flowline")]
            flowline_links: self.flowline_links,
            extras: self.extras,
            _marker: PhantomData,
        }
    }

    /// Like [`Self::finish`], for a pipeline that hands back the state of its
    /// last node when it ends.
    ///
    /// Start the result with [`PipefitterWithState::start`], not [`Pipefitter::start`].
    /// [`PipefitterWithState::join`] then returns the states of the last node's
    /// workers instead of passing them to [`Node::cleanup`].
    ///
    /// - Only the last node's state is returned: the node that writes
    ///   `output`. It must be the only writer of that link and an ordinary
    ///   node (not an external node or a weighted branch), or `start` fails
    ///   with [`PipefitterError::InvalidGraph`].
    /// - `State` must be that node's [`Node::State`]. Nothing ties the two
    ///   together at compile time, and `State` cannot be inferred from the
    ///   arguments, so it is written out: `finish_with_state::<Out,
    ///   MyState>(output)`. A wrong type compiles, and `join` then fails with
    ///   [`PipefitterError::Internal`].
    /// - A worker that scaling retires before the end takes its state with it:
    ///   it goes to `cleanup` and is missing from what `join` returns. To keep
    ///   every state, build the node with [`node_with_state_merge`] or give it
    ///   `fixed_threads`.
    pub fn finish_with_state<Out, State>(
        self,
        output: GraphLink<Out>,
    ) -> PipelineGraphWithState<In, Out, State, E, false>
    where
        Out: Send + 'static,
        State: Send + 'static,
    {
        let mut graph = self.finish(output);
        graph.state_return = Some(StateReturnConfig {
            require_merge: false,
        });
        PipelineGraphWithState {
            graph,
            _marker: PhantomData,
        }
    }

    /// Like [`Self::finish_with_state`], for a last node built with
    /// [`node_with_state_merge`]. The resulting [`PipefitterWithState`] also has
    /// [`PipefitterWithState::join_merged`], which returns the workers' states
    /// merged into one. If the last node has no merge function, `start` fails
    /// with [`PipefitterError::MissingStateMerge`]. The same warning about the
    /// `State` type applies.
    pub fn finish_with_merged_state<Out, State>(
        self,
        output: GraphLink<Out>,
    ) -> PipelineGraphWithState<In, Out, State, E, true>
    where
        Out: Send + 'static,
        State: Send + 'static,
    {
        let mut graph = self.finish(output);
        graph.state_return = Some(StateReturnConfig {
            require_merge: true,
        });
        PipelineGraphWithState {
            graph,
            _marker: PhantomData,
        }
    }
}

impl<In, E> Default for PipelineGraphBuilder<In, E>
where
    In: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    fn default() -> Self {
        Self::new()
    }
}

struct GraphNodeSpec<E>
where
    E: Debug + Display + Send + 'static,
{
    name: String,
    stage: Option<Arc<dyn DynNode<E>>>,
    output_acquire_builder: Option<Arc<dyn OutputAcquireBuilder + Send + Sync>>,
    is_anchor: bool,
    thread_hints: ThreadPolicyHints,
    input_link: usize,
    output_links: Vec<usize>,
    weighted_branch_config: Option<SingleThreadWeightedBranchConfig>,
    external_index: Option<usize>,
    options: NodeOptions,
    tag_access: Option<TagAccess>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum ResolvedThreadPolicy {
    Fixed(usize),
    Scalable(ResolvedScalePolicy),
    ImplicitSupport,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ResolvedScalePolicy {
    initial_threads: usize,
    max_threads: usize,
    target_queue_seconds: f64,
    low_queue_seconds: f64,
    scale_down_after: Duration,
    underutilized_busy_ratio: f64,
}

fn thread_policy_kind(policy: ResolvedThreadPolicy) -> NodeThreadPolicyKind {
    match policy {
        ResolvedThreadPolicy::Fixed(_) => NodeThreadPolicyKind::Fixed,
        ResolvedThreadPolicy::Scalable(_) => NodeThreadPolicyKind::Scalable,
        ResolvedThreadPolicy::ImplicitSupport => NodeThreadPolicyKind::ImplicitSupport,
    }
}

fn fixed_thread_count(policy: ResolvedThreadPolicy) -> Option<usize> {
    match policy {
        ResolvedThreadPolicy::Fixed(count) => Some(count),
        _ => None,
    }
}

fn max_thread_count(policy: ResolvedThreadPolicy) -> Option<usize> {
    match policy {
        ResolvedThreadPolicy::Scalable(policy) => Some(policy.max_threads),
        _ => None,
    }
}

fn target_queue_seconds(policy: ResolvedThreadPolicy) -> Option<f64> {
    match policy {
        ResolvedThreadPolicy::Scalable(policy) => Some(policy.target_queue_seconds),
        _ => None,
    }
}

fn low_queue_seconds(policy: ResolvedThreadPolicy) -> Option<f64> {
    match policy {
        ResolvedThreadPolicy::Scalable(policy) => Some(policy.low_queue_seconds),
        _ => None,
    }
}

#[derive(Clone)]
struct RuntimeNode<E>
where
    E: Debug + Display + Send + 'static,
{
    name: String,
    stage: Option<Arc<dyn DynNode<E>>>,
    output_acquire: Option<DynAcquire>,
    is_anchor: bool,
    thread_policy: ResolvedThreadPolicy,
    input_link: usize,
    output_links: Vec<usize>,
    weighted_branch_config: Option<SingleThreadWeightedBranchConfig>,
    is_external: bool,
    external_index: Option<usize>,
    return_state_on_exit: bool,
    #[cfg(feature = "error-policy")]
    error_sink: Option<Arc<error_policy::ErrorSink<E>>>,
}

enum WorkerCommand<E>
where
    E: Debug + Display + Send + 'static,
{
    Run(WorkerAssignment<E>),
    RunWeightedBranch(WeightedBranchAssignment),
    Stop,
}

struct WorkerAssignment<E>
where
    E: Debug + Display + Send + 'static,
{
    node_index: usize,
    stage: Arc<dyn DynNode<E>>,
    initial_state: Option<BoxedAny>,
    input: LinkReceiver,
    input_stats: LinkCounters,
    output: LinkSender,
    output_stats: LinkCounters,
    output_acquire: Option<DynAcquire>,
    is_input_stage: bool,
    retire: Arc<RetireControl>,
    merge_pending: Arc<AtomicBool>,
    merge_requests: channel::Receiver<MergeRequest>,
    shutdown: Arc<AtomicBool>,
    abort: Arc<AtomicBool>,
    poll_interval: Duration,
    internal_failure: channel::Sender<InternalFailure>,
    stats: Arc<WorkerStats>,
    return_state_on_exit: bool,
    input_link: usize,
    epoch_port: Option<EpochPort>,
    core_affinity: Option<Arc<[usize]>>,
    /// Keyed nodes: where other workers send the key states they give up.
    key_handoff: Option<channel::Receiver<keyed::Handoff>>,
    track_resources: bool,
    #[cfg(feature = "error-policy")]
    error_sink: Option<Arc<error_policy::ErrorSink<E>>>,
}

struct MergeRequest {
    source_worker_id: usize,
    state_receiver: channel::Receiver<BoxedAny>,
}

struct WeightedBranchAssignment {
    node_index: usize,
    input: LinkReceiver,
    input_stats: LinkCounters,
    left_output: LinkSender,
    left_output_stats: LinkCounters,
    right_output: LinkSender,
    right_output_stats: LinkCounters,
    left_queue_len: Arc<AtomicUsize>,
    right_queue_len: Arc<AtomicUsize>,
    controller: WeightedBranchController,
    sample_interval: Duration,
    is_input_stage: bool,
    retire: Arc<RetireControl>,
    shutdown: Arc<AtomicBool>,
    abort: Arc<AtomicBool>,
    poll_interval: Duration,
    internal_failure: channel::Sender<InternalFailure>,
    stats: Arc<WorkerStats>,
    epoch: Option<BranchEpoch>,
}

/// Epoch bookkeeping for a weighted branch, which forwards type-erased items.
struct BranchEpoch {
    rt: Arc<EpochRuntime>,
    access: TagAccess,
    input_link: usize,
    in_producers: u64,
    left_link: usize,
    right_link: usize,
    left_src: u32,
    right_src: u32,
}

#[derive(Clone, Copy, Debug)]
struct WeightedBranchArmState {
    last_arrivals: u64,
    last_drains: u64,
    drain_rate_ewma: f64,
    net_rate_ewma: f64,
    smoothed_len: f64,
    /// Whether an item has arrived, so that the figures above are measured.
    known: bool,
    ready: bool,
}

impl Default for WeightedBranchArmState {
    fn default() -> Self {
        Self {
            last_arrivals: 0,
            last_drains: 0,
            drain_rate_ewma: 0.0,
            net_rate_ewma: 0.0,
            smoothed_len: 0.0,
            known: false,
            ready: false,
        }
    }
}

struct WeightedBranchController {
    target_queue_seconds: f64,
    ewma_half_life_secs: f64,
    left: WeightedBranchArmState,
    right: WeightedBranchArmState,
    next_alternate_left: bool,
}

impl WeightedBranchController {
    fn new(config: SingleThreadWeightedBranchConfig) -> Self {
        Self {
            target_queue_seconds: config.target_queue_seconds,
            ewma_half_life_secs: config.ewma_half_life.as_secs_f64().max(0.000_001),
            left: WeightedBranchArmState::default(),
            right: WeightedBranchArmState::default(),
            next_alternate_left: true,
        }
    }

    fn sample_arms(
        &mut self,
        elapsed_secs: f64,
        left_stats: &LinkStats,
        right_stats: &LinkStats,
        left_queue_len: usize,
        right_queue_len: usize,
    ) {
        let alpha = 1.0 - 0.5_f64.powf(elapsed_secs / self.ewma_half_life_secs);
        Self::sample_arm(
            &mut self.left,
            left_stats,
            left_queue_len,
            elapsed_secs,
            alpha,
        );
        Self::sample_arm(
            &mut self.right,
            right_stats,
            right_queue_len,
            elapsed_secs,
            alpha,
        );
    }

    fn sample_arm(
        arm: &mut WeightedBranchArmState,
        stats: &LinkStats,
        queue_len: usize,
        elapsed_secs: f64,
        alpha: f64,
    ) {
        let arrivals = stats.arrivals();
        let drains = stats.drains();
        let delta_arrivals = arrivals.saturating_sub(arm.last_arrivals);
        let delta_drains = drains.saturating_sub(arm.last_drains);
        arm.last_arrivals = arrivals;
        arm.last_drains = drains;

        let arrival_rate = delta_arrivals as f64 / elapsed_secs;
        let drain_rate = delta_drains as f64 / elapsed_secs;
        let net_rate = arrival_rate - drain_rate;

        let known = arm.known;
        arm.known = arrivals > 0;
        let smooth = |previous: f64, sample: f64| ewma(known.then_some(previous), sample, alpha);
        arm.drain_rate_ewma = smooth(arm.drain_rate_ewma, drain_rate);
        arm.net_rate_ewma = smooth(arm.net_rate_ewma, net_rate);
        arm.smoothed_len = smooth(arm.smoothed_len, queue_len as f64);

        if arm.smoothed_len >= 1.0 || arm.net_rate_ewma > 0.0 {
            arm.ready = true;
        }
    }

    fn arms_ready(&self) -> bool {
        self.left.ready && self.right.ready
    }

    fn choose_route(&mut self, left_queue_len: usize, right_queue_len: usize) -> bool {
        let left_len = Self::effective_queue_len(left_queue_len, self.left.smoothed_len);
        let right_len = Self::effective_queue_len(right_queue_len, self.right.smoothed_len);
        if !self.left.ready || !self.right.ready {
            let route_left = self.next_alternate_left;
            self.next_alternate_left = !self.next_alternate_left;
            return route_left;
        }

        let left_fill = Self::fill_ratio(
            left_len,
            self.left.drain_rate_ewma,
            self.target_queue_seconds,
        );
        let right_fill = Self::fill_ratio(
            right_len,
            self.right.drain_rate_ewma,
            self.target_queue_seconds,
        );

        if left_fill < right_fill {
            return true;
        }
        if right_fill < left_fill {
            return false;
        }

        let route_left = self.next_alternate_left;
        self.next_alternate_left = !self.next_alternate_left;
        route_left
    }

    fn effective_queue_len(observed_len: usize, smoothed_len: f64) -> usize {
        if observed_len == 0 {
            return 0;
        }

        let smoothed_len = if smoothed_len.is_finite() && smoothed_len > 0.0 {
            smoothed_len.ceil() as usize
        } else {
            0
        };

        observed_len.max(smoothed_len)
    }

    fn fill_ratio(queue_len: usize, drain_rate_ewma: f64, target_queue_seconds: f64) -> f64 {
        let virtual_capacity = Self::virtual_capacity(drain_rate_ewma, target_queue_seconds);
        queue_len as f64 / virtual_capacity.max(1) as f64
    }

    fn virtual_capacity(drain_rate_ewma: f64, target_queue_seconds: f64) -> usize {
        (drain_rate_ewma * target_queue_seconds).ceil().max(1.0) as usize
    }
}

fn validate_weighted_branch_config<E>(
    branch: &str,
    config: &SingleThreadWeightedBranchConfig,
) -> Result<(), E>
where
    E: Debug + Display + Send + 'static,
{
    if config.target_queue_seconds <= 0.0 || !config.target_queue_seconds.is_finite() {
        return Err(PipefitterError::InvalidWeightedBranchConfig {
            branch: branch.to_string(),
            message: "target_queue_seconds must be positive and finite".to_string(),
        });
    }
    if config.ewma_half_life == Duration::ZERO {
        return Err(PipefitterError::InvalidWeightedBranchConfig {
            branch: branch.to_string(),
            message: "ewma_half_life must be greater than zero".to_string(),
        });
    }
    Ok(())
}

enum WorkerEvent<E>
where
    E: Debug + Display + Send + 'static,
{
    Started {
        worker_id: usize,
    },
    Parked {
        worker_id: usize,
        node_index: usize,
        returned_state: Option<BoxedAny>,
    },
    MergeCompleted {
        worker_id: usize,
        node_index: usize,
        source_worker_id: usize,
    },
    Failed {
        worker_id: usize,
        node_index: usize,
        worker: String,
        failure: NodeFailure<E>,
    },
    Stopped,
}

struct WorkerSlot<E>
where
    E: Debug + Display + Send + 'static,
{
    name: String,
    command: channel::Sender<WorkerCommand<E>>,
    handle: Option<JoinHandle<()>>,
    active_node: Option<usize>,
    retire: Option<Arc<RetireControl>>,
    merge_pending: Option<Arc<AtomicBool>>,
    merge_sender: Option<channel::Sender<MergeRequest>>,
    stats: Arc<WorkerStats>,
    /// The worker's queue on its node's partitioned input link.
    key_slot: Option<usize>,
}

struct RetireControl {
    requested: AtomicBool,
    transfer_sender: Mutex<Option<channel::Sender<BoxedAny>>>,
}

enum RetireAction {
    Cleanup,
    Transfer(channel::Sender<BoxedAny>),
}

impl RetireControl {
    fn new() -> Self {
        Self {
            requested: AtomicBool::new(false),
            transfer_sender: Mutex::new(None),
        }
    }

    fn request_cleanup(&self) {
        self.requested.store(true, Ordering::Release);
    }

    /// Takes back a request made with `request_cleanup`. False if the worker
    /// has already taken it, and is leaving.
    fn withdraw(&self) -> bool {
        self.requested.swap(false, Ordering::AcqRel)
    }

    fn request_transfer(&self, sender: channel::Sender<BoxedAny>) {
        *self.transfer_sender.lock() = Some(sender);
        self.requested.store(true, Ordering::Release);
    }

    #[inline]
    fn take_request(&self) -> Option<RetireAction> {
        if !self.requested.load(Ordering::Acquire) {
            return None;
        }
        self.take_requested()
    }

    #[cold]
    fn take_requested(&self) -> Option<RetireAction> {
        // The supervisor may take a request back (`withdraw`): only one of the
        // two gets it.
        if !self.requested.swap(false, Ordering::AcqRel) {
            return None;
        }
        let transfer = self.transfer_sender.lock().take();
        Some(match transfer {
            Some(sender) => RetireAction::Transfer(sender),
            None => RetireAction::Cleanup,
        })
    }
}

#[derive(Default)]
struct WorkerStats {
    /// Wall time spent on items, without time held up by a full output link.
    process_nanos: AtomicU64,
    wait_nanos: AtomicU64,
    /// Wall time held up sending into a full bounded output link.
    blocked_nanos: AtomicU64,
    /// Processor time the worker thread used (processing and waiting alike).
    /// Published less often than the counters above, so it comes with the
    /// items of the same stretch.
    cpu_nanos: AtomicU64,
    cpu_items: AtomicU64,
    /// One run of items measured on both clocks since the last collection:
    /// how long per item the worker was off the processors while working on
    /// them, and why ([`cputime::OffCpu`], packed; zero means no sample).
    off_cpu_sample: AtomicU64,
    processed_items: AtomicU64,
    /// Items the worker finished in the supervisor's last sample. Written and
    /// read by the supervisor only.
    last_sample_items: AtomicU64,
    /// Time the worker was seen held up (budget, pool, full link) in the item
    /// it is still in, and which the scaler has therefore left out already.
    /// Written and read by the supervisor only, as is the next.
    held_up_nanos: AtomicU64,
    /// How long the worker has been in the item it is in, less the time it
    /// was held up, to the length of a sample.
    in_item_nanos: AtomicU64,
    /// Bumped by the supervisor each time it collects these stats, so the
    /// worker publishes what it has before the next collection.
    collections: AtomicU64,
    /// Wall time waiting for budgets and pools (kept out of `process_nanos`).
    resource_blocked_nanos: AtomicU64,
    /// Wall time waiting for another worker to hand over key state.
    handoff_nanos: AtomicU64,
    /// `PHASE_IDLE`, `PHASE_WORKING` or `PHASE_WAITING`.
    phase: AtomicU8,
    /// How many waits (budget, pool, full link, handoff) the worker is in.
    blocked_now: Arc<AtomicU32>,
}

const PHASE_IDLE: u8 = 0;
const PHASE_WORKING: u8 = 1;
const PHASE_WAITING: u8 = 2;

/// A node's worker time since the start, in nanoseconds.
#[derive(Clone, Copy, Default)]
struct NodeTimes {
    computing: u64,
    waiting: u64,
    blocked_output: u64,
    handoff: u64,
}

/// Moves what a worker has measured into its node's totals. Returns the
/// sample for the scalers: time held up on budgets and pools counts as
/// blocked there, and time waiting for a handoff as waiting.
fn take_worker_sample(stats: &WorkerStats, times: &mut NodeTimes) -> NodeSample {
    let process_nanos = stats.process_nanos.swap(0, Ordering::Relaxed);
    let wait_nanos = stats.wait_nanos.swap(0, Ordering::Relaxed);
    let blocked_nanos = stats.blocked_nanos.swap(0, Ordering::Relaxed);
    let resource_nanos = stats.resource_blocked_nanos.swap(0, Ordering::Relaxed);
    let handoff_nanos = stats.handoff_nanos.swap(0, Ordering::Relaxed);
    times.computing += process_nanos;
    times.waiting += wait_nanos;
    times.blocked_output += blocked_nanos;
    times.handoff += handoff_nanos;
    NodeSample {
        process_nanos,
        wait_nanos: wait_nanos.saturating_add(handoff_nanos),
        blocked_nanos: blocked_nanos.saturating_add(resource_nanos),
        cpu_nanos: stats.cpu_nanos.swap(0, Ordering::Relaxed),
        cpu_items: stats.cpu_items.swap(0, Ordering::Relaxed),
        processed_items: stats.processed_items.swap(0, Ordering::Relaxed),
        occupied_nanos: 0.0,
    }
}

impl WorkerStats {
    fn reset(&self) {
        self.resource_blocked_nanos.store(0, Ordering::Relaxed);
        self.handoff_nanos.store(0, Ordering::Relaxed);
        self.phase.store(PHASE_IDLE, Ordering::Relaxed);
        self.process_nanos.store(0, Ordering::Relaxed);
        self.wait_nanos.store(0, Ordering::Relaxed);
        self.blocked_nanos.store(0, Ordering::Relaxed);
        self.cpu_nanos.store(0, Ordering::Relaxed);
        self.cpu_items.store(0, Ordering::Relaxed);
        self.off_cpu_sample.store(0, Ordering::Relaxed);
        self.processed_items.store(0, Ordering::Relaxed);
        self.held_up_nanos.store(0, Ordering::Relaxed);
        self.in_item_nanos.store(0, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ScaleDirection {
    Add,
    Remove,
    Merge,
}

enum PendingScale {
    Add {
        worker_id: usize,
        node_index: usize,
    },
    Remove {
        worker_id: usize,
        node_index: usize,
    },
    MergeDown {
        source_worker_id: usize,
        target_worker_id: usize,
        node_index: usize,
        state_receiver: Option<channel::Receiver<BoxedAny>>,
        waiting_for_target: bool,
    },
}

impl NodeControl {
    /// The fewest and the most workers the node's settings allow, or the
    /// limits set through `PipefitterControl` in their place.
    fn worker_limits(&self) -> (usize, usize) {
        #[cfg(feature = "control")]
        if let Some((min, max)) = self.limit_override {
            return (min.max(1), max);
        }
        match self.thread_policy {
            ResolvedThreadPolicy::Fixed(count) => (count, count),
            ResolvedThreadPolicy::Scalable(policy) => (1, policy.max_threads),
            ResolvedThreadPolicy::ImplicitSupport => (1, usize::MAX),
        }
    }
}

#[cfg_attr(test, derive(Clone))]
struct NodeControl {
    is_external: bool,
    is_weighted_branch: bool,
    is_anchor: bool,
    thread_policy: ResolvedThreadPolicy,
    processed_count: u64,
    busy_ratio: f64,
    service_time_ewma: f64,
    per_worker_throughput: f64,
    desired_workers: usize,
    backlog_seconds: f64,
    last_sample_processed: u64,
    last_sample_cpu_nanos: u64,
    last_sample_cpu_items: u64,
    /// Worker time spent on items in the last sample, by the clock.
    last_sample_process_nanos: u64,
    /// This sample's per-worker measurements of time off the processors per
    /// item, in nanoseconds.
    off_cpu_samples: Vec<cputime::OffCpu>,
    /// Time the node's workers were occupied (not waiting for input, not held
    /// up by a full output link) and the items they finished, both as
    /// sums that fade as items are finished. Their ratio is the time a worker
    /// is taken up per item, and unlike `service_time_ewma` it also counts
    /// items still in progress, such as those of workers queueing for a lock.
    occupied_nanos: f64,
    /// Occupied time of the samples since the last one that finished an item.
    occupied_pending: f64,
    /// Occupied time as a share of the workers' time, smoothed over samples.
    working_share: f64,
    occupied_items: f64,
    /// The last ratio of the two that was backed by at least one item, in
    /// seconds; zero until there is one. Kept while the node is idle.
    occupied_service_secs: f64,
    /// This sample's occupied time and the items it covers, for the profile;
    /// both zero while the node settles after a change of workers.
    last_sample_occupied_nanos: f64,
    last_sample_occupied_items: u64,
    /// Whether the last sample was one of those a node is given to settle
    /// after a change of its workers. Its items are known and its time is
    /// not, so nothing is judged by it. `settling` itself ends with the last
    /// such sample.
    last_sample_settling: bool,
    /// What workers that have left the node measured between the last
    /// sample and leaving, not yet in the profile: time taken up, items,
    /// processor time and the items it was measured over.
    left_for_profile: (f64, u64, u64, u64),
    scaling_state: NodeScalingState,
    settling: bool,
    settle_samples: u32,
    settle_observed_work: bool,
    scale_down_eligible_since: Option<Instant>,
    /// Anchor scaling, a node without thread settings: since when it has had
    /// more workers than are wanted for it.
    over_desired_since: Option<Instant>,
    /// Workers that were asked to leave and have not yet.
    leaving: usize,
    last_anchor_pressure_reason: Option<AnchorPressureReason>,
    last_operation: Option<(ScaleDirection, Instant)>,
    times: NodeTimes,
    /// Worker limits set through `PipefitterControl`.
    #[cfg(feature = "control")]
    limit_override: Option<(usize, usize)>,
}

#[derive(Default)]
struct NodeSample {
    process_nanos: u64,
    wait_nanos: u64,
    blocked_nanos: u64,
    cpu_nanos: u64,
    cpu_items: u64,
    processed_items: u64,
    /// Time the workers were taken up: see `collect_node_samples`.
    occupied_nanos: f64,
}

#[derive(Clone, Debug)]
struct LinkControl {
    last_arrivals: u64,
    last_drains: u64,
    /// Arrivals during the last sample.
    delta_arrivals: u64,
    len: usize,
    previous_len: usize,
    smoothed_len: f64,
    arrival_rate: f64,
    drain_rate: f64,
    net_rate: f64,
    trend: QueueTrend,
    /// How full a bounded link is, smoothed: 1 at its bound. 0 for a link
    /// without one.
    fill: f64,
    /// Whether an item has ever arrived, so that the figures above are
    /// measured.
    known: bool,
}

impl LinkControl {
    /// Whether the link's bound holds its senders back. Arrivals are then no
    /// faster than drains whatever the senders have to give, and the queue
    /// does not grow: the rates and the trend say nothing of the demand.
    fn is_full(&self) -> bool {
        self.fill >= FULL_LINK
    }
}

impl Default for LinkControl {
    fn default() -> Self {
        Self {
            last_arrivals: 0,
            last_drains: 0,
            delta_arrivals: 0,
            len: 0,
            previous_len: 0,
            smoothed_len: 0.0,
            arrival_rate: 0.0,
            drain_rate: 0.0,
            net_rate: 0.0,
            trend: QueueTrend::Starved,
            fill: 0.0,
            known: false,
        }
    }
}

fn resolve_scale_policy<E>(node: &str, mut policy: NodeScalePolicy) -> Result<ResolvedScalePolicy, E>
where
    E: Debug + Display + Send + 'static,
{
    let available = thread::available_parallelism()
        .map(|value| value.get())
        .unwrap_or(1)
        .max(1);
    if policy.max_threads == 0 {
        policy.max_threads = available;
    }
    if policy.initial_threads == 0 {
        policy.initial_threads = policy.max_threads.div_ceil(2).max(1);
    }
    if policy.max_threads == 0 || policy.initial_threads == 0 {
        return Err(PipefitterError::InvalidThreadCount);
    }
    let reject = |field: &str, value: f64, wants: &str| {
        Err(PipefitterError::InvalidGraph {
            message: format!("node `{node}`: NodeScalePolicy::{field} is {value}, it has to be {wants}"),
        })
    };
    let (target, low, ratio) =
        (policy.target_queue_seconds, policy.low_queue_seconds, policy.underutilized_busy_ratio);
    // 0 and infinity work: any backlog is too much, and none is.
    for (field, value) in [("target_queue_seconds", target), ("low_queue_seconds", low)] {
        if !(value >= 0.0) {
            return reject(field, value, "0 or a number above it");
        }
    }
    if !(0.0..=1.0).contains(&ratio) {
        return reject("underutilized_busy_ratio", ratio, "from 0 to 1");
    }
    Ok(ResolvedScalePolicy {
        max_threads: policy.max_threads,
        initial_threads: policy.initial_threads.min(policy.max_threads),
        target_queue_seconds: policy.target_queue_seconds,
        low_queue_seconds: policy.low_queue_seconds,
        scale_down_after: policy.scale_down_after,
        underutilized_busy_ratio: policy.underutilized_busy_ratio,
    })
}

/// Whether the items on `link` arrive in the same order every run, in epoch
/// mode: written by the input with one epoch source, by a node that releases
/// in tag order (ordered, join, zip), or by a node limited to one worker
/// whose own input arrives in order. The one-worker nodes relied on are
/// added to `pinned`.
fn epoch_link_in_order<E>(
    link: usize,
    input_link: usize,
    epoch_sources: usize,
    stages: &[GraphNodeSpec<E>],
    link_producers: &[Vec<usize>],
    pinned: &mut Vec<usize>,
) -> bool
where
    E: Debug + Display + Send + 'static,
{
    let producers = &link_producers[link];
    if link == input_link {
        return producers.is_empty() && epoch_sources == 1;
    }
    let [producer] = producers[..] else {
        return false;
    };
    let stage = &stages[producer];
    if stage.stage.as_ref().is_some_and(|node| node.epoch_hook().is_some()) && !stage.options.commutative {
        return true;
    }
    let hints = &stage.thread_hints;
    let one_worker = hints.fixed_threads == Some(1)
        || (hints.fixed_threads.is_none() && hints.max_threads == Some(1));
    if !one_worker || stage.options.partition.is_some() {
        return false;
    }
    pinned.push(producer);
    epoch_link_in_order(stage.input_link, input_link, epoch_sources, stages, link_producers, pinned)
}

fn resolve_thread_policy<E>(
    node: &str,
    is_anchor: bool,
    hints: ThreadPolicyHints,
) -> Result<ResolvedThreadPolicy, E>
where
    E: Debug + Display + Send + 'static,
{
    if let Some(fixed_threads) = hints.fixed_threads {
        if fixed_threads == 0 {
            return Err(PipefitterError::InvalidThreadCount);
        }
        return Ok(ResolvedThreadPolicy::Fixed(fixed_threads));
    }

    let needs_scalable = hints.scale_policy.is_some()
        || hints.max_threads.is_some()
        || hints.initial_threads.is_some()
        || is_anchor;

    if needs_scalable {
        let mut policy = hints.scale_policy.unwrap_or_default();
        if let Some(max_threads) = hints.max_threads {
            policy.max_threads = max_threads;
        }
        if let Some(initial_threads) = hints.initial_threads {
            policy.initial_threads = initial_threads;
        }
        return Ok(ResolvedThreadPolicy::Scalable(resolve_scale_policy(node, policy)?));
    }

    Ok(ResolvedThreadPolicy::ImplicitSupport)
}

fn build_node_controls<E>(nodes: &[RuntimeNode<E>]) -> Vec<NodeControl>
where
    E: Debug + Display + Send + 'static,
{
    nodes
        .iter()
        .map(|node| NodeControl {
            is_external: node.is_external,
            is_weighted_branch: node.weighted_branch_config.is_some(),
            is_anchor: node.is_anchor,
            thread_policy: node.thread_policy,
            processed_count: 0,
            busy_ratio: 0.0,
            service_time_ewma: 0.0,
            per_worker_throughput: 0.0,
            desired_workers: 1,
            backlog_seconds: 0.0,
            last_sample_processed: 0,
            last_sample_cpu_nanos: 0,
            last_sample_cpu_items: 0,
            last_sample_process_nanos: 0,
            off_cpu_samples: Vec::new(),
            occupied_nanos: 0.0,
            occupied_pending: 0.0,
            working_share: 0.0,
            occupied_items: 0.0,
            occupied_service_secs: 0.0,
            last_sample_occupied_nanos: 0.0,
            last_sample_occupied_items: 0,
            last_sample_settling: false,
            left_for_profile: (0.0, 0, 0, 0),
            scaling_state: NodeScalingState::Eligible,
            settling: false,
            settle_samples: 0,
            settle_observed_work: false,
            scale_down_eligible_since: None,
            over_desired_since: None,
            leaving: 0,
            last_anchor_pressure_reason: None,
            last_operation: None,
            times: NodeTimes::default(),
            #[cfg(feature = "control")]
            limit_override: None,
        })
        .collect()
}

fn resolve_global_worker_cap(
    configured: Option<usize>,
    node_count: usize,
    required_base: usize,
    flow_scaling: bool,
) -> usize {
    let available = thread::available_parallelism()
        .map(|value| value.get())
        .unwrap_or(1)
        .max(1);
    // Flow scaling budgets processor time, so its thread cap is only a
    // safety limit and leaves room for nodes that mostly wait.
    let per_core = if flow_scaling { FLOW_THREADS_PER_CORE } else { 2 };
    configured
        .unwrap_or_else(|| available.saturating_mul(per_core).max(node_count))
        .max(node_count)
        .max(required_base)
}

fn startup_worker_count(policy: ResolvedThreadPolicy) -> (usize, usize) {
    match policy {
        ResolvedThreadPolicy::Fixed(count) => (count, 0),
        ResolvedThreadPolicy::Scalable(policy) => (1, policy.initial_threads.saturating_sub(1)),
        ResolvedThreadPolicy::ImplicitSupport => (1, 0),
    }
}

fn required_base_workers<E>(nodes: &[RuntimeNode<E>]) -> usize
where
    E: Debug + Display + Send + 'static,
{
    nodes
        .iter()
        .map(|node| {
            if node.is_external {
                0
            } else if node.weighted_branch_config.is_some() {
                1
            } else {
                startup_worker_count(node.thread_policy).0
                    + startup_worker_count(node.thread_policy).1
            }
        })
        .sum()
}

fn validate_graph_is_acyclic<E>(stages: &[GraphNodeSpec<E>]) -> Result<(), E>
where
    E: Debug + Display + Send + 'static,
{
    let mut adjacency = vec![Vec::<usize>::new(); stages.len()];
    for (producer_index, producer) in stages.iter().enumerate() {
        for (consumer_index, consumer) in stages.iter().enumerate() {
            if producer
                .output_links.contains(&consumer.input_link)
            {
                adjacency[producer_index].push(consumer_index);
            }
        }
    }

    fn visit(
        node: usize,
        adjacency: &[Vec<usize>],
        temporary: &mut [bool],
        permanent: &mut [bool],
    ) -> bool {
        if permanent[node] {
            return false;
        }
        if temporary[node] {
            return true;
        }
        temporary[node] = true;
        for child in &adjacency[node] {
            if visit(*child, adjacency, temporary, permanent) {
                return true;
            }
        }
        temporary[node] = false;
        permanent[node] = true;
        false
    }

    let mut temporary = vec![false; stages.len()];
    let mut permanent = vec![false; stages.len()];
    for index in 0..stages.len() {
        if visit(index, &adjacency, &mut temporary, &mut permanent) {
            return Err(PipefitterError::InvalidGraph {
                message: "graph cycles are not supported".to_string(),
            });
        }
    }
    Ok(())
}

/// A running pipeline.
///
/// [`Pipefitter::start`] starts a supervisor thread (`pipe-supervisor`), which
/// samples the queues, scales the nodes and publishes telemetry, and a pool of
/// worker threads (`pipe-worker-N`) that it assigns to nodes. A run then
/// goes:
///
/// 1. feed it through [`Pipefitter::sender`] and collect results through
///    [`Pipefitter::receiver`], from as many threads as needed;
/// 2. call [`Pipefitter::shutdown`] when there is no more input: what is queued is
///    still processed;
/// 3. keep receiving until the receiver reports `Closed`;
/// 4. call [`Pipefitter::join`], which waits for the threads and returns `Ok(())`
///    or the error that stopped the run.
///
/// For a finite batch, [`Pipefitter::run_all`] does all four. It consumes the
/// pipeline, so nothing else can be called while it runs: to read
/// [`Pipefitter::get_telemetry`] during a run, write the loop above with `sender()`
/// and `receiver()`.
///
/// Things to know:
///
/// - The pipeline does not end by itself. Dropping every sender is not a
///   shutdown, and a receiver waits until `shutdown()`, `abort()` or a
///   failure.
/// - There is no `Drop`: a `Pipefitter` dropped without `shutdown`, `abort` or
///   `join` leaves its threads running. End every pipeline with `join`.
/// - An error or a panic in any node stops the whole pipeline; `join` returns
///   it.
/// - Outputs come in arrival order, not input order.
pub struct Pipefitter<In, Out, E = String>
where
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    sender: PipefitterSender<In>,
    receiver: PipefitterReceiver<Out>,
    shutdown: Arc<AtomicBool>,
    abort: Arc<AtomicBool>,
    snapshot: Arc<RwLock<PipefitterSnapshot>>,
    profile: Arc<parking_lot::Mutex<profile::Profile>>,
    /// Items waiting now on the input link, and in all the links together,
    /// read from the queues themselves and not from the last sample.
    backlog: Arc<BacklogFn>,
    unit_scale: Arc<UnitScale>,
    seeded: bool,
    supervisor: Option<JoinHandle<Result<SupervisorResult, E>>>,
    external_nodes: Vec<Option<UntypedExternalNode>>,
    state_return_stage: Option<Arc<dyn DynNode<E>>>,
    epoch: Option<Arc<EpochRuntime>>,
    wake: channel::Sender<WorkerEvent<E>>,
    /// How often telemetry is sampled (used by `run_all`).
    sample_interval: Duration,
    #[cfg(feature = "control")]
    control: control::PipefitterControl,
    #[cfg(feature = "error-policy")]
    error_reports: Option<channel::Receiver<error_policy::NodeError<E>>>,
    #[cfg(feature = "error-policy")]
    error_tallies: Vec<Arc<error_policy::ErrorTally>>,
}

impl<In, Out, E> Pipefitter<In, Out, E>
where
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    /// Checks the graph, makes the links, and starts the supervisor and every
    /// node's starting workers. It returns when those threads have been
    /// started and the first telemetry is there to read.
    ///
    /// It does not wait for [`Node::init`], which each worker runs afterwards
    /// on its own thread: an error from `init` stops the pipeline and is
    /// returned by [`Pipefitter::join`]. (The one state of an [`ordered_node`] is
    /// made here, and its error returned here.)
    ///
    /// Errors: [`PipefitterError::NoNodes`]; [`PipefitterError::InvalidGraph`], with a
    /// message naming the rule that was broken;
    /// [`PipefitterError::InvalidThreadCount`];
    /// [`PipefitterError::InvalidWeightedBranchConfig`];
    /// [`PipefitterError::MissingStateMerge`]; [`PipefitterError::Telemetry`] when the
    /// CSV log cannot be created (its file must not exist yet);
    /// [`PipefitterError::SpawnFailed`]; and [`PipefitterError::Internal`] if the
    /// starting workers cannot be started, or are not within 10 s.
    ///
    /// A graph made by `finish_with_state` or `finish_with_merged_state` is
    /// started with [`PipefitterWithState::start`] instead.
    pub fn start(config: PipefitterConfig, graph: PipelineGraph<In, Out, E>) -> Result<Self, E> {
        let sample_interval = config.sample_interval;
        if graph.nodes.is_empty() {
            return Err(PipefitterError::NoNodes);
        }

        let PipelineGraph {
            input_link,
            output_link,
            link_count,
            nodes: mut stages,
            external_count,
            state_return,
            #[cfg(feature = "flowline")]
            flowline_links,
            extras,
            ..
        } = graph;

        // Zip inputs: the producer of each zip input link writes straight into
        // the zip's own link, as producer `input index`.
        let mut src_overrides: Vec<(usize, usize, u32)> = Vec::new();
        for &(from, to, side) in &extras.zip_aliases {
            if from == input_link || from == output_link {
                return Err(PipefitterError::InvalidGraph {
                    message: "epoch zip inputs must be node outputs, not `input` or `output`"
                        .to_string(),
                });
            }
            let producers: Vec<usize> = stages
                .iter()
                .enumerate()
                .filter_map(|(index, stage)| stage.output_links.contains(&from).then_some(index))
                .collect();
            if producers.len() != 1 || stages.iter().any(|stage| stage.input_link == from) {
                return Err(PipefitterError::InvalidGraph {
                    message: "each epoch zip input must be produced by exactly one node and feed nothing else"
                        .to_string(),
                });
            }
            for link in &mut stages[producers[0]].output_links {
                if *link == from {
                    *link = to;
                }
            }
            src_overrides.push((producers[0], to, side));
        }

        if input_link >= link_count || output_link >= link_count {
            return Err(PipefitterError::InvalidGraph {
                message: "input or output link is outside the graph".to_string(),
            });
        }

        for stage in &stages {
            if stage.input_link >= link_count {
                return Err(PipefitterError::InvalidGraph {
                    message: format!("node `{}` references a missing link", stage.name),
                });
            }
            for &output_link in &stage.output_links {
                if output_link >= link_count {
                    return Err(PipefitterError::InvalidGraph {
                        message: format!("node `{}` references a missing link", stage.name),
                    });
                }
            }
            if let Some(config) = &stage.weighted_branch_config {
                validate_weighted_branch_config(&stage.name, config)?;
                if stage.output_links.len() != 2 {
                    return Err(PipefitterError::InvalidGraph {
                        message: format!(
                            "weighted branch `{}` must have exactly two output links",
                            stage.name
                        ),
                    });
                }
                #[cfg(feature = "flowline")]
                for (link_index, &output_link) in stage.output_links.iter().enumerate() {
                    if flowline_links.contains_key(&output_link) {
                        return Err(PipefitterError::UnsupportedWeightedBranchFlowlineOutput {
                            branch: stage.name.clone(),
                            link: link_index,
                        });
                    }
                }
            } else if stage.output_links.len() != 1 {
                return Err(PipefitterError::InvalidGraph {
                    message: format!("node `{}` must have exactly one output link", stage.name),
                });
            }
        }
        validate_graph_is_acyclic(&stages)?;
        // A link with room for so much and no reader stops the node that
        // writes it for ever once it is full.
        for stage in &stages {
            for &link in &stage.output_links {
                if link == output_link || stages.iter().any(|reader| reader.input_link == link) {
                    continue;
                }
                let limit = if extras.bounded_links.iter().any(|(index, _)| *index == link) {
                    "bounded"
                } else if extras.byte_bounds.iter().any(|(index, _)| *index == link) {
                    "bounded by bytes"
                } else if extras.link_budgets.iter().any(|(index, _)| *index == link) {
                    "charged to a budget"
                } else {
                    continue;
                };
                return Err(PipefitterError::InvalidGraph {
                    message: format!(
                        "node `{}` writes link {link}, which is {limit} and which nothing reads: \
                         the node would wait for ever once it is full. Read the link with a node, \
                         finish the graph with it as the output, or leave it without a limit",
                        stage.name
                    ),
                });
            }
        }

        let return_state_node_index = if let Some(config) = state_return {
            let producers: Vec<_> = stages
                .iter()
                .enumerate()
                .filter_map(|(index, stage)| {
                    stage
                        .output_links.contains(&output_link)
                        .then_some(index)
                })
                .collect();
            if producers.len() != 1 {
                return Err(PipefitterError::InvalidGraph {
                    message:
                        "return_state requires exactly one managed node to feed `output`"
                            .to_string(),
                });
            }
            let node_index = producers[0];
            let stage = &stages[node_index];
            if stage.external_index.is_some()
                || stage.weighted_branch_config.is_some()
                || stage.stage.is_none()
            {
                return Err(PipefitterError::InvalidGraph {
                    message:
                        "return_state requires the final output producer to be a managed node"
                            .to_string(),
                });
            }
            let stage_impl = stage.stage.as_ref().expect("managed state exists");
            if config.require_merge && !stage_impl.can_merge_state() {
                return Err(PipefitterError::MissingStateMerge {
                    node: stage.name.clone(),
                });
            }
            Some(node_index)
        } else {
            None
        };
        let state_return_stage = return_state_node_index
            .and_then(|index| stages[index].stage.as_ref().cloned());

        let anchor_count = stages.iter().filter(|stage| stage.is_anchor).count();
        if anchor_count == 0 && config.global_worker_cap == Some(0) {
            return Err(PipefitterError::InvalidGraph {
                message: "graphs without anchor nodes require a finite non-zero worker cap".to_string(),
            });
        }

        let shutdown = Arc::new(AtomicBool::new(false));
        let abort = Arc::new(AtomicBool::new(false));
        let (internal_failure_sender, internal_failure_receiver) = channel::unbounded();
        let lease_runtime = LeaseRuntime {
            shutdown: Arc::clone(&shutdown),
            abort: Arc::clone(&abort),
            internal_failure: internal_failure_sender.clone(),
        };

        let mut links = Vec::with_capacity(link_count);
        for link_index in 0..link_count {
            let bounded = extras
                .bounded_links
                .iter()
                .find(|(index, _)| *index == link_index)
                .map(|(_, capacity)| *capacity);
            #[cfg(feature = "flowline")]
            let kind = if let Some(capacity) = bounded {
                if flowline_links.contains_key(&link_index) {
                    return Err(PipefitterError::InvalidGraph {
                        message: format!("link {link_index} cannot be both bounded and flowline"),
                    });
                }
                bounded_link_kind(capacity, &abort)?
            } else if let Some(cfg) = flowline_links.get(&link_index) {
                let flowline = Arc::new(
                    flowline::Flowline::<Message>::builder().build(),
                );
                LinkKind::Flowline {
                    lease: Some(Arc::new(FlowlineLease(Arc::clone(&flowline)))),
                    flowline,
                    low: cfg.water_low,
                    high: cfg.water_high,
                }
            } else {
                let (sender, receiver) = channel::unbounded::<Message>();
                LinkKind::Standard {
                    sender: Some(sender),
                    receiver,
                }
            };
            #[cfg(not(feature = "flowline"))]
            let kind = if let Some(capacity) = bounded {
                bounded_link_kind(capacity, &abort)?
            } else {
                let (sender, receiver) = channel::unbounded::<Message>();
                LinkKind::Standard {
                    sender: Some(sender),
                    receiver,
                }
            };
            links.push(Link {
                stats: Arc::new(LinkStats::default()),
                capacity: bounded,
                kind,
                policy: None,
                router: None,
                router_lease: None,
            });
        }

        // Links that weigh, bound by bytes, charge a budget or route by key.
        let mut resources = extras.resources.clone();
        for &(index, _) in extras
            .byte_bounds
            .iter()
            .chain(extras.item_bytes.iter())
        {
            if index >= link_count {
                return Err(PipefitterError::InvalidGraph {
                    message: format!("link {index} is outside the graph"),
                });
            }
        }
        for link_index in 0..link_count {
            let weigh = extras
                .link_weights
                .iter()
                .find(|(index, _)| *index == link_index)
                .map(|(_, weigh)| weigh.0.clone());
            let byte_bound = extras
                .byte_bounds
                .iter()
                .find(|(index, _)| *index == link_index)
                .map(|(_, bytes)| *bytes);
            let budget = extras
                .link_budgets
                .iter()
                .find(|(index, _)| *index == link_index)
                .map(|(_, budget)| budget.clone());
            let partition = stages
                .iter()
                .find(|stage| stage.input_link == link_index && stage.options.partition.is_some())
                .and_then(|stage| stage.options.partition.clone());
            if weigh.is_none() && byte_bound.is_none() && budget.is_none() && partition.is_none() {
                continue;
            }
            #[cfg(feature = "flowline")]
            if matches!(links[link_index].kind, LinkKind::Flowline { .. }) {
                return Err(PipefitterError::InvalidGraph {
                    message: format!(
                        "link {link_index} is a flowline link: it cannot be weighted, byte-bounded, charged or partitioned"
                    ),
                });
            }
            if weigh.is_none() && (byte_bound.is_some() || budget.is_some()) {
                return Err(PipefitterError::InvalidGraph {
                    message: format!(
                        "link {link_index} has a byte bound or a budget but no weight: call `weigh_link` or `weighted_link` for it"
                    ),
                });
            }
            if partition.is_some()
                && (link_index == output_link
                    || stages
                        .iter()
                        .filter(|stage| stage.input_link == link_index)
                        .count()
                        != 1)
                {
                    return Err(PipefitterError::InvalidGraph {
                        message: format!(
                            "link {link_index} feeds a keyed node: that node must be its only reader"
                        ),
                    });
                }
            if let Some(&(_, declared)) = extras
                .item_bytes
                .iter()
                .find(|(index, _)| *index == link_index)
                && let Some(budget) = &budget
                    && declared > budget.tightest_capacity() {
                        let node = stages
                            .iter()
                            .find(|stage| stage.output_links.contains(&link_index))
                            .map(|stage| stage.name.as_str())
                            .unwrap_or("input");
                        return Err(PipefitterError::InvalidGraph {
                            message: format!(
                                "`{node}` cannot hold one item of link {link_index} ({declared} bytes): budget `{}` allows {}",
                                budget.name(),
                                budget.tightest_capacity()
                            ),
                        });
                    }
            let count_bound = extras
                .bounded_links
                .iter()
                .find(|(index, _)| *index == link_index)
                .map(|(_, capacity)| *capacity);
            // The gate does the bounding on these links, so the channel
            // underneath is unbounded.
            if weigh.is_some() || partition.is_some() {
                if matches!(links[link_index].kind, LinkKind::Bounded { .. }) {
                    let (sender, receiver) = channel::unbounded::<Message>();
                    links[link_index].kind = LinkKind::Standard {
                        sender: Some(sender),
                        receiver,
                    };
                }
                if weigh.is_some() || count_bound.is_some() {
                    links[link_index].policy = Some(Arc::new(weight::LinkPolicy {
                        weigh,
                        budget,
                        gate: weight::Gate::new(count_bound, byte_bound),
                        cancel: Arc::clone(&abort),
                        stop: (link_index == input_link).then(|| Arc::clone(&shutdown)),
                        on_cancelled: (link_index != input_link).then(|| {
                            let failures = internal_failure_sender.clone();
                            let abort = Arc::clone(&abort);
                            Box::new(move |budget: &str| {
                                let _ = failures.send(InternalFailure::internal(format!(
                                    "budget `{budget}` was cancelled while an item waited for it"
                                )));
                                abort.store(true, Ordering::Release);
                            }) as Box<dyn Fn(&str) + Send + Sync>
                        }),
                        recent: Default::default(),
                        first: Default::default(),
                    }));
                }
            }
            if let Some(partition) = partition {
                let router = Arc::new(keyed::Router::new(partition.0));
                links[link_index].router_lease =
                    Some(Arc::new(keyed::RouterLease(Arc::clone(&router))));
                links[link_index].router = Some(router);
            }
        }
        for stage in &stages {
            for (budget, bytes) in &stage.options.requires {
                resources.add_budget(budget);
                if *bytes > budget.tightest_capacity() {
                    return Err(PipefitterError::InvalidGraph {
                        message: format!(
                            "node `{}` needs {bytes} bytes of budget `{}` for one item: the budget allows {}",
                            stage.name,
                            budget.name(),
                            budget.tightest_capacity()
                        ),
                    });
                }
            }
        }
        resources.attach_abort(&abort);
        let track_resources = !resources.is_empty();

        let input_sender = links[input_link].make_output();
        let output_receiver = links[output_link].make_input();
        let input_stats = links[input_link].stats.counters();
        let output_stats = links[output_link].stats.counters();

        for &(index, _) in &extras.bounded_links {
            if index >= link_count {
                return Err(PipefitterError::InvalidGraph {
                    message: format!("bounded link {index} is outside the graph"),
                });
            }
        }

        // Producers of each link, in node order; a producer's rank is its
        // `src` (input index) on that link.
        let mut link_producers = vec![Vec::<usize>::new(); link_count];
        for (index, stage) in stages.iter().enumerate() {
            for &link in &stage.output_links {
                link_producers[link].push(index);
            }
        }
        let src_of = |node: usize, link: usize| -> u32 {
            if let Some(&(_, _, side)) = src_overrides
                .iter()
                .find(|(producer, to, _)| *producer == node && *to == link)
            {
                return side;
            }
            link_producers[link]
                .iter()
                .position(|&producer| producer == node)
                .unwrap_or(0) as u32
        };
        let epoch_sources = extras.epoch_sources.unwrap_or(1);
        if epoch_sources == 0 || epoch_sources > u32::MAX as usize {
            return Err(PipefitterError::InvalidGraph {
                message: "epoch_sources must be at least 1".to_string(),
            });
        }
        // The pipeline input has one producer per epoch sender.
        let link_producer_count = |link: usize| -> usize {
            link_producers[link].len() + if link == input_link { epoch_sources } else { 0 }
        };
        let mut node_extras: Vec<NodeExtra> = stages
            .iter()
            .enumerate()
            .map(|(index, stage)| NodeExtra {
                core_affinity: stage.options.core_affinity.clone(),
                epoch_port: None,
                out_srcs: stage
                    .output_links
                    .iter()
                    .map(|&link| src_of(index, link))
                    .collect(),
                in_producers: link_producer_count(stage.input_link) as u64,
                fanout: stage.options.fanout,
                commutative: stage.options.commutative,
                tag_access: stage.tag_access,
                track_resources,
            })
            .collect();
        let epochs_enabled = extras.epochs
            || stages.iter().any(|stage| {
                stage
                    .stage
                    .as_ref()
                    .is_some_and(|stage| stage.epoch_hook().is_some())
            });
        if epochs_enabled {
            if stages.iter().any(|stage| stage.external_index.is_some()) {
                return Err(PipefitterError::InvalidGraph {
                    message: "epoch mode does not support external nodes".to_string(),
                });
            }
            #[cfg(feature = "flowline")]
            if !flowline_links.is_empty() {
                return Err(PipefitterError::InvalidGraph {
                    message: "epoch mode does not support flowline links".to_string(),
                });
            }
            for stage in &stages {
                if link_producer_count(stage.input_link) == 0 {
                    return Err(PipefitterError::InvalidGraph {
                        message: format!(
                            "epoch mode: node `{}` reads a link nothing writes to",
                            stage.name
                        ),
                    });
                }
            }
            for link in 0..link_count {
                if link != output_link
                    && !link_producers[link].is_empty()
                    && !stages.iter().any(|stage| stage.input_link == link)
                {
                    return Err(PipefitterError::InvalidGraph {
                        message: format!("epoch mode: link {link} is written to but never read"),
                    });
                }
            }
        }
        // A keyed node carries state from item to item of a key, so its
        // results are identical at any worker count only if each key's items
        // reach it in the same order every run. The nodes that order relies
        // on are kept to one worker (`single_worker_for_order`).
        let mut single_worker_for_order = vec![false; stages.len()];
        if epochs_enabled {
            for stage in &stages {
                if stage.options.partition.is_none() || stage.options.commutative {
                    continue;
                }
                let mut pinned = Vec::new();
                if !epoch_link_in_order(
                    stage.input_link,
                    input_link,
                    epoch_sources,
                    &stages,
                    &link_producers,
                    &mut pinned,
                ) {
                    return Err(PipefitterError::InvalidGraph {
                        message: format!(
                            "epoch mode: keyed node `{}` would see a key's items in a different order from run to run. Feed it from the input with one epoch source, from an ordered node, or through nodes limited to one worker; or mark it `.commutative()` if its results do not depend on that order",
                            stage.name
                        ),
                    });
                }
                for node in pinned {
                    single_worker_for_order[node] = true;
                }
            }
        }
        let epoch_link_specs: Vec<epoch::EpochLinkSpec> = (0..link_count)
            .map(|link| epoch::EpochLinkSpec {
                producers: link_producer_count(link),
                consumers: stages
                    .iter()
                    .enumerate()
                    .filter_map(|(index, stage)| (stage.input_link == link).then_some(index))
                    .collect(),
            })
            .collect();
        let epoch_node_outputs: Vec<Vec<usize>> =
            stages.iter().map(|stage| stage.output_links.clone()).collect();

        #[cfg(feature = "error-policy")]
        let (error_report_tx, error_report_rx) = {
            if stages
                .iter()
                .any(|stage| stage.options.on_error == error_policy::OnError::Report)
            {
                let (tx, rx) = channel::bounded(error_policy::REPORT_QUEUE);
                (Some(tx), Some(rx))
            } else {
                (None, None)
            }
        };
        #[cfg(feature = "error-policy")]
        let mut error_tallies = Vec::new();
        let runtime_stages: Vec<_> = stages
            .into_iter()
            .enumerate()
            .map(|(index, stage)| {
                #[cfg(feature = "error-policy")]
                let error_sink = match stage.options.on_error {
                    error_policy::OnError::Stop => None,
                    policy => {
                        if stage.stage.as_ref().is_some_and(|node| {
                            node.has_shared_state() || node.epoch_hook().is_some()
                        }) {
                            return Err(PipefitterError::InvalidGraph {
                                message: format!(
                                    "node `{}`: on_error is not supported on ordered nodes and epoch joins",
                                    stage.name
                                ),
                            });
                        }
                        let sink = Arc::new(error_policy::ErrorSink::new(
                            stage.name.clone(),
                            policy,
                            stage.options.error_limit,
                            error_report_tx.clone(),
                        ));
                        error_tallies.push(sink.tally());
                        Some(sink)
                    }
                };
                // Under flow scaling an anchor marker by itself changes
                // nothing: the node scales like any other. Explicit thread
                // hints on it still apply.
                let thread_policy = resolve_thread_policy(
                    &stage.name,
                    stage.is_anchor && !(extras.flow_scaling && !extras.fixed_mode),
                    stage.thread_hints,
                )?;
                let is_external = stage.external_index.is_some();
                Ok(RuntimeNode {
                    name: stage.name,
                    stage: stage.stage,
                    output_acquire: stage
                        .output_acquire_builder
                        .map(|builder| builder.build(lease_runtime.clone())),
                    is_anchor: stage.is_anchor,
                    thread_policy,
                    input_link: stage.input_link,
                    output_links: stage.output_links,
                    weighted_branch_config: stage.weighted_branch_config,
                    is_external,
                    external_index: stage.external_index,
                    return_state_on_exit: return_state_node_index == Some(index),
                    #[cfg(feature = "error-policy")]
                    error_sink,
                })
            })
            .collect::<Result<Vec<_>, E>>()?;
        #[cfg(feature = "error-policy")]
        drop(error_report_tx);

        let external_live = Arc::new(AtomicUsize::new(0));
        let external_busy = Arc::new(AtomicUsize::new(0));
        let mut external_nodes: Vec<Option<UntypedExternalNode>> =
            (0..external_count).map(|_| None).collect();
        for stage in &runtime_stages {
            if let Some(external_index) = stage.external_index {
                external_nodes[external_index] = Some(UntypedExternalNode {
                    name: stage.name.clone(),
                    is_input_stage: stage.input_link == input_link,
                    live: ExternalLive::new(
                        Arc::clone(&external_live),
                        stage.name.clone(),
                        Arc::clone(&abort),
                        internal_failure_sender.clone(),
                    ),
                    input: links[stage.input_link].make_input(),
                    input_stats: links[stage.input_link].stats.counters(),
                    output: links[stage.output_links[0]].make_output(),
                    output_stats: links[stage.output_links[0]].stats.counters(),
                    shutdown: Arc::clone(&shutdown),
                    abort: Arc::clone(&abort),
                    internal_failure: internal_failure_sender.clone(),
                    output_acquire: stage.output_acquire.clone(),
                    busy: Arc::clone(&external_busy),
                });
            }
        }

        let required_base = required_base_workers(&runtime_stages);
        let global_worker_cap = resolve_global_worker_cap(
            config.global_worker_cap,
            runtime_stages.len(),
            required_base,
            extras.flow_scaling && !extras.fixed_mode,
        );

        let snapshot = Arc::new(RwLock::new(PipefitterSnapshot {
            samples: 0,
            links: (0..link_count)
                .map(|index| LinkSnapshot {
                    index,
                    len: 0,
                    bytes: 0,
                    peak_bytes: 0,
                    trend: QueueTrend::Starved,
                    arrival_rate: 0.0,
                    drain_rate: 0.0,
                    net_rate: 0.0,
                    smoothed_len: 0.0,
                })
                .collect(),
            nodes: runtime_stages
                .iter()
                .enumerate()
                .map(|(index, stage)| NodeSnapshot {
                    index,
                    name: stage.name.clone(),
                    input_link: stage.input_link,
                    output_link: stage.output_links[0],
                    output_links: stage.output_links.clone(),
                    active_threads: 0,
                    processed_count: 0,
                    busy_ratio: 0.0,
                    service_time: Duration::ZERO,
                    per_worker_throughput: 0.0,
                    desired_workers: 1,
                    scaling_state: NodeScalingState::Eligible,
                    is_anchor: stage.is_anchor,
                    thread_policy_kind: thread_policy_kind(stage.thread_policy),
                    fixed_thread_count: fixed_thread_count(stage.thread_policy),
                    max_thread_count: max_thread_count(stage.thread_policy),
                    target_queue_seconds: target_queue_seconds(stage.thread_policy),
                    low_queue_seconds: low_queue_seconds(stage.thread_policy),
                    backlog_seconds: 0.0,
                    is_external: stage.is_external,
                    external_input_rate: 0.0,
                    external_output_rate: 0.0,
                    time: NodeTimeSplit::default(),
                    keys: stage
                        .stage
                        .as_ref()
                        .and_then(|stage| stage.key_stats())
                        .map(|_| KeySnapshot::default()),
                })
                .collect(),
            anchors: runtime_stages
                .iter()
                .enumerate()
                .filter(|&(_index, stage)| stage.is_anchor).map(|(index, stage)| AnchorSnapshot {
                        node_index: index,
                        node_name: stage.name.clone(),
                        active_threads: 0,
                        last_pressure_reason: None,
                    })
                .collect(),
            parked_threads: 0,
            total_active_workers: 0,
            global_worker_cap,
            budget_pressure: false,
            processor_budget_factor: 1.0,
            output_backpressure: false,
            shutdown_requested: false,
            abort_requested: false,
            pending_scale_operation: false,
            budgets: resources.budget_snapshots(),
            pools: resources.pool_snapshots(),
            caches: resources.cache_snapshots(),
            charged_bytes: 0,
            process_rss_bytes: None,
            process_peak_rss_bytes: None,
        }));

        let csv_recorder = start_telemetry_log_recorder(
            config.csv_telemetry.clone(),
            Arc::clone(&snapshot),
            internal_failure_sender.clone(),
            Arc::clone(&abort),
            input_link,
            output_link,
        )?;

        let epoch_rt = if epochs_enabled {
            let hooks: Vec<Option<Arc<dyn epoch::EpochHook>>> = runtime_stages
                .iter()
                .map(|stage| stage.stage.as_ref().and_then(|stage| stage.epoch_hook()))
                .collect();
            // Items a buffering node or the receiver holds back are weighed
            // with their input link's weight function, if it has one.
            let hold_total = Arc::new(epoch::HoldTotal::default());
            let meter_for = |link: usize| {
                links[link].policy.as_ref().and_then(|policy| {
                    policy.weigh.as_ref().map(|weigh| {
                        Arc::new(epoch::HoldMeter::new(
                            Arc::clone(weigh),
                            policy.budget.clone(),
                            Arc::clone(&hold_total),
                        ))
                    })
                })
            };
            let mut meters = Vec::new();
            for (stage, hook) in runtime_stages.iter().zip(&hooks) {
                if let (Some(hook), Some(meter)) = (hook, meter_for(stage.input_link)) {
                    hook.set_hold_meter(Arc::clone(&meter));
                    meters.push(meter);
                }
            }
            let output_meter = meter_for(output_link);
            if let Some(meter) = &output_meter {
                // Active once an epoch receiver is made (`epoch_receiver`).
                meter.set_active(false);
            }
            meters.extend(output_meter.clone());
            let rt = Arc::new(EpochRuntime::new(
                extras.epoch_window.unwrap_or(64),
                epoch_link_specs,
                epoch_node_outputs,
                hooks,
                input_link,
                output_link,
                links[output_link].make_output(),
                Arc::clone(&abort),
                Arc::clone(&shutdown),
                meters,
                output_meter,
                hold_total,
            ));
            for (index, stage) in runtime_stages.iter().enumerate() {
                let out_link = stage.output_links[0];
                let port = EpochPort {
                    rt: Arc::clone(&rt),
                    out_link,
                    out_src: node_extras[index].out_srcs[0],
                    in_producers: node_extras[index].in_producers,
                    fanout: node_extras[index].fanout,
                };
                if rt.has_hook(index) {
                    let stage_impl = stage.stage.as_ref().expect("hooked node is managed");
                    let bound = stage_impl.bind_epoch(
                        RuntimeNodeContext {
                            output: links[out_link].make_output(),
                            output_stats: links[out_link].stats.counters(),
                            output_acquire: stage.output_acquire.clone(),
                            shutdown: Arc::clone(&shutdown),
                            abort: Arc::clone(&abort),
                            internal_failure: internal_failure_sender.clone(),
                            epoch: Some(port.clone()),
                        },
                        index,
                        node_extras[index].commutative,
                    );
                    if let Err(failure) = bound {
                        rt.release_all();
                        return Err(node_failure_to_pipefitter_error_for(
                            &stage.name,
                            stage.name.clone(),
                            failure,
                        ));
                    }
                }
                node_extras[index].epoch_port = Some(port);
            }
            Some(rt)
        } else {
            None
        };

        let (worker_event_sender, worker_event_receiver) = channel::unbounded::<WorkerEvent<E>>();
        let wake = worker_event_sender.clone();
        let supervisor_snapshot = Arc::clone(&snapshot);
        let supervisor_shutdown = Arc::clone(&shutdown);
        let supervisor_abort = Arc::clone(&abort);
        #[cfg(feature = "control")]
        let (control_handle, control_commands) = {
            let (commands, receiver) = channel::unbounded();
            (
                control::PipefitterControl {
                    commands,
                    names: runtime_stages.iter().map(|stage| stage.name.clone()).collect(),
                    fixed_mode: extras.fixed_mode,
                    single_worker: single_worker_for_order.into(),
                    unmanaged: runtime_stages
                        .iter()
                        .map(|stage| stage.is_external || stage.weighted_branch_config.is_some())
                        .collect(),
                },
                receiver,
            )
        };
        let fingerprint = profile::fingerprint(
            runtime_stages
                .iter()
                .map(|stage| (stage.name.as_str(), stage.input_link, stage.output_links.as_slice())),
        );
        let stage_names: Vec<String> =
            runtime_stages.iter().map(|stage| stage.name.clone()).collect();
        let profile_cell = Arc::new(parking_lot::Mutex::new(profile::Profile::empty(
            fingerprint.clone(),
            &stage_names,
            links.len(),
        )));
        // A profile is used only by flow scaling, and only when it was
        // measured on this graph.
        let seed = extras
            .seed_profile
            .clone()
            .filter(|seed| {
                extras.flow_scaling
                    && !extras.fixed_mode
                    && seed.version == profile::PROFILE_VERSION
                    && seed.graph == fingerprint
                    && seed.nodes.len() == runtime_stages.len()
                    && seed.links.len() == links.len()
                    && seed.is_measured()
            });
        let seeded = seed.is_some();
        // The links' counters, to count what waits in them at any moment.
        // Their totals and not the queues: a copy of a link's receiver or
        // sender kept here would keep the link open after its real ends
        // were dropped.
        let backlog: Arc<BacklogFn> = {
            let stats: Vec<Arc<LinkStats>> = links.iter().map(|link| Arc::clone(&link.stats)).collect();
            Arc::new(move |head: usize| {
                let waiting = |stats: &Arc<LinkStats>| {
                    let (arrivals, drains) = stats.cells.lock().sweep();
                    arrivals.saturating_sub(drains) as usize
                };
                let head = head.min(stats.len());
                (
                    waiting(&stats[input_link]),
                    stats[..head].iter().map(waiting).sum(),
                    stats[head..].iter().map(waiting).sum(),
                )
            })
        };
        let source_held = Arc::new(AtomicU64::new(0));
        let unit_scale = Arc::new(UnitScale::default());
        let supervisor_extras = SupervisorExtras {
            node_extras,
            epoch: epoch_rt.clone(),
            fixed_mode: extras.fixed_mode,
            flow_scaling: extras.flow_scaling,
            fair_share: extras.fair_share,
            source_held: Arc::clone(&source_held),
            unit_scale: Arc::clone(&unit_scale),
            worker_event_sender,
            worker_event_receiver,
            resources: resources.clone(),
            deadlock_timeout: extras
                .deadlock_timeout
                .unwrap_or(Duration::from_secs(10)),
            external_live: Arc::clone(&external_live),
            external_busy,
            profile: Arc::clone(&profile_cell),
            seed,
            #[cfg(feature = "control")]
            control_commands,
        };
        let (startup_ready_tx, startup_ready_rx) = channel::unbounded();
        let supervisor = thread::Builder::new()
            .name("pipe-supervisor".to_string())
            .spawn(move || {
                run_supervisor(
                    config,
                    runtime_stages,
                    links,
                    input_link,
                    output_link,
                    supervisor_shutdown,
                    supervisor_abort,
                    supervisor_snapshot,
                    internal_failure_sender,
                    internal_failure_receiver,
                    csv_recorder,
                    startup_ready_tx,
                    supervisor_extras,
                )
            })
            .map_err(|source| {
                if let Some(rt) = &epoch_rt {
                    rt.release_all();
                }
                PipefitterError::SpawnFailed {
                    worker: "pipe-supervisor".to_string(),
                    source,
                }
            })?;
        if startup_ready_rx
            .recv_timeout(Duration::from_secs(10))
            .is_err()
        {
            if let Some(rt) = &epoch_rt {
                rt.release_all();
            }
            return Err(PipefitterError::Internal {
                worker: "pipe-supervisor".to_string(),
                message: "initial workers were not ready before startup completed".to_string(),
            });
        }

        Ok(Pipefitter {
            sender: PipefitterSender {
                inner: input_sender,
                stats: input_stats,
                shutdown: Arc::clone(&shutdown),
                held: source_held,
                _marker: PhantomData,
            },
            receiver: PipefitterReceiver {
                inner: output_receiver,
                stats: output_stats,
                _marker: PhantomData,
            },
            shutdown,
            abort,
            snapshot,
            profile: profile_cell,
            backlog,
            unit_scale,
            seeded,
            supervisor: Some(supervisor),
            external_nodes,
            state_return_stage,
            epoch: epoch_rt,
            wake,
            sample_interval,
            #[cfg(feature = "control")]
            control: control_handle,
            #[cfg(feature = "error-policy")]
            error_reports: error_report_rx,
            #[cfg(feature = "error-policy")]
            error_tallies,
        })
    }

    /// What the run has measured so far about each node and link, in a form
    /// a later run can start from
    /// ([`PipelineGraphBuilder::seed_profile`]). Read it after the work has
    /// drained and before [`Pipefitter::join`], which consumes the pipeline. The
    /// figures are totals over the run, refreshed once per sample; fixed mode
    /// does not sample, so its profile has no measurements
    /// ([`Profile::is_measured`]). See [`profile`].
    pub fn profile(&self) -> Profile {
        self.profile.lock().clone()
    }

    /// Whether the pipeline started from a profile. False when none was
    /// given, and when the one given was not used: it was measured on a
    /// graph with other nodes or links, has no measurements, or the graph
    /// does not use flow scaling.
    pub fn seeded(&self) -> bool {
        self.seeded
    }

    /// A handle that changes worker limits while the pipeline runs (feature
    /// `control`). Requests are applied at the supervisor's next sample.
    #[cfg(feature = "control")]
    pub fn control(&self) -> control::PipefitterControl {
        self.control.clone()
    }

    /// Errors skipped by nodes with `on_error(OnError::Report)` (feature
    /// `error-policy`). `None` when no node reports. The receiver ends once
    /// the pipeline has finished.
    #[cfg(feature = "error-policy")]
    pub fn errors(&self) -> Option<error_policy::ErrorReceiver<E>> {
        self.error_reports
            .as_ref()
            .map(|receiver| error_policy::ErrorReceiver {
                receiver: receiver.clone(),
            })
    }

    /// Errors skipped so far by each node with an error policy (feature
    /// `error-policy`).
    #[cfg(feature = "error-policy")]
    pub fn error_counts(&self) -> Vec<error_policy::ErrorCount> {
        self.error_tallies.iter().map(|tally| tally.count()).collect()
    }

    /// Epoch mode: the sender that tags items and closes epochs. There is one
    /// per pipeline, or as many as `epoch_sources(n)`; a further call fails.
    /// Plain `sender()` keeps working for untagged items.
    ///
    /// With several sources, a sender's rank is the order of these calls:
    /// the first call returns source 0, the next source 1, and items with
    /// the same seq are ordered by that rank. Take every sender on one
    /// thread, in a fixed order, and then move each to its producer thread.
    /// Calling this from the producer threads makes the ranks, and so the
    /// order of the output, depend on which thread gets here first.
    pub fn epoch_sender(&self) -> Result<EpochSender<In>, E> {
        let rt = self.epoch.as_ref().ok_or_else(|| PipefitterError::InvalidGraph {
            message: "epoch mode is not enabled (call enable_epochs() on the builder)".to_string(),
        })?;
        let Some(src) = rt.take_sender_slot() else {
            return Err(PipefitterError::InvalidGraph {
                message: "every epoch sender was already taken".to_string(),
            });
        };
        Ok(EpochSender {
            src,
            rt: Arc::clone(rt),
            inner: self.sender.inner.clone(),
            stats: self.sender.stats.clone(),
            shutdown: Arc::clone(&self.shutdown),
            epoch: 0,
            seq: 0,
            acquired: false,
            begun: false,
            _marker: PhantomData,
        })
    }

    /// Epoch mode: an ordered receiver on the pipeline output. Use one ordered
    /// receiver and do not also drain the plain receiver.
    pub fn epoch_receiver(&self) -> EpochReceiver<Out> {
        EpochReceiver {
            inner: self.receiver.inner.clone(),
            stats: self.receiver.stats.clone(),
            pending: Default::default(),
            gate: epoch::EpochGateHandle::new(),
            rt: self.epoch.clone(),
            ready: Default::default(),
            meter: self.epoch.as_ref().and_then(|rt| rt.output_meter.clone()).inspect(|meter| meter.set_active(true)),
            ready_bytes: Default::default(),
            #[cfg(feature = "epoch-data")]
            ended_data: Default::default(),
            #[cfg(feature = "epoch-data")]
            last_data: None,
            #[cfg(feature = "epoch-data")]
            marker_data: Default::default(),
        }
    }

    /// Epochs opened by the source and not yet complete at the output.
    pub fn open_epochs(&self) -> usize {
        self.epoch.as_ref().map_or(0, |rt| rt.open_epochs())
    }

    /// Epoch mode: bytes that ordered nodes, epoch joins and the epoch
    /// receiver hold back to put items in order, now and at most, as weighed
    /// by their input links' weight functions (0 on unweighted links).
    pub fn held_epoch_bytes(&self) -> (u64, u64) {
        self.epoch.as_ref().map_or((0, 0), |rt| rt.held_bytes())
    }

    /// A sender for the pipeline's input link. Call it as often as needed, or
    /// clone the result: every sender feeds the same link, and each can be
    /// moved to a producer thread.
    ///
    /// `send` returns at once when the input link is unbounded (the default),
    /// waits for room when it is bounded, and fails once `shutdown()` has been
    /// called or the pipeline has stopped. See [`PipefitterSender`]. In epoch mode
    /// this sender carries untagged items; [`Pipefitter::epoch_sender`] tags them.
    pub fn sender(&self) -> PipefitterSender<In> {
        self.sender.clone()
    }

    /// A receiver for the pipeline's output link. Call it as often as needed,
    /// or clone the result, and move receivers to consumer threads: each
    /// output goes to exactly one of them.
    ///
    /// `recv` waits for the next output, and reports `Closed` only after
    /// `shutdown()` once everything queued has been processed and received, or
    /// after an abort or a failure. See [`PipefitterReceiver`]. For results in
    /// order in epoch mode, use [`Pipefitter::epoch_receiver`] and do not also read
    /// from this one.
    pub fn receiver(&self) -> PipefitterReceiver<Out> {
        self.receiver.clone()
    }

    /// Asks for a graceful stop and returns at once.
    ///
    /// From now on a new `send` fails. Everything already accepted is still
    /// processed and its outputs delivered, a `send` that another thread was
    /// in the middle of included: one that waits for room on the input link
    /// goes in. One that waits for a budget fails instead, because nothing
    /// says that there will be room. In epoch mode an epoch that is still
    /// open ends with the items it has ([`EpochReceiver::was_cut_short`]).
    ///
    /// The rest goes in order: the nodes that read the input link stop when
    /// it is empty, and each later node stops when the nodes before it have
    /// finished and its own queue is empty. Workers then run
    /// [`Node::cleanup`], and receivers get `Closed` after the last output.
    /// While the queues drain the scaler may still add workers, but retires
    /// none.
    ///
    /// This does not wait for any of that: [`Pipefitter::join`] does. Calling it
    /// again changes nothing.
    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        let _ = self.wake.send(WorkerEvent::Stopped);
    }

    /// The count of nanoseconds senders were held back, which flow scaling
    /// reads and clears each sample. A caller that holds its own senders
    /// back before the input link adds its waits here.
    pub(crate) fn source_held(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.sender.held)
    }

    /// Where a caller that sends several of its units as one item says how
    /// many, for flow scaling ([`UnitScale`]).
    pub(crate) fn unit_scale(&self) -> Arc<UnitScale> {
        Arc::clone(&self.unit_scale)
    }

    /// Counts the items waiting in the links at the moment it is called
    /// ([`BacklogFn`]).
    pub(crate) fn backlog_fn(&self) -> Arc<BacklogFn> {
        Arc::clone(&self.backlog)
    }

    /// The profile the supervisor keeps up to date.
    pub(crate) fn profile_handle(&self) -> Arc<Mutex<Profile>> {
        Arc::clone(&self.profile)
    }

    /// The telemetry snapshot the supervisor keeps up to date.
    pub(crate) fn snapshot_handle(&self) -> Arc<RwLock<PipefitterSnapshot>> {
        Arc::clone(&self.snapshot)
    }

    /// Something that can call [`Pipefitter::shutdown`] without the pipeline.
    pub(crate) fn shutdown_fn(&self) -> Box<dyn Fn() + Send + Sync> {
        let shutdown = Arc::clone(&self.shutdown);
        let wake = self.wake.clone();
        Box::new(move || {
            shutdown.store(true, Ordering::SeqCst);
            let _ = wake.send(WorkerEvent::Stopped);
        })
    }

    /// Stops the pipeline as fast as it can, discarding work, and returns at
    /// once.
    ///
    /// Each worker stops after the item it is processing (a `process` call is
    /// not interrupted; a long one can check `ctx.is_aborting()`). Items still
    /// queued for a node are dropped; outputs already on the output link can
    /// still be received before it reads `Closed`. This pipeline's waits on
    /// full links, budgets and pools end with an error; another pipeline that
    /// shares a budget or pool with it goes on. If no node had failed before
    /// and a node returns the error of a wait that ended this way, `join`
    /// returns that error; to have it return `Ok(())`, let the node return
    /// `Ok(())` when `ctx.is_aborting()`. [`Node::cleanup`] is not called,
    /// and no state is returned.
    ///
    /// An abort is not an error: [`Pipefitter::join`] afterwards returns `Ok(())`
    /// unless a node failed. The same stop happens by itself when a node
    /// fails.
    pub fn abort(&self) {
        self.abort.store(true, Ordering::Release);
        let _ = self.wake.send(WorkerEvent::Stopped);
    }

    /// A copy of the latest telemetry snapshot: workers, rates and time split
    /// per node, queue lengths per link, budgets, pools, caches and memory.
    /// See [`PipefitterSnapshot`].
    ///
    /// The supervisor refreshes the snapshot once per sample interval (10 ms
    /// by default), so calling this more often returns the same values. In
    /// fixed mode it is refreshed on worker events and at least every 50 ms,
    /// and the sampled rates stay at zero. The call takes a read lock and
    /// clones the snapshot; it does not disturb the workers.
    ///
    /// [`Pipefitter::run_all`] consumes the pipeline, so this cannot be called
    /// during it: for telemetry during a run, feed and collect with `sender()`
    /// and `receiver()` and call this from the same loop or another thread.
    pub fn get_telemetry(&self) -> PipefitterSnapshot {
        self.snapshot.read().clone()
    }

    /// Exchanges a token from `add_external_node` for the [`ExternalNode`]
    /// handle its loop uses. Call it once per token after `start`, and move
    /// the handle to the thread that runs the loop.
    ///
    /// It panics if the handle of this token was already taken. Handles that
    /// are never taken are dropped by `join`; a handle that was taken must be
    /// dropped by its loop before [`Pipefitter::join`] can return.
    pub fn take_external_node<ExtIn, ExtOut>(
        &mut self,
        token: ExternalNodeToken<ExtIn, ExtOut>,
    ) -> ExternalNode<ExtIn, ExtOut, E>
    where
        ExtIn: Send + 'static,
        ExtOut: Send + 'static,
    {
        self.external_nodes
            .get_mut(token.index)
            .and_then(Option::take)
            .unwrap_or_else(|| panic!("external node handle {} is unavailable", token.index))
            .into_typed()
    }

    fn join_supervisor(mut self) -> Result<SupervisorResult, E> {
        self.shutdown();
        self.external_nodes.clear();
        if let Some(supervisor) = self.supervisor.take() {
            supervisor
                .join()
                .map_err(|payload| PipefitterError::WorkerPanicked {
                    worker: "pipe-supervisor".to_string(),
                    message: panic_payload_to_string(payload),
                })?
        } else {
            Ok(SupervisorResult {
                returned_states: Vec::new(),
            })
        }
    }

    /// Shuts the pipeline down and waits for it to finish.
    ///
    /// It calls [`Pipefitter::shutdown`] itself, so queued work is still processed
    /// first; to stop without finishing it, call [`Pipefitter::abort`] before. It
    /// then waits until every worker has left its node and every
    /// [`ExternalNode`] handle has been dropped.
    ///
    /// Returns `Ok(())` when the run ended without a failure. That includes a
    /// run ended by `abort()`: after an abort, `join` returns `Ok(())` if no
    /// node failed. Otherwise it returns the failure that stopped the
    /// pipeline: a node's error ([`PipefitterError::UserInit`],
    /// [`PipefitterError::UserProcess`], [`PipefitterError::UserCleanup`],
    /// [`PipefitterError::UserMerge`]), [`PipefitterError::NodePanicked`],
    /// [`PipefitterError::ExternalNode`], [`PipefitterError::NodeStuck`],
    /// [`PipefitterError::BudgetDeadlock`], [`PipefitterError::Epoch`],
    /// [`PipefitterError::Telemetry`] or [`PipefitterError::Internal`]. The first
    /// failure aborts the pipeline and is the one returned; failures that
    /// follow from it (a wait it cut short, say) are not.
    ///
    /// It waits for ever if an external node's handle is never dropped, if the
    /// output link is bounded, full and nobody receives from it, or if a
    /// `process` call never returns.
    pub fn join(self) -> Result<(), E> {
        self.join_supervisor().map(|_| ())
    }

    fn join_returned_states<State>(self) -> Result<Vec<State>, E>
    where
        State: Send + 'static,
    {
        let result = self.join_supervisor()?;
        result
            .returned_states
            .into_iter()
            .map(|state| {
                state
                    .downcast::<State>()
                    .map(|state| *state)
                    .map_err(|_| PipefitterError::Internal {
                        worker: "pipe-supervisor".to_string(),
                        message: "returned node state type mismatch".to_string(),
                    })
            })
            .collect()
    }

    fn join_merged_state<State>(self) -> Result<State, E>
    where
        State: Send + 'static,
    {
        let stage = self
            .state_return_stage
            .as_ref()
            .cloned()
            .ok_or_else(|| PipefitterError::Internal {
                worker: "pipe-supervisor".to_string(),
                message: "pipeline does not have a returned state node".to_string(),
            })?;
        if !stage.can_merge_state() {
            return Err(PipefitterError::MissingStateMerge {
                node: "returned-state node".to_string(),
            });
        }

        let mut states = self.join_supervisor()?.returned_states.into_iter();
        let mut merged = states.next().ok_or_else(|| PipefitterError::Internal {
            worker: "pipe-supervisor".to_string(),
            message: "no returned node state was collected".to_string(),
        })?;
        for state in states {
            stage
                .merge_box(merged.as_mut(), state)
                .map_err(|failure| node_failure_to_pipefitter_error("pipe-supervisor", failure))?;
        }
        merged
            .downcast::<State>()
            .map(|state| *state)
            .map_err(|_| PipefitterError::Internal {
                worker: "pipe-supervisor".to_string(),
                message: "returned node state type mismatch".to_string(),
            })
    }
}

/// A running pipeline that hands back its last node's state when it ends: a
/// [`Pipefitter`] whose `join` returns states. It is made from a graph finished
/// with [`PipelineGraphBuilder::finish_with_state`] (`MERGE = false`) or
/// [`PipelineGraphBuilder::finish_with_merged_state`] (`MERGE = true`, which
/// adds [`PipefitterWithState::join_merged`]).
///
/// Everything else works as on [`Pipefitter`], and the methods here pass straight
/// through to it. There is no `run_all`: feed it with `sender()` and collect
/// with `receiver()`.
pub struct PipefitterWithState<In, Out, State, E = String, const MERGE: bool = false>
where
    In: Send + 'static,
    Out: Send + 'static,
    State: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    inner: Pipefitter<In, Out, E>,
    _marker: PhantomData<fn() -> State>,
}

impl<In, Out, State, E, const MERGE: bool> PipefitterWithState<In, Out, State, E, MERGE>
where
    In: Send + 'static,
    Out: Send + 'static,
    State: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    /// Starts the pipeline, as [`Pipefitter::start`] does and with the same errors.
    /// Two more apply to the returned state: [`PipefitterError::InvalidGraph`]
    /// unless exactly one ordinary node (not an external node or a weighted
    /// branch) writes the output link, and [`PipefitterError::MissingStateMerge`]
    /// when the graph came from `finish_with_merged_state` and that node was
    /// not built with [`node_with_state_merge`].
    pub fn start(
        config: PipefitterConfig,
        graph: PipelineGraphWithState<In, Out, State, E, MERGE>,
    ) -> Result<Self, E> {
        Pipefitter::start(config, graph.graph).map(|inner| Self {
            inner,
            _marker: PhantomData,
        })
    }

    /// A sender for the pipeline's input link. See [`Pipefitter::sender`].
    pub fn sender(&self) -> PipefitterSender<In> {
        self.inner.sender()
    }

    /// A receiver for the pipeline's output link. See [`Pipefitter::receiver`].
    pub fn receiver(&self) -> PipefitterReceiver<Out> {
        self.inner.receiver()
    }

    /// Asks for a graceful stop: no more input, queued work is finished. See
    /// [`Pipefitter::shutdown`].
    pub fn shutdown(&self) {
        self.inner.shutdown();
    }

    /// Stops at once and discards queued work. No state is returned after an
    /// abort. See [`Pipefitter::abort`].
    pub fn abort(&self) {
        self.inner.abort();
    }

    /// What the run has measured so far, in a form a later run can start
    /// from. See [`Pipefitter::profile`].
    pub fn profile(&self) -> Profile {
        self.inner.profile()
    }

    /// Whether the pipeline started from a profile. See [`Pipefitter::seeded`].
    pub fn seeded(&self) -> bool {
        self.inner.seeded()
    }

    /// A copy of the latest telemetry snapshot. See [`Pipefitter::get_telemetry`].
    pub fn get_telemetry(&self) -> PipefitterSnapshot {
        self.inner.get_telemetry()
    }

    /// Exchanges a token for its external node's handle. See
    /// [`Pipefitter::take_external_node`].
    pub fn take_external_node<ExtIn, ExtOut>(
        &mut self,
        token: ExternalNodeToken<ExtIn, ExtOut>,
    ) -> ExternalNode<ExtIn, ExtOut, E>
    where
        ExtIn: Send + 'static,
        ExtOut: Send + 'static,
    {
        self.inner.take_external_node(token)
    }

    /// Epoch mode: the sender that tags items and closes epochs. See
    /// [`Pipefitter::epoch_sender`].
    pub fn epoch_sender(&self) -> Result<EpochSender<In>, E> {
        self.inner.epoch_sender()
    }

    /// Epoch mode: an ordered receiver on the pipeline output. See
    /// [`Pipefitter::epoch_receiver`].
    pub fn epoch_receiver(&self) -> EpochReceiver<Out> {
        self.inner.epoch_receiver()
    }

    /// Epochs opened by the source and not yet complete at the output. See
    /// [`Pipefitter::open_epochs`].
    pub fn open_epochs(&self) -> usize {
        self.inner.open_epochs()
    }

    /// See [`Pipefitter::held_epoch_bytes`].
    pub fn held_epoch_bytes(&self) -> (u64, u64) {
        self.inner.held_epoch_bytes()
    }

    /// A handle that changes worker limits while the pipeline runs (feature
    /// `control`). See `Pipefitter::control`.
    #[cfg(feature = "control")]
    pub fn control(&self) -> control::PipefitterControl {
        self.inner.control()
    }

    /// Errors skipped by nodes with `on_error(OnError::Report)` (feature
    /// `error-policy`). See `Pipefitter::errors`.
    #[cfg(feature = "error-policy")]
    pub fn errors(&self) -> Option<error_policy::ErrorReceiver<E>> {
        self.inner.errors()
    }

    /// Errors skipped so far by each node with an error policy (feature
    /// `error-policy`). See `Pipefitter::error_counts`.
    #[cfg(feature = "error-policy")]
    pub fn error_counts(&self) -> Vec<error_policy::ErrorCount> {
        self.inner.error_counts()
    }

    /// Shuts down and waits as [`Pipefitter::join`] does, then returns the last
    /// node's states.
    ///
    /// There is one state per worker that the last node still had when it
    /// finished, in no particular order: each is what that worker's
    /// [`Node::init`] made and its `process` calls changed, and
    /// [`Node::cleanup`] is not called for it. An [`ordered_node`] gives one
    /// state. The list can be shorter than the most workers the node ever had:
    /// the state of a worker that scaling retired earlier was merged into
    /// another ([`node_with_state_merge`]) or passed to `cleanup` (plain
    /// [`node`]).
    ///
    /// It returns an error when the pipeline failed, as `Pipefitter::join` does.
    /// Aborted workers return no state: after `abort()` it returns `Ok` with
    /// an empty list, or with only the states of workers that had already
    /// finished after an earlier `shutdown()`. If `State` is not the last
    /// node's state type, it returns [`PipefitterError::Internal`].
    pub fn join(self) -> Result<Vec<State>, E> {
        self.inner.join_returned_states()
    }
}

fn bounded_link_kind<E>(capacity: usize, abort: &Arc<AtomicBool>) -> Result<LinkKind, E>
where
    E: Debug + Display + Send + 'static,
{
    if capacity == 0 {
        return Err(PipefitterError::InvalidGraph {
            message: "bounded link capacity must be at least 1".to_string(),
        });
    }
    let (sender, receiver) = channel::bounded::<Message>(capacity);
    Ok(LinkKind::Bounded {
        sender: Some(sender),
        receiver,
        cancel: Arc::clone(abort),
    })
}

#[derive(Clone)]
struct NodeExtra {
    core_affinity: Option<Arc<[usize]>>,
    epoch_port: Option<EpochPort>,
    out_srcs: Vec<u32>,
    in_producers: u64,
    fanout: u64,
    commutative: bool,
    tag_access: Option<TagAccess>,
    /// The pipeline has budgets, pools or caches to account for.
    track_resources: bool,
}

struct SupervisorExtras<E>
where
    E: Debug + Display + Send + 'static,
{
    node_extras: Vec<NodeExtra>,
    epoch: Option<Arc<EpochRuntime>>,
    fixed_mode: bool,
    flow_scaling: bool,
    fair_share: bool,
    /// Nanoseconds the pipeline's senders were held back since the last
    /// sample: at a bounded input link, or at a described pipeline's limit.
    source_held: Arc<AtomicU64>,
    /// What an item stands for at the leading nodes, where a caller told.
    unit_scale: Arc<UnitScale>,
    worker_event_sender: channel::Sender<WorkerEvent<E>>,
    worker_event_receiver: channel::Receiver<WorkerEvent<E>>,
    resources: resources::ResourceSet,
    deadlock_timeout: Duration,
    /// Live external-node handles; the supervisor finishes only at zero.
    external_live: Arc<AtomicUsize>,
    /// Busy guards held by external nodes (see `ExternalNode::busy`).
    external_busy: Arc<AtomicUsize>,
    /// The profile the supervisor keeps up to date (`Pipefitter::profile`).
    profile: Arc<parking_lot::Mutex<profile::Profile>>,
    /// The profile to start from, already checked against this graph.
    seed: Option<profile::Profile>,
    #[cfg(feature = "control")]
    control_commands: channel::Receiver<control::Command>,
}

impl<In, Out, State, E> PipefitterWithState<In, Out, State, E, true>
where
    In: Send + 'static,
    Out: Send + 'static,
    State: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    /// [`PipefitterWithState::join`], with the returned states merged into one by
    /// the last node's merge function. The merging happens on the calling
    /// thread, one state after another into the first.
    ///
    /// It exists only for a pipeline from `finish_with_merged_state`. Beyond
    /// the errors of `join`, it returns [`PipefitterError::UserMerge`] when the
    /// merge function fails, and [`PipefitterError::Internal`] when there is no
    /// state to return, as after `abort()`, or when `State` is not the last
    /// node's state type.
    pub fn join_merged(self) -> Result<State, E> {
        self.inner.join_merged_state()
    }
}

fn node_failure_to_pipefitter_error<E>(worker: &str, failure: NodeFailure<E>) -> PipefitterError<E>
where
    E: Debug + Display + Send + 'static,
{
    match failure {
        NodeFailure::Init(error) => PipefitterError::UserInit {
            worker: worker.to_string(),
            error,
        },
        NodeFailure::Process(error, _) => PipefitterError::UserProcess {
            worker: worker.to_string(),
            error,
        },
        NodeFailure::Cleanup(error) => PipefitterError::UserCleanup {
            worker: worker.to_string(),
            error,
        },
        NodeFailure::Merge(error) => PipefitterError::UserMerge {
            worker: worker.to_string(),
            error,
        },
        NodeFailure::Internal(message) => PipefitterError::Internal {
            worker: worker.to_string(),
            message,
        },
        NodeFailure::Panic { message, epoch } => PipefitterError::NodePanicked {
            node: worker.to_string(),
            worker: worker.to_string(),
            epoch,
            message,
        },
        NodeFailure::Epoch { epoch, message } => PipefitterError::Epoch {
            node: worker.to_string(),
            epoch,
            message,
        },
    }
}

fn node_failure_to_pipefitter_error_for<E>(node: &str, worker: String, failure: NodeFailure<E>) -> PipefitterError<E>
where
    E: Debug + Display + Send + 'static,
{
    match failure {
        NodeFailure::Init(error) => PipefitterError::UserInit { worker, error },
        NodeFailure::Process(error, _) => PipefitterError::UserProcess { worker, error },
        NodeFailure::Cleanup(error) => PipefitterError::UserCleanup { worker, error },
        NodeFailure::Merge(error) => PipefitterError::UserMerge { worker, error },
        NodeFailure::Internal(message) => PipefitterError::Internal { worker, message },
        NodeFailure::Panic { message, epoch } => PipefitterError::NodePanicked {
            node: node.to_string(),
            worker,
            epoch,
            message,
        },
        NodeFailure::Epoch { epoch, message } => PipefitterError::Epoch {
            node: node.to_string(),
            epoch,
            message,
        },
    }
}

const TELEMETRY_LOG_VERSION_LINE: &str = "# pipefitter-telemetry-log-v2";
const TELEMETRY_MANIFEST_PREFIX: &str = "# manifest ";

#[derive(Serialize)]
struct TelemetryLogManifest {
    version: u32,
    format: &'static str,
    links: Vec<ManifestLink>,
    nodes: Vec<ManifestNode>,
    anchors: Vec<ManifestAnchor>,
    metrics: Vec<ManifestMetric>,
}

#[derive(Serialize)]
struct ManifestNode {
    id: String,
    index: usize,
    name: String,
    input_link: String,
    output_link: String,
    output_links: Vec<String>,
    is_anchor: bool,
    thread_policy_kind: String,
    is_external: bool,
}

#[derive(Serialize)]
struct ManifestLink {
    id: String,
    index: usize,
    kind: String,
    label: String,
    producers: Vec<String>,
    consumers: Vec<String>,
}

#[derive(Serialize)]
struct ManifestAnchor {
    id: String,
    index: usize,
    name: String,
}

#[derive(Serialize)]
struct ManifestMetric {
    column: String,
    object_id: String,
    object_kind: String,
    category: String,
    metric: String,
    label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    unit: Option<String>,
}

struct TelemetryLogRecorder {
    stop: Arc<AtomicBool>,
    handle: JoinHandle<()>,
}

impl TelemetryLogRecorder {
    fn stop<E>(self) -> Result<(), E>
    where
        E: Debug + Display + Send + 'static,
    {
        self.stop.store(true, Ordering::Release);
        self.handle.thread().unpark();
        self.handle
            .join()
            .map_err(|payload| PipefitterError::WorkerPanicked {
                worker: "pipe-telemetry-log".to_string(),
                message: panic_payload_to_string(payload),
            })
    }
}

fn start_telemetry_log_recorder<E>(
    config: Option<TelemetryLogConfig>,
    snapshot: Arc<RwLock<PipefitterSnapshot>>,
    failure_sender: channel::Sender<InternalFailure>,
    abort: Arc<AtomicBool>,
    input_link: usize,
    output_link: usize,
) -> Result<Option<TelemetryLogRecorder>, E>
where
    E: Debug + Display + Send + 'static,
{
    let Some(config) = config else {
        return Ok(None);
    };

    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&config.path)
        .map_err(|source| PipefitterError::Telemetry {
            message: format!(
                "failed to create telemetry log file `{}`: {source}",
                config.path.display()
            ),
        })?;
    let mut writer = BufWriter::new(file);
    let initial_snapshot = snapshot.read().clone();
    let manifest = build_telemetry_manifest(&initial_snapshot, input_link, output_link);
    writeln!(writer, "{TELEMETRY_LOG_VERSION_LINE}").map_err(|source| PipefitterError::Telemetry {
        message: format!(
            "failed to write telemetry log version line `{}`: {source}",
            config.path.display()
        ),
    })?;
    let manifest_json =
        serde_json::to_string(&manifest).map_err(|source| PipefitterError::Telemetry {
            message: format!(
                "failed to serialize telemetry manifest `{}`: {source}",
                config.path.display()
            ),
        })?;
    writeln!(writer, "{TELEMETRY_MANIFEST_PREFIX}{manifest_json}").map_err(|source| {
        PipefitterError::Telemetry {
            message: format!(
                "failed to write telemetry manifest `{}`: {source}",
                config.path.display()
            ),
        }
    })?;
    writeln!(writer, "{}", telemetry_log_header(&manifest)).map_err(|source| {
        PipefitterError::Telemetry {
            message: format!(
                "failed to write telemetry log header `{}`: {source}",
                config.path.display()
            ),
        }
    })?;
    writer.flush().map_err(|source| PipefitterError::Telemetry {
        message: format!(
            "failed to flush telemetry log header `{}`: {source}",
            config.path.display()
        ),
    })?;

    let stop = Arc::new(AtomicBool::new(false));
    let thread_stop = Arc::clone(&stop);
    let path = config.path.clone();
    let handle = thread::Builder::new()
        .name("pipe-telemetry-log".to_string())
        .spawn(move || {
            let started = Instant::now();
            loop {
                // Until the interval is over, or `stop` wakes it.
                let row_at = wait_end(config.interval);
                while !thread_stop.load(Ordering::Acquire) {
                    let left = row_at.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        break;
                    }
                    thread::park_timeout(left);
                }
                let stopping = thread_stop.load(Ordering::Acquire) || abort.load(Ordering::Acquire);
                let snapshot = snapshot.read().clone();
                if let Err(source) = writeln!(
                    writer,
                    "{}",
                    telemetry_log_row(started.elapsed(), &snapshot, &manifest)
                )
                .and_then(|_| writer.flush())
                {
                    let _ = failure_sender.send(InternalFailure::telemetry(format!(
                        "failed to write telemetry log file `{}`: {source}",
                        path.display()
                    )));
                    abort.store(true, Ordering::Release);
                    break;
                }
                if stopping {
                    break;
                }
            }
        })
        .map_err(|source| PipefitterError::SpawnFailed {
            worker: "pipe-telemetry-log".to_string(),
            source,
        })?;

    Ok(Some(TelemetryLogRecorder { stop, handle }))
}

fn link_object_id(index: usize) -> String {
    format!("link{index}")
}

fn node_object_id(index: usize) -> String {
    format!("node{index}")
}

fn anchor_object_id(index: usize) -> String {
    format!("anchor{index}")
}

fn manifest_node_name<'a>(stage_id: &'a str, stages: &'a [ManifestNode]) -> &'a str {
    if stage_id == "input" {
        return "input";
    }
    if stage_id == "output" {
        return "output";
    }
    stages
        .iter()
        .find(|stage| stage.id == stage_id)
        .map(|stage| stage.name.as_str())
        .unwrap_or(stage_id)
}

fn format_manifest_node_list(ids: &[String], stages: &[ManifestNode]) -> String {
    let names: Vec<&str> = ids
        .iter()
        .map(|id| manifest_node_name(id, stages))
        .collect();
    if names.len() == 1 {
        names[0].to_string()
    } else {
        format!("{{{}}}", names.join(", "))
    }
}

fn manifest_link_kind(
    link_index: usize,
    input_link: usize,
    output_link: usize,
    producers: &[String],
    consumers: &[String],
) -> &'static str {
    if link_index == input_link {
        return "input";
    }
    if link_index == output_link {
        return "output";
    }
    match (producers.len(), consumers.len()) {
        (1, 1) => "internal",
        (1, _) if consumers.len() > 1 => "fork",
        (_, 1) if producers.len() > 1 => "join",
        (producer_count, consumer_count) if producer_count > 1 && consumer_count > 1 => "fork_join",
        _ => "internal",
    }
}

fn manifest_link_label(
    kind: &str,
    producers: &[String],
    consumers: &[String],
    stages: &[ManifestNode],
) -> String {
    match kind {
        "input" => format!("input -> {}", format_manifest_node_list(consumers, stages)),
        "output" => format!("{} -> output", format_manifest_node_list(producers, stages)),
        "fork" => format!(
            "{} -> {}",
            format_manifest_node_list(producers, stages),
            format_manifest_node_list(consumers, stages)
        ),
        "join" => format!(
            "{} -> {}",
            format_manifest_node_list(producers, stages),
            format_manifest_node_list(consumers, stages)
        ),
        "fork_join" => format!(
            "{} -> {}",
            format_manifest_node_list(producers, stages),
            format_manifest_node_list(consumers, stages)
        ),
        _ => format!(
            "{} -> {}",
            format_manifest_node_list(producers, stages),
            format_manifest_node_list(consumers, stages)
        ),
    }
}

fn push_manifest_metric(
    metrics: &mut Vec<ManifestMetric>,
    column: impl Into<String>,
    object_id: impl Into<String>,
    object_kind: impl Into<String>,
    category: impl Into<String>,
    metric: impl Into<String>,
    label: impl Into<String>,
    unit: Option<&str>,
) {
    metrics.push(ManifestMetric {
        column: column.into(),
        object_id: object_id.into(),
        object_kind: object_kind.into(),
        category: category.into(),
        metric: metric.into(),
        label: label.into(),
        unit: unit.map(str::to_string),
    });
}

fn build_telemetry_manifest(
    snapshot: &PipefitterSnapshot,
    input_link: usize,
    output_link: usize,
) -> TelemetryLogManifest {
    let link_count = snapshot.links.len();
    let mut producers_by_link = vec![Vec::<String>::new(); link_count];
    let mut consumers_by_link = vec![Vec::<String>::new(); link_count];

    let stages: Vec<ManifestNode> = snapshot
        .nodes
        .iter()
        .map(|stage| ManifestNode {
            id: node_object_id(stage.index),
            index: stage.index,
            name: stage.name.clone(),
            input_link: link_object_id(stage.input_link),
            output_link: link_object_id(stage.output_link),
            output_links: stage
                .output_links
                .iter()
                .map(|&index| link_object_id(index))
                .collect(),
            is_anchor: stage.is_anchor,
            thread_policy_kind: format!("{:?}", stage.thread_policy_kind),
            is_external: stage.is_external,
        })
        .collect();

    for stage in &snapshot.nodes {
        let stage_id = node_object_id(stage.index);
        consumers_by_link[stage.input_link].push(stage_id.clone());
        for &output_link in &stage.output_links {
            producers_by_link[output_link].push(stage_id.clone());
        }
    }
    producers_by_link[input_link] = vec!["input".to_string()];
    for link_index in 0..link_count {
        if link_index == output_link {
            consumers_by_link[link_index] = vec!["output".to_string()];
            continue;
        }
        if producers_by_link[link_index].len() > 1 && consumers_by_link[link_index].len() == 1 {
            let consumer_id = &consumers_by_link[link_index][0];
            if let Some(stage) = snapshot
                .nodes
                .iter()
                .find(|stage| node_object_id(stage.index) == *consumer_id)
                && stage.output_links.contains(&output_link) {
                    consumers_by_link[link_index] = vec!["output".to_string()];
                }
        }
    }

    let links: Vec<ManifestLink> = snapshot
        .links
        .iter()
        .map(|link| {
            let producers = producers_by_link[link.index].clone();
            let consumers = consumers_by_link[link.index].clone();
            let kind =
                manifest_link_kind(link.index, input_link, output_link, &producers, &consumers)
                    .to_string();
            let label = manifest_link_label(&kind, &producers, &consumers, &stages);
            ManifestLink {
                id: link_object_id(link.index),
                index: link.index,
                kind,
                label,
                producers,
                consumers,
            }
        })
        .collect();

    let anchors: Vec<ManifestAnchor> = snapshot
        .anchors
        .iter()
        .enumerate()
        .map(|(index, anchor)| ManifestAnchor {
            id: anchor_object_id(index),
            index,
            name: anchor.node_name.clone(),
        })
        .collect();

    let mut metrics = Vec::new();
    push_manifest_metric(
        &mut metrics,
        "shutdown_requested",
        "pipeline",
        "pipeline",
        "Pipeline",
        "shutdown_requested",
        "shutdown requested",
        None,
    );
    push_manifest_metric(
        &mut metrics,
        "abort_requested",
        "pipeline",
        "pipeline",
        "Pipeline",
        "abort_requested",
        "abort requested",
        None,
    );
    push_manifest_metric(
        &mut metrics,
        "pending_scale_operation",
        "pipeline",
        "pipeline",
        "Pipeline",
        "pending_scale_operation",
        "pending scale operation",
        None,
    );
    push_manifest_metric(
        &mut metrics,
        "parked_threads",
        "pipeline",
        "pipeline",
        "Pipeline",
        "parked_threads",
        "parked threads",
        None,
    );
    push_manifest_metric(
        &mut metrics,
        "total_active_workers",
        "pipeline",
        "pipeline",
        "Pipeline",
        "total_active_workers",
        "active workers",
        None,
    );
    push_manifest_metric(
        &mut metrics,
        "global_worker_cap",
        "pipeline",
        "pipeline",
        "Pipeline",
        "global_worker_cap",
        "global worker cap",
        None,
    );
    push_manifest_metric(
        &mut metrics,
        "budget_pressure",
        "pipeline",
        "pipeline",
        "Pipeline",
        "budget_pressure",
        "budget pressure",
        None,
    );
    push_manifest_metric(
        &mut metrics,
        "output_backpressure",
        "pipeline",
        "pipeline",
        "Pipeline",
        "output_backpressure",
        "output backpressure",
        None,
    );

    for link in &snapshot.links {
        let object_id = link_object_id(link.index);
        for (metric, label, unit) in [
            ("len", "queue length", None),
            ("trend", "queue trend", None),
            ("arrival_rate", "arrival rate", Some("items/s")),
            ("drain_rate", "drain rate", Some("items/s")),
            ("net_rate", "net rate", Some("items/s")),
            ("smoothed_len", "smoothed length", None),
            ("bytes", "bytes queued", Some("bytes")),
            ("peak_bytes", "peak bytes queued", Some("bytes")),
        ] {
            push_manifest_metric(
                &mut metrics,
                format!("link{}_{metric}", link.index),
                &object_id,
                "link",
                "Links",
                metric,
                label,
                unit,
            );
        }
    }

    for stage in &snapshot.nodes {
        let object_id = node_object_id(stage.index);
        for (metric, label, unit) in [
            ("active_threads", "active threads", None),
            ("processed_count", "processed count", None),
            ("busy_ratio", "busy ratio", None),
            ("service_time_ms", "service time", Some("ms")),
            (
                "per_worker_throughput",
                "per-worker throughput",
                Some("items/s"),
            ),
            ("desired_workers", "desired workers", None),
            ("scaling_state", "scaling state", None),
            ("thread_policy_kind", "thread policy", None),
            ("fixed_thread_count", "fixed threads", None),
            ("max_thread_count", "max threads", None),
            ("target_queue_seconds", "target queue seconds", Some("s")),
            ("low_queue_seconds", "low queue seconds", Some("s")),
            ("backlog_seconds", "backlog seconds", Some("s")),
            ("computing_ms", "time computing", Some("ms")),
            ("waiting_for_input_ms", "time waiting for input", Some("ms")),
            ("blocked_on_output_ms", "time blocked on output", Some("ms")),
            ("blocked_on_budget_ms", "time blocked on budgets", Some("ms")),
            ("blocked_on_pool_ms", "time blocked on pools", Some("ms")),
            ("key_handoff_ms", "time waiting for key handoff", Some("ms")),
        ] {
            push_manifest_metric(
                &mut metrics,
                format!("node{}_{metric}", stage.index),
                &object_id,
                "node",
                "Nodes",
                metric,
                label,
                unit,
            );
        }
        for (index, budget) in snapshot.budgets.iter().enumerate() {
            push_manifest_metric(
                &mut metrics,
                format!("node{}_wait_budget{index}_ms", stage.index),
                &object_id,
                "node",
                "Nodes",
                format!("wait_budget{index}_ms"),
                format!("time blocked on budget {}", budget.name),
                Some("ms"),
            );
        }
        for (index, pool) in snapshot.pools.iter().enumerate() {
            push_manifest_metric(
                &mut metrics,
                format!("node{}_wait_pool{index}_ms", stage.index),
                &object_id,
                "node",
                "Nodes",
                format!("wait_pool{index}_ms"),
                format!("time blocked on pool {}", pool.name),
                Some("ms"),
            );
        }
        if stage.keys.is_some() {
            for (metric, label, unit) in [
                ("keys_open", "keys open", None),
                ("key_bytes_mean", "bytes per key (mean)", Some("bytes")),
                ("key_bytes_max", "bytes per key (max)", Some("bytes")),
                ("keys_moved", "key states moved", None),
            ] {
                push_manifest_metric(
                    &mut metrics,
                    format!("node{}_{metric}", stage.index),
                    &object_id,
                    "node",
                    "Keys",
                    metric,
                    label,
                    unit,
                );
            }
        }
        if stage.is_external {
            for (metric, label) in [
                ("external_input_rate", "external input rate"),
                ("external_output_rate", "external output rate"),
            ] {
                push_manifest_metric(
                    &mut metrics,
                    format!("node{}_{metric}", stage.index),
                    &object_id,
                    "node",
                    "External",
                    metric,
                    label,
                    Some("items/s"),
                );
            }
        }
    }

    for (index, _anchor) in snapshot.anchors.iter().enumerate() {
        let object_id = anchor_object_id(index);
        for (metric, label) in [
            ("active_threads", "active threads"),
            ("last_pressure_reason", "last pressure reason"),
        ] {
            push_manifest_metric(
                &mut metrics,
                format!("anchor{index}_{metric}"),
                &object_id,
                "anchor",
                "Anchors",
                metric,
                label,
                None,
            );
        }
    }

    if !snapshot.budgets.is_empty() || !snapshot.pools.is_empty() || !snapshot.caches.is_empty() {
        for (metric, label) in [
            ("charged_bytes", "bytes charged to budgets"),
            ("process_rss_bytes", "process resident memory"),
            ("process_peak_rss_bytes", "process peak resident memory"),
        ] {
            push_manifest_metric(
                &mut metrics,
                metric,
                "pipeline",
                "pipeline",
                "Memory",
                metric,
                label,
                Some("bytes"),
            );
        }
    }
    for (index, budget) in snapshot.budgets.iter().enumerate() {
        for (metric, label, unit) in [
            ("capacity", "capacity", Some("bytes")),
            ("charged", "charged", Some("bytes")),
            ("reserved", "reserved", Some("bytes")),
            ("peak", "peak charged", Some("bytes")),
            ("wait_ms", "total wait", Some("ms")),
            ("waiters", "waiting requests", None),
        ] {
            push_manifest_metric(
                &mut metrics,
                format!("budget{index}_{metric}"),
                format!("budget{index}"),
                "budget",
                "Budgets",
                metric,
                format!("{} {label}", budget.name),
                unit,
            );
        }
    }
    for (index, pool) in snapshot.pools.iter().enumerate() {
        for (metric, label, unit) in [
            ("buffers", "buffers", None),
            ("leased", "buffers out", None),
            ("bytes", "bytes", Some("bytes")),
            ("wait_ms", "total wait", Some("ms")),
            ("waiters", "waiting requests", None),
        ] {
            push_manifest_metric(
                &mut metrics,
                format!("pool{index}_{metric}"),
                format!("pool{index}"),
                "pool",
                "Pools",
                metric,
                format!("{} {label}", pool.name),
                unit,
            );
        }
    }
    for (index, cache) in snapshot.caches.iter().enumerate() {
        for (metric, label, unit) in [
            ("bytes", "bytes", Some("bytes")),
            ("entries", "entries", None),
            ("hits", "hits", None),
            ("misses", "misses", None),
            ("evictions", "evictions", None),
        ] {
            push_manifest_metric(
                &mut metrics,
                format!("cache{index}_{metric}"),
                format!("cache{index}"),
                "cache",
                "Caches",
                metric,
                format!("{} {label}", cache.name),
                unit,
            );
        }
    }

    TelemetryLogManifest {
        version: 2,
        format: "pipefitter-telemetry-log-v2",
        links,
        nodes: stages,
        anchors,
        metrics,
    }
}

fn telemetry_log_header(manifest: &TelemetryLogManifest) -> String {
    let mut fields = vec!["elapsed_ms".to_string()];
    fields.extend(manifest.metrics.iter().map(|metric| metric.column.clone()));
    fields.join(",")
}

fn telemetry_log_metric_value(column: &str, snapshot: &PipefitterSnapshot) -> String {
    match column {
        "shutdown_requested" => snapshot.shutdown_requested.to_string(),
        "abort_requested" => snapshot.abort_requested.to_string(),
        "pending_scale_operation" => snapshot.pending_scale_operation.to_string(),
        "parked_threads" => snapshot.parked_threads.to_string(),
        "total_active_workers" => snapshot.total_active_workers.to_string(),
        "global_worker_cap" => snapshot.global_worker_cap.to_string(),
        "budget_pressure" => snapshot.budget_pressure.to_string(),
        "output_backpressure" => snapshot.output_backpressure.to_string(),
        "charged_bytes" => snapshot.charged_bytes.to_string(),
        "process_rss_bytes" => snapshot
            .process_rss_bytes
            .map(|bytes| bytes.to_string())
            .unwrap_or_default(),
        "process_peak_rss_bytes" => snapshot
            .process_peak_rss_bytes
            .map(|bytes| bytes.to_string())
            .unwrap_or_default(),
        _ => {
            let indexed = |prefix: &str| -> Option<(usize, &str)> {
                let (index, metric) = column.strip_prefix(prefix)?.split_once('_')?;
                Some((index.parse().ok()?, metric))
            };
            let millis = |duration: Duration| format!("{:.3}", duration.as_secs_f64() * 1000.0);
            if let Some((index, metric)) = indexed("budget")
                && let Some(budget) = snapshot.budgets.get(index) {
                    return match metric {
                        "capacity" => budget.capacity.to_string(),
                        "charged" => budget.charged.to_string(),
                        "reserved" => budget.reserved.to_string(),
                        "peak" => budget.peak.to_string(),
                        "wait_ms" => millis(budget.wait),
                        "waiters" => budget.waiters.to_string(),
                        _ => String::new(),
                    };
                }
            if let Some((index, metric)) = indexed("pool")
                && let Some(pool) = snapshot.pools.get(index) {
                    return match metric {
                        "buffers" => pool.buffers.to_string(),
                        "leased" => pool.leased.to_string(),
                        "bytes" => pool.bytes.to_string(),
                        "wait_ms" => millis(pool.wait),
                        "waiters" => pool.waiters.to_string(),
                        _ => String::new(),
                    };
                }
            if let Some((index, metric)) = indexed("cache")
                && let Some(cache) = snapshot.caches.get(index) {
                    return match metric {
                        "bytes" => cache.bytes.to_string(),
                        "entries" => cache.entries.to_string(),
                        "hits" => cache.hits.to_string(),
                        "misses" => cache.misses.to_string(),
                        "evictions" => cache.evictions.to_string(),
                        _ => String::new(),
                    };
                }
            if let Some((node_index, metric)) = indexed("node")
                && let Some(stage) = snapshot.nodes.iter().find(|stage| stage.index == node_index)
                {
                    let named = |list: &[(String, Duration)], name: Option<&str>| {
                        name.and_then(|name| list.iter().find(|(known, _)| known == name))
                            .map(|(_, wait)| millis(*wait))
                            .unwrap_or_else(|| millis(Duration::ZERO))
                    };
                    let numbered = |prefix: &str| -> Option<usize> {
                        metric.strip_prefix(prefix)?.strip_suffix("_ms")?.parse().ok()
                    };
                    if let Some(index) = numbered("wait_budget") {
                        return named(
                            &stage.time.budgets,
                            snapshot.budgets.get(index).map(|budget| budget.name.as_str()),
                        );
                    }
                    if let Some(index) = numbered("wait_pool") {
                        return named(
                            &stage.time.pools,
                            snapshot.pools.get(index).map(|pool| pool.name.as_str()),
                        );
                    }
                    let keys = stage.keys.clone().unwrap_or_default();
                    match metric {
                        "computing_ms" => return millis(stage.time.computing),
                        "waiting_for_input_ms" => return millis(stage.time.waiting_for_input),
                        "blocked_on_output_ms" => return millis(stage.time.blocked_on_output),
                        "blocked_on_budget_ms" => return millis(stage.time.blocked_on_budget),
                        "blocked_on_pool_ms" => return millis(stage.time.blocked_on_pool),
                        "key_handoff_ms" => return millis(stage.time.waiting_for_key_handoff),
                        "keys_open" => return keys.keys_open.to_string(),
                        "key_bytes_mean" => return format!("{:.1}", keys.key_bytes_mean),
                        "key_bytes_max" => return keys.key_bytes_max.to_string(),
                        "keys_moved" => return keys.keys_moved.to_string(),
                        _ => {}
                    }
                }
            if let Some(rest) = column.strip_prefix("link")
                && let Some((index, metric)) = rest.split_once('_')
                    && let Ok(link_index) = index.parse::<usize>()
                        && let Some(link) =
                            snapshot.links.iter().find(|link| link.index == link_index)
                        {
                            return match metric {
                                "len" => link.len.to_string(),
                                "trend" => link.trend.code().to_string(),
                                "arrival_rate" => format!("{:.6}", link.arrival_rate),
                                "drain_rate" => format!("{:.6}", link.drain_rate),
                                "net_rate" => format!("{:.6}", link.net_rate),
                                "smoothed_len" => format!("{:.6}", link.smoothed_len),
                                "bytes" => link.bytes.to_string(),
                                "peak_bytes" => link.peak_bytes.to_string(),
                                _ => String::new(),
                            };
                        }
            if let Some(rest) = column.strip_prefix("node")
                && let Some((index, metric)) = rest.split_once('_')
                    && let Ok(node_index) = index.parse::<usize>()
                        && let Some(stage) = snapshot
                            .nodes
                            .iter()
                            .find(|stage| stage.index == node_index)
                        {
                            return match metric {
                                "active_threads" => stage.active_threads.to_string(),
                                "processed_count" => stage.processed_count.to_string(),
                                "busy_ratio" => format!("{:.6}", stage.busy_ratio),
                                "service_time_ms" => {
                                    format!("{:.3}", stage.service_time.as_secs_f64() * 1000.0)
                                }
                                "per_worker_throughput" => {
                                    format!("{:.6}", stage.per_worker_throughput)
                                }
                                "desired_workers" => stage.desired_workers.to_string(),
                                "scaling_state" => format!("{:?}", stage.scaling_state),
                                "thread_policy_kind" => {
                                    format!("{:?}", stage.thread_policy_kind)
                                }
                                "fixed_thread_count" => stage
                                    .fixed_thread_count
                                    .map(|count| count.to_string())
                                    .unwrap_or_default(),
                                "max_thread_count" => stage
                                    .max_thread_count
                                    .map(|count| count.to_string())
                                    .unwrap_or_default(),
                                "target_queue_seconds" => stage
                                    .target_queue_seconds
                                    .map(|value| format!("{value:.6}"))
                                    .unwrap_or_default(),
                                "low_queue_seconds" => stage
                                    .low_queue_seconds
                                    .map(|value| format!("{value:.6}"))
                                    .unwrap_or_default(),
                                "backlog_seconds" => format!("{:.6}", stage.backlog_seconds),
                                "external_input_rate" => {
                                    format!("{:.6}", stage.external_input_rate)
                                }
                                "external_output_rate" => {
                                    format!("{:.6}", stage.external_output_rate)
                                }
                                _ => String::new(),
                            };
                        }
            if let Some(rest) = column.strip_prefix("anchor")
                && let Some((index, metric)) = rest.split_once('_')
                    && let Ok(anchor_index) = index.parse::<usize>()
                        && let Some(anchor) = snapshot.anchors.get(anchor_index) {
                            return match metric {
                                "active_threads" => anchor.active_threads.to_string(),
                                "last_pressure_reason" => anchor
                                    .last_pressure_reason
                                    .map(|reason| format!("{reason:?}"))
                                    .unwrap_or_default(),
                                _ => String::new(),
                            };
                        }
            String::new()
        }
    }
}

fn telemetry_log_row(
    elapsed: Duration,
    snapshot: &PipefitterSnapshot,
    manifest: &TelemetryLogManifest,
) -> String {
    let mut fields = vec![format!("{:.3}", elapsed.as_secs_f64() * 1000.0)];
    fields.extend(
        manifest
            .metrics
            .iter()
            .map(|metric| telemetry_log_metric_value(&metric.column, snapshot)),
    );
    fields.join(",")
}

fn run_supervisor<E>(
    config: PipefitterConfig,
    stages: Vec<RuntimeNode<E>>,
    mut links: Vec<Link>,
    input_link: usize,
    output_link: usize,
    shutdown: Arc<AtomicBool>,
    abort: Arc<AtomicBool>,
    snapshot: Arc<RwLock<PipefitterSnapshot>>,
    internal_failure_sender: channel::Sender<InternalFailure>,
    internal_failure_receiver: channel::Receiver<InternalFailure>,
    mut csv_recorder: Option<TelemetryLogRecorder>,
    startup_ready_tx: channel::Sender<()>,
    extras: SupervisorExtras<E>,
) -> Result<SupervisorResult, E>
where
    E: Debug + Display + Send + 'static,
{
    let SupervisorExtras {
        node_extras,
        epoch: epoch_rt,
        fixed_mode,
        flow_scaling,
        fair_share,
        source_held,
        unit_scale,
        worker_event_sender,
        worker_event_receiver,
        resources,
        deadlock_timeout,
        external_live,
        external_busy,
        profile: profile_cell,
        seed,
        #[cfg(feature = "control")]
        control_commands,
    } = extras;
    let track_resources = !resources.is_empty();
    let mut deadlock_watch =
        track_resources.then(|| resources::DeadlockWatch::new(deadlock_timeout));
    let mut memory_gate = track_resources
        .then(|| resources::MemoryGate::new(stages.len(), resources.budgets.len()));
    let mut host = HostMemory::default();
    let mut spare = cputime::Spare::default();
    let mut first_event: Option<WorkerEvent<E>> = None;
    let mut epoch_released = vec![false; stages.len()];
    let mut marker_released = false;
    let mut workers = Vec::new();
    let mut active_by_node = vec![Vec::<usize>::new(); stages.len()];
    let mut parked = Vec::new();
    let mut link_controls = vec![LinkControl::default(); links.len()];
    let link_queue_lens: Vec<Arc<AtomicUsize>> = (0..links.len())
        .map(|_| Arc::new(AtomicUsize::new(0)))
        .collect();
    let mut controls = build_node_controls(&stages);
    let required_base = required_base_workers(&stages);
    let flow_scaling = flow_scaling && !fixed_mode;
    #[cfg_attr(not(feature = "control"), allow(unused_mut))]
    let mut global_worker_cap = resolve_global_worker_cap(
        config.global_worker_cap,
        stages.len(),
        required_base,
        flow_scaling,
    );
    let flow_topology = flow::Topology::new(
        &stages
            .iter()
            .map(|stage| (stage.input_link, stage.output_links.clone()))
            .collect::<Vec<_>>(),
        links.len(),
        output_link,
    );
    let mut flow_state = flow::State::new(stages.len(), links.len());
    let flow_cpu_budget = thread::available_parallelism()
        .map(|value| value.get())
        .unwrap_or(1) as f64
        * FLOW_CPU_BUDGET_PER_CORE;
    let mut profile_totals = profile::Totals::new(stages.len(), links.len());
    // Workers asked to leave by a removal of several at once that have not
    // parked yet. They still count against the thread cap, but no longer as
    // workers of their node, so they are not taken for surplus a second time.
    let mut leaving: Vec<usize> = Vec::new();
    // By node, for `hand_on_retirements`.
    let mut finishing_most = vec![0usize; stages.len()];
    if let Some(seed) = &seed {
        seed_flow_state(seed, &mut flow_state, &mut controls);
    }
    let mut units_seen = 0usize;
    let mut pending_scale = None;
    let mut stored_failure = None;
    let mut returned_states = Vec::new();
    let mut supervisor_holds_links = true;
    // Links whose supervisor-held sender was dropped (graceful drain).
    let mut links_closed = vec![false; links.len()];
    let mut last_sample_at = Instant::now();

    let mut scalable_extra: Vec<(usize, usize)> = Vec::new();
    for node_index in 0..stages.len() {
        if stages[node_index].is_external {
            continue;
        }
        let (base, extra) = if stages[node_index].weighted_branch_config.is_some() {
            (1, 0)
        } else {
            startup_worker_count(stages[node_index].thread_policy)
        };
        if extra > 0 {
            scalable_extra.push((node_index, extra));
        }
        for _ in 0..base {
            let name = format!("pipe-worker-{}", workers.len());
            let worker_id = spawn_worker(&mut workers, worker_event_sender.clone(), &name)?;
            assign_worker(
                worker_id,
                node_index,
                &stages,
                &links,
                &config,
                input_link,
                &shutdown,
                &abort,
                &internal_failure_sender,
                &link_queue_lens,
                &node_extras,
                &epoch_rt,
                &mut workers,
                &mut active_by_node,
            )?;
        }
    }

    for (node_index, mut remaining) in scalable_extra {
        while remaining > 0 && active_worker_count(&active_by_node) < global_worker_cap {
            let name = format!("pipe-worker-{}", workers.len());
            let worker_id = spawn_worker(&mut workers, worker_event_sender.clone(), &name)?;
            assign_worker(
                worker_id,
                node_index,
                &stages,
                &links,
                &config,
                input_link,
                &shutdown,
                &abort,
                &internal_failure_sender,
                &link_queue_lens,
                &node_extras,
                &epoch_rt,
                &mut workers,
                &mut active_by_node,
            )?;
            remaining -= 1;
        }
    }

    let parked_target = if fixed_mode {
        0
    } else {
        parked_worker_target(&stages)
    };
    for _ in 0..parked_target {
        let name = format!("pipe-worker-{}", workers.len());
        let worker_id = spawn_worker(&mut workers, worker_event_sender.clone(), &name)?;
        parked.push(worker_id);
    }

    update_snapshot(
        &snapshot,
        &links,
        &stages,
        &active_by_node,
        parked.len(),
        &link_controls,
        &controls,
        output_link,
        global_worker_cap,
        shutdown.load(Ordering::Acquire),
        abort.load(Ordering::Acquire),
        pending_scale.is_some(),
        1.0,
        &resources,
        host.sample(true),
    );

    // After the first snapshot: `start` returns on this, and telemetry read
    // straight after it has to show the workers that were started.
    let _ = startup_ready_tx.send(());

    loop {
        drain_worker_events(
            first_event.take(),
            &worker_event_receiver,
            &stages,
            &mut workers,
            &mut active_by_node,
            &mut parked,
            &mut controls,
            &mut pending_scale,
            &mut leaving,
            &shutdown,
            &abort,
            &internal_failure_receiver,
            &mut stored_failure,
            &mut returned_states,
        );

        drain_internal_failures(&internal_failure_receiver, &abort, &mut stored_failure);

        if shutdown.load(Ordering::Acquire)
            || abort.load(Ordering::Acquire)
            || stored_failure.is_some()
        {
            if supervisor_holds_links {
                let aborting = abort.load(Ordering::Acquire) || stored_failure.is_some();
                if aborting || fixed_mode || epoch_rt.is_some() {
                    for (index, link) in links.iter_mut().enumerate() {
                        if aborting {
                            link.abort();
                        } else {
                            link.close(index == input_link);
                        }
                    }
                    supervisor_holds_links = false;
                } else {
                    // Graceful drain with scaling: nodes may still be grown,
                    // and a new worker needs a sender for its output links.
                    // So each link closes only once no node that writes to
                    // it has a worker left (the input link at once).
                    let mut all_closed = true;
                    for (index, link) in links.iter_mut().enumerate() {
                        if links_closed[index] {
                            continue;
                        }
                        let producers_done = index == input_link
                            || producer_nodes(&stages, index)
                                .all(|node| active_by_node[node].is_empty());
                        if producers_done {
                            link.close(index == input_link);
                            links_closed[index] = true;
                        } else {
                            all_closed = false;
                        }
                    }
                    supervisor_holds_links = !all_closed;
                }
            }
            // Epoch hooks hold output senders; drop them once their node has
            // no workers left, so downstream links can terminate. An epoch is
            // released by whoever finishes its last item on the link, which
            // may be a worker of another node that reads the same link, so
            // those have to be done as well.
            if let Some(rt) = &epoch_rt {
                for node_index in 0..stages.len() {
                    let link = stages[node_index].input_link;
                    if !epoch_released[node_index]
                        && stages
                            .iter()
                            .zip(&active_by_node)
                            .all(|(stage, active)| stage.input_link != link || active.is_empty())
                    {
                        rt.release_node(node_index);
                        epoch_released[node_index] = true;
                    }
                }
                if !marker_released
                    && producer_nodes(&stages, output_link).all(|node| epoch_released[node])
                {
                    rt.release_marker();
                    marker_released = true;
                }
            }
        }

        if !fixed_mode {
            #[cfg(feature = "control")]
            control::apply_commands(
                &control_commands,
                &mut controls,
                &mut global_worker_cap,
                stages.iter().filter(|stage| !stage.is_external).count(),
            );
            let now = Instant::now();
            let sample_elapsed = now
                .duration_since(last_sample_at)
                .max(Duration::from_micros(1));
            last_sample_at = now;
            sample_links(&links, sample_elapsed, &mut link_controls);
            for (index, link) in links.iter().enumerate() {
                link_queue_lens[index].store(link.queue_len().unwrap_or(0), Ordering::Relaxed);
            }
            collect_node_samples(
                &workers,
                &active_by_node,
                &link_controls,
                &stages,
                &mut controls,
                sample_elapsed,
            );
            update_desired_workers(&link_controls, &active_by_node, &stages, &mut controls);
            if let Some(gate) = memory_gate.as_mut() {
                let counts: Vec<usize> = active_by_node.iter().map(Vec::len).collect();
                gate.sample(&resources, &counts, sample_elapsed);
                for (node, control) in controls.iter_mut().enumerate() {
                    let held_back = gate.allow(node, 1) == 0;
                    if held_back && control.scaling_state == NodeScalingState::Eligible {
                        control.scaling_state = NodeScalingState::MemoryBound;
                    } else if !held_back && control.scaling_state == NodeScalingState::MemoryBound
                    {
                        control.scaling_state = NodeScalingState::Eligible;
                    }
                }
            }
            if flow_scaling {
                // A caller changed what an item stands for at the leading
                // nodes: what they are judged against goes into the new
                // unit before this sample is judged.
                if units_seen == 0 {
                    units_seen = unit_scale.start.load(Ordering::Relaxed);
                }
                let units = unit_scale.units.load(Ordering::Relaxed);
                if units_seen > 0 && units > 0 && units != units_seen {
                    let factor = units as f64 / units_seen as f64;
                    let nodes = unit_scale.nodes.load(Ordering::Relaxed).min(controls.len());
                    for node in 0..nodes {
                        flow_state.unit_changed(node, factor);
                    }
                    units_seen = units;
                }
                update_flow_targets(
                    &flow_topology,
                    &mut flow_state,
                    &link_controls,
                    &active_by_node,
                    &mut controls,
                    flow_cpu_budget,
                    global_worker_cap,
                    now,
                    memory_gate.as_ref(),
                    sample_elapsed,
                    fair_share,
                    source_held.swap(0, Ordering::Relaxed),
                    spare.sample(),
                );
            }
            #[cfg(feature = "control")]
            control::clamp_targets(&mut controls);
            // Items of workers that left since the last sample: they are in
            // no sample, and count for the node and for the links it feeds.
            let mut left_items = vec![0u64; controls.len()];
            for (node, control) in controls.iter_mut().enumerate() {
                profile_totals.node(
                    node,
                    control.last_sample_occupied_nanos,
                    control.last_sample_occupied_items,
                    control.last_sample_cpu_nanos,
                    control.last_sample_cpu_items,
                );
                let left = std::mem::take(&mut control.left_for_profile);
                profile_totals.node(node, left.0, left.1, left.2, left.3);
                left_items[node] = left.1;
            }
            for (link, control) in link_controls.iter().enumerate() {
                let produced_from: u64 = flow_topology
                    .producers(link)
                    .iter()
                    .filter(|producer| !controls[**producer].is_external)
                    .map(|producer| {
                        controls[*producer].last_sample_processed + left_items[*producer]
                    })
                    .sum();
                profile_totals.link(link, control.delta_arrivals, produced_from);
            }
            profile_totals.publish(&mut profile_cell.lock(), |node| {
                if flow_scaling { flow_state.off_cpu_secs(node) } else { None }
            });
        } else {
            // Fixed mode has no sampling: only the time split is collected.
            for (node_index, worker_ids) in active_by_node.iter().enumerate() {
                for worker_id in worker_ids {
                    let taken = take_worker_sample(
                        &workers[*worker_id].stats,
                        &mut controls[node_index].times,
                    );
                    controls[node_index].processed_count = controls[node_index]
                        .processed_count
                        .saturating_add(taken.processed_items);
                }
            }
        }

        // Budget deadlock: requests are waiting and nothing has moved.
        if let Some(watch) = deadlock_watch.as_mut() {
            let waiters = resources.waiters();
            let stuck = if waiters == 0 || abort.load(Ordering::Acquire) {
                watch.check(0, true, 0)
            } else {
                let any_computing = external_busy.load(Ordering::Acquire) > 0
                    || active_by_node.iter().flatten().any(|worker_id| {
                    let stats = &workers[*worker_id].stats;
                    stats.phase.load(Ordering::Relaxed) == PHASE_WORKING
                        && stats.blocked_now.load(Ordering::Relaxed) == 0
                });
                let moved = links.iter().fold(resources.progress(), |sum, link| {
                    sum.wrapping_add(link.stats.arrivals())
                        .wrapping_add(link.stats.drains())
                });
                // Results that wait for a reader who has read before: the
                // reader is taking its time, and will make room.
                let output = &links[output_link];
                let consumer_pauses =
                    output.queue_len().is_some_and(|queued| queued > 0) && output.stats.drains() > 0;
                watch.check(waiters, any_computing || consumer_pauses, moved)
            };
            if stuck && stored_failure.is_none() {
                let report = resources.deadlock_report(&|owner| match stages.get(owner) {
                    Some(stage) => format!("node `{}`", stage.name),
                    None => "a thread outside the pipeline's workers".to_string(),
                });
                stored_failure = Some(PipefitterError::BudgetDeadlock { report });
                abort.store(true, Ordering::Release);
            }
        }

        // During a graceful shutdown the queued work still drains, so nodes
        // may still grow (never shrink) while it does. Not in epoch mode,
        // whose shutdown releases nodes as their last worker leaves.
        let draining = shutdown.load(Ordering::Acquire);
        if !fixed_mode && !draining && !abort.load(Ordering::Acquire) {
            hand_on_retirements(
                &active_by_node,
                &stages,
                &links,
                &workers,
                &mut leaving,
                &mut finishing_most,
            );
        }
        if !fixed_mode
            && (!draining || epoch_rt.is_none())
            && !abort.load(Ordering::Acquire)
            && stored_failure.is_none()
            && pending_scale.is_none()
        {
            let leaving_by_node: Vec<usize> = active_by_node
                .iter()
                .map(|active| active.iter().filter(|id| leaving.contains(id)).count())
                .collect();
            for (control, count) in controls.iter_mut().zip(&leaving_by_node) {
                control.leaving = *count;
            }
            #[cfg(feature = "control")]
            let forced = control::enforce(
                &active_by_node,
                &leaving_by_node,
                &controls,
                global_worker_cap,
                draining,
            );
            #[cfg(not(feature = "control"))]
            let forced = None;
            let operation = forced.or_else(|| if flow_scaling {
                choose_flow_operation(
                    &active_by_node,
                    &leaving_by_node,
                    &controls,
                    &mut flow_state,
                    global_worker_cap,
                    Instant::now(),
                    draining,
                )
            } else {
                choose_scale_operation(
                    &link_controls,
                    &active_by_node,
                    &mut controls,
                    &stages,
                    output_link,
                    global_worker_cap,
                )
            });
            // While draining: only growth, only for a node that still has a
            // worker, and not for keyed nodes, whose rebalancing hands key
            // state between workers. A node whose input has ended (the
            // pipeline's input, or a link that no node has a worker left to
            // write) grows only for items still queued there. Its workers leave as they find
            // the queue empty, each at its own poll, so "still has a worker"
            // does not say that work is left: a worker added then would only
            // take the place of one that left, the node would never be
            // without a worker, and the links after it would never close.
            let operation = operation.filter(|operation| {
                !draining
                    || match operation {
                        ScaleOperation::Add { node_index }
                        | ScaleOperation::AddMany { node_index, .. } => {
                            let input = stages[*node_index].input_link;
                            !active_by_node[*node_index].is_empty()
                                && (!links_closed[input]
                                    || links[input].queue_len().is_some_and(|queued| queued > 0))
                                && stages[*node_index]
                                    .output_links
                                    .iter()
                                    .all(|&link| !links_closed[link] && links[link].can_send())
                                && stages[*node_index]
                                    .stage
                                    .as_ref()
                                    .is_some_and(|stage| stage.key_stats().is_none())
                        }
                        _ => false,
                    }
            });
            // A node is not grown past what the budgets have room for.
            let operation = match (operation, memory_gate.as_ref()) {
                (Some(ScaleOperation::Add { node_index }), Some(gate))
                    if gate.allow(node_index, 1) == 0 =>
                {
                    None
                }
                (Some(ScaleOperation::AddMany { node_index, count }), Some(gate)) => {
                    match gate.allow(node_index, count) {
                        0 => None,
                        count => Some(ScaleOperation::AddMany { node_index, count }),
                    }
                }
                (operation, _) => operation,
            };
            // Workers of a plain node are asked to leave here and park on
            // their own, between two items; meanwhile the other nodes are
            // scaled as ever. Never the last one that is staying: a node
            // keeps a worker, also for the epoch it has open. A keyed node
            // or one that merges state gives workers up one at a time below,
            // and nothing else is scaled until that is through.
            let operation = match operation {
                Some(
                    ScaleOperation::RemoveMany { node_index, .. }
                    | ScaleOperation::Remove { node_index },
                ) if links[stages[node_index].input_link].router.is_none()
                    && !node_has_merge_state(&stages[node_index]) =>
                {
                    let count = match operation {
                        Some(ScaleOperation::RemoveMany { count, .. }) => count,
                        _ => 1,
                    };
                    let mut staying: Vec<usize> = active_by_node[node_index]
                        .iter()
                        .rev()
                        .copied()
                        .filter(|id| !leaving.contains(id))
                        .collect();
                    // Those with nothing to do go at once.
                    idle_first(&mut staying, |id| {
                        workers[id].stats.phase.load(Ordering::Relaxed) == PHASE_WORKING
                    });
                    // Under a limit too: the one in a long item is over the
                    // limit until that is done, as any worker is until its
                    // item is.
                    let service_nanos = controls[node_index].service_time_ewma;
                    keep_one_free(&mut staying, |id| {
                        let in_item = workers[id].stats.in_item_nanos.load(Ordering::Relaxed);
                        is_long_item(in_item, service_nanos)
                    });
                    for worker_id in staying.iter().take(count.min(staying.len().saturating_sub(1))) {
                        if let Some(retire) = workers[*worker_id].retire.as_ref() {
                            retire.request_cleanup();
                            leaving.push(*worker_id);
                        }
                    }
                    None
                }
                Some(ScaleOperation::RemoveMany { node_index, .. }) => {
                    Some(ScaleOperation::Remove { node_index })
                }
                operation => operation,
            };
            if let Some(operation) = operation {
                match operation {
                    ScaleOperation::RemoveMany { .. } => {}
                    ScaleOperation::AddMany { node_index, count } => {
                        let before = active_by_node[node_index].len();
                        for _ in 0..count {
                            let worker_id = match parked.pop() {
                                Some(worker_id) => worker_id,
                                None => {
                                    let name = format!("pipe-worker-{}", workers.len());
                                    spawn_worker(&mut workers, worker_event_sender.clone(), &name)?
                                }
                            };
                            assign_worker(
                                worker_id,
                                node_index,
                                &stages,
                                &links,
                                &config,
                                input_link,
                                &shutdown,
                                &abort,
                                &internal_failure_sender,
                                &link_queue_lens,
                                &node_extras,
                                &epoch_rt,
                                &mut workers,
                                &mut active_by_node,
                            )?;
                        }
                        flow_state.workers_added(
                            node_index,
                            before,
                            occupied_service_secs(&controls[node_index]),
                            Instant::now(),
                        );
                        record_node_operation(&mut controls, node_index, ScaleDirection::Add);
                        mark_node_settling(&mut controls, node_index);
                    }
                    ScaleOperation::Add { node_index } => {
                        let worker_id = match parked.pop() {
                            Some(worker_id) => worker_id,
                            None => {
                                let name = format!("pipe-worker-{}", workers.len());
                                spawn_worker(&mut workers, worker_event_sender.clone(), &name)?
                            }
                        };
                        assign_worker(
                            worker_id,
                            node_index,
                            &stages,
                            &links,
                            &config,
                            input_link,
                            &shutdown,
                            &abort,
                            &internal_failure_sender,
                            &link_queue_lens,
                            &node_extras,
                            &epoch_rt,
                            &mut workers,
                            &mut active_by_node,
                        )?;
                        pending_scale = Some(PendingScale::Add {
                            worker_id,
                            node_index,
                        });

                        while parked.len() < parked_target {
                            let name = format!("pipe-worker-{}", workers.len());
                            let worker_id =
                                spawn_worker(&mut workers, worker_event_sender.clone(), &name)?;
                            parked.push(worker_id);
                        }
                    }
                    // Scaling floor: never retire a node's last worker. A node
                    // with an open epoch must keep a worker to finish it.
                    ScaleOperation::Remove { node_index }
                        if active_by_node[node_index].len() <= 1 => {}
                    ScaleOperation::Remove { node_index } => {
                        if let Some(&worker_id) = active_by_node[node_index].first() {
                            if let Some(router) = &links[stages[node_index].input_link].router {
                                // A keyed node's worker leaves through its
                                // queue: it hands its keys on, then retires.
                                if workers[worker_id]
                                    .key_slot
                                    .is_some_and(|slot| router.remove_slot(slot))
                                {
                                    pending_scale = Some(PendingScale::Remove {
                                        worker_id,
                                        node_index,
                                    });
                                }
                            } else if node_has_merge_state(&stages[node_index])
                                && active_by_node[node_index].len() > 1
                            {
                                if let Some(target_worker_id) = active_by_node[node_index]
                                    .iter()
                                    .copied()
                                    .find(|candidate| *candidate != worker_id)
                                    && let Some(retire) = workers[worker_id].retire.as_ref() {
                                        let (state_sender, state_receiver) =
                                            channel::unbounded::<BoxedAny>();
                                        retire.request_transfer(state_sender);
                                        pending_scale = Some(PendingScale::MergeDown {
                                            source_worker_id: worker_id,
                                            target_worker_id,
                                            node_index,
                                            state_receiver: Some(state_receiver),
                                            waiting_for_target: false,
                                        });
                                        controls[node_index].scaling_state =
                                            NodeScalingState::Merging;
                                    }
                            }
                        }
                    }
                }
            }
        }

        update_snapshot(
            &snapshot,
            &links,
            &stages,
            &active_by_node,
            parked.len(),
            &link_controls,
            &controls,
            output_link,
            global_worker_cap,
            shutdown.load(Ordering::Acquire),
            abort.load(Ordering::Acquire),
            pending_scale.is_some() || !leaving.is_empty(),
            flow_state.push_level(),
        &resources,
            host.sample(true),
        );

        let active_count: usize = active_by_node.iter().map(Vec::len).sum();
        // External loops are waited for too: they may still emit, or report
        // a failure, after every internal worker has gone.
        if (shutdown.load(Ordering::Acquire)
            || abort.load(Ordering::Acquire)
            || stored_failure.is_some())
            && active_count == 0
            && external_live.load(Ordering::Acquire) == 0
        {
            drain_internal_failures(&internal_failure_receiver, &abort, &mut stored_failure);
            break;
        }

        if fixed_mode {
            // No sampling: wait for a worker event (or a wake from
            // shutdown/abort), with a timeout as a safety net.
            first_event = worker_event_receiver
                .recv_timeout(FIXED_MODE_IDLE_WAIT)
                .ok();
        } else {
            thread::sleep(config.sample_interval);
        }
    }

    if let Some(rt) = &epoch_rt {
        rt.release_all();
    }
    let graceful = stored_failure.is_none() && !abort.load(Ordering::Acquire);
    for stage in &stages {
        let Some(stage_impl) = stage.stage.as_ref() else {
            continue;
        };
        if !stage_impl.has_shared_state() {
            continue;
        }
        if let Some(state) = stage_impl.take_shared_state() {
            if !graceful {
                continue;
            }
            if stage.return_state_on_exit {
                returned_states.push(state);
            } else if let Err(failure) = stage_impl.cleanup_box(state) {
                stored_failure.get_or_insert(node_failure_to_pipefitter_error_for(
                    &stage.name,
                    stage.name.clone(),
                    failure,
                ));
            }
        }
    }

    for worker_id in parked.drain(..) {
        let _ = workers[worker_id].command.send(WorkerCommand::Stop);
    }

    for worker in &mut workers {
        if let Some(handle) = worker.handle.take() {
            handle
                .join()
                .map_err(|payload| PipefitterError::WorkerPanicked {
                    worker: worker.name.clone(),
                    message: panic_payload_to_string(payload),
                })?;
        }
    }

    update_snapshot(
        &snapshot,
        &links,
        &stages,
        &active_by_node,
        0,
        &link_controls,
        &controls,
        output_link,
        global_worker_cap,
        shutdown.load(Ordering::Acquire),
        abort.load(Ordering::Acquire),
        false,
        flow_state.push_level(),
        &resources,
        host.sample(true),
    );

    if let Some(recorder) = csv_recorder.take() {
        recorder.stop()?;
    }

    if let Some(failure) = stored_failure {
        Err(failure)
    } else {
        Ok(SupervisorResult { returned_states })
    }
}

fn drain_internal_failures<E>(
    receiver: &channel::Receiver<InternalFailure>,
    abort: &Arc<AtomicBool>,
    stored_failure: &mut Option<PipefitterError<E>>,
) where
    E: Debug + Display + Send + 'static,
{
    while let Ok(failure) = receiver.try_recv() {
        let failure = match failure {
            InternalFailure::Internal { message } => PipefitterError::Internal {
                worker: "pipe-supervisor".to_string(),
                message,
            },
            InternalFailure::Telemetry { message } => PipefitterError::Telemetry { message },
            InternalFailure::External { node, error } => match error.downcast::<E>() {
                Ok(error) => PipefitterError::ExternalNode {
                    node,
                    error: *error,
                },
                Err(_) => PipefitterError::Internal {
                    worker: "pipe-supervisor".to_string(),
                    message: format!("external node `{node}` reported an invalid error type"),
                },
            },
            InternalFailure::ExternalPanic { node, message } => PipefitterError::NodePanicked {
                worker: node.clone(),
                node,
                epoch: None,
                message,
            },
            InternalFailure::ExternalStuck { node, message } => {
                PipefitterError::NodeStuck { node, message }
            }
            InternalFailure::Node { node, failure } => match failure.downcast::<NodeFailure<E>>() {
                Ok(failure) => {
                    node_failure_to_pipefitter_error_for(&node, format!("{node} (epoch release)"), *failure)
                }
                Err(_) => PipefitterError::Internal {
                    worker: "pipe-supervisor".to_string(),
                    message: format!("node `{node}` reported an invalid failure type"),
                },
            },
        };
        stored_failure.get_or_insert(failure);
        abort.store(true, Ordering::Release);
    }
}

const FIXED_MODE_IDLE_WAIT: Duration = Duration::from_millis(50);

struct SupervisorResult {
    returned_states: Vec<BoxedAny>,
}

fn spawn_worker<E>(
    workers: &mut Vec<WorkerSlot<E>>,
    event_sender: channel::Sender<WorkerEvent<E>>,
    name: &str,
) -> Result<usize, E>
where
    E: Debug + Display + Send + 'static,
{
    let worker_id = workers.len();
    let (command_sender, command_receiver) = channel::unbounded::<WorkerCommand<E>>();
    let thread_name = name.to_string();
    let worker_thread_name = thread_name.clone();
    let handle = thread::Builder::new()
        .name(thread_name.clone())
        .spawn(move || {
            worker_loop(
                worker_id,
                worker_thread_name,
                command_receiver,
                event_sender,
            )
        })
        .map_err(|source| PipefitterError::SpawnFailed {
            worker: name.to_string(),
            source,
        })?;
    workers.push(WorkerSlot {
        name: name.to_string(),
        command: command_sender,
        handle: Some(handle),
        active_node: None,
        retire: None,
        merge_pending: None,
        merge_sender: None,
        stats: Arc::new(WorkerStats::default()),
        key_slot: None,
    });
    Ok(worker_id)
}

fn parked_worker_target<E>(nodes: &[RuntimeNode<E>]) -> usize
where
    E: Debug + Display + Send + 'static,
{
    nodes
        .iter()
        .filter(|node| {
            !node.is_external
                && node.weighted_branch_config.is_none()
                && !matches!(node.thread_policy, ResolvedThreadPolicy::Fixed(_))
        })
        .count()
}

#[allow(clippy::too_many_arguments)]
fn assign_worker<E>(
    worker_id: usize,
    node_index: usize,
    stages: &[RuntimeNode<E>],
    links: &[Link],
    config: &PipefitterConfig,
    input_link: usize,
    shutdown: &Arc<AtomicBool>,
    abort: &Arc<AtomicBool>,
    internal_failure: &channel::Sender<InternalFailure>,
    link_queue_lens: &[Arc<AtomicUsize>],
    node_extras: &[NodeExtra],
    epoch_rt: &Option<Arc<EpochRuntime>>,
    workers: &mut [WorkerSlot<E>],
    active_by_node: &mut [Vec<usize>],
) -> Result<(), E>
where
    E: Debug + Display + Send + 'static,
{
    let retire = Arc::new(RetireControl::new());
    workers[worker_id].stats.reset();
    let stage = &stages[node_index];
    if let Some(branch_config) = stage.weighted_branch_config {
        let left_link = stage.output_links[0];
        let right_link = stage.output_links[1];
        let assignment = WeightedBranchAssignment {
            node_index,
            input: links[stage.input_link].make_input(),
            input_stats: links[stage.input_link].stats.counters(),
            left_output: links[left_link].make_output(),
            left_output_stats: links[left_link].stats.counters(),
            right_output: links[right_link].make_output(),
            right_output_stats: links[right_link].stats.counters(),
            left_queue_len: Arc::clone(&link_queue_lens[left_link]),
            right_queue_len: Arc::clone(&link_queue_lens[right_link]),
            controller: WeightedBranchController::new(branch_config),
            sample_interval: config.sample_interval,
            is_input_stage: stage.input_link == input_link,
            retire: Arc::clone(&retire),
            shutdown: Arc::clone(shutdown),
            abort: Arc::clone(abort),
            poll_interval: config.poll_interval,
            internal_failure: internal_failure.clone(),
            stats: Arc::clone(&workers[worker_id].stats),
            epoch: match (epoch_rt, node_extras[node_index].tag_access) {
                (Some(rt), Some(access)) => Some(BranchEpoch {
                    rt: Arc::clone(rt),
                    access,
                    input_link: stage.input_link,
                    in_producers: node_extras[node_index].in_producers,
                    left_link,
                    right_link,
                    left_src: node_extras[node_index].out_srcs[0],
                    right_src: node_extras[node_index].out_srcs[1],
                }),
                _ => None,
            },
        };
        workers[worker_id].active_node = Some(node_index);
        workers[worker_id].retire = Some(retire);
        workers[worker_id].merge_pending = None;
        workers[worker_id].merge_sender = None;
        active_by_node[node_index].push(worker_id);
        return workers[worker_id]
            .command
            .send(WorkerCommand::RunWeightedBranch(assignment))
            .map_err(|_| PipefitterError::Internal {
                worker: workers[worker_id].name.clone(),
                message: "worker command channel closed".to_string(),
            });
    }

    let stage_impl = stage.stage.as_ref().ok_or_else(|| PipefitterError::Internal {
        worker: workers[worker_id].name.clone(),
        message: "cannot assign a managed worker to an external node".to_string(),
    })?;
    let output_link = stage.output_links[0];
    let output = links[output_link].make_output();
    let (merge_sender, merge_receiver) = channel::unbounded::<MergeRequest>();
    let merge_pending = Arc::new(AtomicBool::new(false));
    // A keyed node's worker gets a queue of its own on the input link.
    let (input, key_slot, key_handoff) = match &links[stage.input_link].router {
        Some(router) => {
            let slot = router.add_slot();
            (
                links[stage.input_link].make_slot_input(slot.queue),
                Some(slot.index),
                Some(slot.handoff),
            )
        }
        None => (links[stage.input_link].make_input().holding(), None, None),
    };
    workers[worker_id].key_slot = key_slot;
    let assignment = WorkerAssignment {
        node_index,
        stage: Arc::clone(stage_impl),
        initial_state: None,
        input,
        input_stats: links[stage.input_link].stats.counters(),
        output,
        output_stats: links[output_link].stats.counters(),
        output_acquire: stage.output_acquire.clone(),
        is_input_stage: stage.input_link == input_link,
        retire: Arc::clone(&retire),
        merge_pending: Arc::clone(&merge_pending),
        merge_requests: merge_receiver,
        shutdown: Arc::clone(shutdown),
        abort: Arc::clone(abort),
        poll_interval: config.poll_interval,
        internal_failure: internal_failure.clone(),
        stats: Arc::clone(&workers[worker_id].stats),
        return_state_on_exit: stage.return_state_on_exit,
        input_link: stage.input_link,
        epoch_port: node_extras[node_index].epoch_port.clone(),
        core_affinity: node_extras[node_index].core_affinity.clone(),
        key_handoff,
        track_resources: node_extras[node_index].track_resources,
        #[cfg(feature = "error-policy")]
        error_sink: stage.error_sink.clone(),
    };
    workers[worker_id].active_node = Some(node_index);
    workers[worker_id].retire = Some(retire);
    workers[worker_id].merge_pending = Some(merge_pending);
    workers[worker_id].merge_sender = Some(merge_sender);
    active_by_node[node_index].push(worker_id);
    workers[worker_id]
        .command
        .send(WorkerCommand::Run(assignment))
        .map_err(|_| PipefitterError::Internal {
            worker: workers[worker_id].name.clone(),
            message: "worker command channel closed".to_string(),
        })
}

fn worker_loop<E>(
    worker_id: usize,
    worker_name: String,
    command_receiver: channel::Receiver<WorkerCommand<E>>,
    event_sender: channel::Sender<WorkerEvent<E>>,
) where
    E: Debug + Display + Send + 'static,
{
    while let Ok(command) = command_receiver.recv() {
        // Safety net: a panic anywhere in an assignment fails the pipeline
        // instead of killing the thread silently (which used to hang join()).
        let (node_index, result) = match command {
            WorkerCommand::Run(assignment) => {
                let node_index = assignment.node_index;
                (
                    node_index,
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        // Two copies of the loop: a plain node's has none of
                        // the per-item tests that keys and budgets need.
                        if assignment.key_handoff.is_some() || assignment.track_resources {
                            run_assignment::<E, true>(
                                worker_id,
                                &worker_name,
                                assignment,
                                &event_sender,
                            )
                        } else {
                            run_assignment::<E, false>(
                                worker_id,
                                &worker_name,
                                assignment,
                                &event_sender,
                            )
                        }
                    })),
                )
            }
            WorkerCommand::RunWeightedBranch(assignment) => {
                let node_index = assignment.node_index;
                (
                    node_index,
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        run_weighted_branch_assignment(
                            worker_id,
                            &worker_name,
                            assignment,
                            &event_sender,
                        )
                    })),
                )
            }
            WorkerCommand::Stop => break,
        };
        if let Err(payload) = result {
            let _ = event_sender.send(WorkerEvent::Failed {
                worker_id,
                node_index,
                worker: worker_name.clone(),
                failure: NodeFailure::Panic {
                    message: panic_payload_to_string(payload),
                    epoch: None,
                },
            });
        }
    }
    let _ = event_sender.send(WorkerEvent::Stopped);
}

/// Times a worker's processing and waiting with as few clock reads as the
/// workload allows (a clock read costs about as much as a queue operation).
///
/// Time is split into spans. A span of work covers a run of consecutive items
/// that were already queued when the worker asked for them, so the whole span
/// is processing time and one clock read at its end measures all of its items.
/// A span of waiting is measured exactly, with a read on each side.
///
/// Items and their time are published together, so `process_nanos /
/// processed_items` is always a ratio over the same items. The run length
/// adapts to the measured time per item: slow items are timed one by one, and
/// only items faster than [`Self::TARGET_SPAN_NANOS`] share a clock read. A
/// run also ends at the first item finished after the supervisor collected the
/// stats, so every collection sees everything finished before the last one,
/// as it does with per-item timing.
struct WorkTiming<'a> {
    stats: &'a WorkerStats,
    /// Start of the span being measured.
    mark: Instant,
    /// Items processed since `mark`.
    items: u64,
    /// Items after which the span of work is closed.
    run_len: u64,
    /// `stats.collections` when the last span was closed.
    collections: u64,
    /// Thread processor time already published.
    cpu_mark: u64,
    /// Spans closed so far, up to `EAGER_CPU_SPANS`.
    spans: u8,
    /// Items since the processor time was last published.
    cpu_items: u64,
    /// Thread processor time at the start of the current run, when this run
    /// is the one being measured on both clocks.
    sample_start: Option<(u64, cputime::Waits)>,
    /// Whether sends into the node's output can be held up by a full link.
    output_can_block: bool,
    /// Whether the worker can be held up on budgets and pools.
    track_resources: bool,
}

impl<'a> WorkTiming<'a> {
    const MAX_RUN_LEN: u64 = 16;
    const TARGET_SPAN_NANOS: u64 = 8_000;
    /// A new worker publishes its processor time with each of its first
    /// spans, so the supervisor's first sample of it has both clocks.
    const EAGER_CPU_SPANS: u8 = 4;

    fn new(stats: &'a WorkerStats, output_can_block: bool, track_resources: bool) -> Self {
        // Blocked-send time from an earlier assignment on this thread is not
        // this assignment's.
        let _ = channel::take_blocked_send_nanos();
        Self {
            stats,
            mark: Instant::now(),
            items: 0,
            run_len: 1,
            collections: stats.collections.load(Ordering::Relaxed),
            cpu_mark: cputime::thread_nanos().unwrap_or(0),
            spans: 0,
            cpu_items: 0,
            sample_start: None,
            output_can_block,
            track_resources,
        }
    }

    /// Call after a wait for key state that began with `before_wait`.
    fn handoff_done(&mut self, nanos: u64) {
        if nanos > 0 {
            self.stats.handoff_nanos.fetch_add(nanos, Ordering::Relaxed);
        }
        self.mark = Instant::now();
        self.sync_collection();
    }

    #[inline]
    fn item_done(&mut self) {
        self.items += 1;
        if self.items >= self.run_len
            || self.stats.collections.load(Ordering::Relaxed) != self.collections
        {
            self.close_work();
        }
    }

    /// Publishes the items processed since `mark` and the time they took.
    fn close_work(&mut self) {
        let now = Instant::now();
        let nanos = duration_nanos_u64(now.duration_since(self.mark));
        // Nor is time waiting for a budget or a pool buffer.
        let nanos = if self.track_resources {
            let waited = budget::take_blocked_nanos().min(nanos);
            if waited > 0 {
                self.stats
                    .resource_blocked_nanos
                    .fetch_add(waited, Ordering::Relaxed);
            }
            nanos - waited
        } else {
            nanos
        };
        // Time held up by a full output link is not work: the node could have
        // gone faster had the link had room.
        let nanos = if self.output_can_block {
            let blocked = channel::take_blocked_send_nanos().min(nanos);
            if blocked > 0 {
                self.stats.blocked_nanos.fetch_add(blocked, Ordering::Relaxed);
            }
            nanos - blocked
        } else {
            nanos
        };
        if let Some((start, waits)) = self.sample_start.take()
            && let Some(cpu) = cputime::thread_nanos()
        {
            let off = waits.explain(nanos.saturating_sub(cpu.saturating_sub(start)), self.items);
            self.stats.off_cpu_sample.store(off.pack(), Ordering::Relaxed);
        }
        self.stats.process_nanos.fetch_add(nanos, Ordering::Relaxed);
        self.stats
            .processed_items
            .fetch_add(self.items, Ordering::Relaxed);
        self.cpu_items += self.items;
        let per_item = (nanos / self.items).max(1);
        self.run_len = (Self::TARGET_SPAN_NANOS / per_item).clamp(1, Self::MAX_RUN_LEN);
        self.items = 0;
        self.mark = now;
        self.sync_collection();
    }

    /// Once per supervisor collection: publishes the thread's processor time.
    /// Reading that clock is a system call, so it is not done per run.
    #[inline]
    fn sync_collection(&mut self) {
        let collections = self.stats.collections.load(Ordering::Relaxed);
        if collections != self.collections {
            self.collections = collections;
            self.publish_cpu();
        } else if self.spans < Self::EAGER_CPU_SPANS {
            self.spans += 1;
            self.publish_cpu();
        }
    }

    fn publish_cpu(&mut self) {
        if let Some(cpu) = cputime::thread_nanos() {
            self.stats
                .cpu_nanos
                .fetch_add(cpu.saturating_sub(self.cpu_mark), Ordering::Relaxed);
            self.stats
                .cpu_items
                .fetch_add(self.cpu_items, Ordering::Relaxed);
            self.cpu_mark = cpu;
            self.cpu_items = 0;
            // A run starts where this is called from, so it can be the one
            // measured on both clocks. Not while a measurement waits to be
            // collected: after a long item the short one behind it would
            // take its place, and long items would hardly ever be seen.
            self.sample_start = (self.stats.off_cpu_sample.load(Ordering::Relaxed) == 0)
                .then(|| (cpu, cputime::Waits::now()));
        }
    }

    /// Call before blocking for an item (and before leaving the loop).
    #[inline]
    fn before_wait(&mut self) {
        if self.items > 0 {
            self.close_work();
        } else {
            self.sample_start = None;
        }
    }

    /// Call when a blocking receive returns, with or without an item.
    #[inline]
    fn after_wait(&mut self) {
        let now = Instant::now();
        self.stats.wait_nanos.fetch_add(
            duration_nanos_u64(now.duration_since(self.mark)),
            Ordering::Relaxed,
        );
        self.mark = now;
        self.sync_collection();
    }

    /// Call when the assignment ends.
    fn finish(&mut self) {
        self.before_wait();
        self.publish_cpu();
    }
}

fn run_assignment<E, const SPECIAL: bool>(
    worker_id: usize,
    worker_name: &str,
    assignment: WorkerAssignment<E>,
    event_sender: &channel::Sender<WorkerEvent<E>>,
) where
    E: Debug + Display + Send + 'static,
{
    let node_index = assignment.node_index;
    let mut state = match assignment.initial_state {
        Some(state) => state,
        None => match assignment.stage.init_box() {
            Ok(state) => state,
            Err(failure) => {
                let _ = event_sender.send(WorkerEvent::Failed {
                    worker_id,
                    node_index,
                    worker: worker_name.to_string(),
                    failure,
                });
                return;
            }
        },
    };

    affinity::apply(assignment.core_affinity.as_deref());
    let mut ctx = match assignment.stage.make_context(RuntimeNodeContext {
        output: assignment.output.clone(),
        output_stats: assignment.output_stats.clone(),
        output_acquire: assignment.output_acquire.clone(),
        shutdown: Arc::clone(&assignment.shutdown),
        abort: Arc::clone(&assignment.abort),
        internal_failure: assignment.internal_failure.clone(),
        epoch: assignment.epoch_port.clone(),
    }) {
        Ok(ctx) => ctx,
        Err(failure) => {
            let _ = event_sender.send(WorkerEvent::Failed {
                worker_id,
                node_index,
                worker: worker_name.to_string(),
                failure,
            });
            return;
        }
    };
    let epoch_rt = assignment.epoch_port.as_ref().map(|port| Arc::clone(&port.rt));
    let input_link = assignment.input_link;

    let _ = event_sender.send(WorkerEvent::Started { worker_id });

    let mut exit = WorkerExit::Graceful;
    let waits = Arc::clone(&assignment.stats.blocked_now);
    let _owner = if assignment.track_resources {
        Some(budget::enter_owner(node_index, waits))
    } else if assignment.output.can_block() {
        Some(budget::watch_waits(waits))
    } else {
        None
    };
    let _pipeline = budget::enter_pipeline(&assignment.abort);
    let mut key_inbox = assignment.key_handoff.clone().map(keyed::HandoffInbox::new);
    // Known when compiled: see the two calls in `worker_loop`.
    let special = SPECIAL;
    let mut timing = WorkTiming::new(
        &assignment.stats,
        assignment.output.can_block(),
        assignment.track_resources,
    );
    assignment.stats.phase.store(PHASE_WORKING, Ordering::Relaxed);
    let _phase = PhaseGuard(&assignment.stats);
    let mut waiting = false;
    // A node whose output link charges a budget pays for an item before it
    // makes it.
    // Ordered nodes and epoch joins hold their items and emit from the
    // epoch release, not from `process`: nothing to pay for ahead.
    let precharge = if special && assignment.track_resources && assignment.stage.epoch_hook().is_none() {
        assignment.output.charged_policy()
    } else {
        None
    };

    loop {
        if assignment.abort.load(Ordering::Acquire) {
            exit = WorkerExit::Abort;
            break;
        }

        // Checked for every item, so only a read here: the flag is set after
        // its request was sent, and the drain clears it before reading them.
        if assignment.merge_pending.load(Ordering::Acquire)
            && let Err(failure) = drain_merge_requests(
                worker_id,
                node_index,
                assignment.stage.as_ref(),
                state.as_mut(),
                &assignment.merge_pending,
                &assignment.merge_requests,
                event_sender,
            ) {
                let _ = event_sender.send(WorkerEvent::Failed {
                    worker_id,
                    node_index,
                    worker: worker_name.to_string(),
                    failure,
                });
                return;
            }

        if let Some(retire) = assignment.retire.take_request() {
            exit = WorkerExit::Retire(retire);
            break;
        }

        // An item that is already queued is taken without reading the clock.
        let input = match assignment.input.try_recv() {
            Ok(input) => input,
            Err(_) => {
                timing.before_wait();
                // For the deadlock watch, and for the scaler to know whether
                // the time since this worker's last report is an item's.
                if !waiting {
                    waiting = true;
                    assignment.stats.phase.store(PHASE_WAITING, Ordering::Relaxed);
                }
                match assignment.input.recv_poll(assignment.poll_interval) {
                    RecvPoll::Item(input) => {
                        timing.after_wait();
                        input
                    }
                    RecvPoll::Timeout => {
                        timing.after_wait();
                        if assignment.abort.load(Ordering::Acquire) {
                            exit = WorkerExit::Abort;
                            break;
                        }
                        // The queue is looked at last: items sent between the
                        // timeout and the first check (the last ones before
                        // the senders went away) are still to be processed.
                        let over = assignment.input.is_terminated()
                            || (assignment.is_input_stage
                                && assignment.input.ends_when_empty()
                                && assignment.input_stats.input_over(&assignment.shutdown));
                        if over && assignment.is_input_stage && let Some(rt) = &epoch_rt {
                            rt.finish_input();
                        }
                        if over && !assignment.input.has_queued() {
                            break;
                        }
                        continue;
                    }
                    RecvPoll::Disconnected => {
                        timing.after_wait();
                        if assignment.abort.load(Ordering::Acquire) {
                            exit = WorkerExit::Abort;
                        } else if assignment.is_input_stage && let Some(rt) = &epoch_rt {
                            rt.finish_input();
                        }
                        break;
                    }
                }
            }
        };

        if waiting {
            waiting = false;
            assignment.stats.phase.store(PHASE_WORKING, Ordering::Relaxed);
        }
        if special {
            // Keyed nodes: a marker in the queue says keys are changing hands.
            if let Some(inbox) = key_inbox.as_mut().filter(|_| input.is::<keyed::KeyControl>()) {
                timing.before_wait();
                let (waited, outcome) = handle_key_control(
                    assignment.stage.as_ref(),
                    &assignment.abort,
                    inbox,
                    state.as_mut(),
                    input,
                );
                timing.handoff_done(waited);
                match outcome {
                    KeyControlOutcome::Continue => continue,
                    KeyControlOutcome::Leave(leaving) => {
                        exit = leaving;
                        break;
                    }
                    KeyControlOutcome::Failed(failure) => {
                        let _ = event_sender.send(WorkerEvent::Failed {
                            worker_id,
                            node_index,
                            worker: worker_name.to_string(),
                            failure,
                        });
                        return;
                    }
                }
            }
        }

        assignment.input_stats.drain();
        // Held while this worker makes an item before any has been weighed.
        let first_turn = match &precharge {
            Some(policy) if special => match policy.precharge() {
                Ok(turn) => turn,
                Err(()) => {
                    exit = WorkerExit::Abort;
                    break;
                }
            },
            _ => None,
        };
        let result = assignment
            .stage
            .process_box(state.as_mut(), input, ctx.as_mut());
        drop(first_turn);
        if special && assignment.track_resources {
            // The item has been processed: its charge goes back, unless the
            // node took it over, and so does a charge set aside for an emit
            // that did not come.
            budget::clear_input_charge();
            budget::clear_forward_charge();
        }
        match result {
            Ok(None) => {}
            Ok(Some(epoch)) => {
                if let Some(rt) = &epoch_rt {
                    rt.finish(input_link, epoch);
                }
            }
            Err(failure) => {
                // A node with an error policy may skip the item instead.
                #[cfg(feature = "error-policy")]
                let failure = match &assignment.error_sink {
                    Some(sink) => match sink.absorb(failure, worker_name) {
                        Ok(epoch) => {
                            if let (Some(rt), Some(epoch)) = (&epoch_rt, epoch) {
                                rt.finish(input_link, epoch);
                            }
                            timing.item_done();
                            continue;
                        }
                        Err(failure) => failure,
                    },
                    None => failure,
                };
                let _ = event_sender.send(WorkerEvent::Failed {
                    worker_id,
                    node_index,
                    worker: worker_name.to_string(),
                    failure,
                });
                return;
            }
        }
        timing.item_done();
    }
    timing.finish();

    // A state handed over by a retiring worker may have arrived after the
    // last look at the top of the loop. Take it in before this worker's own
    // state is returned or cleaned up, or it would be lost.
    if matches!(exit, WorkerExit::Graceful) {
        if let Err(failure) = drain_merge_requests(
            worker_id,
            node_index,
            assignment.stage.as_ref(),
            state.as_mut(),
            &assignment.merge_pending,
            &assignment.merge_requests,
            event_sender,
        ) {
            let _ = event_sender.send(WorkerEvent::Failed {
                worker_id,
                node_index,
                worker: worker_name.to_string(),
                failure,
            });
            return;
        }
        let mut on_failure = |failure| {
            #[cfg(feature = "error-policy")]
            if let Some(sink) = &assignment.error_sink {
                return sink.absorb(failure, worker_name).map(|_| ());
            }
            Err(failure)
        };
        if let Err(failure) =
            assignment
                .stage
                .finish_box(state.as_mut(), ctx.as_mut(), &mut on_failure)
        {
            let _ = event_sender.send(WorkerEvent::Failed {
                worker_id,
                node_index,
                worker: worker_name.to_string(),
                failure,
            });
            return;
        }
    }

    drop(ctx);
    match exit {
        WorkerExit::Abort => {}
        WorkerExit::Graceful
            if assignment.return_state_on_exit && !assignment.stage.has_shared_state() =>
        {
            let _ = event_sender.send(WorkerEvent::Parked {
                worker_id,
                node_index,
                returned_state: Some(state),
            });
            return;
        }
        WorkerExit::Retire(RetireAction::Transfer(sender)) => {
            if sender.send(state).is_err() {
                let _ = event_sender.send(WorkerEvent::Failed {
                    worker_id,
                    node_index,
                    worker: worker_name.to_string(),
                    failure: NodeFailure::Internal("state transfer receiver closed".to_string()),
                });
                return;
            }
        }
        WorkerExit::Graceful | WorkerExit::Retire(RetireAction::Cleanup) => {
            if let Err(failure) = assignment.stage.cleanup_box(state) {
                let _ = event_sender.send(WorkerEvent::Failed {
                    worker_id,
                    node_index,
                    worker: worker_name.to_string(),
                    failure,
                });
                return;
            }
        }
    }

    let _ = event_sender.send(WorkerEvent::Parked {
        worker_id,
        node_index,
        returned_state: None,
    });
}

enum KeyControlOutcome<E> {
    Continue,
    Leave(WorkerExit),
    Failed(NodeFailure<E>),
}

/// Acts on a marker from a keyed node's queue. Returns the time spent
/// waiting for key state with the outcome.
#[cold]
#[inline(never)]
fn handle_key_control<E>(
    stage: &dyn DynNode<E>,
    abort: &AtomicBool,
    inbox: &mut keyed::HandoffInbox,
    state: &mut (dyn Any + Send),
    input: Message,
) -> (u64, KeyControlOutcome<E>)
where
    E: Debug + Display + Send + 'static,
{
    match input.downcast::<keyed::KeyControl>() {
        Ok(keyed::KeyControl::Release(moves)) => {
            for key_move in moves {
                if let Some(moved) = stage.extract_keys(state, &key_move.buckets) {
                    let _ = key_move.to.send((key_move.transfer, moved));
                }
            }
            (0, KeyControlOutcome::Continue)
        }
        Ok(keyed::KeyControl::Expect(transfer)) => {
            let (outcome, waited) = inbox.wait(transfer, &|| abort.load(Ordering::Acquire));
            let outcome = match outcome {
                keyed::HandoffWait::State(moved) => {
                    match stage.absorb_keys(state, moved) {
                        Ok(()) => KeyControlOutcome::Continue,
                        Err(failure) => KeyControlOutcome::Failed(failure),
                    }
                }
                keyed::HandoffWait::Cancelled if abort.load(Ordering::Acquire) => {
                    KeyControlOutcome::Leave(WorkerExit::Abort)
                }
                keyed::HandoffWait::Cancelled => KeyControlOutcome::Failed(NodeFailure::Internal(
                    "key state handoff was lost".to_string(),
                )),
            };
            (waited, outcome)
        }
        Ok(keyed::KeyControl::Retire) => (
            0,
            KeyControlOutcome::Leave(WorkerExit::Retire(RetireAction::Cleanup)),
        ),
        Err(_) => (0, KeyControlOutcome::Continue),
    }
}

/// Marks the worker idle when its assignment ends, however it ends.
struct PhaseGuard<'a>(&'a WorkerStats);

impl Drop for PhaseGuard<'_> {
    fn drop(&mut self) {
        self.0.phase.store(PHASE_IDLE, Ordering::Relaxed);
    }
}

enum WorkerExit {
    Graceful,
    Abort,
    Retire(RetireAction),
}

fn drain_merge_requests<E>(
    worker_id: usize,
    node_index: usize,
    stage: &dyn DynNode<E>,
    state: &mut dyn Any,
    merge_pending: &AtomicBool,
    merge_requests: &channel::Receiver<MergeRequest>,
    event_sender: &channel::Sender<WorkerEvent<E>>,
) -> std::result::Result<(), NodeFailure<E>>
where
    E: Debug + Display + Send + 'static,
{
    merge_pending.store(false, Ordering::Release);

    loop {
        let request = match merge_requests.try_recv() {
            Ok(request) => request,
            Err(channel::TryRecvError::Empty) => return Ok(()),
            Err(channel::TryRecvError::Closed) => {
                return Err(NodeFailure::Internal(
                    "worker merge request channel closed".to_string(),
                ));
            }
        };
        let source_worker_id = request.source_worker_id;
        let source_state = request.state_receiver.recv().map_err(|_| {
            NodeFailure::Internal("worker state transfer channel closed".to_string())
        })?;
        stage.merge_box(state, source_state)?;
        let _ = event_sender.send(WorkerEvent::MergeCompleted {
            worker_id,
            node_index,
            source_worker_id,
        });
    }
}

fn run_weighted_branch_assignment<E>(
    worker_id: usize,
    _worker_name: &str,
    mut assignment: WeightedBranchAssignment,
    event_sender: &channel::Sender<WorkerEvent<E>>,
) where
    E: Debug + Display + Send + 'static,
{
    let node_index = assignment.node_index;
    affinity::apply(None);
    let _pipeline = budget::enter_pipeline(&assignment.abort);
    let _ = event_sender.send(WorkerEvent::Started { worker_id });
    let mut last_controller_sample =
        Instant::now() - assignment.sample_interval - Duration::from_micros(1);

    loop {
        if assignment.abort.load(Ordering::Acquire) {
            break;
        }
        if assignment.retire.take_request().is_some() {
            break;
        }
        let wait_started = Instant::now();
        match assignment.input.recv_poll(assignment.poll_interval) {
            RecvPoll::Item(message) => {
                assignment.stats.wait_nanos.fetch_add(
                    duration_nanos_u64(wait_started.elapsed()),
                    Ordering::Relaxed,
                );
                assignment
                    .input_stats
                    .drain();

                let now = Instant::now();
                let elapsed = now.duration_since(last_controller_sample);
                if !assignment.controller.arms_ready() || elapsed >= assignment.sample_interval {
                    last_controller_sample = now;
                    assignment.controller.sample_arms(
                        elapsed.as_secs_f64().max(0.000_001),
                        &assignment.left_output_stats.shared,
                        &assignment.right_output_stats.shared,
                        assignment.left_queue_len.load(Ordering::Relaxed),
                        assignment.right_queue_len.load(Ordering::Relaxed),
                    );
                }

                let route_left = assignment.controller.choose_route(
                    assignment.left_queue_len.load(Ordering::Relaxed),
                    assignment.right_queue_len.load(Ordering::Relaxed),
                );
                let (output, output_stats) = if route_left {
                    (&assignment.left_output, &assignment.left_output_stats)
                } else {
                    (&assignment.right_output, &assignment.right_output_stats)
                };

                let mut message = message;
                let mut finished_epoch = None;
                if let Some(branch) = &assignment.epoch
                    && let Some((tag, src)) = (branch.access.read)(&message) {
                        let (link, out_src) = if route_left {
                            (branch.left_link, branch.left_src)
                        } else {
                            (branch.right_link, branch.right_src)
                        };
                        let seq = epoch::derive_seq(tag.seq, 0, 1, branch.in_producers, src)
                            .unwrap_or(tag.seq);
                        (branch.access.write)(
                            &mut message,
                            Tag {
                                epoch: tag.epoch,
                                seq,
                            },
                            out_src,
                        );
                        branch.rt.add_item(link, tag.epoch);
                        finished_epoch = Some(tag.epoch);
                    }

                let sent = output.send(message);
                if let (Some(branch), Some(epoch)) = (&assignment.epoch, finished_epoch) {
                    branch.rt.finish(branch.input_link, epoch);
                }
                match sent {
                    Ok(()) => {
                        output_stats.arrival();
                        assignment
                            .stats
                            .processed_items
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    Err(_)
                        if !assignment.shutdown.load(Ordering::Acquire)
                            && !assignment.abort.load(Ordering::Acquire) =>
                    {
                        assignment.abort.store(true, Ordering::Release);
                        let _ = assignment.internal_failure.send(InternalFailure::internal(
                            "node output channel closed unexpectedly",
                        ));
                    }
                    Err(_) => {}
                }
            }
            RecvPoll::Timeout => {
                assignment.stats.wait_nanos.fetch_add(
                    duration_nanos_u64(wait_started.elapsed()),
                    Ordering::Relaxed,
                );
                // As in `run_assignment`: the queue is looked at last.
                let over = assignment.input.is_terminated()
                    || (assignment.is_input_stage
                        && assignment.input.ends_when_empty()
                        && assignment.input_stats.input_over(&assignment.shutdown));
                if over && assignment.is_input_stage && let Some(branch) = &assignment.epoch {
                    branch.rt.finish_input();
                }
                if over && !assignment.input.has_queued() {
                    break;
                }
            }
            RecvPoll::Disconnected => {
                assignment.stats.wait_nanos.fetch_add(
                    duration_nanos_u64(wait_started.elapsed()),
                    Ordering::Relaxed,
                );
                if assignment.is_input_stage && let Some(branch) = &assignment.epoch {
                    branch.rt.finish_input();
                }
                break;
            }
        }
    }

    let _ = event_sender.send(WorkerEvent::Parked {
        worker_id,
        node_index,
        returned_state: None,
    });
}

#[allow(clippy::too_many_arguments)]
fn drain_worker_events<E>(
    first: Option<WorkerEvent<E>>,
    receiver: &channel::Receiver<WorkerEvent<E>>,
    stages: &[RuntimeNode<E>],
    workers: &mut [WorkerSlot<E>],
    active_by_node: &mut [Vec<usize>],
    parked: &mut Vec<usize>,
    controls: &mut [NodeControl],
    pending_scale: &mut Option<PendingScale>,
    leaving: &mut Vec<usize>,
    shutdown: &Arc<AtomicBool>,
    abort: &Arc<AtomicBool>,
    internal_failures: &channel::Receiver<InternalFailure>,
    stored_failure: &mut Option<PipefitterError<E>>,
    returned_states: &mut Vec<BoxedAny>,
) where
    E: Debug + Display + Send + 'static,
{
    let mut first = first;
    while let Some(event) = first.take().or_else(|| receiver.try_recv().ok()) {
        match event {
            WorkerEvent::Started { worker_id, .. } => {
                if matches!(
                    pending_scale,
                    Some(PendingScale::Add {
                        worker_id: pending_worker,
                        ..
                    }) if *pending_worker == worker_id
                )
                    && let Some(PendingScale::Add { node_index, .. }) = pending_scale.take() {
                        record_node_operation(controls, node_index, ScaleDirection::Add);
                        mark_node_settling(controls, node_index);
                    }
            }
            WorkerEvent::Parked {
                worker_id,
                node_index,
                returned_state,
            } => {
                remove_worker_from_node(active_by_node, node_index, worker_id);
                // What the worker measured since the last collection.
                let left = take_worker_sample(
                    &workers[worker_id].stats,
                    &mut controls[node_index].times,
                );
                controls[node_index].processed_count = controls[node_index]
                    .processed_count
                    .saturating_add(left.processed_items);
                // The profile gets it at the next sample, or when the
                // supervisor ends: a node that does all its work inside
                // one sample is otherwise not in the profile at all.
                let kept = &mut controls[node_index].left_for_profile;
                // As a sample counts it: the wait for room downstream is not
                // part of the time an item takes.
                kept.0 += left.process_nanos as f64;
                kept.1 += left.processed_items;
                kept.2 += left.cpu_nanos;
                kept.3 += left.cpu_items;
                workers[worker_id].key_slot = None;
                workers[worker_id].active_node = None;
                workers[worker_id].retire = None;
                workers[worker_id].merge_pending = None;
                workers[worker_id].merge_sender = None;
                parked.push(worker_id);
                if let Some(state) = returned_state {
                    returned_states.push(state);
                }

                if let Some(position) = leaving.iter().position(|id| *id == worker_id) {
                    leaving.swap_remove(position);
                    record_node_operation(controls, node_index, ScaleDirection::Remove);
                    mark_node_settling(controls, node_index);
                }

                match pending_scale {
                    Some(PendingScale::Remove {
                        worker_id: pending_worker,
                        ..
                    }) if *pending_worker == worker_id => {
                        if let Some(PendingScale::Remove { node_index, .. }) = pending_scale.take()
                        {
                            record_node_operation(controls, node_index, ScaleDirection::Remove);
                            mark_node_settling(controls, node_index);
                        }
                    }
                    Some(PendingScale::MergeDown {
                        source_worker_id,
                        target_worker_id,
                        node_index,
                        state_receiver,
                        waiting_for_target,
                        ..
                    }) if *source_worker_id == worker_id && !*waiting_for_target => {
                        let Some(receiver) = state_receiver.take() else {
                            abort.store(true, Ordering::Release);
                            stored_failure.get_or_insert(PipefitterError::Internal {
                                worker: "pipe-supervisor".to_string(),
                                message: "missing merge state receiver".to_string(),
                            });
                            continue;
                        };
                        // Once shutdown is under way the target may leave
                        // before it sees a merge request, or be gone already.
                        // The state is then finished here: kept with the
                        // returned states where states are returned, cleaned
                        // up otherwise.
                        if shutdown.load(Ordering::Acquire)
                            || workers[*target_worker_id].merge_sender.is_none()
                        {
                            // A worker that retired sent its state before
                            // it reported in. One that left because of the
                            // shutdown instead has dealt with its own state,
                            // and its end of the channel is gone.
                            if let Ok(state) = receiver.recv() {
                                let stage = &stages[*node_index];
                                if stage.return_state_on_exit {
                                    returned_states.push(state);
                                } else if let Some(stage_impl) = stage.stage.as_ref()
                                    && let Err(failure) = stage_impl.cleanup_box(state) {
                                        abort.store(true, Ordering::Release);
                                        stored_failure.get_or_insert(node_failure_to_pipefitter_error(
                                            "pipe-supervisor",
                                            failure,
                                        ));
                                    }
                            }
                            *pending_scale = None;
                            continue;
                        }
                        let Some(sender) = workers[*target_worker_id].merge_sender.as_ref() else {
                            abort.store(true, Ordering::Release);
                            stored_failure.get_or_insert(PipefitterError::Internal {
                                worker: "pipe-supervisor".to_string(),
                                message: "merge target worker is not active".to_string(),
                            });
                            continue;
                        };
                        if sender
                            .send(MergeRequest {
                                source_worker_id: worker_id,
                                state_receiver: receiver,
                            })
                            .is_err()
                        {
                            abort.store(true, Ordering::Release);
                            stored_failure.get_or_insert(PipefitterError::Internal {
                                worker: "pipe-supervisor".to_string(),
                                message: "merge target request channel closed".to_string(),
                            });
                            continue;
                        }
                        if let Some(flag) = workers[*target_worker_id].merge_pending.as_ref() {
                            flag.store(true, Ordering::Release);
                            *waiting_for_target = true;
                            controls[*node_index].scaling_state = NodeScalingState::Merging;
                        } else {
                            abort.store(true, Ordering::Release);
                            stored_failure.get_or_insert(PipefitterError::Internal {
                                worker: "pipe-supervisor".to_string(),
                                message: "merge target pending flag is unavailable".to_string(),
                            });
                        }
                    }
                    _ => {}
                }
            }
            WorkerEvent::MergeCompleted {
                worker_id,
                node_index,
                source_worker_id,
            } => {
                if matches!(
                    pending_scale,
                    Some(PendingScale::MergeDown {
                        source_worker_id: pending_source,
                        target_worker_id,
                        waiting_for_target,
                        ..
                    }) if *pending_source == source_worker_id
                        && *target_worker_id == worker_id
                        && *waiting_for_target
                ) {
                    let _ = pending_scale.take();
                    record_node_operation(controls, node_index, ScaleDirection::Merge);
                    mark_node_settling(controls, node_index);
                }
            }
            WorkerEvent::Failed {
                worker_id,
                node_index,
                worker,
                failure,
            } => {
                remove_worker_from_node(active_by_node, node_index, worker_id);
                workers[worker_id].active_node = None;
                workers[worker_id].retire = None;
                workers[worker_id].merge_pending = None;
                workers[worker_id].merge_sender = None;
                if !parked.contains(&worker_id) {
                    parked.push(worker_id);
                }
                leaving.retain(|id| *id != worker_id);
                if pending_scale_involves_worker(pending_scale.as_ref(), worker_id) {
                    *pending_scale = None;
                }
                let node = stages
                    .get(node_index)
                    .map(|stage| stage.name.as_str())
                    .unwrap_or("unknown");
                // What stopped the pipeline is reported before it stops, so
                // it is here already, and this failure may only follow from
                // it. The first one is kept.
                drain_internal_failures(internal_failures, abort, stored_failure);
                if stored_failure.is_none() {
                    // Workers are pooled and named by number; the node's name
                    // goes in front so the error says which node failed.
                    let worker = format!("{node}/{worker}");
                    *stored_failure =
                        Some(node_failure_to_pipefitter_error_for(node, worker, failure));
                }
                abort.store(true, Ordering::Release);
            }
            WorkerEvent::Stopped => {}
        }
    }
}

/// Puts the workers that are not in an item first. `working` may answer
/// differently each time it is asked, as the workers go on meanwhile, and a
/// sort panics on that: it is asked once for each.
fn idle_first(workers: &mut [usize], working: impl Fn(usize) -> bool) {
    workers.sort_by_cached_key(|&id| working(id));
}

/// Whether an item that has taken `in_item` nanoseconds so far is far beyond
/// what the node's items take.
fn is_long_item(in_item: u64, service_nanos: f64) -> bool {
    const LEAST: f64 = 50e6;
    in_item as f64 > (service_nanos * 4.0).max(LEAST)
}

/// Moves one worker that is not in a long item to the end of those that are
/// to leave in order. Left with only workers in long items, a node would let
/// its other items wait for as long as those take.
fn keep_one_free(workers: &mut Vec<usize>, in_long_item: impl Fn(usize) -> bool) {
    if let Some(free) = workers.iter().rposition(|&id| !in_long_item(id)) {
        let id = workers.remove(free);
        workers.push(id);
    }
}

/// A worker asked to leave does so between two items. One that is held up in
/// its item (waiting for a lock, a connection, a slow reply) can take any
/// length of time over it while others of its node finish one item after
/// another, and where those others keep taking the very thing it waits for
/// it may never get there. Which worker leaves does not matter, so a request
/// that sat through a whole sample in which its worker finished nothing goes
/// to one that is finishing items.
///
/// Those are also the ones that get the node's work done, and the others may
/// be held up for good reason (long items). So the node keeps at least half
/// as many finishing workers as it has had in a sample since the requests
/// were made (`finishing_most`, by node): where the ones that leave are
/// replaced from among the held up this goes on every sample, and where they
/// are not it stops. Not for keyed nodes and nodes that merge
/// state: there a particular worker's state is on its way to another.
fn hand_on_retirements<E>(
    active_by_node: &[Vec<usize>],
    stages: &[RuntimeNode<E>],
    links: &[Link],
    workers: &[WorkerSlot<E>],
    leaving: &mut [usize],
    finishing_most: &mut [usize],
) where
    E: Debug + Display + Send + 'static,
{
    if leaving.is_empty() {
        finishing_most.fill(0);
        return;
    }
    let finished_none =
        |id: usize| workers[id].stats.last_sample_items.load(Ordering::Relaxed) == 0;
    for (node_index, active) in active_by_node.iter().enumerate() {
        if links[stages[node_index].input_link].router.is_some()
            || node_has_merge_state(&stages[node_index])
        {
            continue;
        }
        let asked = |id: &usize| leaving.contains(id);
        let held_up: Vec<usize> =
            active.iter().copied().filter(|id| asked(id) && finished_none(*id)).collect();
        if held_up.is_empty() {
            finishing_most[node_index] = 0;
            continue;
        }
        let finishing: Vec<usize> =
            active.iter().copied().filter(|id| !asked(id) && !finished_none(*id)).collect();
        let most = &mut finishing_most[node_index];
        *most = (*most).max(finishing.len());
        let spare = finishing.len().saturating_sub(most.div_ceil(2));
        for (from, to) in held_up.into_iter().zip(finishing).take(spare) {
            let (Some(from_retire), Some(to_retire)) =
                (workers[from].retire.as_ref(), workers[to].retire.as_ref())
            else {
                continue;
            };
            if !from_retire.withdraw() {
                continue;
            }
            to_retire.request_cleanup();
            if let Some(entry) = leaving.iter_mut().find(|id| **id == from) {
                *entry = to;
            }
        }
    }
}

fn mark_node_settling(controls: &mut [NodeControl], node_index: usize) {
    controls[node_index].settling = true;
    controls[node_index].settle_samples = 0;
    controls[node_index].settle_observed_work = false;
    controls[node_index].scaling_state = NodeScalingState::Settling;
}

fn pending_scale_involves_worker(pending: Option<&PendingScale>, worker_id: usize) -> bool {
    match pending {
        Some(PendingScale::Add {
            worker_id: pending, ..
        })
        | Some(PendingScale::Remove {
            worker_id: pending, ..
        }) => *pending == worker_id,
        Some(PendingScale::MergeDown {
            source_worker_id,
            target_worker_id,
            ..
        }) => *source_worker_id == worker_id || *target_worker_id == worker_id,
        None => false,
    }
}

fn remove_worker_from_node(
    active_by_node: &mut [Vec<usize>],
    node_index: usize,
    worker_id: usize,
) {
    if let Some(position) = active_by_node[node_index]
        .iter()
        .position(|id| *id == worker_id)
    {
        active_by_node[node_index].swap_remove(position);
    }
}

fn record_node_operation(
    controls: &mut [NodeControl],
    node_index: usize,
    direction: ScaleDirection,
) {
    controls[node_index].last_operation = Some((direction, Instant::now()));
}

const RATE_EWMA_ALPHA: f64 = 0.35;
const SERVICE_EWMA_ALPHA: f64 = 0.30;
const STABLE_RATE_RATIO: f64 = 0.12;
const FAST_RATE_RATIO: f64 = 0.45;
const RUNAWAY_RATE_RATIO: f64 = 0.85;
const SETTLE_SAMPLES: u32 = 2;
/// Share of the occupied-time sums kept when every worker of the node has
/// finished an item, or from one sample to the next if they finish more.
const OCCUPIED_KEEP: f64 = 0.7;
/// Share of their time a node's workers spend in items when the node has no
/// worker to spare.
const WORKING_ALL_THE_TIME: f64 = 0.8;
/// Share of its bound a link holds when it counts as full. Between a worker
/// taking an item and the waiting sender filling its place the link is short
/// of one, so a sample seldom finds it at the bound itself.
const FULL_LINK: f64 = 0.75;
const SETTLE_IDLE_SAMPLES: u32 = 20;
const DEFAULT_BACKLOG_DRAIN_SECS: f64 = 1.0;
/// How long a node without thread settings must have more workers than are
/// wanted for it before anchor scaling takes one away. As the default of
/// `NodeScalePolicy::scale_down_after`.
const SUPPORT_SCALE_DOWN_AFTER: Duration = Duration::from_millis(500);

fn sample_links(links: &[Link], elapsed: Duration, controls: &mut [LinkControl]) {
    let seconds = elapsed.as_secs_f64().max(0.000_001);
    for (index, link) in links.iter().enumerate() {
        let arrivals = link.stats.arrivals();
        let drains = link.stats.drains();
        let delta_arrivals = arrivals.saturating_sub(controls[index].last_arrivals);
        let delta_drains = drains.saturating_sub(controls[index].last_drains);
        // A flowline does not say how much it holds; the counters do, but for
        // the items a thread has taken and not counted yet.
        let len = link
            .queue_len()
            .unwrap_or_else(|| arrivals.saturating_sub(drains) as usize);
        let previous_len = controls[index].len;
        let arrival_rate = delta_arrivals as f64 / seconds;
        let drain_rate = delta_drains as f64 / seconds;
        let net_rate = arrival_rate - drain_rate;

        controls[index].last_arrivals = arrivals;
        controls[index].last_drains = drains;
        controls[index].delta_arrivals = delta_arrivals;
        controls[index].previous_len = previous_len;
        controls[index].len = len;
        // The first sample with an arrival counts in full, from then on a
        // rate of zero is a rate like any other.
        let known = controls[index].known;
        controls[index].known = arrivals > 0;
        let smooth = |previous: f64, sample: f64, alpha: f64| {
            ewma(known.then_some(previous), sample, alpha)
        };
        controls[index].arrival_rate =
            smooth(controls[index].arrival_rate, arrival_rate, RATE_EWMA_ALPHA);
        controls[index].drain_rate =
            smooth(controls[index].drain_rate, drain_rate, RATE_EWMA_ALPHA);
        controls[index].net_rate = smooth(controls[index].net_rate, net_rate, RATE_EWMA_ALPHA);
        controls[index].smoothed_len = smooth(controls[index].smoothed_len, len as f64, 0.25);
        controls[index].fill = smooth(controls[index].fill, link.fill(len), 0.25);
        controls[index].trend = classify_queue_trend(
            len,
            previous_len,
            controls[index].arrival_rate,
            controls[index].drain_rate,
            controls[index].net_rate,
        );
    }
}

/// The next value of a smoothed figure; `None` when there is none yet.
fn ewma(previous: Option<f64>, sample: f64, alpha: f64) -> f64 {
    match previous {
        Some(previous) => (previous * (1.0 - alpha)) + (sample * alpha),
        None => sample,
    }
}

fn classify_queue_trend(
    len: usize,
    previous_len: usize,
    arrival_rate: f64,
    drain_rate: f64,
    net_rate: f64,
) -> QueueTrend {
    let total_rate = arrival_rate + drain_rate;
    if len == 0 && total_rate < 0.01 {
        return QueueTrend::Starved;
    }
    if len == 0 && previous_len == 0 {
        return QueueTrend::Stable;
    }

    let basis = arrival_rate.max(drain_rate).max(1.0);
    let ratio = net_rate / basis;
    let length_delta = len as isize - previous_len as isize;

    if ratio <= -FAST_RATE_RATIO {
        QueueTrend::FastDraining
    } else if ratio <= -STABLE_RATE_RATIO {
        QueueTrend::Draining
    } else if ratio >= RUNAWAY_RATE_RATIO && length_delta > 0 {
        QueueTrend::Runaway
    } else if ratio >= FAST_RATE_RATIO {
        QueueTrend::FastGrowing
    } else if ratio >= STABLE_RATE_RATIO || length_delta > 2 {
        QueueTrend::Growing
    } else {
        QueueTrend::Stable
    }
}

fn effective_backlog_len(link: &LinkControl) -> f64 {
    if link.len == 0 {
        return 0.0;
    }
    let smoothed = if link.smoothed_len.is_finite() && link.smoothed_len > 0.0 {
        link.smoothed_len.ceil()
    } else {
        0.0
    };
    link.len.max(smoothed as usize) as f64
}

fn collect_node_samples<E>(
    workers: &[WorkerSlot<E>],
    active_by_node: &[Vec<usize>],
    links: &[LinkControl],
    nodes: &[RuntimeNode<E>],
    controls: &mut [NodeControl],
    sample_elapsed: Duration,
) where
    E: Debug + Display + Send + 'static,
{
    let now = Instant::now();
    let window = duration_nanos_u64(sample_elapsed);
    for (node_index, worker_ids) in active_by_node.iter().enumerate() {
        let mut sample = NodeSample::default();
        controls[node_index].off_cpu_samples.clear();
        for worker_id in worker_ids {
            let stats = &workers[*worker_id].stats;
            if let Some(off) = cputime::OffCpu::unpack(stats.off_cpu_sample.swap(0, Ordering::Relaxed)) {
                controls[node_index].off_cpu_samples.push(off);
            }
            let taken = take_worker_sample(stats, &mut controls[node_index].times);
            sample.process_nanos += taken.process_nanos;
            sample.wait_nanos += taken.wait_nanos;
            sample.blocked_nanos += taken.blocked_nanos;
            sample.cpu_nanos += taken.cpu_nanos;
            sample.cpu_items += taken.cpu_items;
            sample.processed_items += taken.processed_items;
            // A worker inside an item was occupied for all of the sample
            // that it did not wait. One that waits now, for input or for
            // room, has not said how long it has: the time of the items it
            // finished is what counts.
            let working = stats.phase.load(Ordering::Relaxed) == PHASE_WORKING;
            let held_up = working && stats.blocked_now.load(Ordering::Relaxed) != 0;
            // Time held up in an item is told when the item ends. What earlier
            // samples have left out of it is not taken off again; what they
            // counted is, so this can come out below zero.
            let left_out = stats.held_up_nanos.load(Ordering::Relaxed);
            let blocked = taken.blocked_nanos.saturating_sub(left_out);
            let worked = taken.process_nanos.min(window);
            let occupied = if working && !held_up {
                window.saturating_sub(taken.wait_nanos).max(worked)
            } else {
                worked.saturating_add(blocked).min(window)
            };
            sample.occupied_nanos += occupied as f64 - blocked as f64;
            let same_item = taken.processed_items == 0;
            let mut left_out = if same_item { left_out.saturating_sub(taken.blocked_nanos) } else { 0 };
            if held_up {
                left_out += window - occupied;
            }
            stats.held_up_nanos.store(left_out, Ordering::Relaxed);
            let in_item = if same_item { stats.in_item_nanos.load(Ordering::Relaxed) } else { 0 };
            let in_item = match (working, held_up) {
                (true, false) => in_item + window,
                (true, true) => in_item,
                (false, _) => 0,
            };
            stats.in_item_nanos.store(in_item, Ordering::Relaxed);
            stats.last_sample_items.store(taken.processed_items, Ordering::Relaxed);
            stats.collections.fetch_add(1, Ordering::Relaxed);
        }

        let control = &mut controls[node_index];
        let share = sample.occupied_nanos / (window.max(1) as f64 * worker_ids.len().max(1) as f64);
        control.working_share = control.working_share * 0.75 + share * 0.25;
        control.last_sample_processed = sample.processed_items;
        control.last_sample_cpu_nanos = sample.cpu_nanos;
        control.last_sample_cpu_items = sample.cpu_items;
        control.last_sample_process_nanos = sample.process_nanos;
        control.last_sample_occupied_nanos = 0.0;
        control.last_sample_occupied_items = 0;
        control.last_sample_settling = control.settling;
        if !control.settling {
            control.last_sample_occupied_nanos = sample.occupied_nanos;
            control.last_sample_occupied_items = sample.processed_items;
            control.occupied_pending += sample.occupied_nanos;
            if sample.processed_items > 0 {
                // One round of the node's workers fades the sums once, over
                // as many samples as that takes.
                let rounds = sample.processed_items as f64 / worker_ids.len().max(1) as f64;
                let keep = OCCUPIED_KEEP.powf(rounds.min(1.0));
                control.occupied_nanos =
                    control.occupied_nanos * keep + std::mem::take(&mut control.occupied_pending);
                control.occupied_items =
                    control.occupied_items * keep + sample.processed_items as f64;
            }
            if control.occupied_items >= 1.0 && control.occupied_nanos > 0.0 {
                control.occupied_service_secs =
                    control.occupied_nanos / control.occupied_items / 1e9;
            }
        }
        control.processed_count = control
            .processed_count
            .saturating_add(sample.processed_items);

        // A worker held up by a full output link is still occupied, so that
        // time counts as busy; it is only kept out of the service time.
        let occupied_nanos = sample.process_nanos.saturating_add(sample.blocked_nanos);
        let total_nanos = occupied_nanos.saturating_add(sample.wait_nanos);
        if total_nanos > 0 {
            control.busy_ratio = occupied_nanos as f64 / total_nanos as f64;
        }

        if sample.processed_items > 0 && sample.process_nanos > 0 {
            let service_time = sample.process_nanos as f64 / sample.processed_items as f64;
            control.service_time_ewma =
                ewma((control.service_time_ewma > 0.0).then_some(control.service_time_ewma), service_time, SERVICE_EWMA_ALPHA);
            control.per_worker_throughput = 1_000_000_000.0 / control.service_time_ewma.max(1.0);
        }

        if control.settling {
            control.settle_samples = control.settle_samples.saturating_add(1);
            control.settle_observed_work |= sample.processed_items > 0;
            // A node that has had nothing to do since the change counts as
            // settled after a while, or it could never give workers back.
            if control.settle_samples >= SETTLE_SAMPLES
                && (control.settle_observed_work || control.settle_samples >= SETTLE_IDLE_SAMPLES)
            {
                control.settling = false;
                control.scaling_state = NodeScalingState::Eligible;
            }
        }

        if let ResolvedThreadPolicy::Scalable(policy) = control.thread_policy {
            let throughput = control.per_worker_throughput;
            let input = &links[nodes[node_index].input_link];
            control.backlog_seconds = if throughput > 0.0 {
                effective_backlog_len(input) / throughput
            } else {
                0.0
            };
            let underutilized = control.backlog_seconds <= policy.low_queue_seconds
                && control.busy_ratio < policy.underutilized_busy_ratio;
            if underutilized {
                control.scale_down_eligible_since.get_or_insert(now);
            } else {
                control.scale_down_eligible_since = None;
            }
        }
    }
}

fn update_desired_workers<E>(
    links: &[LinkControl],
    active_by_node: &[Vec<usize>],
    nodes: &[RuntimeNode<E>],
    controls: &mut [NodeControl],
) where
    E: Debug + Display + Send + 'static,
{
    let now = Instant::now();
    for node_index in 0..controls.len() {
        if controls[node_index].is_external {
            controls[node_index].desired_workers = 0;
            continue;
        }
        if controls[node_index].is_weighted_branch {
            controls[node_index].desired_workers = 1;
            continue;
        }

        let active = active_by_node[node_index].len().max(1);
        let input = &links[nodes[node_index].input_link];
        let throughput = controls[node_index].per_worker_throughput;
        let (_, most) = controls[node_index].worker_limits();
        // The node cannot keep up, and not because its own output holds it
        // up: its workers work nearly all the time. How far it falls short
        // is not known, so one more at a time.
        let falls_behind =
            input.is_full() && controls[node_index].working_share >= WORKING_ALL_THE_TIME;

        let desired = match controls[node_index].thread_policy {
            ResolvedThreadPolicy::Fixed(count) => count,
            ResolvedThreadPolicy::Scalable(policy) => {
                if throughput > 0.0 {
                    let backlog_len = effective_backlog_len(input);
                    controls[node_index].backlog_seconds = backlog_len / throughput;
                    let workers_for_arrivals =
                        (input.arrival_rate / throughput).ceil().max(1.0) as usize;
                    let workers_for_backlog = (backlog_len
                        / (policy.target_queue_seconds * throughput))
                        .ceil()
                        .max(1.0) as usize;
                    workers_for_arrivals
                        .max(workers_for_backlog)
                        .clamp(1, most)
                } else if input.trend.is_growing() {
                    active.saturating_add(1).clamp(1, most)
                } else {
                    active.max(1)
                }
            }
            ResolvedThreadPolicy::ImplicitSupport => {
                if throughput > 0.0 {
                    let mut required_rate = input.arrival_rate.max(0.0);
                    // The backlog counts also while it does not grow: with
                    // the workers for the arrivals alone it would stay, and
                    // a worker added when it grew would be taken away again.
                    // But not where the workers have time to spare beside a
                    // backlog: they wait for room behind them, and more of
                    // them would wait there too. That a full link grows says
                    // nothing: it does by one item each time one was taken.
                    if controls[node_index].working_share >= WORKING_ALL_THE_TIME
                        || (input.trend.is_growing() && !input.is_full())
                    {
                        required_rate +=
                            effective_backlog_len(input) / DEFAULT_BACKLOG_DRAIN_SECS;
                    }
                    if input.trend.is_growing() {
                        required_rate += input.net_rate.max(0.0);
                    }
                    (required_rate / throughput).ceil().max(1.0) as usize
                } else if input.trend.is_growing() {
                    active.saturating_add(1)
                } else {
                    active
                }
                .max(1)
            }
        };
        let desired = if falls_behind {
            desired.max(active.saturating_add(1).min(most))
        } else {
            desired
        };
        controls[node_index].desired_workers = desired;
        if active > desired {
            controls[node_index].over_desired_since.get_or_insert(now);
        } else {
            controls[node_index].over_desired_since = None;
        }
    }
}

enum ScaleOperation {
    Add {
        node_index: usize,
    },
    /// Flow scaling: several workers at once, without waiting for each to
    /// report that it started.
    AddMany {
        node_index: usize,
        count: usize,
    },
    /// Flow scaling: several workers at once from a node far above its
    /// target, to make room under the thread cap for a node below its own.
    RemoveMany {
        node_index: usize,
        count: usize,
    },
    Remove {
        node_index: usize,
    },
}

fn choose_scale_operation<E>(
    links: &[LinkControl],
    active_by_node: &[Vec<usize>],
    controls: &mut [NodeControl],
    nodes: &[RuntimeNode<E>],
    output_link: usize,
    global_worker_cap: usize,
) -> Option<ScaleOperation>
where
    E: Debug + Display + Send + 'static,
{
    if let Some(operation) = choose_scalable_scale_up(
        links,
        active_by_node,
        controls,
        nodes,
        output_link,
        global_worker_cap,
    ) {
        return Some(operation);
    }

    if let Some(operation) = choose_support_operation(
        links,
        active_by_node,
        controls,
        nodes,
        output_link,
        global_worker_cap,
    ) {
        return Some(operation);
    }

    if let Some(operation) = choose_anchor_pressure_operation(
        links,
        active_by_node,
        controls,
        nodes,
        output_link,
        global_worker_cap,
    ) {
        return Some(operation);
    }

    choose_scale_down_operation(links, active_by_node, controls, nodes, output_link)
}

/// Threads per core allowed by default under flow scaling.
const FLOW_THREADS_PER_CORE: usize = 16;
/// Processor time flow scaling may plan for, per core. Measured at 1.2: 1%
/// more throughput for 14% more worker-seconds.
const FLOW_CPU_BUDGET_PER_CORE: f64 = 1.0;
/// How busy flow scaling aims to keep workers when processors are not the
/// limit. Lower buys latency with workers: on a paced load with a threefold
/// step, 0.5 held the 99th percentile at 0.3 ms for 18% more worker-seconds
/// than 0.7, which let it reach 3 to 8 ms.
const FLOW_TARGET_UTILIZATION: f64 = 0.7;
/// Flow scaling never gives a second worker to a node faster than this. Zero:
/// in measurement even nodes of a quarter microsecond per item gained from a
/// second worker (a four-node chain of them ran 8% faster at two workers
/// each), and the processor budget already keeps their counts low.
const FLOW_MIN_SCALE_SERVICE: Duration = Duration::ZERO;
/// How long a node's workers are in their first items, on average, before
/// flow scaling adds to them without knowing how long an item takes. A cold
/// first item (a connection, a model to load) is often over by then.
const UNMEASURED_AFTER: Duration = Duration::from_millis(250);
/// Most workers flow scaling adds to one node in one tick.
const FLOW_MAX_ADD: usize = 32;
const FLOW_SCALE_DOWN_AFTER: Duration = Duration::from_millis(500);
/// Flow scaling sizes a node to work its queue off in this long. It is kept
/// shorter than the scale-down hold so that a node finishing a backlog is not
/// slowed down for the last of it.
const FLOW_DRAIN_SECS: f64 = 0.25;
/// With at least this many outputs waiting to be read, and they at least
/// half of all that is queued, the consumer is what limits the pipeline.
/// A pipeline allowed to hold fewer items than this never reaches it, and a
/// slow consumer there reads as a sender held back. A smaller count has not
/// been measured: beside other work a reader that is briefly off the
/// processors leaves a few outputs waiting, and must not read as the limit.
const FLOW_CONSUMER_BOUND_LEAST: usize = 8;
/// A send that takes less than this was not held back.
const SOURCE_HELD_LEAST: Duration = Duration::from_micros(20);

/// Flow scaling: measures, plans the whole graph and stores each node's
/// target in `desired_workers`.
#[allow(clippy::too_many_arguments)]
fn update_flow_targets(
    topology: &flow::Topology,
    state: &mut flow::State,
    links: &[LinkControl],
    active_by_node: &[Vec<usize>],
    controls: &mut [NodeControl],
    cpu_budget: f64,
    thread_cap: usize,
    now: Instant,
    memory_gate: Option<&resources::MemoryGate>,
    sample_elapsed: Duration,
    fair_share: bool,
    source_held_nanos: u64,
    spare: bool,
) {
    for (node, control) in controls.iter().enumerate() {
        state.observe_node(
            node,
            flow::NodeSampleInput {
                workers: active_by_node[node].len(),
                items: control.last_sample_processed,
                cpu_nanos: control.last_sample_cpu_nanos,
                cpu_items: control.last_sample_cpu_items,
                busy_secs: control.last_sample_occupied_nanos / 1e9,
                settling: control.last_sample_settling,
            },
            now,
        );
        state.observe_off_cpu(node, &control.off_cpu_samples, spare);
    }
    let mut outgrown = vec![false; links.len()];
    for (link, control) in links.iter().enumerate() {
        // What an external node or the source sends cannot be set against
        // items, and those links are planned from what arrives.
        let producers = topology.producers(link);
        let external = producers.iter().filter(|&&node| controls[node].is_external).count();
        if external == producers.len() {
            continue;
        }
        let produced_from: u64 = producers
            .iter()
            .filter(|&&node| !controls[node].is_external)
            .map(|&node| controls[node].last_sample_processed)
            .sum();
        if external > 0 {
            // The plan needs to know how much the nodes among the producers
            // send for each item, a filter's one in a hundred say. What the
            // external one sends is counted to them. What arrives while they
            // finish nothing is its doing alone.
            if produced_from > 0 {
                state.observe_link(link, control.delta_arrivals, produced_from);
            }
            continue;
        }
        state.observe_link(link, control.delta_arrivals, produced_from);
        let workers = producers.iter().map(|&node| active_by_node[node].len()).sum();
        outgrown[link] = state.outgrown(link, workers);
    }
    // Beside other work the pipeline's threads get only their share of the
    // cores. Unless told to keep to that share, the budget grows while more
    // threads are found to bring more.
    let cpu_budget = if fair_share {
        cpu_budget
    } else {
        let mut sample = flow::MachineSample {
            cores: cpu_budget / FLOW_CPU_BUDGET_PER_CORE,
            elapsed_secs: sample_elapsed.as_secs_f64(),
            ..Default::default()
        };
        for (node, control) in controls.iter().enumerate() {
            if control.is_external {
                continue;
            }
            let items = control.last_sample_processed as f64;
            let cpu = items * state.measured_cpu_secs(node);
            if cpu <= 0.0 {
                continue;
            }
            if state.is_waiting(node) {
                sample.waiting_cpu_secs += cpu;
            } else {
                sample.cpu_secs += cpu;
                sample.work_secs += control.last_sample_process_nanos as f64 / 1e9;
            }
        }
        cpu_budget * state.observe_machine(sample, now)
    };

    let limits: Vec<flow::NodeLimits> = controls
        .iter()
        .enumerate()
        .map(|(node, control)| {
            let (min, max) = if control.is_weighted_branch {
                (1, 1)
            } else {
                match control.thread_policy {
                    ResolvedThreadPolicy::Fixed(count) => (count, count),
                    ResolvedThreadPolicy::Scalable(policy) => (1, policy.max_threads),
                    ResolvedThreadPolicy::ImplicitSupport => (1, thread_cap),
                }
            };
            // Limits set through `PipefitterControl` replace the node's own.
            #[cfg(feature = "control")]
            let (min, max) = match control.limit_override {
                Some((low, high)) if !control.is_weighted_branch => (low, high.min(thread_cap)),
                _ => (min, max),
            };
            let max = match state.ceiling(node) {
                Some(ceiling) => max.min(ceiling.max(min)),
                None => max,
            };
            // A budget is one more limit: no more workers than it has room
            // for, and none while the node is held up on it.
            let max = match memory_gate {
                Some(gate) => {
                    let active = active_by_node[node].len();
                    let within = match gate.limit(node) {
                        Some(limit) => limit,
                        None => active.saturating_add(gate.allow(node, thread_cap)),
                    };
                    max.min(within.max(min))
                }
                None => max,
            };
            flow::NodeLimits {
                managed: !control.is_external,
                min,
                max,
            }
        })
        .collect();
    let node_rates: Vec<flow::NodeRates> = controls
        .iter()
        .enumerate()
        .map(|(node, control)| flow::NodeRates {
            service_secs: state.planning_service_secs(node, occupied_service_secs(control)),
            cpu_secs: state.cpu_secs(node, occupied_service_secs(control)),
            active: if state.planning_service_secs(node, occupied_service_secs(control)) > 0.0 {
                active_by_node[node].len()
            } else {
                unmeasured_target(topology, node, links, control, active_by_node[node].len(), cpu_budget)
            },
            drain_secs: match control.thread_policy {
                ResolvedThreadPolicy::Scalable(policy) => policy.low_queue_seconds,
                _ => FLOW_DRAIN_SECS,
            },
        })
        .collect();
    // A sender that was held back would have sent more: what arrived in the
    // time it was not waiting is the rate it offers. Without this a pipeline
    // with a small limit on what it holds plans from its own throughput, and
    // where its workers get less than a processor each (beside other work)
    // each plan is smaller than the last. Not when the outputs are what
    // waits: then the consumer is the limit, and more workers bring nothing.
    let queued: usize = links.iter().map(|link| link.len).sum();
    let output_queued = links[topology.output_link()].len;
    let consumer_bound = output_queued >= FLOW_CONSUMER_BOUND_LEAST && output_queued * 2 >= queued;
    let held_back = if consumer_bound {
        1.0
    } else {
        flow::offered_factor(source_held_nanos as f64 / 1e9, sample_elapsed.as_secs_f64())
    };
    let link_rates: Vec<flow::LinkRates> = links
        .iter()
        .enumerate()
        .map(|(link, control)| flow::LinkRates {
            backlog: effective_backlog_len(control),
            arrival_rate: if topology.producers(link).is_empty() {
                control.arrival_rate.max(0.0) * held_back
            } else {
                control.arrival_rate.max(0.0)
            },
            ratio: state.ratio(link),
            outgrown: outgrown[link],
        })
        .collect();
    let plan = flow::plan(
        topology,
        &limits,
        &node_rates,
        &link_rates,
        &flow::Params {
            cpu_budget,
            thread_cap,
            utilization: FLOW_TARGET_UTILIZATION,
            min_scale_service_secs: FLOW_MIN_SCALE_SERVICE.as_secs_f64(),
        },
    );
    for (node, control) in controls.iter_mut().enumerate() {
        if !control.is_external {
            control.desired_workers = plan.targets[node];
        }
    }
}

/// Items an earlier run's time per item counts as when a seeded node's own
/// first samples are averaged in. Small, so that a busy node's measurements
/// replace a wrong profile within a sample or two.
const SEED_WEIGHT_ITEMS: f64 = 16.0;

/// Starts flow scaling from a profile: puts the profile's measurements where
/// each node's own will go. No worker is started for them: a seeded node
/// still begins at its own starting count, and takes the count planned from
/// the profile in one step as soon as there is work to plan for.
fn seed_flow_state(seed: &profile::Profile, state: &mut flow::State, controls: &mut [NodeControl]) {
    for (node, entry) in seed.nodes.iter().enumerate() {
        // A profile is read from a file, which may hold anything.
        let measured = entry.service_secs > 0.0 && entry.service_secs < 1e9;
        if entry.items == 0 || !measured || controls[node].is_external {
            continue;
        }
        state.seed_node(node, entry.service_secs, entry.cpu_secs, entry.off_cpu_secs);
        let control = &mut controls[node];
        control.occupied_service_secs = entry.service_secs;
        control.occupied_items = SEED_WEIGHT_ITEMS;
        control.occupied_nanos = SEED_WEIGHT_ITEMS * entry.service_secs * 1e9;
    }
    for (link, entry) in seed.links.iter().enumerate() {
        if entry.items > 0 {
            state.seed_ratio(link, entry.outputs_per_input);
        }
    }
}

/// Flow scaling, a node that has not finished an item yet, so that nothing
/// is known of its rate: twice its workers each time they have been in their
/// items for a while and more items wait. No more than the processors the
/// pipeline may use, as the work may be computing, and none against a full
/// output, where the time may be spent waiting for room.
fn unmeasured_target(
    topology: &flow::Topology,
    node: usize,
    links: &[LinkControl],
    control: &NodeControl,
    active: usize,
    cpu_budget: f64,
) -> usize {
    let each_nanos = control.occupied_pending / active.max(1) as f64;
    if each_nanos < UNMEASURED_AFTER.as_nanos() as f64
        || topology.outputs(node).iter().any(|&link| links[link].is_full())
    {
        return active;
    }
    let queued = links[topology.input(node)].len;
    (active * 2).min(active + queued).min(cpu_budget as usize).max(active)
}

/// Seconds a worker of the node is taken up per item, zero while unknown.
fn occupied_service_secs(control: &NodeControl) -> f64 {
    control.occupied_service_secs
}

/// Flow scaling: one step from the current worker counts toward the targets.
fn choose_flow_operation(
    active_by_node: &[Vec<usize>],
    leaving_by_node: &[usize],
    controls: &[NodeControl],
    state: &mut flow::State,
    thread_cap: usize,
    now: Instant,
    draining: bool,
) -> Option<ScaleOperation> {
    // The node furthest above its target, and whether it has been above it
    // long enough to shrink without being asked to make room.
    let mut most_over: Option<(usize, usize, bool)> = None;
    // The same among the nodes that may make room: above their target for
    // long enough, or by a good part of their workers. Two nodes whose
    // targets move by one and back would else hand a worker to and fro.
    let mut most_spare: Option<(usize, usize)> = None;
    for (node, control) in controls.iter().enumerate() {
        // Workers already asked to leave are not surplus again.
        let active = active_by_node[node].len().saturating_sub(leaving_by_node[node]);
        let over = active > control.desired_workers.max(1);
        let hold = match control.thread_policy {
            ResolvedThreadPolicy::Scalable(policy) => policy.scale_down_after,
            _ => FLOW_SCALE_DOWN_AFTER,
        };
        let ripe = state.over_target(node, over, hold, now) || state.shrink_now(node, active);
        if over && node_can_scale(control) {
            let excess = active - control.desired_workers.max(1);
            if most_over.is_none_or(|(_, most, _)| excess > most) {
                most_over = Some((node, excess, ripe));
            }
            let clear = ripe || excess * 5 >= active;
            if clear && most_spare.is_none_or(|(_, most)| excess > most) {
                most_spare = Some((node, excess));
            }
        }
    }

    // The node furthest below its target, relative to that target.
    let mut most_under: Option<(usize, f64)> = None;
    for (node, control) in controls.iter().enumerate() {
        let active = active_by_node[node].len();
        // While a graceful shutdown drains, a node with no workers has
        // finished (its input ended) and cannot be grown.
        if active >= control.desired_workers {
            state.at_target(node);
            continue;
        }
        if !node_can_scale(control)
            || (state.growth_on_hold(node) && !state.trusted(node))
            || (draining && active == 0)
        {
            continue;
        }
        let filled = active as f64 / control.desired_workers as f64;
        if most_under.is_none_or(|(_, least)| filled < least) {
            most_under = Some((node, filled));
        }
    }

    if let Some((node, _)) = most_under {
        let room = thread_cap.saturating_sub(active_worker_count(active_by_node));
        let gap = controls[node].desired_workers - active_by_node[node].len();
        if room == 0 {
            // Make room first, without waiting out the hold: as many as the
            // node below its target is short of and are not leaving already,
            // from the node furthest over.
            let wanted = gap.saturating_sub(leaving_by_node.iter().sum());
            return most_spare
                .filter(|_| wanted > 0)
                .map(|(node_index, excess)| ScaleOperation::RemoveMany {
                    node_index,
                    count: excess.min(wanted),
                });
        }
        // A node still on a profile's figures takes its whole gap: the
        // profile has seen it at that size.
        if state.trusted(node) {
            return Some(ScaleOperation::AddMany {
                node_index: node,
                count: gap.min(room),
            });
        }
        return Some(ScaleOperation::AddMany {
            node_index: node,
            // At most a quadrupling per step, so one bad estimate cannot
            // flood a node with workers.
            count: gap
                .min((active_by_node[node].len() * 3).max(3))
                .min(room)
                .min(FLOW_MAX_ADD),
        });
    }

    match most_over {
        // A suspected ceiling is checked by stepping down, and the check is
        // only as good as it is prompt: the whole step at once.
        Some((node_index, excess, true))
            if state.shrink_now(
                node_index,
                active_by_node[node_index].len().saturating_sub(leaving_by_node[node_index]),
            ) =>
        {
            Some(ScaleOperation::RemoveMany {
                node_index,
                count: excess,
            })
        }
        // One at a time: the next when this one has gone.
        Some((node_index, _, true)) if leaving_by_node[node_index] == 0 => {
            Some(ScaleOperation::Remove {
                node_index,
            })
        }
        _ => None,
    }
}

fn downstream_blocks_scale_up<E>(
    links: &[LinkControl],
    nodes: &[RuntimeNode<E>],
    node_index: usize,
    output_link: usize,
) -> bool
where
    E: Debug + Display + Send + 'static,
{
    links[output_link].trend.is_growing()
        || links[nodes[node_index].output_links[0]].trend.is_growing()
}

fn choose_scalable_scale_up<E>(
    links: &[LinkControl],
    active_by_node: &[Vec<usize>],
    controls: &mut [NodeControl],
    nodes: &[RuntimeNode<E>],
    output_link: usize,
    global_worker_cap: usize,
) -> Option<ScaleOperation>
where
    E: Debug + Display + Send + 'static,
{
    if active_worker_count(active_by_node) >= global_worker_cap {
        return None;
    }

    for node_index in 0..controls.len() {
        let ResolvedThreadPolicy::Scalable(policy) = controls[node_index].thread_policy else {
            continue;
        };
        if !node_can_step(&controls[node_index]) {
            continue;
        }
        if downstream_blocks_scale_up(links, nodes, node_index, output_link) {
            continue;
        }
        let active = active_by_node[node_index].len();
        if active >= controls[node_index].desired_workers
            || active >= controls[node_index].worker_limits().1
        {
            continue;
        }
        let input = &links[nodes[node_index].input_link];
        if controls[node_index].backlog_seconds <= policy.target_queue_seconds
            && !input.trend.is_growing()
            && !input.is_full()
        {
            continue;
        }
        return Some(ScaleOperation::Add {
            node_index,
        });
    }

    None
}

fn choose_support_operation<E>(
    links: &[LinkControl],
    active_by_node: &[Vec<usize>],
    controls: &mut [NodeControl],
    nodes: &[RuntimeNode<E>],
    output_link: usize,
    global_worker_cap: usize,
) -> Option<ScaleOperation>
where
    E: Debug + Display + Send + 'static,
{
    if links[output_link].trend.is_growing() {
        return None;
    }

    for link_index in 0..links.len() {
        if !links[link_index].trend.is_growing() && !links[link_index].is_full() {
            continue;
        }
        for consumer_index in consumer_nodes(nodes, link_index) {
            if !matches!(
                controls[consumer_index].thread_policy,
                ResolvedThreadPolicy::ImplicitSupport
            ) {
                continue;
            }
            if active_by_node[consumer_index].len() < controls[consumer_index].desired_workers
                && node_can_step(&controls[consumer_index])
                && !downstream_blocks_scale_up(links, nodes, consumer_index, output_link)
            {
                return add_or_rebalance_for_node(
                    consumer_index,
                    active_by_node,
                    controls,
                    global_worker_cap,
                );
            }
        }
    }

    None
}

fn choose_anchor_pressure_operation<E>(
    links: &[LinkControl],
    active_by_node: &[Vec<usize>],
    controls: &mut [NodeControl],
    nodes: &[RuntimeNode<E>],
    output_link: usize,
    global_worker_cap: usize,
) -> Option<ScaleOperation>
where
    E: Debug + Display + Send + 'static,
{
    if links[output_link].trend.is_growing() {
        return None;
    }

    for anchor_index in anchor_node_indices(controls).collect::<Vec<_>>() {
        let input_link = nodes[anchor_index].input_link;
        let target_queue = match controls[anchor_index].thread_policy {
            ResolvedThreadPolicy::Scalable(policy) => policy.target_queue_seconds,
            _ => 1.0,
        };
        if controls[anchor_index].busy_ratio <= 0.60
            || !link_underfeeds_node(
                &links[input_link],
                active_by_node[anchor_index].len(),
                controls[anchor_index].backlog_seconds,
                target_queue,
            )
        {
            continue;
        }

        for producer_index in producer_nodes(nodes, input_link) {
            if matches!(
                controls[producer_index].thread_policy,
                ResolvedThreadPolicy::Fixed(_)
            ) {
                continue;
            }
            if links[nodes[producer_index].input_link].trend == QueueTrend::Starved {
                continue;
            }
            if !node_can_step(&controls[producer_index])
                || downstream_blocks_scale_up(links, nodes, producer_index, output_link)
            {
                continue;
            }
            if active_by_node[producer_index].len() < controls[producer_index].desired_workers {
                controls[anchor_index].last_anchor_pressure_reason =
                    Some(AnchorPressureReason::InputUnderfed);
                return add_or_rebalance_for_node(
                    producer_index,
                    active_by_node,
                    controls,
                    global_worker_cap,
                );
            }
        }
    }

    None
}

fn choose_scale_down_operation<E>(
    links: &[LinkControl],
    active_by_node: &[Vec<usize>],
    controls: &mut [NodeControl],
    nodes: &[RuntimeNode<E>],
    output_link: usize,
) -> Option<ScaleOperation>
where
    E: Debug + Display + Send + 'static,
{
    let now = Instant::now();
    for node_index in 0..controls.len() {
        if active_by_node[node_index].len() <= controls[node_index].worker_limits().0
            || !node_can_step(&controls[node_index])
        {
            continue;
        }
        if downstream_blocks_scale_up(links, nodes, node_index, output_link) {
            continue;
        }

        match controls[node_index].thread_policy {
            ResolvedThreadPolicy::Scalable(policy) => {
                let Some(since) = controls[node_index].scale_down_eligible_since else {
                    continue;
                };
                if now.duration_since(since) < policy.scale_down_after {
                    continue;
                }
                if controls[node_index].backlog_seconds > policy.low_queue_seconds {
                    continue;
                }
                return Some(ScaleOperation::Remove {
                    node_index,
                });
            }
            ResolvedThreadPolicy::ImplicitSupport => {
                if active_by_node[node_index].len()
                    <= controls[node_index].desired_workers.max(1)
                {
                    continue;
                }
                if links[nodes[node_index].input_link].trend.is_growing() {
                    continue;
                }
                // Held a while, or a node whose load is just under what some
                // workers can do gains and loses one all the time.
                if controls[node_index]
                    .over_desired_since
                    .is_none_or(|since| now.duration_since(since) < SUPPORT_SCALE_DOWN_AFTER)
                {
                    continue;
                }
                return Some(ScaleOperation::Remove {
                    node_index,
                });
            }
            ResolvedThreadPolicy::Fixed(_) => {}
        }
    }

    None
}

fn link_underfeeds_node(
    link: &LinkControl,
    active_threads: usize,
    backlog_seconds: f64,
    target_queue_seconds: f64,
) -> bool {
    if backlog_seconds > target_queue_seconds {
        return false;
    }
    link.trend == QueueTrend::Starved
        || (link.trend == QueueTrend::FastDraining
            && backlog_seconds <= target_queue_seconds
            && link.len <= active_threads.saturating_mul(2).max(1))
        || (link.trend.is_draining()
            && link.trend != QueueTrend::FastDraining
            && link.len <= active_threads.saturating_mul(2).max(1))
}

fn node_can_scale(control: &NodeControl) -> bool {
    !control.is_external
        && !control.is_weighted_branch
        && !matches!(control.thread_policy, ResolvedThreadPolicy::Fixed(_))
        && !control.settling
        && control.scaling_state != NodeScalingState::Settling
        && control.scaling_state != NodeScalingState::Merging
}

/// As [`node_can_scale`], for anchor scaling: one change of a node at a time.
fn node_can_step(control: &NodeControl) -> bool {
    node_can_scale(control) && control.leaving == 0
}

fn node_has_merge_state<E>(node: &RuntimeNode<E>) -> bool
where
    E: Debug + Display + Send + 'static,
{
    node.stage
        .as_ref()
        .is_some_and(|stage| stage.can_merge_state())
}

fn add_or_rebalance_for_node(
    node_index: usize,
    active_by_node: &[Vec<usize>],
    controls: &mut [NodeControl],
    global_worker_cap: usize,
) -> Option<ScaleOperation> {
    if active_worker_count(active_by_node) < global_worker_cap {
        return Some(ScaleOperation::Add {
            node_index,
        });
    }

    // One worker is making room already.
    if controls.iter().any(|control| control.leaving > 0) {
        return None;
    }
    for anchor_index in anchor_node_indices(controls).collect::<Vec<_>>() {
        if node_index != anchor_index
            && matches!(
                controls[anchor_index].thread_policy,
                ResolvedThreadPolicy::Scalable(_)
            )
            && active_by_node[anchor_index].len() > 1
            && node_can_step(&controls[anchor_index])
        {
            controls[anchor_index].last_anchor_pressure_reason =
                Some(AnchorPressureReason::BudgetPressure);
            return Some(ScaleOperation::Remove {
                node_index: anchor_index,
            });
        }
    }

    None
}

fn active_worker_count(active_by_node: &[Vec<usize>]) -> usize {
    active_by_node.iter().map(Vec::len).sum()
}

fn anchor_node_indices(controls: &[NodeControl]) -> impl Iterator<Item = usize> + '_ {
    controls
        .iter()
        .enumerate()
        .filter_map(|(index, control)| control.is_anchor.then_some(index))
}

fn consumer_nodes<E>(
    nodes: &[RuntimeNode<E>],
    link_index: usize,
) -> impl Iterator<Item = usize> + '_
where
    E: Debug + Display + Send + 'static,
{
    nodes
        .iter()
        .enumerate()
        .filter_map(move |(index, node)| (node.input_link == link_index).then_some(index))
}

fn producer_nodes<E>(
    nodes: &[RuntimeNode<E>],
    link_index: usize,
) -> impl Iterator<Item = usize> + '_
where
    E: Debug + Display + Send + 'static,
{
    nodes.iter().enumerate().filter_map(move |(index, node)| {
        node.output_links.contains(&link_index)
            .then_some(index)
    })
}

fn duration_nanos_u64(duration: Duration) -> u64 {
    duration.as_nanos().min(u64::MAX as u128) as u64
}
#[allow(clippy::too_many_arguments)]
fn update_snapshot<E>(
    snapshot: &Arc<RwLock<PipefitterSnapshot>>,
    links: &[Link],
    stages: &[RuntimeNode<E>],
    active_by_node: &[Vec<usize>],
    parked_threads: usize,
    link_controls: &[LinkControl],
    controls: &[NodeControl],
    output_link: usize,
    global_worker_cap: usize,
    shutdown_requested: bool,
    abort_requested: bool,
    pending_scale_operation: bool,
    processor_budget_factor: f64,
    resources: &resources::ResourceSet,
    host: (Option<u64>, Option<u64>),
) where
    E: Debug + Display + Send + 'static,
{
    let mut snapshot = snapshot.write();
    snapshot.samples += 1;
    snapshot.budgets = resources.budget_snapshots();
    snapshot.pools = resources.pool_snapshots();
    snapshot.caches = resources.cache_snapshots();
    snapshot.charged_bytes = resources.charged_total();
    snapshot.process_rss_bytes = host.0;
    snapshot.process_peak_rss_bytes = host.1;
    snapshot.links = link_controls
        .iter()
        .enumerate()
        .map(|(index, control)| LinkSnapshot {
            index,
            len: links[index].queue_len().unwrap_or(0),
            bytes: links[index].queued_bytes().0,
            peak_bytes: links[index].queued_bytes().1,
            trend: control.trend,
            arrival_rate: control.arrival_rate,
            drain_rate: control.drain_rate,
            net_rate: control.net_rate,
            smoothed_len: control.smoothed_len,
        })
        .collect();
    snapshot.nodes = stages
        .iter()
        .enumerate()
        .map(|(index, stage)| {
            let desired_workers = if controls[index].is_weighted_branch {
                1
            } else {
                controls[index].desired_workers
            };
            let active_threads = if controls[index].is_weighted_branch {
                active_by_node[index].len().max(1)
            } else {
                active_by_node[index].len()
            };
            NodeSnapshot {
                index,
                name: stage.name.clone(),
                input_link: stage.input_link,
                output_link: stage.output_links[0],
                output_links: stage.output_links.clone(),
                active_threads,
                processed_count: controls[index].processed_count,
                busy_ratio: controls[index].busy_ratio,
                service_time: Duration::from_nanos(
                    controls[index]
                        .service_time_ewma
                        .max(0.0)
                        .min(u64::MAX as f64) as u64,
                ),
                per_worker_throughput: controls[index].per_worker_throughput,
                desired_workers,
                scaling_state: controls[index].scaling_state,
                is_anchor: controls[index].is_anchor,
                thread_policy_kind: thread_policy_kind(controls[index].thread_policy),
                fixed_thread_count: fixed_thread_count(controls[index].thread_policy),
                max_thread_count: max_thread_count(controls[index].thread_policy),
                target_queue_seconds: target_queue_seconds(controls[index].thread_policy),
                low_queue_seconds: low_queue_seconds(controls[index].thread_policy),
                backlog_seconds: controls[index].backlog_seconds,
                is_external: stage.is_external,
                external_input_rate: if stage.is_external {
                    link_controls[stage.input_link].drain_rate
                } else {
                    0.0
                },
                external_output_rate: if stage.is_external {
                    link_controls[stage.output_links[0]].arrival_rate
                } else {
                    0.0
                },
                time: node_time_split(index, &controls[index].times, resources),
                keys: stage
                    .stage
                    .as_ref()
                    .and_then(|stage| stage.key_stats())
                    .map(|stats| {
                        let started = stats.started.load(Ordering::Relaxed);
                        let ended = stats.ended.load(Ordering::Relaxed);
                        let router = links[stage.input_link].router.as_ref();
                        KeySnapshot {
                            keys_open: started.saturating_sub(ended),
                            keys_started: started,
                            keys_ended: ended,
                            key_bytes_mean: if ended > 0 {
                                stats.bytes_sum.load(Ordering::Relaxed) as f64 / ended as f64
                            } else {
                                0.0
                            },
                            key_bytes_max: stats.bytes_max.load(Ordering::Relaxed),
                            keys_moved: stats.moved.load(Ordering::Relaxed),
                            rebalances: router
                                .map(|router| router.rebalances.load(Ordering::Relaxed))
                                .unwrap_or(0),
                        }
                    }),
            }
        })
        .collect();
    snapshot.anchors = controls
        .iter()
        .enumerate()
        .filter(|&(_index, control)| control.is_anchor).map(|(index, control)| AnchorSnapshot {
                node_index: index,
                node_name: stages[index].name.clone(),
                active_threads: active_by_node[index].len(),
                last_pressure_reason: control.last_anchor_pressure_reason,
            })
        .collect();
    snapshot.parked_threads = parked_threads;
    snapshot.total_active_workers = active_worker_count(active_by_node);
    snapshot.global_worker_cap = global_worker_cap;
    snapshot.budget_pressure = snapshot.total_active_workers >= global_worker_cap;
    snapshot.output_backpressure = link_controls[output_link].trend.is_growing();
    snapshot.shutdown_requested = shutdown_requested;
    snapshot.abort_requested = abort_requested;
    snapshot.pending_scale_operation = pending_scale_operation;
    snapshot.processor_budget_factor = processor_budget_factor;
}

fn node_time_split(
    node: usize,
    times: &NodeTimes,
    resources: &resources::ResourceSet,
) -> NodeTimeSplit {
    let named = |names: Vec<String>, nanos: Vec<u64>| -> Vec<(String, Duration)> {
        names
            .into_iter()
            .zip(nanos)
            .filter(|(_, nanos)| *nanos > 0)
            .map(|(name, nanos)| (name, Duration::from_nanos(nanos)))
            .collect()
    };
    let budgets = named(
        resources
            .budgets
            .iter()
            .map(|budget| budget.name().to_string())
            .collect(),
        resources.budget_wait_nanos(node),
    );
    let pools = named(
        resources.pools.iter().map(|pool| pool.name.clone()).collect(),
        resources.pool_wait_nanos(node),
    );
    // A request waits in the queue of one budget, so the per-budget waits of
    // a node do not overlap.
    NodeTimeSplit {
        computing: Duration::from_nanos(times.computing),
        waiting_for_input: Duration::from_nanos(times.waiting),
        blocked_on_output: Duration::from_nanos(times.blocked_output),
        blocked_on_budget: budgets.iter().map(|(_, wait)| *wait).sum(),
        blocked_on_pool: pools.iter().map(|(_, wait)| *wait).sum(),
        waiting_for_key_handoff: Duration::from_nanos(times.handoff),
        budgets,
        pools,
    }
}

/// Resident memory of the process, read at most every 100 ms.
#[derive(Default)]
struct HostMemory {
    read_at: Option<Instant>,
    rss: Option<u64>,
    peak: Option<u64>,
}

impl HostMemory {
    fn sample(&mut self, wanted: bool) -> (Option<u64>, Option<u64>) {
        if wanted
            && self
                .read_at
                .is_none_or(|at| at.elapsed() >= Duration::from_millis(100))
        {
            self.read_at = Some(Instant::now());
            self.rss = resources::process_rss_bytes();
            self.peak = resources::process_peak_rss_bytes();
        }
        (self.rss, self.peak)
    }
}

/// Turns the payload of a caught panic (from `std::panic::catch_unwind` or a
/// thread's `join`) into its message: the `String` or `&'static str` the panic
/// was raised with, or `<non-string panic payload>` for anything else. Pipefitter
/// fills the `message` of its panic errors with it. It is public for the loop
/// of an external node that catches a panic and reports it with
/// [`ExternalNode::fail_panicked`].
pub fn panic_payload_to_string(payload: Box<dyn Any + Send + 'static>) -> String {
    if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else if let Some(s) = payload.downcast_ref::<&'static str>() {
        (*s).to_string()
    } else {
        String::from("<non-string panic payload>")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Error)]
    enum TestError {
        #[error("boom")]
        Boom,
    }

    struct TestNode;

    impl Node for TestNode {
        type Input = u8;
        type Output = u8;
        type Error = TestError;
        type State = ();

        fn init(&self) -> std::result::Result<Self::State, Self::Error> {
            Ok(())
        }

        fn process(
            &self,
            _state: &mut Self::State,
            input: Self::Input,
            ctx: &mut NodeContext<Self::Output, Self::Error>,
        ) -> std::result::Result<(), Self::Error> {
            ctx.emit(input);
            Ok(())
        }
    }

    fn test_config() -> PipefitterConfig {
        PipefitterConfig {
            sample_interval: Duration::from_millis(1),
            poll_interval: Duration::from_millis(1),
            global_worker_cap: Some(8),
            csv_telemetry: None,
        }
    }

    fn support_control() -> NodeControl {
        NodeControl {
            is_external: false,
            is_weighted_branch: false,
            is_anchor: false,
            thread_policy: ResolvedThreadPolicy::ImplicitSupport,
            processed_count: 0,
            busy_ratio: 0.0,
            service_time_ewma: 1_000_000.0,
            per_worker_throughput: 1_000.0,
            desired_workers: 1,
            backlog_seconds: 0.0,
            last_sample_processed: 0,
            last_sample_cpu_nanos: 0,
            last_sample_cpu_items: 0,
            last_sample_process_nanos: 0,
            off_cpu_samples: Vec::new(),
            occupied_nanos: 0.0,
            occupied_pending: 0.0,
            working_share: 0.0,
            occupied_items: 0.0,
            occupied_service_secs: 0.0,
            last_sample_occupied_nanos: 0.0,
            last_sample_occupied_items: 0,
            last_sample_settling: false,
            left_for_profile: (0.0, 0, 0, 0),
            scaling_state: NodeScalingState::Eligible,
            settling: false,
            settle_samples: 0,
            settle_observed_work: false,
            scale_down_eligible_since: None,
            over_desired_since: None,
            leaving: 0,
            last_anchor_pressure_reason: None,
            last_operation: None,
            times: NodeTimes::default(),
            #[cfg(feature = "control")]
            limit_override: None,
        }
    }

    fn scalable_control(max_threads: usize) -> NodeControl {
        NodeControl {
            is_anchor: true,
            thread_policy: ResolvedThreadPolicy::Scalable(ResolvedScalePolicy {
                initial_threads: 1,
                max_threads,
                target_queue_seconds: 1.0,
                low_queue_seconds: 0.25,
                scale_down_after: Duration::from_millis(500),
                underutilized_busy_ratio: 0.35,
            }),
            busy_ratio: 0.8,
            desired_workers: max_threads,
            ..support_control()
        }
    }

    fn link(trend: QueueTrend) -> LinkControl {
        LinkControl {
            trend,
            len: if trend.is_growing() { 8 } else { 0 },
            previous_len: 4,
            arrival_rate: if trend.is_growing() { 100.0 } else { 10.0 },
            drain_rate: if trend.is_draining() { 100.0 } else { 10.0 },
            net_rate: if trend.is_growing() {
                90.0
            } else if trend.is_draining() {
                -90.0
            } else {
                0.0
            },
            ..LinkControl::default()
        }
    }

    fn linear_runtime_nodes(count: usize) -> Vec<RuntimeNode<TestError>> {
        (0..count)
            .map(|index| RuntimeNode {
                name: format!("node{index}"),
                stage: Some(Arc::new(NodeAdapter { stage: TestNode })),
                output_acquire: None,
                is_anchor: false,
                thread_policy: ResolvedThreadPolicy::ImplicitSupport,
                input_link: index,
                output_links: vec![index + 1],
                weighted_branch_config: None,
                is_external: false,
                external_index: None,
                return_state_on_exit: false,
                #[cfg(feature = "error-policy")]
                error_sink: None,
            })
            .collect()
    }

    fn linear_runtime_nodes_with_anchor(count: usize, anchor_index: usize) -> Vec<RuntimeNode<TestError>> {
        let mut nodes = linear_runtime_nodes(count);
        nodes[anchor_index].is_anchor = true;
        nodes[anchor_index].thread_policy = ResolvedThreadPolicy::Scalable(ResolvedScalePolicy {
            initial_threads: 1,
            max_threads: 4,
            target_queue_seconds: 1.0,
            low_queue_seconds: 0.25,
            scale_down_after: Duration::from_millis(500),
            underutilized_busy_ratio: 0.35,
        });
        nodes
    }

    #[test]
    fn queue_trend_classification_distinguishes_stable_empty_from_starved() {
        assert_eq!(
            classify_queue_trend(0, 0, 0.0, 0.0, 0.0),
            QueueTrend::Starved
        );
        assert_eq!(
            classify_queue_trend(0, 0, 100.0, 100.0, 0.0),
            QueueTrend::Stable
        );
        assert_eq!(
            classify_queue_trend(20, 10, 100.0, 10.0, 90.0),
            QueueTrend::Runaway
        );
        assert_eq!(
            classify_queue_trend(2, 20, 10.0, 100.0, -90.0),
            QueueTrend::FastDraining
        );
    }

    #[test]
    fn merging_state_blocks_more_scale_decisions() {
        let mut control = scalable_control(4);
        assert!(node_can_scale(&control));
        control.scaling_state = NodeScalingState::Merging;
        assert!(!node_can_scale(&control));
    }

    fn branch_controller(config: SingleThreadWeightedBranchConfig) -> WeightedBranchController {
        WeightedBranchController::new(config)
    }

    fn default_branch_config() -> SingleThreadWeightedBranchConfig {
        SingleThreadWeightedBranchConfig::default()
    }

    #[test]
    fn weighted_branch_warmup_alternates_left_and_right() {
        let mut controller = branch_controller(default_branch_config());
        assert!(controller.choose_route(0, 0));
        assert!(!controller.choose_route(0, 0));
        assert!(controller.choose_route(0, 0));
    }

    #[test]
    fn weighted_branch_one_ready_arm_stays_in_warmup() {
        let mut controller = branch_controller(default_branch_config());
        controller.left.ready = true;
        assert!(controller.choose_route(0, 0));
        assert!(!controller.choose_route(0, 0));
    }

    #[test]
    fn weighted_branch_both_ready_uses_fill_ratio() {
        let mut controller = branch_controller(default_branch_config());
        controller.left.ready = true;
        controller.right.ready = true;
        controller.left.drain_rate_ewma = 10.0;
        controller.right.drain_rate_ewma = 1.0;
        assert!(controller.choose_route(0, 10));
        assert!(!controller.choose_route(10, 0));
    }

    #[test]
    fn weighted_branch_empty_observed_queue_ignores_stale_smoothed_len() {
        let mut controller = branch_controller(default_branch_config());
        controller.left.ready = true;
        controller.right.ready = true;
        controller.left.drain_rate_ewma = 10.0;
        controller.right.drain_rate_ewma = 10.0;
        controller.left.smoothed_len = 0.0;
        controller.right.smoothed_len = 10.0;
        controller.next_alternate_left = false;

        assert!(!controller.choose_route(0, 0));
    }

    #[test]
    fn weighted_branch_nonempty_observed_queue_keeps_smoothed_backlog_penalty() {
        let mut controller = branch_controller(default_branch_config());
        controller.left.ready = true;
        controller.right.ready = true;
        controller.left.drain_rate_ewma = 10.0;
        controller.right.drain_rate_ewma = 10.0;
        controller.left.smoothed_len = 0.0;
        controller.right.smoothed_len = 10.0;

        assert!(controller.choose_route(0, 1));
    }

    #[test]
    fn weighted_branch_higher_drain_rate_ewma_increases_virtual_capacity() {
        let config = default_branch_config();
        let low = WeightedBranchController::virtual_capacity(1.0, config.target_queue_seconds);
        let high = WeightedBranchController::virtual_capacity(10.0, config.target_queue_seconds);
        assert!(high > low);
    }

    #[test]
    fn weighted_branch_lower_fill_ratio_is_chosen() {
        let mut controller = branch_controller(default_branch_config());
        controller.left.ready = true;
        controller.right.ready = true;
        controller.left.drain_rate_ewma = 10.0;
        controller.right.drain_rate_ewma = 10.0;
        assert!(controller.choose_route(1, 8));
        assert!(!controller.choose_route(8, 1));
    }

    #[test]
    fn weighted_branch_drain_rate_ewma_affects_later_routing() {
        let mut controller = branch_controller(default_branch_config());
        controller.left.ready = true;
        controller.right.ready = true;
        controller.left.drain_rate_ewma = 10.0;
        controller.right.drain_rate_ewma = 10.0;
        assert!(!controller.choose_route(8, 1));
        controller.left.drain_rate_ewma = 100.0;
        assert!(controller.choose_route(8, 1));
    }

    #[test]
    fn link_counters_share_cells_per_thread_and_keep_totals() {
        let stats = Arc::new(LinkStats::default());
        let original = stats.counters();
        // Nothing is allocated until an endpoint counts or is cloned.
        assert_eq!(stats.cells.lock().live.len(), 0);

        // Clones used on the thread they were made on share one set of cells.
        for _ in 0..10 {
            original.clone().arrival();
        }
        original.arrival();
        assert_eq!(stats.cells.lock().live.len(), 1);
        assert_eq!(stats.arrivals(), 11);

        // A clone used on another thread gets its own.
        let moved = original.clone();
        thread::spawn(move || {
            for _ in 0..5 {
                moved.arrival();
                moved.drain();
            }
        })
        .join()
        .unwrap();
        // The other thread's endpoint is gone; its counts are kept.
        assert_eq!(stats.arrivals(), 16);
        assert_eq!(stats.drains(), 5);
        assert_eq!(stats.cells.lock().live.len(), 1);

        drop(original);
        assert_eq!(stats.arrivals(), 16);
        assert_eq!(stats.cells.lock().live.len(), 0);
    }

    #[test]
    fn link_sampling_tracks_rates_and_numeric_trends() {
        let (sender, receiver) = channel::unbounded::<Message>();
        let links = vec![Link {
            capacity: None,
            stats: Arc::new(LinkStats::default()),
            kind: LinkKind::Standard {
                sender: Some(sender.clone()),
                receiver,
            },
            policy: None,
            router: None,
            router_lease: None,
        }];
        let mut controls = vec![LinkControl::default()];
        let counters = links[0].stats.counters();

        for _ in 0..10 {
            sender.send(Message::new(1_u8)).unwrap();
            counters.arrival();
        }
        sample_links(&links, Duration::from_secs(1), &mut controls);

        assert_eq!(controls[0].arrival_rate, 10.0);
        assert_eq!(controls[0].drain_rate, 0.0);
        assert!(controls[0].trend.is_growing());
        assert_eq!(QueueTrend::Runaway.code(), 6);
    }

    /// A worker of node 0 that is in the middle of an item.
    fn working_slot() -> WorkerSlot<TestError> {
        let stats = WorkerStats::default();
        stats.phase.store(PHASE_WORKING, Ordering::Relaxed);
        WorkerSlot {
            name: String::new(),
            command: channel::unbounded().0,
            handle: None,
            active_node: Some(0),
            retire: None,
            merge_pending: None,
            merge_sender: None,
            stats: Arc::new(stats),
            key_slot: None,
        }
    }

    #[test]
    fn a_step_is_not_judged_by_a_sample_of_the_settling_time() {
        // Two workers taken up all the time, four items a sample between
        // them: 5 ms an item. The last sample of the settling time used to
        // count with its items and without its time.
        let workers = vec![working_slot(), working_slot()];
        let active = vec![vec![0, 1]];
        let topology = flow::Topology::new(&[(0, vec![1])], 2, 1);
        let mut state = flow::State::new(1, 2);
        let mut controls = vec![support_control()];
        let links = vec![LinkControl::default(), LinkControl::default()];
        let nodes = linear_runtime_nodes(1);
        mark_node_settling(&mut controls, 0);
        for sample in 0..20 {
            for worker in &workers {
                worker.stats.processed_items.store(2, Ordering::Relaxed);
                worker.stats.process_nanos.store(10_000_000, Ordering::Relaxed);
            }
            let elapsed = Duration::from_millis(10);
            collect_node_samples(&workers, &active, &links, &nodes, &mut controls, elapsed);
            let now = Instant::now();
            update_flow_targets(
                &topology, &mut state, &links, &active, &mut controls, 8.0, 64, now, None, elapsed, true, 0, false,
            );
            let measured = state.steady_service_secs(0);
            assert!(measured == 0.0 || (measured - 0.005).abs() < 1e-9, "sample {sample}: {measured}");
        }
        assert!(state.steady_service_secs(0) > 0.0);
    }

    #[test]
    fn growing_internal_link_adds_consumer() {
        let active = vec![vec![0], vec![1]];
        let links = vec![
            link(QueueTrend::Stable),
            link(QueueTrend::Growing),
            link(QueueTrend::Stable),
        ];
        let mut controls = vec![scalable_control(1), support_control()];
        controls[1].desired_workers = 2;
        let nodes = linear_runtime_nodes(active.len());

        assert!(matches!(
            choose_scale_operation(&links, &active, &mut controls, &nodes, 2, 4),
            Some(ScaleOperation::Add { node_index: 1 })
        ));
    }

    #[test]
    fn draining_anchor_input_adds_nearest_upstream_producer() {
        let active = vec![vec![0], vec![1], vec![2, 3]];
        let links = vec![
            link(QueueTrend::Stable),
            link(QueueTrend::Stable),
            link(QueueTrend::Draining),
            link(QueueTrend::Stable),
        ];
        let mut controls = vec![support_control(), support_control(), scalable_control(4)];
        controls[1].desired_workers = 2;
        controls[2].busy_ratio = 0.8;
        let nodes = linear_runtime_nodes_with_anchor(active.len(), 2);

        assert!(matches!(
            choose_scale_operation(&links, &active, &mut controls, &nodes, 3, 6),
            Some(ScaleOperation::Add { node_index: 1, .. })
        ));
        assert_eq!(
            controls[2].last_anchor_pressure_reason,
            Some(AnchorPressureReason::InputUnderfed)
        );
    }

    #[test]
    fn global_cap_full_reduces_anchor_before_support_growth() {
        let active = vec![vec![0, 1], vec![2]];
        let links = vec![
            link(QueueTrend::Stable),
            link(QueueTrend::Growing),
            link(QueueTrend::Stable),
        ];
        let mut controls = vec![scalable_control(4), support_control()];
        controls[1].desired_workers = 2;
        let nodes = linear_runtime_nodes(active.len());

        assert!(matches!(
            choose_scale_operation(&links, &active, &mut controls, &nodes, 2, 3),
            Some(ScaleOperation::Remove {
                node_index: 0,
                ..
            })
        ));
    }

    #[test]
    fn output_growth_blocks_scale_up() {
        let active = vec![vec![0], vec![1]];
        let links = vec![
            link(QueueTrend::Stable),
            link(QueueTrend::Stable),
            link(QueueTrend::Growing),
        ];
        let mut controls = vec![scalable_control(4), support_control()];
        controls[0].backlog_seconds = 2.0;
        controls[0].desired_workers = 3;
        controls[1].desired_workers = 3;
        let nodes = linear_runtime_nodes(active.len());

        // Neither the scalable node nor the one that writes the output, nor
        // that one when its own input is full.
        assert!(choose_scale_operation(&links, &active, &mut controls, &nodes, 2, 8).is_none());
        let mut full = links.clone();
        full[1].fill = 1.0;
        assert!(choose_scale_operation(&full, &active, &mut controls, &nodes, 2, 8).is_none());
        // With an output that is read, both of them.
        let mut read = links.clone();
        read[2] = link(QueueTrend::Stable);
        assert!(matches!(
            choose_scale_operation(&read, &active, &mut controls, &nodes, 2, 8),
            Some(ScaleOperation::Add { node_index: 0 })
        ));
        controls[0].desired_workers = 1;
        read[1].fill = 1.0;
        assert!(matches!(
            choose_scale_operation(&read, &active, &mut controls, &nodes, 2, 8),
            Some(ScaleOperation::Add { node_index: 1 })
        ));
    }

    #[test]
    fn a_smoothed_rate_of_zero_is_a_rate() {
        assert_eq!(ewma(None, 500.0, 0.35), 500.0);
        assert_eq!(ewma(Some(0.0), 500.0, 0.35), 175.0);
        assert_eq!(ewma(Some(100.0), 200.0, 0.25), 125.0);
    }

    #[test]
    fn a_link_in_balance_does_not_take_one_sample_for_a_trend() {
        let (sender, receiver) = channel::unbounded::<Message>();
        let links = vec![Link {
            capacity: None,
            stats: Arc::new(LinkStats::default()),
            kind: LinkKind::Standard { sender: Some(sender.clone()), receiver: receiver.clone() },
            policy: None,
            router: None,
            router_lease: None,
        }];
        let mut controls = vec![LinkControl::default()];
        let counters = links[0].stats.counters();
        let mut second = |arrivals: usize, drains: usize| {
            for _ in 0..arrivals {
                sender.send(Message::new(1_u8)).unwrap();
                counters.arrival();
            }
            for _ in 0..drains {
                receiver.recv().unwrap();
                counters.drain();
            }
            sample_links(&links, Duration::from_secs(1), &mut controls);
            controls[0].clone()
        };
        // Nothing has arrived yet: that is no measurement of a rate, and the
        // first sample with items counts in full.
        assert_eq!(second(0, 0).arrival_rate, 0.0);
        assert_eq!(second(100, 100).arrival_rate, 100.0);
        assert_eq!(second(100, 100).net_rate, 0.0);
        let after = second(110, 90);
        assert!((after.net_rate - 7.0).abs() < 1e-9, "{after:?}");
        assert_eq!(after.smoothed_len, 5.0);
    }

    #[test]
    fn trends_change_at_their_bounds() {
        // Net rates of a link with 1,000 arrivals a second, its length steady.
        for (net, trend) in [
            (0.0, QueueTrend::Stable),
            (119.0, QueueTrend::Stable),
            (121.0, QueueTrend::Growing),
            (449.0, QueueTrend::Growing),
            (451.0, QueueTrend::FastGrowing),
            (-119.0, QueueTrend::Stable),
            (-121.0, QueueTrend::Draining),
            (-451.0, QueueTrend::FastDraining),
        ] {
            assert_eq!(classify_queue_trend(10, 10, 1_000.0, 1_000.0, net), trend, "net {net}");
        }
        // Three more items in a sample are growth whatever the rates say, two are not.
        assert_eq!(classify_queue_trend(13, 10, 1_000.0, 1_000.0, 0.0), QueueTrend::Growing);
        assert_eq!(classify_queue_trend(12, 10, 1_000.0, 1_000.0, 0.0), QueueTrend::Stable);
        // Runaway only while the queue really gets longer.
        assert_eq!(classify_queue_trend(11, 10, 1_000.0, 100.0, 900.0), QueueTrend::Runaway);
        assert_eq!(classify_queue_trend(10, 10, 1_000.0, 100.0, 900.0), QueueTrend::FastGrowing);
    }

    #[test]
    fn a_backlog_is_the_longer_of_now_and_lately() {
        let lengths = |len, smoothed_len| {
            effective_backlog_len(&LinkControl { len, smoothed_len, ..LinkControl::default() })
        };
        assert_eq!(lengths(0, 50.0), 0.0);
        assert_eq!(lengths(10, 3.2), 10.0);
        assert_eq!(lengths(1, 3.2), 4.0);
        assert_eq!(lengths(5, f64::NAN), 5.0);
    }

    #[test]
    fn a_link_underfeeds_its_node_only_when_it_is_short() {
        let with = |trend, len| LinkControl { trend, len, ..LinkControl::default() };
        // Two workers; a second of work is what the queue should hold.
        assert!(link_underfeeds_node(&with(QueueTrend::Starved, 0), 2, 0.0, 1.0));
        assert!(link_underfeeds_node(&with(QueueTrend::Draining, 4), 2, 0.5, 1.0));
        assert!(link_underfeeds_node(&with(QueueTrend::FastDraining, 4), 2, 0.5, 1.0));
        assert!(!link_underfeeds_node(&with(QueueTrend::Draining, 5), 2, 0.5, 1.0));
        assert!(!link_underfeeds_node(&with(QueueTrend::FastDraining, 4), 2, 1.5, 1.0));
        assert!(!link_underfeeds_node(&with(QueueTrend::Stable, 0), 2, 0.0, 1.0));
        assert!(!link_underfeeds_node(&with(QueueTrend::Growing, 1), 2, 0.0, 1.0));
    }

    /// `update_desired_workers` for one node with `workers` workers.
    fn desired(control: &mut NodeControl, workers: usize, input: LinkControl) -> usize {
        let links = [input, LinkControl::default()];
        let mut controls = [control.clone()];
        let active = [(0..workers).collect::<Vec<usize>>()];
        update_desired_workers(&links, &active, &linear_runtime_nodes(1), &mut controls);
        *control = controls[0].clone();
        control.desired_workers
    }

    #[test]
    fn anchor_scaling_wants_workers_for_arrivals_and_backlog() {
        let rates = |arrival_rate, len| LinkControl {
            arrival_rate,
            drain_rate: arrival_rate,
            len,
            trend: QueueTrend::Stable,
            ..LinkControl::default()
        };
        // A worker does 1,000 items a second.
        let mut support = support_control();
        assert_eq!(desired(&mut support, 1, rates(0.0, 0)), 1);
        assert_eq!(desired(&mut support, 1, rates(2_500.0, 0)), 3);
        support.working_share = 0.9;
        assert_eq!(desired(&mut support, 1, rates(1_900.0, 200)), 3, "backlog that does not grow");
        support.working_share = 0.5;
        assert_eq!(desired(&mut support, 1, rates(1_900.0, 200)), 2, "it waits for its reader");
        let growing = LinkControl { trend: QueueTrend::Growing, ..rates(1_900.0, 200) };
        assert_eq!(desired(&mut support, 1, growing.clone()), 3);
        assert_eq!(desired(&mut support, 1, LinkControl { fill: 1.0, ..growing }), 2, "by one item");
        support.per_worker_throughput = 0.0;
        assert_eq!(desired(&mut support, 2, rates(2_500.0, 0)), 2, "nothing known");
        assert_eq!(desired(&mut support, 2, link(QueueTrend::Growing)), 3);

        let mut scalable = scalable_control(4);
        assert_eq!(desired(&mut scalable, 1, rates(2_500.0, 0)), 3);
        assert_eq!(desired(&mut scalable, 1, rates(9_000.0, 0)), 4);
        assert_eq!(desired(&mut scalable, 1, rates(0.0, 2_000)), 2);
        // Behind a full link the rates say nothing.
        let full = LinkControl { fill: 1.0, ..rates(1_000.0, 8) };
        scalable.working_share = 0.9;
        assert_eq!(desired(&mut scalable, 2, full.clone()), 3);
        scalable.working_share = 0.5;
        assert_eq!(desired(&mut scalable, 2, full), 1);
    }

    #[test]
    fn a_support_node_is_over_for_a_while_before_it_shrinks() {
        let nodes = linear_runtime_nodes(1);
        let active = vec![vec![0, 1, 2]];
        let input = |arrival_rate| LinkControl {
            arrival_rate,
            drain_rate: arrival_rate,
            trend: QueueTrend::Stable,
            ..LinkControl::default()
        };
        let mut controls = vec![support_control()];
        let mut choose = |arrival_rate: f64, back: Duration| {
            let links = [input(arrival_rate), LinkControl::default()];
            update_desired_workers(&links, &active, &nodes, &mut controls);
            if let Some(since) = controls[0].over_desired_since.as_mut() {
                *since -= back;
            }
            choose_scale_down_operation(&links, &active, &mut controls, &nodes, 1).is_some()
        };
        let hold = SUPPORT_SCALE_DOWN_AFTER;
        assert!(!choose(1_900.0, Duration::ZERO));
        assert!(!choose(1_900.0, hold / 2));
        // Needed once in between: from the start again.
        assert!(!choose(2_100.0, Duration::ZERO));
        assert!(!choose(1_900.0, hold / 2));
        assert!(choose(1_900.0, hold));
    }

    #[test]
    fn a_node_that_gives_a_worker_up_gives_no_second_one() {
        let nodes = linear_runtime_nodes(2);
        let active = vec![vec![0, 1, 2], vec![3]];
        let links = [link(QueueTrend::Stable), link(QueueTrend::Growing), link(QueueTrend::Stable)];
        let mut controls = vec![support_control(), support_control()];
        controls[0].over_desired_since = Some(Instant::now() - SUPPORT_SCALE_DOWN_AFTER * 2);
        controls[0].leaving = 1;
        assert!(choose_scale_down_operation(&links, &active, &mut controls, &nodes, 2).is_none());
        // The other node grows meanwhile.
        controls[1].desired_workers = 2;
        assert!(matches!(
            choose_scale_operation(&links, &active, &mut controls, &nodes, 2, 8),
            Some(ScaleOperation::Add { node_index: 1 })
        ));
        controls[0].leaving = 0;
        controls[1].desired_workers = 1;
        let mut links = links;
        links[1] = link(QueueTrend::Stable);
        assert!(choose_scale_down_operation(&links, &active, &mut controls, &nodes, 2).is_some());
    }

    #[test]
    fn flow_scaling_at_a_full_cap_does_not_hand_a_worker_to_and_fro() {
        let mut active = vec![(0..8).collect::<Vec<usize>>(), (8..16).collect()];
        let mut state = flow::State::new(2, 3);
        let started = Instant::now();
        let mut moves = 0;
        // Two targets that change by one, every 50 ms, for five seconds.
        for sample in 0..500u32 {
            let desired = if sample / 5 % 2 == 0 { [9, 7] } else { [7, 9] };
            let controls = flow_controls(&desired);
            let now = started + Duration::from_millis(10) * sample;
            let operation =
                choose_flow_operation(&active, &[0, 0], &controls, &mut state, 16, now, false);
            match operation {
                Some(ScaleOperation::RemoveMany { node_index, count }) => {
                    moves += 1;
                    let kept = active[node_index].len() - count;
                    active[node_index].truncate(kept);
                }
                Some(ScaleOperation::AddMany { node_index, count }) => {
                    active[node_index].extend(100..100 + count);
                }
                Some(_) => panic!("neither a move nor an addition"),
                None => {}
            }
        }
        assert_eq!(moves, 0);
        // One that lasts is made after the hold, a large one at once.
        let mut lasting = |desired: [usize; 2], after: Duration| {
            let controls = flow_controls(&desired);
            let now = started + Duration::from_secs(6) + after;
            choose_flow_operation(&active, &[0, 0], &controls, &mut state, 16, now, false)
        };
        assert!(lasting([9, 7], Duration::ZERO).is_none());
        assert!(matches!(
            lasting([9, 7], FLOW_SCALE_DOWN_AFTER),
            Some(ScaleOperation::RemoveMany { node_index: 1, count: 1 })
        ));
        assert!(matches!(
            lasting([4, 12], FLOW_SCALE_DOWN_AFTER),
            Some(ScaleOperation::RemoveMany { node_index: 0, count: 4 })
        ));
    }

    /// Workers start and finish items while the scaler picks those to leave.
    /// Sorting by what they are at that instant ended the supervisor.
    #[test]
    fn workers_are_sorted_while_their_phases_change() {
        let asked = std::cell::Cell::new(1u64);
        for _ in 0..200 {
            let mut workers: Vec<usize> = (0..128).collect();
            idle_first(&mut workers, |_| {
                asked.set(asked.get().wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1));
                asked.get() >> 63 == 1
            });
            workers.sort_unstable();
            assert!(workers.into_iter().eq(0..128));
        }
        let mut workers = vec![4, 3, 2, 1];
        idle_first(&mut workers, |id| id > 2);
        assert_eq!(workers, [2, 1, 4, 3]);
    }

    #[test]
    fn a_worker_that_is_free_leaves_last() {
        let mut workers = vec![1, 2, 3, 4, 5];
        keep_one_free(&mut workers, |id| id > 3);
        assert_eq!(workers, [1, 2, 4, 5, 3]);
        keep_one_free(&mut workers, |_| true);
        assert_eq!(workers, [1, 2, 4, 5, 3]);
        assert!(!is_long_item(40_000_000, 1e3), "short in itself");
        assert!(is_long_item(60_000_000, 5e6));
        assert!(!is_long_item(3_000_000_000, 1e9), "as long as the others");
    }

    #[test]
    fn a_scale_policy_with_a_figure_that_is_none_is_refused() {
        let refused = |change: fn(&mut NodeScalePolicy)| {
            let mut policy = NodeScalePolicy::default();
            change(&mut policy);
            match resolve_scale_policy::<TestError>("odd", policy) {
                Err(PipefitterError::InvalidGraph { message }) => {
                    assert!(message.contains("`odd`"), "{message}");
                    true
                }
                Err(other) => panic!("{other}"),
                Ok(_) => false,
            }
        };
        assert!(!refused(|_| {}));
        assert!(!refused(|policy| policy.low_queue_seconds = 0.0));
        assert!(!refused(|policy| policy.underutilized_busy_ratio = 0.0));
        assert!(!refused(|policy| policy.target_queue_seconds = 0.0));
        assert!(!refused(|policy| policy.target_queue_seconds = f64::INFINITY));
        assert!(!refused(|policy| policy.low_queue_seconds = f64::INFINITY));
        assert!(refused(|policy| policy.target_queue_seconds = -1.0));
        assert!(refused(|policy| policy.target_queue_seconds = f64::NAN));
        assert!(refused(|policy| policy.low_queue_seconds = -0.1));
        assert!(refused(|policy| policy.low_queue_seconds = f64::NAN));
        assert!(refused(|policy| policy.underutilized_busy_ratio = f64::NAN));
        assert!(refused(|policy| policy.underutilized_busy_ratio = 1.5));
    }

    #[test]
    fn lease_returns_recycled_value_on_drop() {
        let (recycle_sender, recycle_receiver) = channel::unbounded();
        let (failure_sender, _failure_receiver) = channel::unbounded();
        let runtime = LeaseRuntime {
            shutdown: Arc::new(AtomicBool::new(false)),
            abort: Arc::new(AtomicBool::new(false)),
            internal_failure: failure_sender,
        };

        {
            let mut lease = BufferLease::new(vec![1, 2, 3], recycle_sender, runtime);
            lease.push(4);
        }

        let recycled = recycle_receiver.recv().unwrap();
        assert!(recycled.is_empty());
        assert!(recycled.capacity() >= 4);
    }

    #[test]
    fn lease_recycle_failure_is_fatal_outside_shutdown() {
        let (recycle_sender, recycle_receiver) = channel::unbounded();
        drop(recycle_receiver);
        let (failure_sender, failure_receiver) = channel::unbounded();
        let abort = Arc::new(AtomicBool::new(false));
        let runtime = LeaseRuntime {
            shutdown: Arc::new(AtomicBool::new(false)),
            abort: Arc::clone(&abort),
            internal_failure: failure_sender,
        };

        drop(BufferLease::new(vec![1], recycle_sender, runtime));

        assert!(abort.load(Ordering::Acquire));
        let InternalFailure::Internal { message } = failure_receiver.recv().unwrap() else {
            panic!("expected internal recycle failure");
        };
        assert!(message.contains("recycle"));
    }

    #[test]
    fn cleanup_failure_is_reported_from_join() {
        let config = test_config();
        let mut builder = PipelineGraphBuilder::<u8, TestError>::new();
        let input = builder.input();
        let output = builder.add_node(
            input,
            anchor(
                inline_node(
                    "cleanup",
                    || -> std::result::Result<(), TestError> { Ok(()) },
                    |_state: &mut (), input: u8, ctx: &mut NodeContext<u8, TestError>| {
                        ctx.emit(input);
                        Ok(())
                    },
                )
                .with_cleanup(|_state| Err(TestError::Boom)),
            )
            .max_threads(1),
        );
        let pipefitter = Pipefitter::<u8, u8, TestError>::start(config, builder.finish(output)).unwrap();

        pipefitter.shutdown();
        let error = pipefitter.join().expect_err("cleanup failure should fail join");
        assert!(matches!(error, PipefitterError::UserCleanup { .. }));
    }

    fn flow_controls(desired: &[usize]) -> Vec<NodeControl> {
        desired
            .iter()
            .map(|desired| NodeControl {
                desired_workers: *desired,
                ..support_control()
            })
            .collect()
    }

    #[test]
    fn flow_scaling_sheds_what_the_short_node_needs_when_the_cap_is_full() {
        // Node 0 has ten workers and wants two; node 1 has two and wants
        // twelve; the cap of twelve is full.
        let controls = flow_controls(&[2, 12]);
        let active = vec![(0..10).collect::<Vec<usize>>(), (10..12).collect()];
        let mut state = flow::State::new(2, 3);
        let operation = choose_flow_operation(
            &active,
            &[0, 0],
            &controls,
            &mut state,
            12,
            Instant::now(),
            false,
        );
        assert!(matches!(
            operation,
            Some(ScaleOperation::RemoveMany { node_index: 0, count: 8 })
        ));
    }

    #[test]
    fn flow_scaling_does_not_shed_workers_that_are_already_leaving() {
        let controls = flow_controls(&[2, 12]);
        let active = vec![(0..10).collect::<Vec<usize>>(), (10..12).collect()];
        let mut state = flow::State::new(2, 3);
        // Eight of node 0's ten have been asked to leave and are finishing
        // their items: the two that stay are what the node wants.
        let operation = choose_flow_operation(
            &active,
            &[8, 0],
            &controls,
            &mut state,
            12,
            Instant::now(),
            false,
        );
        assert!(operation.is_none());
        // Five leaving: three more are surplus, not eight.
        let operation = choose_flow_operation(
            &active,
            &[5, 0],
            &controls,
            &mut state,
            12,
            Instant::now(),
            false,
        );
        assert!(matches!(
            operation,
            Some(ScaleOperation::RemoveMany { node_index: 0, count: 3 })
        ));
    }
}
