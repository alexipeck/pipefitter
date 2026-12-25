//! A pipeline given as a description: its stages in order, and what is wanted
//! from the run.
//!
//! [`PipelineGraphBuilder`] makes any graph and leaves every choice to the
//! caller. A [`Description`] makes the common one, a chain of stages, and
//! takes over what callers of the builder otherwise write themselves:
//!
//! - **results in input order** ([`Description::ordered`]);
//! - **a limit on how many inputs are in the pipeline at once**
//!   ([`Description::in_flight`]), which is what holds a fast source to the
//!   pipeline's pace and bounds its memory;
//! - **a profile kept in a file** ([`Description::profile`]): read at the
//!   start if it is there, so the run knows its stages' costs before its
//!   first item, and written at the end;
//! - **the scaler**: always flow scaling, which sizes every stage from its
//!   measured cost;
//! - **batching** ([`Batching`]): through the stages that are plain
//!   functions, from the first stage up to the first that is not, several
//!   inputs travel as one message when an input takes little work, at a
//!   size the run finds for itself;
//! - **the end of the run**: dropping the [`Feed`] ends the input, the
//!   pipeline finishes what it holds, and [`Outputs`] ends when that is done.
//!
//! ```
//! # fn main() -> Result<(), pipefitter::PipefitterError<String>> {
//! let lengths = pipefitter::describe::<String, String>()
//!     .map("trim", |line: String| Ok(line.trim().to_string()))
//!     .map("measure", |line: String| Ok(line.len()))
//!     .ordered()
//!     .run(["a ".to_string(), " bcd".to_string(), "ef".to_string()])?;
//! assert_eq!(lengths, [1, 3, 2]);
//! # Ok(()) }
//! ```
//!
//! A stage is anything [`PipelineGraphBuilder::add_node`] takes (a [`Node`],
//! `node(..)`, `inline_node(..)`, `keyed_node(..)`, with any thread setter),
//! or a plain function through [`Description::map`]. For a graph that forks,
//! joins, or has an external or device node, use the builder;
//! [`PipelineGraphBuilder::seed_profile`] and [`Pipefitter::profile`] work there
//! too.
//!
//! # What to set, and when
//!
//! Every setting has a default that suits most runs, so the shortest
//! description (the stages and nothing else) is a sound one. This table is
//! for whoever writes the description, a person or a coding agent: leave a
//! setting out unless its row applies.
//!
//! | Setting | Set it when | To what |
//! |---|---|---|
//! | [`ordered`](Description::ordered) | The consumer needs outputs in the order of the inputs: it writes them out in sequence, or pairs them with the inputs by position. Not for sums, counts, or outputs that carry their own id. | No value. |
//! | [`in_flight_bytes`](Description::in_flight_bytes) | An input, or what a stage makes from it, is large: an image, a frame, a chunk of a file, anything of 100 KiB or more. | `bytes`: the memory the pipeline may hold, from what the machine has to spare (a quarter of its memory is a common choice). `weigh`: the most bytes one input stands for at any point in the pipeline, so the decoded size, not the size of the path that names it. |
//! | [`in_flight`](Description::in_flight) | Something outside the pipeline can only take a known number of inputs at once (handles, sessions). Not to bound memory (use bytes) and not for order (`ordered` sizes its own limit). | At least four times the workers of the widest stage. A smaller limit stops the pipeline whenever the machine pauses one worker. |
//! | [`profile`](Description::profile) | The same pipeline runs again and again on input of the same kind, and a run lasts seconds or more. | A path that stays the same between runs, one per pipeline and kind of input. Before the first real run, [`train`](Description::train) on a sample that takes a second or more to process. |
//! | [`backlog_limit`](Description::backlog_limit) | The source must never wait on a slow consumer, or the consumer reads in bursts and the pipeline should work through its pauses. Only for runs with none of the three settings above. | See [`BacklogLimit`], which has its own table. |
//! | [`batching`](Description::batching) | Each input must be passed on the moment it arrives, or you know the delay an input may wait for company. | See [`Batching`], which has its own table. |
//! | [`fair_share`](Description::fair_share) | Other work on the machine matters more than this pipeline: your own threads in the same process, or a machine shared with other people. | No value. |
//! | A thread setter on a stage | The stage must never run on two threads at once (`fixed_threads(1)`), or something outside limits how many may run (`max_threads(n)` for `n` connections). Not to make a stage faster: the scaler sizes stages from what it measures. | The outside limit. |
//!
//! [`Node`]: crate::Node

use crate::epoch::{EpochEvent, EpochReceiver, EpochSender};
use crate::{
    BacklogFn, Batch, GraphLink, IntoNodeSpec, NodeContext, NodeSpec, PipelineGraphBuilder, Pipefitter,
    PipefitterConfig, PipefitterError, PipefitterReceiver, PipefitterSender, PipefitterSnapshot, Profile, SendInputError,
    UnitScale, inline_node,
};
use std::collections::VecDeque;
use std::fmt::{Debug, Display};
use std::marker::PhantomData;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

/// Items the input link holds when no in-flight limit is given: enough that
/// a hand-over between the source and the first stage is rare even for items
/// that take microseconds.
const PLAIN_INPUT_BOUND: usize = 4_096;

/// Threads per core flow scaling may use. The in-flight limit of an ordered
/// run that was given none starts at twice the thread cap, so that every
/// worker can hold an item with as many again queued.
const THREADS_PER_CORE: usize = 16;

/// An in-flight limit that was not given is sized as this much work at the
/// fastest pace the run has reached. Inputs come out in order, so one worker
/// that the machine takes off its processor while it holds the oldest input
/// holds back every input behind it; the limit is what the other workers
/// can go on with meanwhile. It has to cover such a pause several times
/// over, or the pipeline stops and starts with the scheduler.
const IN_FLIGHT_HORIZON: Duration = Duration::from_millis(250);

/// The most a limit that was not given grows to.
///
/// With batches of up to 1,024 inputs this is 16 full batches, and under
/// `Batching::Auto` a batch is at most the limit over twice the cores, 819
/// inputs on 10 cores. Letting the limit of a run that batches grow further
/// was measured and not adopted: on one 10-core Apple machine in December
/// 2026, in use by other programs (load average 25 to 58), ordered runs of
/// three `map` stages over 30 and 20 million inputs, twelve rounds with the
/// values taken in turn and this value run twice, medians in nanoseconds
/// per input: near-empty stages 18.6 and 18.2 at 16,384 against 15.9 at
/// 40,960, 17.4 at 81,920 and 17.1 at 163,840; 100 ns stages 48.8 and 51.7
/// against 46.9, 40.2 and 48.8. No value gained a tenth on both and the
/// gains do not rise with the limit. The fastest run of each value was 13.6
/// to 15.6 for near-empty stages, both ends being the two sets of runs at
/// this value, and 34.7 to 36.6 for 100 ns stages. A gain of a few percent
/// is not excluded by that; one worth the memory is not shown. The
/// unordered run of the near-empty stages took 9.4, so most of what order
/// costs there is not a matter of this limit. A larger limit also costs memory whether or not it is used:
/// the epoch window is allocated at this size, 128 bytes a place on every
/// link.
const IN_FLIGHT_MOST: usize = 16_384;

/// The pace is measured over stretches of at least this long: several of
/// the pipeline's own samples, which is where the counts come from.
const PACE_STRETCH: Duration = Duration::from_millis(100);

/// A run with no in-flight limit holds its feed back while this many times
/// its input link's bound are waiting in all its links together. The input
/// link's own bound holds the feed to the first stage; this holds it to the
/// rest, and to the consumer.
const BACKLOG_BOUNDS: usize = 2;

/// A feed that sends single items looks at what is waiting once in this
/// many sends.
const BACKLOG_LOOK_EVERY: u32 = 32;
/// How much a message counts in what messages held lately.
const MESSAGE_ALPHA: f64 = 0.125;

/// A feed held back for what is waiting looks again this often.
const BACKLOG_PAUSE: Duration = Duration::from_micros(200);

/// `Batching::Auto` sizes a batch as this much work by all the batched
/// stages together. Pipefitter's own cost for a message on one link is about 50 ns, more
/// where workers contend, so at this size it is a fraction of a percent of
/// the work, and a batch is still far too short to matter to how work
/// spreads over workers.
const BATCH_WORK: Duration = Duration::from_micros(250);

/// `Batching::Auto` does not batch fewer inputs than this: below it the work
/// per input is over 30 µs and Pipefitter's cost per message is already under
/// half a percent of it.
const BATCH_LEAST: usize = 8;

/// The most inputs `Batching::Auto` puts in one batch.
const BATCH_MOST: usize = 1_024;

/// `Batching::Auto` measures the work per input over stretches of at least
/// this many inputs.
const BATCH_MEASURE_INPUTS: u64 = 64;

/// `Batching::Auto` first looks at the work per input this long after the
/// start, and then every `PACE_STRETCH`: three of the pipeline's samples at
/// the default interval.
const BATCH_FIRST_LOOK: Duration = Duration::from_millis(30);

/// Whether a described pipeline sends its inputs through the stages in
/// batches, set with [`Description::batching`]. The default is
/// [`Batching::auto`], and most pipelines should leave it there.
///
/// # What batching is
///
/// Pipefitter spends about 50 ns handing one message from a stage to the next.
/// For an input that takes 20 µs of work that is nothing; for one that takes
/// 100 ns it is most of the run. A pipeline that batches sends several
/// inputs as one message: each stage's function is called once per input as
/// before, on the inputs of a message one after another, and the outputs
/// come out one at a time as before. With three near-empty stages, single
/// items cost 50 ns each and batches of 64 cost 2.4 ns each.
///
/// What a caller can see of it:
///
/// - **Latency.** An input may wait for others before it is sent on, at most
///   about `hold` (1 ms unless you say otherwise). A batch that is full goes
///   at once; so does a part-filled one when the feed is dropped, when
///   [`Feed::flush`] is called, or when the in-flight limit is reached.
/// - **Telemetry counts messages.** In [`Run::telemetry`] a batched
///   stage's `processed_count`, `service_time` and queue lengths are in
///   messages, not inputs. Profiles ([`Run::profile`], [`Finished`], the
///   profile file) are always per input, at every stage.
///   [`Run::batch_size`] says what a message is now.
/// - **Epochs are messages, for a stage that looks.** With an in-flight
///   limit ([`Description::ordered`], [`Description::in_flight`],
///   [`Description::in_flight_bytes`]) a run that does not batch has one
///   epoch per input. One that batches has one epoch per message, so in a
///   stage after the batched part [`NodeContext::epoch`] counts messages
///   and [`NodeContext::tag`] gives an input's place in its message. A
///   stage that uses either for more than order needs `Batching::Off`.
/// - **Nothing else.** Order (with [`Description::ordered`]), the in-flight
///   limits (which count inputs), the limit on what waits in a run without
///   one, errors (the first one stops the run and names its stage) and the
///   outputs are the same with and without.
///
/// # Which stages are batched
///
/// The stages that are functions of one item ([`Description::map`],
/// [`Description::map_with`], [`map_stage`], [`map_stage_with`], with any
/// thread setter), from the first stage of the pipeline up to the first
/// stage that is not one. Those stages are given messages; the last of them
/// emits its outputs one at a time, and the rest of the pipeline runs as it
/// does without batching. [`Run::batched_stages`] says how many stages are
/// batched and [`Run::batching_ended_by`] which stage ended the batched
/// part and why; [`Finished`] has both.
///
/// What ends the batched part: a stage that is not a function of one item
/// (a [`Node`](crate::Node), `inline_node`, `keyed_node`, `ordered_node`),
/// or a function stage with a setting that is counted per item (an error
/// policy that skips items, a budget need, `max_outputs_per_item`).
/// Functions that come after such a stage are not batched again: putting
/// items back into batches inside the pipeline would need a stage that
/// sends on a part-filled batch when its time is up, and no stage runs
/// without an input.
///
/// No stage is batched, and the run is the one `Off` gives, when the first
/// stage is not a function of one item; when [`Description::builder`] was
/// used; and when, with an in-flight limit, a stage after the batched part
/// works by whole epochs (an `ordered_node`), since its epochs would be
/// messages where they were inputs. Under `Auto` the run goes ahead and
/// [`Run::not_batched`] says why. Under `Fixed` it is refused at start: a
/// size was asked for that no stage can be given.
///
/// # Choosing a value
///
/// Written for whoever sets up the pipeline, a person or a coding agent.
/// Take the first row that applies.
///
/// | The pipeline | Use |
/// |---|---|
/// | Nothing special is known | leave it out (`Batching::auto()`) |
/// | Each input must be passed on the moment it arrives, even alone (an interactive session, a live feed with a deadline under a millisecond or two) | `Batching::Off` |
/// | Inputs arrive slowly or in bursts and a result may wait `d` for company (logs, metrics, events) | `Batching::auto().hold(d)`, with `d` the delay you would accept; 5 to 50 ms is usual |
/// | A finite job where only the total time matters | leave it out; a longer `hold` gains nothing when the source is fast, because batches fill before it runs out |
/// | You have measured that a particular size is best and want it held | `Batching::fixed(n)`, and `.hold(d)` as above |
/// | A stage must see each input in a message of its own (it calls a service that is rate-limited per call and you count calls from telemetry, for example) | `Batching::Off` |
/// | A stage that is not a function reads [`NodeContext::epoch`] or [`NodeContext::tag`] and takes the epoch for the input's number | `Batching::Off` |
///
/// Do not set a size because items "look small": `Auto` measures the work
/// per input while the pipeline runs and sizes the batch from that, starts
/// from the profile when there is one, and does not batch at all when an
/// input takes more than about 30 µs. The work that counts is that of the
/// batched stages: a stage after them, however heavy, takes single items
/// either way.
///
/// On memory: with an in-flight limit ([`Description::in_flight`],
/// [`Description::in_flight_bytes`], or `ordered`) batching changes
/// nothing, because the limits count inputs and a batch holds no more than
/// they let in. Without one, the input link holds up to 256 messages where
/// it would hold 4,096 single inputs, which with full batches is more
/// inputs waiting. If the inputs are large enough for that to matter, they
/// need `in_flight_bytes` in any case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Batching {
    /// Every input is a message of its own.
    Off,
    /// Pipefitter decides whether to batch and how many inputs to a batch, from
    /// the work per input it measures at the stages that can be batched,
    /// and changes its mind while the pipeline runs if the work changes. A
    /// batch is about a quarter of a millisecond of those stages' work, at
    /// most 1,024 inputs, and with an in-flight limit no more than a share
    /// of it. An input is held for at most about
    /// `hold` waiting for a batch to fill.
    Auto {
        /// The longest an input waits for a batch to fill.
        hold: Duration,
    },
    /// Batches of `items` inputs, whatever they cost, through the stages
    /// that can be batched (see "Which stages are batched" above). An input
    /// is held for at most about `hold` waiting for a batch to fill. A
    /// pipeline in which no stage can be batched is refused at start.
    ///
    /// With an in-flight limit, keep `items` well under it (`Auto` uses the
    /// limit over twice the cores): a batch as large as the limit takes
    /// every place, and the pipeline then works on one message at a time.
    Fixed {
        /// Inputs to a batch.
        items: usize,
        /// The longest an input waits for a batch to fill.
        hold: Duration,
    },
}

impl Batching {
    /// The `hold` of [`Batching::auto`] and [`Batching::fixed`]: one
    /// millisecond.
    pub const HOLD: Duration = Duration::from_millis(1);

    /// `Auto` with a `hold` of [`Batching::HOLD`]: the default.
    pub const fn auto() -> Self {
        Batching::Auto { hold: Self::HOLD }
    }

    /// `Fixed` batches of `items` inputs with a `hold` of
    /// [`Batching::HOLD`].
    pub const fn fixed(items: usize) -> Self {
        Batching::Fixed { items, hold: Self::HOLD }
    }

    /// The same with another `hold`. `Off` stays `Off`.
    pub const fn hold(self, hold: Duration) -> Self {
        match self {
            Batching::Off => Batching::Off,
            Batching::Auto { .. } => Batching::Auto { hold },
            Batching::Fixed { items, .. } => Batching::Fixed { items, hold },
        }
    }
}

impl Default for Batching {
    fn default() -> Self {
        Self::auto()
    }
}

/// The batch `Batching::Auto` wants for inputs that take `work` seconds of
/// all the batched stages together.
fn batch_for(work: f64) -> usize {
    if work <= 0.0 || !work.is_finite() {
        return 1;
    }
    let wanted = BATCH_WORK.as_secs_f64() / work;
    if wanted < BATCH_LEAST as f64 {
        return 1;
    }
    let wanted = (wanted as usize).min(BATCH_MOST);
    // The power of two at or below it.
    1 << wanted.ilog2()
}

/// The most inputs `Batching::Auto` puts in a batch under an in-flight limit
/// of `limit`: the limit over `spread`, which is twice the cores, so that
/// every core can have a batch with as many again waiting.
fn spread_of(limit: usize, spread: usize) -> usize {
    (limit / spread.max(1)).max(1)
}

/// Seconds of work per input by the first `head` stages together (the ones
/// that travel in batches), from a profile whose figures are per input.
/// `None` for a profile with no measurements.
fn work_per_input(profile: &Profile, head: usize) -> Option<f64> {
    profile
        .is_measured()
        .then(|| profile.nodes.iter().take(head).filter(|node| node.items > 0).map(work_of).sum())
}

/// The work one item is at a node, for sizing batches: its processor time,
/// and the time the work itself keeps a worker off the processors, where
/// those were measured; else the time a worker was taken up by the clock.
/// The clock alone will not do: beside other work it counts the time a
/// worker waits for a processor, the work looks heavier than it is, and a
/// run stops batching just when each message has become dear.
fn work_of(node: &crate::profile::NodeProfile) -> f64 {
    if node.cpu_secs > 0.0 {
        node.service_secs.min(node.cpu_secs + node.off_cpu_secs.unwrap_or(0.0))
    } else {
        node.service_secs
    }
}

/// A profile of a chain whose first `head` stages travel in batches, from
/// figures per input to figures per message of `factor` inputs, or back with
/// the reciprocal. Each stage is rescaled by what it is given:
///
/// - the first `head` stages take messages, so their per-item times are
///   multiplied by `factor` and their counts divided by it, and so are the
///   counts of the links they read (the first `head` links);
/// - the stages after them take single items, and their figures and their
///   links' counts are left as they are. The link between the two parts
///   (link number `head`) is one of these as far as its count goes; its
///   outputs per input are another matter ([`between_parts`]).
///
/// A `head` at or past the number of stages is a chain that is batched from
/// end to end: every stage and every link is rescaled.
fn rescaled(mut profile: Profile, factor: f64, head: usize) -> Profile {
    if factor == 1.0 || factor <= 0.0 || !factor.is_finite() {
        return profile;
    }
    let whole = head >= profile.nodes.len();
    for node in profile.nodes.iter_mut().take(head) {
        node.service_secs *= factor;
        node.cpu_secs *= factor;
        node.off_cpu_secs = node.off_cpu_secs.map(|secs| secs * factor);
        node.items = (node.items as f64 / factor).round() as u64;
    }
    for (number, link) in profile.links.iter_mut().enumerate() {
        if whole || number < head {
            link.items = (link.items as f64 / factor).round() as u64;
        }
    }
    profile
}

/// A profile of a chain whose first `head` stages travel in batches, with
/// the outputs per input of the link between the two parts (link number
/// `head`) set to `per_item`. That link carries the single items its
/// producer makes from messages, and its producer is a function of one
/// item, so the figure is known without being measured: one output per
/// input in a profile whose figures are per input, and as many as a message
/// holds in one whose figures are per message. It is set, not rescaled from
/// what the run measured: a short run may not have measured the link at
/// all, and a run whose batch size changed measured a mixture. A chain
/// batched from end to end has no such link and is returned as it is.
fn between_parts(mut profile: Profile, head: usize, per_item: f64) -> Profile {
    if head < profile.nodes.len()
        && let Some(link) = profile.links.get_mut(head)
    {
        link.outputs_per_input = per_item;
    }
    profile
}


/// A stage made from a function of one item: `f` is called once per input and
/// its result is the stage's one output. The stage has no state. Such a
/// stage is what a described pipeline can batch ([`Batching`]). Give the
/// result to [`Description::stage`] or to a field of a `describe!` pipeline,
/// with a thread setter if it needs one (`map_stage(f).fixed_threads(64)`).
///
/// The stage is named `"map"`; [`NodeSpec::named`] renames it, and
/// [`Description::map`] and `describe!` name it for you.
pub fn map_stage<In, Out, E, F>(f: F) -> NodeSpec<In, Out, E>
where
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
    F: Fn(In) -> Result<Out, E> + Send + Sync + 'static,
{
    let f = Arc::new(f);
    let each = Arc::clone(&f);
    let singly = Arc::clone(&f);
    let unbatching = inline_node(
        "map",
        || -> Result<(), E> { Ok(()) },
        move |_: &mut (), input: Batch<In>, ctx: &mut NodeContext<Out, E>| {
            match input {
                Batch::One(input) => ctx.emit(singly(input)?),
                Batch::Many(inputs) => {
                    for input in inputs {
                        ctx.emit(singly(input)?);
                    }
                }
            }
            Ok(())
        },
    )
    .into_node_spec();
    let batched = inline_node(
        "map",
        || -> Result<(), E> { Ok(()) },
        move |_: &mut (), input: Batch<In>, ctx: &mut NodeContext<Batch<Out>, E>| {
            ctx.emit(match input {
                Batch::One(input) => Batch::One(each(input)?),
                Batch::Many(inputs) => {
                    let mut outputs = Vec::with_capacity(inputs.len());
                    for input in inputs {
                        outputs.push(each(input)?);
                    }
                    Batch::Many(outputs)
                }
            });
            Ok(())
        },
    )
    .into_node_spec();
    inline_node(
        "map",
        || -> Result<(), E> { Ok(()) },
        move |_: &mut (), input: In, ctx: &mut NodeContext<Out, E>| {
            ctx.emit(f(input)?);
            Ok(())
        },
    )
    .into_node_spec()
    .with_batched(batched, unbatching)
}

/// A stage made from a function of one item that also gets a state of its
/// worker: `init` makes the state when a worker starts (a scratch buffer, a
/// connection), and `f` is called with it once per input. Each worker has its
/// own state, and it ends with the worker. See [`map_stage`].
pub fn map_stage_with<In, Out, E, State, Init, F>(init: Init, f: F) -> NodeSpec<In, Out, E>
where
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
    State: Send + 'static,
    Init: Fn() -> Result<State, E> + Send + Sync + 'static,
    F: Fn(&mut State, In) -> Result<Out, E> + Send + Sync + 'static,
{
    let (init, f) = (Arc::new(init), Arc::new(f));
    let (init_batched, each) = (Arc::clone(&init), Arc::clone(&f));
    let (init_unbatching, singly) = (Arc::clone(&init), Arc::clone(&f));
    let unbatching = inline_node(
        "map",
        move || init_unbatching(),
        move |state: &mut State, input: Batch<In>, ctx: &mut NodeContext<Out, E>| {
            match input {
                Batch::One(input) => ctx.emit(singly(state, input)?),
                Batch::Many(inputs) => {
                    for input in inputs {
                        ctx.emit(singly(state, input)?);
                    }
                }
            }
            Ok(())
        },
    )
    .into_node_spec();
    let batched = inline_node(
        "map",
        move || init_batched(),
        move |state: &mut State, input: Batch<In>, ctx: &mut NodeContext<Batch<Out>, E>| {
            ctx.emit(match input {
                Batch::One(input) => Batch::One(each(state, input)?),
                Batch::Many(inputs) => {
                    let mut outputs = Vec::with_capacity(inputs.len());
                    for input in inputs {
                        outputs.push(each(state, input)?);
                    }
                    Batch::Many(outputs)
                }
            });
            Ok(())
        },
    )
    .into_node_spec();
    inline_node(
        "map",
        move || init(),
        move |state: &mut State, input: In, ctx: &mut NodeContext<Out, E>| {
            ctx.emit(f(state, input)?);
            Ok(())
        },
    )
    .into_node_spec()
    .with_batched(batched, unbatching)
}

/// Starts a description of a pipeline that takes `In` and whose stages fail
/// with `E`. Add stages with [`Description::stage`] or [`Description::map`].
/// See the [module documentation](self).
pub fn describe<In, E>() -> Description<In, In, E>
where
    In: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    let builder = PipelineGraphBuilder::<In, E>::new();
    let tail = builder.input();
    let batched = PipelineGraphBuilder::<Batch<In>, E>::new();
    let batched_tail = batched.input();
    Description {
        builder,
        tail,
        batched: Batchable::Whole {
            builder: batched,
            end: WholeEnd::Input(batched_tail),
            stages: 0,
        },
        batching: Batching::default(),
        backlog_limit: BacklogLimit::default(),
        builder_used: false,
        config: PipefitterConfig::default(),
        ordered: false,
        in_flight: None,
        in_flight_bytes: None,
        profile_path: None,
        seed: None,
        stages: 0,
    }
}

/// How many inputs may wait in a described pipeline's queues before the
/// feed is held back ([`Description::backlog_limit`]).
///
/// A run with no in-flight limit has one bound of its own on the input
/// link, which holds a fast source to the first stage. Nothing else in the
/// pipeline is bounded, so a stage quicker than the one after it, or a
/// consumer slower than the pipeline, fills a queue. This limit holds the
/// feed to the whole pipeline and its consumer: it counts what waits in all
/// the links together, the output link included.
///
/// How it is counted depends on the run. One that batches from end to end
/// ([`Batching`]; all its stages are functions of one item) counts its
/// inputs exactly:
/// those taken by the feed whose outputs the consumer has not yet taken,
/// with what workers have in hand, but not the part-filled batch the feed
/// holds. Any other run counts the items in its queues when the feed looks
/// (every few sends; a message of a batched head counts as the inputs a
/// message holds now), so the limit is kept to about, not exactly; items a
/// worker has in hand are not counted, and a stage that emits several
/// outputs for an input fills it that much sooner. Neither is a bound on
/// memory for large inputs: use
/// [`in_flight_bytes`](Description::in_flight_bytes) for that. When [`Outputs`] is
/// dropped the limit is lifted (the run is then a sink and nothing waits
/// for a consumer); the input link keeps its bound.
///
/// # Choosing a value
///
/// Written for whoever sets up the pipeline, a person or a coding agent.
/// Take the first row that applies.
///
/// | The pipeline | Use |
/// |---|---|
/// | Nothing special is known | leave it out (`BacklogLimit::Auto`) |
/// | Inputs or outputs are large (100 KiB or more) | not this: [`in_flight_bytes`](Description::in_flight_bytes), which bounds memory |
/// | The consumer reads in long bursts with long pauses, and the pipeline should go on working through a pause | `BacklogLimit::Inputs(n)`, with `n` the outputs you are willing to hold in memory during the longest pause |
/// | The source must never wait on the consumer (it would drop data, miss a deadline, or stall something upstream), and holding every unread output in memory is acceptable | `BacklogLimit::Unbounded`, and watch the process's memory |
/// | Results are kept until the end and then read at once (you call `start`, send everything, and only then read `Outputs`) | `BacklogLimit::Unbounded`, or [`run`](Description::run), which reads as it sends |
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BacklogLimit {
    /// The feed waits while about 8,192 inputs wait in the queues together
    /// (more when batches are large: never less than a few batches per
    /// core). Memory stays bounded whatever the consumer does. Measured with a
    /// consumer slower than the pipeline, small items, 4 s on one 10-core
    /// Apple machine in December 2026: 46 MiB at the peak, against
    /// 8,707 MiB with no limit, at the same throughput.
    #[default]
    Auto,
    /// The feed waits while about this many inputs wait in the queues
    /// together. The count is kept as given: one smaller than a few
    /// batches per core leaves workers without work ([`Batching`]).
    Inputs(usize),
    /// Only the input link is bounded. Queues after it, and outputs not
    /// yet read, grow without limit when something downstream is slower.
    Unbounded,
}

/// What an input weighs, for [`Description::in_flight_bytes`].
type WeighInput<In> = Box<dyn Fn(&In) -> u64 + Send>;

/// The most inputs the stage that ends the batched part of a chain may be
/// handed in one message. Under an in-flight limit a message is one tagged
/// input of that stage and its inputs are that input's outputs, numbered
/// from zero, so the number only has to leave room for the stages after it
/// to number their own.
const UNBATCH_MOST: u64 = u32::MAX as u64;

/// How much of a description's chain can travel in batches: the stages over
/// batches as far as they go, in a builder of their own beside the one over
/// single items. A chain batches from its first stage up to its first stage
/// that is not a function of one item; the last function stage before that
/// one takes batches and emits single items, and the rest of the chain runs
/// as it would without batching.
enum Batchable<In, Out, E>
where
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    /// Every stage so far is a function of one item.
    Whole {
        builder: PipelineGraphBuilder<Batch<In>, E>,
        end: WholeEnd<In, Out, E>,
        stages: usize,
    },
    /// The chain has a stage that is not; the stages before it are batched.
    Head(BatchedHead<In, Out, E>),
    /// Nothing can be batched, and why.
    No(String),
}

/// Where a chain made wholly of function stages ends.
enum WholeEnd<In, Out, E>
where
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    /// No stage yet: the pipeline's input.
    Input(GraphLink<Batch<Out>>),
    /// The latest stage, not yet in the builder.
    Latest(Latest<In, Out, E>),
}

/// The latest function stage of a chain, held back from the builder until
/// the next stage, or the start, says which form it takes: batches out when
/// a function follows it or it is the last stage, single items out when the
/// stage after it is not a function.
struct Latest<In, Out, E>
where
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    batched: AddStage<In, Batch<Out>, E>,
    unbatching: AddStage<In, Out, E>,
}

/// Adds a stage that was held back to the builder over batches, and returns
/// the link it writes.
type AddStage<In, To, E> = Box<dyn FnOnce(&mut PipelineGraphBuilder<Batch<In>, E>) -> GraphLink<To> + Send>;

/// A chain whose first `stages` stages take batches and whose other stages
/// take single items.
struct BatchedHead<In, Out, E>
where
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    builder: PipelineGraphBuilder<Batch<In>, E>,
    tail: GraphLink<Out>,
    stages: usize,
    /// The stage that ended the batched part, and what about it did.
    ended_by: String,
    /// The first stage after the batched part that works by whole epochs,
    /// if there is one.
    by_epochs: Option<String>,
}

/// The graph a run that batches starts.
enum BatchedChain<In, Out, E>
where
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    /// Batches from end to end.
    Whole(PipelineGraphBuilder<Batch<In>, E>, GraphLink<Batch<Out>>, usize),
    Head(BatchedHead<In, Out, E>),
}

impl<In, Out, E> Batchable<In, Out, E>
where
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    /// The chain with `stage` after it.
    fn then<Next>(self, stage: &NodeSpec<Out, Next, E>) -> Batchable<In, Next, E>
    where
        Next: Send + 'static,
    {
        match self {
            Batchable::No(why) => Batchable::No(why),
            Batchable::Head(mut head) => {
                let tail = head.builder.add_node(head.tail, stage.duplicate());
                Batchable::Head(BatchedHead {
                    builder: head.builder,
                    tail,
                    stages: head.stages,
                    ended_by: head.ended_by,
                    by_epochs: head
                        .by_epochs
                        .or_else(|| stage.works_by_epochs().then(|| stage.name.clone())),
                })
            }
            Batchable::Whole { mut builder, end, stages } => {
                match stage.batched().and_then(|batched| Ok((batched, stage.unbatching(UNBATCH_MOST)?))) {
                    Ok((batched, unbatching)) => {
                        let tail = match end {
                            WholeEnd::Input(link) => link,
                            WholeEnd::Latest(latest) => (latest.batched)(&mut builder),
                        };
                        Batchable::Whole {
                            builder,
                            end: WholeEnd::Latest(Latest {
                                batched: Box::new(move |builder| builder.add_node(tail, batched)),
                                unbatching: Box::new(move |builder| builder.add_node(tail, unbatching)),
                            }),
                            stages: stages + 1,
                        }
                    }
                    Err(why) => {
                        let ended_by = format!("stage `{}` {why}", stage.name);
                        match end {
                            WholeEnd::Input(_) => Batchable::No(ended_by),
                            WholeEnd::Latest(latest) => {
                                let tail = (latest.unbatching)(&mut builder);
                                let tail = builder.add_node(tail, stage.duplicate());
                                Batchable::Head(BatchedHead {
                                    builder,
                                    tail,
                                    stages,
                                    ended_by,
                                    by_epochs: stage.works_by_epochs().then(|| stage.name.clone()),
                                })
                            }
                        }
                    }
                }
            }
        }
    }

    /// The builder over batches, if there is one.
    fn builder(&mut self) -> Option<&mut PipelineGraphBuilder<Batch<In>, E>> {
        match self {
            Batchable::Whole { builder, .. } => Some(builder),
            Batchable::Head(head) => Some(&mut head.builder),
            Batchable::No(_) => None,
        }
    }

    /// The graph to start for a run that batches, or why the run cannot.
    /// `gated` is a run with an in-flight limit: a message is then an epoch,
    /// and a stage after the batched part that works by whole epochs would
    /// be given other epochs than in the run that does not batch.
    fn chain(self, gated: bool) -> Result<BatchedChain<In, Out, E>, String> {
        match self {
            Batchable::No(why) => Err(why),
            Batchable::Whole { end: WholeEnd::Input(_), .. } => Err("the description has no stage".to_string()),
            Batchable::Whole { mut builder, end: WholeEnd::Latest(latest), stages } => {
                let tail = (latest.batched)(&mut builder);
                Ok(BatchedChain::Whole(builder, tail, stages))
            }
            Batchable::Head(head) => match &head.by_epochs {
                Some(name) if gated => Err(format!(
                    "{}, and stage `{name}` after it works by whole epochs, which under an in-flight limit \
                     (`in_flight`, `in_flight_bytes`, `ordered`) would be batches, not inputs",
                    head.ended_by
                )),
                _ => Ok(BatchedChain::Head(head)),
            },
        }
    }
}

/// A chain of stages from `In` to `Out` and what is wanted from running it.
/// Made by [`describe`]; see the [module documentation](self).
pub struct Description<In, Out, E = String>
where
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    builder: PipelineGraphBuilder<In, E>,
    tail: GraphLink<Out>,
    /// The same chain over batches, as far as it can be batched.
    batched: Batchable<In, Out, E>,
    batching: Batching,
    backlog_limit: BacklogLimit,
    /// [`Description::builder`] was called: the graph may hold what a
    /// description by itself never has (a flowline link, a bounded link).
    builder_used: bool,
    config: PipefitterConfig,
    ordered: bool,
    in_flight: Option<usize>,
    in_flight_bytes: Option<(u64, WeighInput<In>)>,
    profile_path: Option<PathBuf>,
    seed: Option<Profile>,
    stages: usize,
}

impl<In, Out, E> Description<In, Out, E>
where
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    /// Adds a stage that takes what the chain gives so far. Anything the
    /// builder's `add_node` takes: a [`Node`](crate::Node), or the result of
    /// `node`, `inline_node`, `keyed_node`, `ordered_node`,
    /// `node_with_state_merge`, [`map_stage`], with any thread setter. A
    /// stage with no thread setter is sized by the scaler, from one worker
    /// up to the pipeline's worker cap.
    ///
    /// A stage that is not a [`map_stage`] or [`map_stage_with`] ends the
    /// part of the chain that travels in batches: the stages before it are
    /// batched, it and the stages after it are not ([`Batching`]).
    pub fn stage<S>(mut self, stage: S) -> Description<In, S::Output, E>
    where
        S: IntoNodeSpec<E, Input = Out>,
    {
        let stage = stage.into_node_spec();
        let batched = self.batched.then(&stage);
        let tail = self.builder.add_node(self.tail, stage);
        Description {
            builder: self.builder,
            tail,
            batched,
            batching: self.batching,
            backlog_limit: self.backlog_limit,
            builder_used: self.builder_used,
            config: self.config,
            ordered: self.ordered,
            in_flight: self.in_flight,
            in_flight_bytes: self.in_flight_bytes,
            profile_path: self.profile_path,
            seed: self.seed,
            stages: self.stages + 1,
        }
    }

    /// Adds a stage that is a function of one item ([`map_stage`]), named
    /// `name`.
    pub fn map<Next, F>(self, name: impl Into<String>, f: F) -> Description<In, Next, E>
    where
        Next: Send + 'static,
        F: Fn(Out) -> Result<Next, E> + Send + Sync + 'static,
    {
        self.stage(map_stage(f).named(name))
    }

    /// Adds a stage that is a function of one item and its worker's state
    /// ([`map_stage_with`]), named `name`.
    pub fn map_with<Next, State, Init, F>(
        self,
        name: impl Into<String>,
        init: Init,
        f: F,
    ) -> Description<In, Next, E>
    where
        Next: Send + 'static,
        State: Send + 'static,
        Init: Fn() -> Result<State, E> + Send + Sync + 'static,
        F: Fn(&mut State, Out) -> Result<Next, E> + Send + Sync + 'static,
    {
        self.stage(map_stage_with(init, f).named(name))
    }

    /// Asks for outputs in input order: everything the first input caused,
    /// then everything the second caused, and so on, the same at any worker
    /// count.
    ///
    /// The run then uses epoch mode with one epoch per input (per message of
    /// several inputs, where the run batches: [`Batching`]), which costs
    /// the sending thread some time per item: on 8 workers, 32 % against
    /// unordered output with items of 2.4 µs and 1.6 % with items of 24 µs
    /// (`examples/ordered_stream_bench.rs`).
    ///
    /// It also limits the inputs in the pipeline at once
    /// ([`Description::in_flight`]). When no limit is given the run sizes
    /// its own: it starts at twice the worker cap and grows to about a
    /// quarter of a second of work at the fastest pace the run has reached
    /// (`IN_FLIGHT_HORIZON`), up to a fixed most. It does not shrink. The
    /// reason for the size is what order costs on a busy machine: one worker
    /// taken off its processor while it holds the oldest input holds back
    /// every input behind it, and the limit is what the other workers can go
    /// on with meanwhile. [`Run::in_flight`] reads the limit. The count
    /// knows nothing of memory: for large items, where a quarter of a
    /// second of them may be more than the machine has, add
    /// [`Description::in_flight_bytes`].
    ///
    /// A stage that emits more than one output for an input must say how
    /// many at most with
    /// [`max_outputs_per_item`](NodeSpec::max_outputs_per_item), as in epoch
    /// mode; the run fails at the first input that emits more. Such outputs
    /// stay together and in the order emitted. What epoch mode refuses, an ordered
    /// description refuses at start: external and device nodes, flowline
    /// links, and a keyed node behind a stage with several workers unless it
    /// is marked commutative.
    pub fn ordered(mut self) -> Self {
        self.ordered = true;
        self
    }

    /// Limits how many inputs are in the pipeline at once: [`Feed::send`]
    /// waits while `inputs` of them have been sent and not yet come out the
    /// end (with everything they caused). This is what holds a fast source
    /// to the pipeline's pace, and with large items it is the bound on
    /// memory: at most `inputs` inputs, and what the stages have made of
    /// them, exist at once, as long as the outputs are read.
    ///
    /// An input holds its place until the consumer has read the last of its
    /// outputs, so outputs waiting to be read count. If [`Outputs`] is
    /// dropped, or the run stops, a waiting `send` returns its error.
    ///
    /// At most 1,048,576: a higher number is taken as that.
    ///
    /// Give at least as many as the workers of the widest stage, or those
    /// workers can never all be busy, and many more than that if the machine
    /// may be busy with other work: with a small limit, a worker that loses
    /// its processor while holding the oldest input stops the whole
    /// pipeline until it runs again. Measured on a 10-core machine beside
    /// ten busy threads, with 0.18 ms of work per input: 7,500 to 10,600
    /// inputs a second at a limit of 16, 10,000 at 64 and 28,000 with no
    /// limit given, against 41,000 to 44,000 at any of them on the quiet
    /// machine. The limit also turns ordered output
    /// on: both are the same mechanism (one epoch per input), so see [`Description::ordered`] for what it
    /// costs and refuses. Without a limit and without `ordered`, the feed
    /// is held back by the backlog limit instead
    /// ([`Description::backlog_limit`]), and outputs come as they finish.
    pub fn in_flight(mut self, inputs: usize) -> Self {
        self.in_flight = Some(inputs.max(1));
        self
    }

    /// Limits the memory of the inputs in the pipeline at once, by a weight
    /// you give each input: [`Feed::send`] waits while the inputs sent and
    /// not yet come out the end weigh `bytes` together and the next would
    /// take them past it. An input heavier than `bytes` is let in when
    /// nothing else is in flight.
    ///
    /// Pipefitter cannot tell how much memory a value holds, nor what the stages
    /// will make of it, so `weigh` has to say: return what one input costs
    /// while it is in the pipeline, counting what the stages make from it
    /// (a path that a stage decodes into a 40 MiB frame weighs 40 MiB, not
    /// the length of the path). The weight is taken once, when the input is
    /// sent, and given back when the consumer has read the last of its
    /// outputs. Nothing checks it against what is allocated.
    ///
    /// This is the limit to set for large items. It applies beside the count
    /// of inputs ([`Description::in_flight`], or the count an ordered run
    /// sizes for itself, which without this may grow to thousands of
    /// inputs): a send waits for both. Like `in_flight` it turns on epoch
    /// mode with one epoch per input, so see [`Description::ordered`] for
    /// what that costs and refuses, and outputs come in input order.
    /// [`Run::in_flight_bytes`] reads the weight in flight.
    pub fn in_flight_bytes<W>(mut self, bytes: u64, weigh: W) -> Self
    where
        W: Fn(&In) -> u64 + Send + 'static,
    {
        self.in_flight_bytes = Some((bytes.max(1), Box::new(weigh)));
        self
    }

    /// How many inputs may wait in the pipeline's queues, outputs not yet
    /// read included, before [`Feed::send`] waits; [`BacklogLimit`] says
    /// what each value is for. It applies to a run with no in-flight limit
    /// (no [`ordered`](Description::ordered), `in_flight` or
    /// `in_flight_bytes`); with one of those, that limit is the bound and
    /// this setting does nothing.
    pub fn backlog_limit(mut self, limit: BacklogLimit) -> Self {
        self.backlog_limit = limit;
        self
    }

    /// Whether the pipeline sends its inputs through the stages in batches,
    /// and who chooses the size. The default, [`Batching::auto`], lets Pipefitter
    /// measure and decide, and holds no input longer than about a
    /// millisecond; [`Batching`] says what batching changes and how to
    /// choose.
    pub fn batching(mut self, batching: Batching) -> Self {
        self.batching = batching;
        self
    }

    /// Keeps a profile of this pipeline in a file. If the file holds a
    /// profile of this graph when the run starts, the run is seeded from it
    /// ([`PipelineGraphBuilder::seed_profile`]); a missing or unreadable
    /// file, or a profile of another graph, means a cold start and is not an
    /// error. When the run finishes and has measured its stages, the file is
    /// replaced with what this run measured, so the profile follows the data
    /// as it changes. [`Finished`] says whether the run was seeded and
    /// whether the file could be written.
    ///
    /// To make the file before the first real run, call
    /// [`Description::train`] on a sample of the input.
    pub fn profile(mut self, path: impl Into<PathBuf>) -> Self {
        self.profile_path = Some(path.into());
        self
    }

    /// Seeds the run from this profile instead of from a file. With both, the
    /// profile given here is the one used, and the file is still written at
    /// the end.
    pub fn seed(mut self, profile: &Profile) -> Self {
        self.seed = Some(profile.clone());
        self
    }

    /// Keeps the pipeline to its threads' share of a busy machine
    /// ([`PipelineGraphBuilder::fair_share`]). By default a pipeline whose
    /// workers are held off the processors by other work asks for more
    /// threads, and what it gains it takes from that work. Set this when the
    /// other work matters more: your own threads in the same process, or a
    /// machine shared with other people.
    pub fn fair_share(mut self) -> Self {
        self.builder.fair_share();
        if let Some(batched) = self.batched.builder() {
            batched.fair_share();
        }
        self
    }

    /// The pipeline's configuration (sample interval, worker cap, CSV
    /// telemetry). The default is `PipefitterConfig::default()`.
    pub fn config(mut self, config: PipefitterConfig) -> Self {
        self.config = config;
        self
    }

    /// The link the last stage added so far writes to (the pipeline's input
    /// before any stage), for the builder calls that take a link.
    pub fn link(&self) -> GraphLink<Out> {
        self.tail
    }

    /// The builder under the description, for what the description has no
    /// call of its own for: budgets and weights on a link
    /// (`budget`, `weigh_link`, `charge_link` with [`Description::link`]),
    /// tracked pools and caches, the deadlock timeout. Do not add nodes
    /// through it, or change the scaler or the epoch settings: the
    /// description sets those when it starts.
    ///
    /// A description whose builder was used batches no stage
    /// ([`Batching`]): what is set here is set on links that carry single
    /// items.
    pub fn builder(&mut self) -> &mut PipelineGraphBuilder<In, E> {
        if !matches!(self.batched, Batchable::No(_)) {
            self.batched = Batchable::No("the builder under the description was used".to_string());
        }
        self.builder_used = true;
        &mut self.builder
    }

    /// Starts the pipeline. Returns the [`Feed`] to send inputs through, the
    /// [`Outputs`] to read, and the [`Run`] to finish with:
    ///
    /// ```
    /// # fn main() -> Result<(), pipefitter::PipefitterError<String>> {
    /// let (mut feed, outputs, run) = pipefitter::describe::<u64, String>()
    ///     .map("double", |x: u64| Ok(x * 2))
    ///     .start()?;
    /// let feeder = std::thread::spawn(move || {
    ///     for x in 0..100u64 {
    ///         if feed.send(x).is_err() { break; }   // the run has stopped
    ///     }
    ///     // dropping `feed` here ends the input
    /// });
    /// let total: u64 = outputs.sum();               // ends when all work is done
    /// feeder.join().unwrap();
    /// run.finish()?;                                // the first error, if any
    /// assert_eq!(total, 9_900);
    /// # Ok(()) }
    /// ```
    ///
    /// Keep the [`Run`], whether or not you call [`Run::finish`]: dropping
    /// it stops the pipeline, and `let (feed, outputs, _) = ...` drops it at
    /// once. The feed then refuses inputs and the outputs end early, with
    /// nothing to say why.
    ///
    /// A description with no stage is refused
    /// ([`PipefitterError::InvalidGraph`]), as is anything the graph's own checks
    /// refuse.
    pub fn start(self) -> crate::Result<Started<In, Out, E>, E> {
        let Description {
            builder,
            tail,
            batched,
            batching,
            backlog_limit,
            builder_used,
            config,
            ordered,
            in_flight,
            in_flight_bytes,
            profile_path,
            seed,
            stages,
        } = self;
        if stages == 0 {
            return Err(PipefitterError::InvalidGraph {
                message: "a description needs at least one stage".to_string(),
            });
        }
        let seed = seed.or_else(|| {
            profile_path
                .as_ref()
                .and_then(|path| Profile::load(path).ok())
        });
        let (most_bytes, weigh) = match in_flight_bytes {
            Some((bytes, weigh)) => (bytes, Some(weigh)),
            None => (u64::MAX, None),
        };
        let wanted = Wanted {
            ordered: ordered || in_flight.is_some() || weigh.is_some(),
            in_flight,
            most_bytes,
        };
        let sample_interval = config.sample_interval;

        // Which graph runs: the stages over single items, or the one whose
        // leading function stages take batches.
        let asked = match batching {
            Batching::Off => None,
            Batching::Auto { hold } => Some((None, hold)),
            Batching::Fixed { items, hold } => Some((Some((items as u64).clamp(1, UNBATCH_MOST) as usize), hold)),
        };
        let (batched, not_batched) = match asked {
            None => (None, None),
            Some((fixed, hold)) => match batched.chain(wanted.ordered) {
                Ok(chain) => (Some((chain, fixed, hold)), None),
                Err(why) if fixed.is_none() => (None, Some(why)),
                Err(why) => {
                    return Err(PipefitterError::InvalidGraph {
                        message: format!("`Batching::Fixed` was asked for and no stage of this pipeline can be batched: {why}"),
                    });
                }
            },
        };
        let (batched_stages, batching_ended_by) = match &batched {
            Some((BatchedChain::Whole(_, _, stages), ..)) => (Some(*stages), None),
            Some((BatchedChain::Head(head), ..)) => (Some(head.stages), Some(head.ended_by.clone())),
            None => (None, None),
        };

        let input_ended = Arc::new(AtomicBool::new(false));
        let (engine, gate, feed_inner, outputs_inner, batcher, backlog): BatchedParts<In, Out, E> = match batched {
            None => {
                let gate = wanted.gate(&config);
                let pipefitter = launch(builder, tail, config, gate.as_deref(), seed.as_ref(), PLAIN_INPUT_BOUND)?;
                if let Some(gate) = &gate {
                    let _ = gate.held.set(pipefitter.source_held());
                }
                let backlog = gate
                    .is_none()
                    .then(|| Arc::new(Backlog::new(pipefitter.backlog_fn(), pipefitter.source_held(), 1, backlog_limit, false, usize::MAX)));
                let (feed, outputs) = match &gate {
                    Some(gate) => (
                        FeedInner::Epochs(pipefitter.epoch_sender()?, Arc::clone(gate), weigh),
                        OutputsInner::Epochs(Box::new(pipefitter.epoch_receiver()), Arc::clone(gate)),
                    ),
                    None => (
                        FeedInner::Plain(pipefitter.sender(), backlog.clone(), 0),
                        OutputsInner::Plain(pipefitter.receiver()),
                    ),
                };
                (Box::new(pipefitter), gate, feed, outputs, None, backlog)
            }
            // Batches from end to end: the outputs come as messages.
            Some((BatchedChain::Whole(builder, tail, _), fixed, hold)) => {
                start_batches(builder, tail, usize::MAX, fixed, hold, backlog_limit, &wanted, config, seed, weigh, |pipefitter, gate| {
                    let source = match gate {
                        Some(gate) => BatchSource::Epochs(Box::new(pipefitter.epoch_receiver()), Arc::clone(gate)),
                        None => BatchSource::Plain(pipefitter.receiver()),
                    };
                    OutputsInner::Batches(source, Vec::new().into_iter())
                })?
            }
            // A batched head: the outputs come singly, as in a run that does
            // not batch, and with a gate an epoch is still a message.
            Some((BatchedChain::Head(head), fixed, hold)) => start_batches(
                head.builder,
                head.tail,
                head.stages,
                fixed,
                hold,
                backlog_limit,
                &wanted,
                config,
                seed,
                weigh,
                |pipefitter, gate| match gate {
                    Some(gate) => OutputsInner::Epochs(Box::new(pipefitter.epoch_receiver()), Arc::clone(gate)),
                    None => OutputsInner::Plain(pipefitter.receiver()),
                },
            )?,
        };

        // The input has ended when the feed is dropped. The pipeline is shut
        // down only once its queues are empty: after a shutdown the scaler
        // no longer shrinks a stage, and a keyed stage no longer grows, for
        // work that is still queued. A run with no gate reads the queues
        // themselves for that, which is quicker than waiting for samples to
        // agree; not when the builder was used, since a flowline link is not
        // in that count.
        let live_queues = (gate.is_none() && !builder_used)
            .then(|| backlog.as_ref().map(|backlog| Arc::clone(&backlog.waiting)))
            .flatten();
        let run_over = Arc::new(AtomicBool::new(false));
        let watcher = {
            let (input_ended, run_over) = (Arc::clone(&input_ended), Arc::clone(&run_over));
            let snapshot = engine.snapshot_handle();
            let shutdown = engine.shutdown_fn();
            let gate = gate.clone();
            let batcher = batcher.clone();
            let watcher_backlog = backlog.clone();
            thread::Builder::new()
                .name("pipe-described-end".to_string())
                .spawn(move || {
                    end_of_input(
                        &input_ended,
                        &run_over,
                        &snapshot,
                        sample_interval,
                        gate.as_deref(),
                        batcher.as_deref().map(|batcher| batcher as &dyn Batches),
                        live_queues.as_deref(),
                    );
                    // The run is ending, for whatever reason: a feed held
                    // back for the backlog must not wait for it to clear.
                    if let Some(backlog) = &watcher_backlog {
                        backlog.end();
                    }
                    shutdown();
                })
                .map_err(|source| PipefitterError::SpawnFailed {
                    worker: "pipe-described-end".to_string(),
                    source,
                })?
        };

        Ok((
            Feed {
                inner: feed_inner,
                ended: input_ended,
                send_held: batcher.clone().map(|batcher| {
                    Box::new(move || {
                        let _ = batcher.flush_now();
                    }) as Box<dyn FnOnce() + Send>
                }),
            },
            Outputs {
                discard: match &outputs_inner {
                    OutputsInner::Plain(receiver) => discard_rest(receiver),
                    OutputsInner::Batches(BatchSource::Plain(receiver), _) => discard_rest(receiver),
                    _ => None,
                },
                inner: outputs_inner,
                backlog: backlog.clone(),
            },
            Run {
                pipefitter: Some(engine),
                profile_path,
                run_over,
                watcher: Some(watcher),
                gate,
                batcher,
                backlog,
                not_batched,
                batched_stages,
                batching_ended_by,
                _marker: PhantomData,
            },
        ))
    }

    /// Runs a finite batch: sends every input, and returns every output once
    /// all the work is done. With [`Description::ordered`] the outputs are in
    /// input order, otherwise in the order they finished. The first error
    /// stops the run and is returned. A profile file
    /// ([`Description::profile`]) is read before and written after, as for
    /// any run.
    pub fn run<I>(self, inputs: I) -> crate::Result<Vec<Out>, E>
    where
        I: IntoIterator<Item = In>,
    {
        let (outputs, _) = self.run_collecting(inputs, true)?;
        Ok(outputs)
    }

    /// A training run: sends every item of `sample` through the pipeline,
    /// drops the outputs, and returns the profile the run measured. With
    /// [`Description::profile`] the profile is also written to that file,
    /// ready for the next start.
    ///
    /// Train on input that looks like the real input: the profile records
    /// what the stages cost on the items they were given. The stages really
    /// run, so a stage with effects (it writes files, calls a service) has
    /// them in a training run too.
    ///
    /// The profile returned has no measurements ([`Profile::is_measured`])
    /// when the sample was too short for the pipeline to take a sample of its
    /// own (it samples every `sample_interval`, 10 ms by default); such a
    /// profile is not written to the file.
    pub fn train<I>(self, sample: I) -> crate::Result<Profile, E>
    where
        I: IntoIterator<Item = In>,
    {
        let (_, finished) = self.run_collecting(sample, false)?;
        Ok(finished.profile)
    }

    fn run_collecting<I>(self, inputs: I, keep: bool) -> crate::Result<(Vec<Out>, Finished), E>
    where
        I: IntoIterator<Item = In>,
    {
        let (mut feed, outputs, run) = self.start()?;
        let collector = thread::Builder::new()
            .name("pipe-collect".to_string())
            .spawn(move || {
                let mut kept = Vec::new();
                for output in outputs {
                    if keep {
                        kept.push(output);
                    }
                }
                kept
            })
            .map_err(|source| PipefitterError::SpawnFailed {
                worker: "pipe-collect".to_string(),
                source,
            })?;
        for input in inputs {
            if feed.send(input).is_err() {
                // The run has stopped; `finish` says why.
                break;
            }
        }
        drop(feed);
        let outputs = collector.join().map_err(|payload| PipefitterError::WorkerPanicked {
            worker: "pipe-collect".to_string(),
            message: crate::panic_payload_to_string(payload),
        })?;
        let finished = run.finish()?;
        Ok((outputs, finished))
    }
}

/// What starting a pipeline gives the run: the pipeline, its gate, the two
/// ends, and for a run that batches its batcher; and the limit on what
/// waits, for a run with no gate.
type BatchedParts<In, Out, E> = (
    Box<dyn Engine<E>>,
    Option<Arc<Gate>>,
    FeedInner<In>,
    OutputsInner<Out>,
    Option<Arc<Batcher<In>>>,
    Option<Arc<Backlog>>,
);

/// Starts the graph of a run that batches: its first `head` stages take
/// messages (all of them when `head` is past the last), and its last stage
/// writes `Sent`s, which `outputs` turns into the run's outputs.
#[allow(clippy::too_many_arguments)]
fn start_batches<In, Sent, Out, E>(
    builder: PipelineGraphBuilder<Batch<In>, E>,
    tail: GraphLink<Sent>,
    head: usize,
    fixed: Option<usize>,
    hold: Duration,
    backlog_limit: BacklogLimit,
    wanted: &Wanted,
    config: PipefitterConfig,
    seed: Option<Profile>,
    weigh: Option<WeighInput<In>>,
    outputs: impl FnOnce(&Pipefitter<Batch<In>, Sent, E>, Option<&Arc<Gate>>) -> OutputsInner<Out>,
) -> crate::Result<BatchedParts<In, Out, E>, E>
where
    In: Send + 'static,
    Sent: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    // The size to start at: the one given, or the one the profile's work
    // per input asks for. The profile's figures are per input; the
    // pipeline's are per message at the stages that take messages.
    let gate = wanted.gate(&config);
    let spread = 2 * thread::available_parallelism().map_or(1, |cores| cores.get());
    let size = fixed
        .or_else(|| seed.as_ref().and_then(|seed| work_per_input(seed, head)).map(batch_for))
        .unwrap_or(1);
    // What a message will hold at the start, which under `Auto` an
    // in-flight limit may make less than the size.
    let first = match &gate {
        Some(gate) if fixed.is_none() => size.min(spread_of(gate.limit_hint(), spread)),
        _ => size,
    };
    let seed = seed.map(|seed| between_parts(rescaled(seed, first as f64, head), head, first as f64));
    let pipefitter = launch(builder, tail, config, gate.as_deref(), seed.as_ref(), PLAIN_INPUT_BOUND)?;
    if let Some(gate) = &gate {
        let _ = gate.held.set(pipefitter.source_held());
    }
    // A profile the pipeline did not take (it is of another graph) says
    // nothing about this one's work: the run is cold, and a cold run starts
    // with single inputs.
    let size = if fixed.is_none() && !pipefitter.seeded() { 1 } else { size };
    // Large batches: every core a message, and as many again.
    let least = 2 * thread::available_parallelism().map_or(1, |cores| cores.get());
    let backlog = gate
        .is_none()
        .then(|| {
            // A run batched from end to end counts its inputs: one output
            // read is one input gone. Behind a batched head the rest of the
            // chain may drop inputs or make several outputs of one, so such
            // a run counts what its links hold.
            let counts_inputs = head == usize::MAX;
            Arc::new(Backlog::new(pipefitter.backlog_fn(), pipefitter.source_held(), least, backlog_limit, counts_inputs, head))
        });
    let link = match &gate {
        Some(_) => BatchLink::Epochs(pipefitter.epoch_sender()?),
        None => BatchLink::Plain(pipefitter.sender()),
    };
    let outputs = outputs(&pipefitter, gate.as_ref());
    let batcher = Arc::new(Batcher {
        state: parking_lot::Mutex::new(BatcherState {
            link,
            weigh,
            buffer: Vec::new(),
            waited: false,
            since_look: 0,
        }),
        measured: parking_lot::Mutex::new(Measured {
            since: Instant::now(),
            stages: Vec::new(),
            inputs: 0,
            messages: 0,
            settling: false,
        }),
        gate: gate.clone(),
        size: AtomicUsize::new(size),
        sizes_itself: fixed.is_none(),
        hold,
        spread,
        head,
        inputs: AtomicU64::new(0),
        messages: AtomicU64::new(0),
        lately: AtomicU64::new(1f64.to_bits()),
        backlog: backlog.clone(),
        stopped: AtomicBool::new(false),
        closing: AtomicBool::new(false),
        profile: pipefitter.profile_handle(),
        unit_scale: pipefitter.unit_scale(),
    });
    // The scaler's figures for the stages that take messages are per
    // message: it is told what a message holds now, which is what the seed
    // was rescaled by, and again whenever that changes.
    batcher.unit_scale.nodes.store(head, Ordering::Relaxed);
    batcher.unit_scale.start.store(batcher.size_now().max(1), Ordering::Relaxed);
    batcher.tell_scaler();
    Ok((
        Box::new(pipefitter),
        gate,
        FeedInner::Batches(Arc::clone(&batcher)),
        outputs,
        Some(batcher),
        backlog,
    ))
}

/// What a description asks of the run besides its stages.
struct Wanted {
    /// One epoch per message: outputs in input order, and a gate.
    ordered: bool,
    in_flight: Option<usize>,
    most_bytes: u64,
}

impl Wanted {
    /// The gate, for a run that has one.
    fn gate(&self, config: &PipefitterConfig) -> Option<Arc<Gate>> {
        if !self.ordered {
            return None;
        }
        Some(Arc::new(match self.in_flight {
            Some(limit) => {
                let limit = limit.min(crate::epoch::WINDOW_MOST);
                Gate::new(limit, limit, self.most_bytes)
            }
            None => {
                let cap = config.global_worker_cap.unwrap_or_else(|| {
                    thread::available_parallelism().map_or(1, |cores| cores.get()) * THREADS_PER_CORE
                });
                let least = (2 * cap).max(64);
                Gate::new(least, least.max(IN_FLIGHT_MOST), self.most_bytes)
            }
        }))
    }
}

/// Starts the pipeline of one of a description's two graphs, in epoch mode
/// if the run has a gate.
fn launch<I, O, E>(
    mut builder: PipelineGraphBuilder<I, E>,
    tail: GraphLink<O>,
    config: PipefitterConfig,
    gate: Option<&Gate>,
    seed: Option<&Profile>,
    input_bound: usize,
) -> crate::Result<Pipefitter<I, O, E>, E>
where
    I: Send + 'static,
    O: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    builder.flow_scaling();
    if let Some(seed) = seed {
        builder.seed_profile(seed);
    }
    if let Some(gate) = gate {
        builder.enable_epochs();
        // The gate is the limit. The epoch window only has to be no
        // smaller than the gate ever gets, and the output link needs no
        // bound: an input holds its place in the gate until the consumer
        // has read the last of its outputs.
        builder.epoch_window(gate.most);
    } else {
        let input = builder.input();
        builder.bounded_link(input, input_bound);
    }
    Pipefitter::start(config, builder.finish(tail))
}

/// The running pipeline, whichever of the two graphs it is.
trait Engine<E>: Send + Sync
where
    E: Debug + Display + Send + 'static,
{
    fn telemetry(&self) -> PipefitterSnapshot;
    fn profile(&self) -> Profile;
    fn profile_handle(&self) -> Arc<parking_lot::Mutex<Profile>>;
    fn seeded(&self) -> bool;
    fn abort(&self);
    fn shutdown(&self);
    fn snapshot_handle(&self) -> Arc<parking_lot::RwLock<PipefitterSnapshot>>;
    fn shutdown_fn(&self) -> Box<dyn Fn() + Send + Sync>;
    fn join(self: Box<Self>) -> crate::Result<(), E>;
}

impl<I, O, E> Engine<E> for Pipefitter<I, O, E>
where
    I: Send + 'static,
    O: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    fn telemetry(&self) -> PipefitterSnapshot {
        self.get_telemetry()
    }
    fn profile(&self) -> Profile {
        Pipefitter::profile(self)
    }
    fn profile_handle(&self) -> Arc<parking_lot::Mutex<Profile>> {
        Pipefitter::profile_handle(self)
    }
    fn seeded(&self) -> bool {
        Pipefitter::seeded(self)
    }
    fn abort(&self) {
        Pipefitter::abort(self);
    }
    fn shutdown(&self) {
        Pipefitter::shutdown(self);
    }
    fn snapshot_handle(&self) -> Arc<parking_lot::RwLock<PipefitterSnapshot>> {
        Pipefitter::snapshot_handle(self)
    }
    fn shutdown_fn(&self) -> Box<dyn Fn() + Send + Sync> {
        Pipefitter::shutdown_fn(self)
    }
    fn join(self: Box<Self>) -> crate::Result<(), E> {
        Pipefitter::join(*self)
    }
}

/// The pipeline's pace in inputs a second, from its own counts.
///
/// It is read from the last stage, which can go no faster than the slowest
/// stage before it lets it, so a burst is never counted as pace: not the
/// source refilling an emptied pipeline (that shows at the first stage), and
/// not a consumer reading off outputs that had waited for it (no stage works
/// for those). The last stage counts its own inputs, which are not the
/// pipeline's when a stage before it emits several per input. The ratio is
/// taken stage by stage, from what each has taken in and what it has made of
/// it: what the next stage has done and what still waits for it. The totals
/// of the first and the last stage alone would count the inputs waiting
/// between them as done, and with those a larger limit lets more in, which
/// would read as a faster pace and make the limit larger again. (An item in
/// a worker's hands is in neither count. There are never more of those than
/// workers, and the limit starts at two inputs for each.)
struct Pace {
    since: Instant,
    last_stage_then: u64,
}

impl Pace {
    fn new() -> Self {
        Self {
            since: Instant::now(),
            last_stage_then: 0,
        }
    }

    /// The pace over the stretch that has just ended, if one has.
    /// `inputs_per_message` is 1 for a pipeline that does not batch.
    /// `unbatched` is for a run whose first stage counts messages and whose
    /// last counts single items: the inputs per message over the whole run,
    /// which is what makes the two totals comparable.
    fn observe(&mut self, snapshot: &PipefitterSnapshot, inputs_per_message: f64, unbatched: Option<f64>) -> Option<f64> {
        let elapsed = self.since.elapsed();
        if elapsed < PACE_STRETCH {
            return None;
        }
        // A description is a chain, its nodes in order, with none external.
        let last = snapshot.nodes.last()?.processed_count;
        let done = last.saturating_sub(self.last_stage_then);
        self.since = Instant::now();
        self.last_stage_then = last;
        // What the last stage takes in for each message the first one does.
        let mut last_per_first = 1.0;
        for pair in snapshot.nodes.windows(2) {
            let taken = pair[0].processed_count;
            let waiting = snapshot.links.get(pair[1].input_link).map_or(0, |link| link.len);
            let made = pair[1].processed_count + waiting as u64;
            if taken == 0 || made == 0 {
                return None;
            }
            last_per_first *= made as f64 / taken as f64;
        }
        let inputs_per_item = unbatched.unwrap_or(inputs_per_message) / last_per_first;
        Some(done as f64 * inputs_per_item / elapsed.as_secs_f64())
    }
}

/// How many samples after the first that showed every queue empty must show
/// it too before a run whose input has ended is taken as done.
const SETTLE_SAMPLES: u64 = 2;

/// Waits for the feed to be dropped and then for the work to be done, or for
/// the run to end another way. With an in-flight limit the work is done when
/// nothing is in flight: every output of every input has been read; if the
/// outputs are not being read, it is taken as done when every node's input
/// queue has read empty over several samples. Without an in-flight limit
/// there is nothing to wait for: the pipeline's shutdown finishes what is
/// queued.
///
/// Meanwhile, for a run that sizes its own in-flight limit, follows the
/// pipeline's pace and makes room for it; and for a run that batches, sends
/// on a batch that has waited its time and keeps the batch size to the work.
fn end_of_input(
    input_ended: &AtomicBool,
    run_over: &AtomicBool,
    snapshot: &parking_lot::RwLock<PipefitterSnapshot>,
    sample_interval: Duration,
    gate: Option<&Gate>,
    batches: Option<&dyn Batches>,
    live_queues: Option<&BacklogFn>,
) {
    let pause = (sample_interval / 2).clamp(Duration::from_millis(1), Duration::from_millis(10));
    let settle = (sample_interval * 4).max(Duration::from_millis(20));
    // A part-filled batch is sent on at the second tick that finds it, so
    // two ticks are the hold and its first input waits between one and two.
    let tick = batches.map(|batches| (batches.hold() / 2).max(Duration::from_micros(100)));
    let mut last_tick = Instant::now();
    // When the queues were first seen empty, and in which sample.
    let mut empty_since: Option<(Instant, u64)> = None;
    let mut pace = Pace::new();
    let mut inputs_then = 0u64;
    let mut messages_then = 0u64;
    loop {
        if run_over.load(Ordering::Acquire) {
            return;
        }
        let (stopping, queued, sample) = {
            let snapshot = snapshot.read();
            if let Some(gate) = gate.filter(|gate| gate.sizes_itself()) {
                let (inputs, messages) = batches.map_or((0, 0), |batches| batches.counts());
                let per_message = if messages > messages_then {
                    (inputs - inputs_then) as f64 / (messages - messages_then) as f64
                } else {
                    1.0
                };
                let unbatched = batches.and_then(|batches| batches.unbatched_mean());
                if let Some(pace) = pace.observe(&snapshot, per_message, unbatched) {
                    gate.grow_for(pace);
                    // A larger limit may let a larger batch through.
                    if let Some(batches) = batches {
                        batches.tell_scaler();
                    }
                    (inputs_then, messages_then) = (inputs, messages);
                }
            }
            let queued: usize = snapshot
                .nodes
                .iter()
                .filter(|node| !node.is_external)
                .filter_map(|node| snapshot.links.get(node.input_link))
                .map(|link| link.len)
                .sum();
            (snapshot.abort_requested || snapshot.shutdown_requested, queued, snapshot.samples)
        };
        if stopping {
            return;
        }
        if let Some(batches) = batches {
            batches.resize();
        }
        let ended = input_ended.load(Ordering::Acquire);
        if ended && gate.is_some_and(|gate| gate.now().0 == 0) {
            return;
        }
        // Nothing waits in any link. What workers have in hand, and what
        // they emit from it, the pipeline's own shutdown finishes.
        if ended && live_queues.is_some_and(|queued| {
            let (_, messages, singles) = queued(usize::MAX);
            messages + singles == 0
        }) {
            return;
        }
        if !ended || queued > 0 {
            empty_since = None;
        } else {
            // By samples and not only by the clock: where the supervisor
            // gets to run late, one old sample from before the inputs were
            // sent would otherwise read as a pipeline that stays empty.
            let (since, first) = *empty_since.get_or_insert_with(|| (Instant::now(), sample));
            if since.elapsed() >= settle && sample >= first + SETTLE_SAMPLES {
                return;
            }
        }
        match (batches, tick) {
            // While batches are being made, wake often enough to keep the
            // hold; otherwise there is nothing held to send on.
            (Some(batches), Some(tick)) if tick < pause && batches.batching() => {
                let until = Instant::now() + pause;
                while Instant::now() < until && !run_over.load(Ordering::Acquire) {
                    thread::sleep(tick);
                    batches.tick();
                    last_tick = Instant::now();
                }
            }
            (Some(batches), Some(tick)) => {
                thread::sleep(pause);
                if last_tick.elapsed() >= tick {
                    batches.tick();
                    last_tick = Instant::now();
                }
            }
            _ => thread::sleep(pause),
        }
    }
}

/// The limit of a run that has no in-flight limit: what waits in all its
/// links together, the output link included. Without it only the input link
/// is bounded, and a stage that is quicker than the one after it, or a
/// consumer slower than the pipeline, fills a queue without end.
///
/// It is a count of what is in the queues, read when the feed looks, so it
/// is kept to about, not exactly. In a run that batches, the links the
/// batched stages read hold messages and the others hold single items; the
/// limits are in inputs either way.
struct Backlog {
    /// What waits on the input link, in the links that hold messages, and
    /// in the others.
    waiting: Arc<BacklogFn>,
    /// The links numbered below this hold messages.
    message_links: usize,
    /// The most inputs that wait in all the links together.
    most: usize,
    /// The most inputs that wait on the input link.
    most_input: usize,
    /// The fewest messages either limit ever comes down to: with large
    /// batches every worker must still find one, with as many again behind.
    least_messages: usize,
    /// Where flow scaling reads how long the feed was held back.
    held: Arc<AtomicU64>,
    /// A run that batches counts its inputs itself: those sent on in
    /// messages, and those whose outputs the consumer has taken. Every
    /// stage of such a run gives one output for one input, so the
    /// difference is what the pipeline holds, whatever the size of the
    /// messages that carry it. A run of single items counts what is in the
    /// queues.
    counts_inputs: bool,
    sent: AtomicU64,
    read: AtomicU64,
    /// The count was given ([`BacklogLimit::Inputs`]) and is kept as given.
    /// The default is raised to a few messages per core when batches are
    /// large, so that no worker goes without.
    given: bool,
    /// The limit on all the links is off: the outputs were dropped. The run
    /// is then a sink, and nothing waits for a consumer. The input link
    /// keeps its limit.
    lifted: AtomicBool,
    /// Inputs a feed of a batched head has sent, for looking every few.
    looks: AtomicU32,
    /// The run is over: no feed waits any more.
    over: AtomicBool,
}

impl Backlog {
    fn new(
        pipefitter_backlog: Arc<BacklogFn>,
        held: Arc<AtomicU64>,
        least_messages: usize,
        limit: BacklogLimit,
        counts_inputs: bool,
        message_links: usize,
    ) -> Self {
        let most = match limit {
            BacklogLimit::Inputs(inputs) => inputs.max(1),
            BacklogLimit::Auto | BacklogLimit::Unbounded => BACKLOG_BOUNDS * PLAIN_INPUT_BOUND,
        };
        Self {
            waiting: pipefitter_backlog,
            message_links,
            most,
            // The input link's own share is never more than the whole.
            most_input: PLAIN_INPUT_BOUND.min(most),
            least_messages,
            held,
            counts_inputs,
            given: matches!(limit, BacklogLimit::Inputs(_)),
            sent: AtomicU64::new(0),
            read: AtomicU64::new(0),
            // Unbounded is the limit lifted from the start: the input link
            // keeps its bound, as it always had one.
            lifted: AtomicBool::new(limit == BacklogLimit::Unbounded),
            looks: AtomicU32::new(0),
            over: AtomicBool::new(false),
        }
    }

    /// Waits while the queues hold their most, for a run that counts what
    /// is in them. `per_message` is how many inputs a message carries now.
    /// A run that counts its inputs waits here only for the input link.
    fn hold(&self, per_message: usize) {
        let per_message = per_message.max(1);
        // A count that was given is kept as given.
        let most = if self.given {
            (self.most / per_message).max(1)
        } else {
            (self.most / per_message).max(BACKLOG_BOUNDS * self.least_messages)
        };
        let most_input = (self.most_input / per_message).max(self.least_messages);
        self.wait_while(|| {
            let (input, messages, singles) = (self.waiting)(self.message_links);
            // Single items count as the messages they would fill.
            let all = messages + singles.div_ceil(per_message);
            input >= most_input
                || (!self.counts_inputs && all >= most && !self.lifted.load(Ordering::Relaxed))
        });
    }

    /// Waits while the links hold the most inputs, for a run with a batched
    /// head: messages on the head's links count as the inputs a message has
    /// held lately (`per_message`), items on the others singly.
    fn hold_queued(&self, per_message: f64) {
        let most = self.most_held(per_message);
        self.wait_while(|| {
            let (_, messages, singles) = (self.waiting)(self.message_links);
            messages as f64 * per_message + singles as f64 >= most && !self.lifted.load(Ordering::Relaxed)
        });
    }

    /// The most inputs that wait in all the links of a run that batches,
    /// its messages holding `per_message` lately. With large batches the
    /// default is never less than a few messages per core, or workers would
    /// go without. What a message may hold does not count: one that is
    /// flushed or sent on for its time holds far fewer, and a limit raised
    /// for full ones would let a hundred thousand inputs in.
    fn most_held(&self, per_message: f64) -> f64 {
        if self.given {
            self.most as f64
        } else {
            (self.most as f64).max((BACKLOG_BOUNDS * self.least_messages) as f64 * per_message.max(1.0))
        }
    }

    /// Waits while the pipeline holds its most inputs, for a run that
    /// counts them: before an input is taken, whoever sends it on later.
    #[inline]
    fn hold_inputs(&self, per_message: f64) {
        if !self.counts_inputs {
            return;
        }
        let most = self.most_held(per_message) as u64;
        let full = || {
            let held = self
                .sent
                .load(Ordering::Relaxed)
                .saturating_sub(self.read.load(Ordering::Relaxed));
            held >= most && !self.lifted.load(Ordering::Relaxed)
        };
        if full() {
            self.wait_while(full);
        }
    }

    /// Sleeps in short steps while `full`, and tells flow scaling of each
    /// step as it is taken, so that a long wait is seen while it lasts and
    /// not as one burst at its end.
    fn wait_while(&self, full: impl Fn() -> bool) {
        while !self.over.load(Ordering::Relaxed) && full() {
            let started = Instant::now();
            thread::sleep(BACKLOG_PAUSE);
            self.held.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }

    fn lift(&self) {
        self.lifted.store(true, Ordering::Relaxed);
    }

    fn end(&self) {
        self.over.store(true, Ordering::Relaxed);
    }
}

/// What the watcher asks of a batcher, whatever its input type.
trait Batches {
    /// The longest an input waits in a part-filled batch.
    fn hold(&self) -> Duration;
    /// Whether inputs may be waiting in a part-filled batch.
    fn batching(&self) -> bool;
    /// Sends on a part-filled batch that the last tick already found.
    fn tick(&self);
    /// Inputs and messages sent so far.
    fn counts(&self) -> (u64, u64);
    /// For a run whose last stage takes single items: inputs per message
    /// over the run so far. `None` for a run batched from end to end.
    fn unbatched_mean(&self) -> Option<f64>;
    /// Sets the batch size from the work per input measured since the last
    /// time, when the size is the run's to choose.
    fn resize(&self);
    /// Tells flow scaling the inputs to a message now. Call it straight
    /// after anything that may have changed them (the size, or the in-flight
    /// limit that bounds it): the scaler has to know of a larger message
    /// before it measures one, or it takes the message for a slower stage.
    fn tell_scaler(&self);
}

/// Where a batcher sends its messages.
enum BatchLink<In> {
    Plain(PipefitterSender<Batch<In>>),
    /// One epoch per message.
    Epochs(EpochSender<Batch<In>>),
}

/// Groups the inputs of a run that batches into messages. The feed adds
/// inputs; the watcher sends on a batch that has waited its time, and for
/// `Batching::Auto` sets the size.
struct Batcher<In> {
    state: parking_lot::Mutex<BatcherState<In>>,
    gate: Option<Arc<Gate>>,
    /// Inputs to a message now. At 1 an input is sent as it comes.
    size: AtomicUsize,
    /// `Batching::Auto`: the size follows the measured work.
    sizes_itself: bool,
    hold: Duration,
    /// With an in-flight limit, `Auto` puts at most the limit over this in a
    /// batch: twice the cores, so that every core can have a batch with as
    /// many again waiting.
    spread: usize,
    /// The stages that take messages: the first this many, or every stage
    /// when it is `usize::MAX`. The others take single items.
    head: usize,
    inputs: AtomicU64,
    messages: AtomicU64,
    /// Inputs per message over the last few messages (an `f64`'s bits): what
    /// those that wait in the links hold. Written under the lock.
    lately: AtomicU64,
    /// The limit on what waits in the links, for a run with no gate.
    backlog: Option<Arc<Backlog>>,
    /// The run takes no more input. Not under the lock: a feed waiting at
    /// the gate holds that, and stopping the run must not wait for it.
    stopped: AtomicBool,
    /// The input is ending: sends are refused from now, though what is held
    /// may still be sent on. Set before the limit on what waits is lifted
    /// for the end, so that a feed it was holding does not pour in.
    closing: AtomicBool,
    /// The pipeline's own profile, whose figures are per message.
    profile: Arc<parking_lot::Mutex<Profile>>,
    /// Where flow scaling reads the inputs to a message, so that what it
    /// judges the batched stages against follows a change of size.
    unit_scale: Arc<UnitScale>,
    /// `Auto`: the totals when the size was last looked at. Only the watcher uses it; it is not under the feed's lock,
    /// which a feed that sends without pause hardly lets go of.
    measured: parking_lot::Mutex<Measured>,
}

/// What a batcher had counted when it last looked at its size.
struct Measured {
    since: Instant,
    /// Per stage, as totals: seconds taken up by the clock, processor
    /// seconds, and messages finished.
    stages: Vec<(f64, f64, u64)>,
    inputs: u64,
    messages: u64,
    /// The size was changed at the last look: the stretch since is not
    /// judged.
    settling: bool,
}

struct BatcherState<In> {
    link: BatchLink<In>,
    weigh: Option<WeighInput<In>>,
    buffer: Vec<In>,
    /// The watcher's last tick found what is held now, and left it.
    waited: bool,
    /// Single inputs sent since the feed last looked at the backlog.
    since_look: u32,
}

impl<In> Batcher<In>
where
    In: Send + 'static,
{
    fn send(&self, input: In) -> Result<(), SendInputError> {
        // Before the lock, so that the watcher can still send on what is
        // held while this waits; and for every input, so that the limit
        // holds whoever sends the message it ends up in.
        if let Some(backlog) = &self.backlog {
            if backlog.counts_inputs {
                backlog.hold_inputs(self.lately());
            } else if backlog.looks.fetch_add(1, Ordering::Relaxed) % BACKLOG_LOOK_EVERY == 0 {
                // A batched head: what the links hold, looked at every few
                // inputs whatever becomes of them.
                backlog.hold_queued(self.lately());
            }
        }
        let mut state = self.state.lock();
        if self.stopped.load(Ordering::Acquire) || self.closing.load(Ordering::Acquire) {
            return Err(SendInputError);
        }
        if let Some(gate) = &self.gate {
            let weight = state.weigh.as_ref().map_or(0, |weigh| weigh(&input));
            if !gate.try_enter(weight) {
                // Room comes only from outputs being read, and the outputs
                // of the inputs held here cannot come before they are sent.
                self.flush(&mut state)?;
                if !gate.enter(weight) {
                    return Err(SendInputError);
                }
            }
        }
        let size = self.size_now();
        if size <= 1 && state.buffer.is_empty() {
            state.since_look += 1;
            if state.since_look >= BACKLOG_LOOK_EVERY {
                state.since_look = 0;
                self.hold_for_backlog();
            }
            return self.send_message(&mut state, Batch::One(input), 1);
        }
        if state.buffer.capacity() == 0 {
            // No more than the most an automatic batch holds: a fixed size
            // may be far larger than what ever comes to be held.
            state.buffer.reserve(size.min(BATCH_MOST));
        }
        state.buffer.push(input);
        if state.buffer.len() >= size {
            // A batch is many inputs: look every time.
            self.hold_for_backlog();
            self.flush(&mut state)?;
        }
        Ok(())
    }

    /// Waits while the input link holds its most. Only the feed's own
    /// sends wait; a batch the watcher sends on for its time does not. What
    /// the whole pipeline holds is limited where an input is taken
    /// ([`Backlog::hold_inputs`]).
    fn hold_for_backlog(&self) {
        if let Some(backlog) = &self.backlog {
            backlog.hold(self.size_now());
        }
    }

    /// Inputs to a message now: the size, and under `Auto` with an
    /// in-flight limit no more than the limit over `spread`.
    fn size_now(&self) -> usize {
        let size = self.size.load(Ordering::Relaxed);
        match &self.gate {
            Some(gate) if self.sizes_itself => size.min(spread_of(gate.limit_hint(), self.spread)),
            _ => size,
        }
    }

    /// Sends on what is held, if anything.
    fn flush(&self, state: &mut BatcherState<In>) -> Result<(), SendInputError> {
        match state.buffer.len() {
            0 => Ok(()),
            1 => {
                let input = state.buffer.pop().expect("one input is held");
                self.send_message(state, Batch::One(input), 1)
            }
            count => {
                let inputs = std::mem::take(&mut state.buffer);
                self.send_message(state, Batch::Many(inputs), count)
            }
        }
    }

    fn send_message(&self, state: &mut BatcherState<In>, message: Batch<In>, count: usize) -> Result<(), SendInputError> {
        state.waited = false;
        if let Some(backlog) = &self.backlog {
            backlog.sent.fetch_add(count as u64, Ordering::Relaxed);
        }
        self.inputs.fetch_add(count as u64, Ordering::Relaxed);
        self.messages.fetch_add(1, Ordering::Relaxed);
        let lately = self.lately() + (count as f64 - self.lately()) * MESSAGE_ALPHA;
        self.lately.store(lately.to_bits(), Ordering::Relaxed);
        let sent = match &mut state.link {
            BatchLink::Plain(sender) => sender.send(message),
            BatchLink::Epochs(sender) => {
                if let Some(gate) = &self.gate {
                    gate.batch_sent(count);
                }
                let epoch = sender.current_epoch();
                sender
                    .send(message)
                    .and_then(|_| sender.close_epoch(epoch))
                    .map_err(|_| SendInputError)
            }
        };
        if sent.is_err() {
            self.stopped.store(true, Ordering::Release);
            state.buffer.clear();
        }
        sent
    }

    /// Sends on what is held, for the feed.
    fn flush_now(&self) -> Result<(), SendInputError> {
        let mut state = self.state.lock();
        if self.stopped.load(Ordering::Acquire) {
            return Err(SendInputError);
        }
        self.flush(&mut state)
    }

    /// Refuses sends from now, without the lock: a feed that keeps sending
    /// could keep the lock from this thread for as long as it is tried for.
    fn close(&self) {
        self.closing.store(true, Ordering::Release);
    }

    /// The end of the input: what is held is sent on unless the run is being
    /// thrown away, and later sends fail. It does not wait for a feed that
    /// is in `send` on another thread: such a feed holds nothing while it
    /// waits, and its send fails or is the last to go in.
    fn stop(&self, send_held: bool) {
        if self.stopped.load(Ordering::Acquire) {
            return;
        }
        self.close();
        // The watcher holds the lock for a moment at a time; a feed in
        // `send` may hold it until the pipeline has room, which with the
        // outputs unread never comes. Long enough for a feed that was let
        // go a moment ago to send on the batch it has in hand.
        if send_held && let Some(mut state) = self.state.try_lock_for(Duration::from_secs(2)) {
            let _ = self.flush(&mut state);
            // Under the lock: a send that comes next sees it, and cannot
            // put an input in a buffer nobody will send on.
            self.stopped.store(true, Ordering::Release);
            return;
        }
        self.stopped.store(true, Ordering::Release);
    }

    /// Inputs per message over the last few messages; 1 before the first.
    fn lately(&self) -> f64 {
        f64::from_bits(self.lately.load(Ordering::Relaxed))
    }

    /// Inputs per message over the run so far; 1 before the first message.
    fn mean(&self) -> f64 {
        let (inputs, messages) = self.counts();
        if messages == 0 { 1.0 } else { inputs as f64 / messages as f64 }
    }
}

impl<In> Batches for Batcher<In>
where
    In: Send + 'static,
{
    fn hold(&self) -> Duration {
        self.hold
    }

    fn batching(&self) -> bool {
        self.size_now() > 1
    }

    fn tick(&self) {
        // A feed that holds the lock is sending, or waiting at the gate
        // with nothing held.
        let Some(mut state) = self.state.try_lock() else {
            return;
        };
        if self.stopped.load(Ordering::Acquire) || state.buffer.is_empty() {
            return;
        }
        // What is held goes at the second tick that finds it: its first
        // input has then waited between one tick and two.
        if state.waited {
            let _ = self.flush(&mut state);
        } else {
            state.waited = true;
        }
    }

    fn counts(&self) -> (u64, u64) {
        (self.inputs.load(Ordering::Relaxed), self.messages.load(Ordering::Relaxed))
    }

    fn unbatched_mean(&self) -> Option<f64> {
        (self.head != usize::MAX).then(|| self.mean())
    }

    fn tell_scaler(&self) {
        self.unit_scale.units.store(self.size_now().max(1), Ordering::Relaxed);
    }

    fn resize(&self) {
        if !self.sizes_itself {
            return;
        }
        // Of the stages that take messages (the others do not travel in
        // batches, and their work is no part of a batch's):
        // each stage's time taken up and messages finished so far, and the
        // inputs and messages sent. All are totals, so their differences
        // over a stretch give the work per message at each stage, and the
        // inputs per message, as long as one batch size held through it (the
        // stretch after a change of size is passed over). A stage is measured by its own count of messages, not by what was sent:
        // what the feed sends in a stretch and what the stages finish in it
        // differ by whatever the queues took up or gave back.
        //
        // Only the clock and processor figures are totals over the run. The
        // time off the processors for the work itself is the scaler's
        // latest estimate, so it is added as it stands and not differenced.
        let (stages, off_cpu): (Vec<(f64, f64, u64)>, Vec<f64>) = {
            let profile = self.profile.lock();
            profile
                .nodes
                .iter()
                .take(self.head)
                .map(|node| {
                    let items = node.items as f64;
                    (
                        (node.service_secs * items, node.cpu_secs * items, node.items),
                        node.off_cpu_secs.unwrap_or(0.0),
                    )
                })
                .unzip()
        };
        let (inputs, messages) = self.counts();
        let mut measured = self.measured.lock();
        // The first look comes sooner: a run that starts cold sends single
        // inputs until it.
        let stretch = if measured.messages == 0 { BATCH_FIRST_LOOK } else { PACE_STRETCH };
        if measured.since.elapsed() < stretch {
            return;
        }
        if measured.stages.len() != stages.len() {
            measured.stages = vec![(0.0, 0.0, 0); stages.len()];
        }
        let sent_messages = messages - measured.messages;
        let sent_inputs = inputs - measured.inputs;
        let mut per_message = 0.0;
        for (((clock, cpu, done), (clock_then, cpu_then, done_then)), off_cpu) in
            stages.iter().zip(&measured.stages).zip(&off_cpu)
        {
            if done <= done_then || clock <= clock_then {
                // A stage finished nothing: the stretch goes on.
                return;
            }
            let finished = (done - done_then) as f64;
            let clock = (clock - clock_then) / finished;
            let cpu = (cpu - cpu_then) / finished;
            // As `work_of`: processor time and the time off the processors
            // for the work itself where those were measured, else the clock.
            per_message += if cpu > 0.0 { clock.min(cpu + off_cpu) } else { clock };
        }
        if sent_messages == 0 || sent_inputs < BATCH_MEASURE_INPUTS {
            return;
        }
        let settling = std::mem::replace(
            &mut *measured,
            Measured {
                since: Instant::now(),
                stages,
                inputs,
                messages,
                settling: false,
            },
        )
        .settling;
        drop(measured);
        if settling {
            return;
        }
        let per_input = per_message * sent_messages as f64 / sent_inputs as f64;
        let wanted = BATCH_WORK.as_secs_f64() / per_input;
        let now = self.size.load(Ordering::Relaxed);
        // Up when twice the size is wanted, down when under half of it: a
        // measurement that wavers about a power of two, or about the least
        // size worth batching, does not move the size back and forth. A
        // size up to twice what is wanted costs nothing that shows.
        if wanted >= 2.0 * now as f64 || wanted < 0.5 * now as f64 {
            let size = batch_for(per_input);
            self.size.store(size, Ordering::Relaxed);
            self.tell_scaler();
            // The next stretch is of both sizes: messages of the old one
            // are still being finished while the new one is sent.
            self.measured.lock().settling = true;
            if size <= 1 && let Some(mut state) = self.state.try_lock() {
                // Nothing fills a batch any more, and the watcher stops
                // ticking for one: what is held goes now.
                let _ = self.flush(&mut state);
            }
        }
    }
}

/// The in-flight limit: a count of inputs sent whose outputs the consumer
/// has not yet read to the end, and the most that count may be.
struct Gate {
    state: parking_lot::Mutex<GateState>,
    freed: parking_lot::Condvar,
    /// The limit, to read without the lock.
    limit_hint: AtomicUsize,
    /// The limit never falls below this, nor rises above `most`. Equal when
    /// the limit was given.
    least: usize,
    most: usize,
    /// The most the inputs in flight may weigh together; `u64::MAX` when no
    /// weight limit was given.
    most_bytes: u64,
    /// Where flow scaling reads how long feeds waited here; set once the
    /// pipeline is started.
    held: std::sync::OnceLock<Arc<AtomicU64>>,
}

struct GateState {
    in_flight: usize,
    limit: usize,
    /// What the inputs in flight weigh together, and each one's weight in
    /// the order sent, which is the order they leave in.
    bytes: u64,
    weights: VecDeque<u64>,
    /// In a run that batches: the inputs in each message in flight, in the
    /// order sent.
    batches: VecDeque<usize>,
    /// The run takes no more input: it ended, failed or was stopped, or its
    /// outputs were dropped.
    closed: bool,
}

/// The longest a feed waits at the gate before flow scaling is told of it.
const GATE_HELD_STEP: Duration = Duration::from_millis(5);

impl Gate {
    fn new(least: usize, most: usize, most_bytes: u64) -> Self {
        let least = least.max(1);
        Self {
            state: parking_lot::Mutex::new(GateState {
                in_flight: 0,
                limit: least,
                bytes: 0,
                weights: VecDeque::new(),
                batches: VecDeque::new(),
                closed: false,
            }),
            freed: parking_lot::Condvar::new(),
            held: std::sync::OnceLock::new(),
            limit_hint: AtomicUsize::new(least),
            least,
            most: most.max(least),
            most_bytes,
        }
    }

    fn weighs(&self) -> bool {
        self.most_bytes != u64::MAX
    }

    /// Takes a place for one input of `weight`, waiting while either limit
    /// is reached. An input heavier than the whole weight limit goes in when
    /// nothing is in flight. `false` when the run takes no more input.
    fn enter(&self, weight: u64) -> bool {
        let mut state = self.state.lock();
        // Flow scaling counts the wait as demand it did not see arrive. It
        // is told in steps, so that a long wait is seen while it lasts and
        // not as one burst at its end.
        while !state.closed && self.full(&state, weight) {
            let started = Instant::now();
            self.freed.wait_for(&mut state, GATE_HELD_STEP);
            if let Some(held) = self.held.get() {
                held.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
        if state.closed {
            return false;
        }
        self.take(&mut state, weight);
        true
    }

    /// Takes a place for one input of `weight` if there is one now. `false`
    /// when there is none, and when the run takes no more input.
    fn try_enter(&self, weight: u64) -> bool {
        let mut state = self.state.lock();
        if state.closed || self.full(&state, weight) {
            return false;
        }
        self.take(&mut state, weight);
        true
    }

    fn full(&self, state: &GateState, weight: u64) -> bool {
        state.in_flight >= state.limit
            || (state.in_flight > 0 && state.bytes.saturating_add(weight) > self.most_bytes)
    }

    fn take(&self, state: &mut GateState, weight: u64) {
        state.in_flight += 1;
        if self.weighs() {
            state.bytes = state.bytes.saturating_add(weight);
            state.weights.push_back(weight);
        }
    }

    /// In a run that batches: a message of `inputs` inputs, each of which
    /// has taken its place, is about to be sent.
    fn batch_sent(&self, inputs: usize) {
        self.state.lock().batches.push_back(inputs);
    }

    /// In a run that batches: the consumer has read the last output of the
    /// oldest message in flight, and its inputs give their places back.
    fn batch_left(&self) {
        let mut state = self.state.lock();
        let inputs = state.batches.pop_front().unwrap_or(1);
        state.in_flight = state.in_flight.saturating_sub(inputs);
        for _ in 0..inputs {
            if let Some(weight) = state.weights.pop_front() {
                state.bytes = state.bytes.saturating_sub(weight);
            }
        }
        drop(state);
        // With weights, room for one heavy input may be room for several
        // light ones, but there is one feed, so one waiter.
        self.freed.notify_one();
    }

    fn limit_hint(&self) -> usize {
        self.limit_hint.load(Ordering::Relaxed)
    }

    /// Gives a place back: the consumer has read the last output of the
    /// oldest input in flight, or, in a run that batches, of the oldest
    /// message, whose inputs all give their places back.
    fn leave(&self) {
        self.batch_left();
    }

    fn bytes_now(&self) -> (u64, u64) {
        (self.state.lock().bytes, self.most_bytes)
    }

    /// Whether the limit was left to the run to size.
    fn sizes_itself(&self) -> bool {
        self.most > self.least
    }

    /// Makes room for `IN_FLIGHT_HORIZON` of work at `pace` inputs a second,
    /// if that is more than there is. The limit only grows: it follows the
    /// fastest pace the pipeline has reached, not the latest, because on a
    /// machine that has just become busy the latest is low for the very
    /// pauses the limit is there to ride out.
    fn grow_for(&self, pace: f64) {
        let wanted = (pace * IN_FLIGHT_HORIZON.as_secs_f64()).ceil() as usize;
        let limit = wanted.clamp(self.least, self.most);
        let mut state = self.state.lock();
        if limit > state.limit {
            state.limit = limit;
            self.limit_hint.store(limit, Ordering::Relaxed);
            drop(state);
            self.freed.notify_all();
        }
    }

    fn close(&self) {
        self.state.lock().closed = true;
        self.freed.notify_all();
    }

    fn now(&self) -> (usize, usize) {
        let state = self.state.lock();
        (state.in_flight, state.limit)
    }
}

enum FeedInner<In> {
    /// The sender, the limit on what waits in the links, and the sends
    /// since the feed last looked at it.
    Plain(PipefitterSender<In>, Option<Arc<Backlog>>, u32),
    Epochs(EpochSender<In>, Arc<Gate>, Option<WeighInput<In>>),
    Batches(Arc<Batcher<In>>),
}

/// The input side of a started [`Description`]. Dropping it ends the input:
/// the pipeline finishes what it holds and then stops, and [`Outputs`] ends.
/// Move it to the thread that produces the inputs. There is one feed per
/// run; for several producer threads, send through a channel of your own
/// into one feeding thread, or use the builder with `epoch_sources`.
pub struct Feed<In> {
    inner: FeedInner<In>,
    ended: Arc<AtomicBool>,
    /// In a run that batches: sends on what is held, for when the feed is
    /// dropped.
    send_held: Option<Box<dyn FnOnce() + Send>>,
}

impl<In> Feed<In>
where
    In: Send + 'static,
{
    /// Sends one input. Waits while the pipeline is full: while the
    /// in-flight limit is reached, or, without one, while the input link is
    /// at its bound or as many inputs wait in the pipeline's queues as the
    /// backlog limit allows ([`BacklogLimit`]), outputs not yet read
    /// included. So read [`Outputs`] on another thread while sending: a
    /// loop that sends everything and reads afterwards waits here for ever
    /// once the limit is reached. The error means the run has stopped (it failed or was
    /// aborted) and takes no more input; [`Run::finish`] says why.
    ///
    /// In a run that batches ([`Batching`]) the input may be held for a
    /// moment for others to join it; [`Feed::flush`] sends it on now.
    pub fn send(&mut self, input: In) -> Result<(), SendInputError> {
        match &mut self.inner {
            FeedInner::Batches(batcher) => batcher.send(input),
            FeedInner::Plain(sender, backlog, since_look) => {
                if let Some(backlog) = backlog {
                    *since_look += 1;
                    if *since_look >= BACKLOG_LOOK_EVERY {
                        *since_look = 0;
                        backlog.hold(1);
                    }
                }
                sender.send(input)
            }
            FeedInner::Epochs(sender, gate, weigh) => {
                let weight = weigh.as_ref().map_or(0, |weigh| weigh(&input));
                if !gate.enter(weight) {
                    return Err(SendInputError);
                }
                let epoch = sender.current_epoch();
                sender.send(input).map_err(|_| SendInputError)?;
                sender.close_epoch(epoch).map_err(|_| SendInputError)
            }
        }
    }
}

impl<In> Feed<In>
where
    In: Send + 'static,
{
    /// Sends on any inputs held to fill a batch, without waiting for the
    /// batch to fill or for its time to run out. Call it where the source
    /// knows nothing more is coming for a while (the end of a request, a
    /// socket that has gone quiet). It does nothing in a run that does not
    /// batch. The error is [`Feed::send`]'s.
    pub fn flush(&mut self) -> Result<(), SendInputError> {
        match &self.inner {
            FeedInner::Batches(batcher) => batcher.flush_now(),
            _ => Ok(()),
        }
    }
}

impl<In> Drop for Feed<In> {
    fn drop(&mut self) {
        // What is held goes first: the input has not ended before it.
        if let Some(send_held) = self.send_held.take() {
            send_held();
        }
        self.ended.store(true, Ordering::Release);
    }
}

enum OutputsInner<Out> {
    Plain(PipefitterReceiver<Out>),
    Epochs(Box<EpochReceiver<Out>>, Arc<Gate>),
    /// Messages of a run that batches, and what is left of the one being
    /// read.
    Batches(BatchSource<Out>, std::vec::IntoIter<Out>),
}

enum BatchSource<Out> {
    Plain(PipefitterReceiver<Batch<Out>>),
    Epochs(Box<EpochReceiver<Batch<Out>>>, Arc<Gate>),
}

/// The output side of a started [`Description`]: an iterator that waits for
/// each output and ends when the run is over, which is after the [`Feed`] was
/// dropped and all the work is done, or when the run failed or was aborted
/// ([`Run::finish`] says which). Read it to the end, and while the feed is
/// sending: outputs not yet read count against the in-flight limit, or
/// without one against the backlog limit ([`BacklogLimit`]), and a pipeline
/// whose outputs are not read stops taking input. Dropping it instead lifts
/// the backlog limit, and the run goes on as a sink; with an in-flight
/// limit the feed's sends then fail.
pub struct Outputs<Out> {
    inner: OutputsInner<Out>,
    backlog: Option<Arc<Backlog>>,
    /// Reads the outputs that are still to come and throws them away, for a
    /// run that goes on without its reader. `None` once they have all been
    /// read, and for a run with a gate, which ends instead.
    discard: Option<Discard>,
}

type Discard = Box<dyn FnOnce() + Send + Sync>;

/// What `Outputs` leaves behind when it is dropped before the end.
fn discard_rest<T: Send + 'static>(receiver: &PipefitterReceiver<T>) -> Option<Discard> {
    let receiver = receiver.clone();
    Some(Box::new(move || while receiver.recv().is_ok() {}))
}

impl<Out> Outputs<Out>
where
    Out: Send + 'static,
{
    /// The next output, waiting for it; `None` when the run is over.
    pub fn recv(&mut self) -> Option<Out> {
        match &mut self.inner {
            OutputsInner::Plain(receiver) => {
                let output = receiver.recv().ok();
                if output.is_none() {
                    self.discard = None;
                }
                output
            }
            OutputsInner::Epochs(receiver, gate) => loop {
                match receiver.recv() {
                    Ok(EpochEvent::Item { value, .. }) | Ok(EpochEvent::Untagged(value)) => {
                        return Some(value);
                    }
                    // Every output of one input has been read, or of one
                    // message in a run whose leading stages batch.
                    Ok(EpochEvent::EndOfEpoch { .. }) => gate.leave(),
                    Err(_) => {
                        // The run is over; a feed still waiting must not.
                        gate.close();
                        return None;
                    }
                }
            },
            OutputsInner::Batches(source, rest) => loop {
                if let Some(output) = rest.next() {
                    return Some(output);
                }
                let message = match source {
                    BatchSource::Plain(receiver) => match receiver.recv() {
                        Ok(message) => message,
                        Err(_) => {
                            self.discard = None;
                            return None;
                        }
                    },
                    BatchSource::Epochs(receiver, gate) => match receiver.recv() {
                        Ok(EpochEvent::Item { value, .. }) | Ok(EpochEvent::Untagged(value)) => value,
                        // Every output of one message has been read.
                        Ok(EpochEvent::EndOfEpoch { .. }) => {
                            gate.batch_left();
                            continue;
                        }
                        Err(_) => {
                            gate.close();
                            return None;
                        }
                    },
                };
                // Taken from the pipeline: no longer part of what it holds.
                let count = match &message {
                    Batch::One(_) => 1,
                    Batch::Many(outputs) => outputs.len(),
                };
                if let Some(backlog) = &self.backlog {
                    backlog.read.fetch_add(count as u64, Ordering::Relaxed);
                }
                match message {
                    Batch::One(output) => return Some(output),
                    Batch::Many(outputs) => *rest = outputs.into_iter(),
                }
            },
        }
    }
}

impl<Out> Drop for Outputs<Out> {
    fn drop(&mut self) {
        // With nobody to read the outputs, nothing would ever leave the
        // gate: the feed is told the run takes no more input.
        if let OutputsInner::Epochs(_, gate) | OutputsInner::Batches(BatchSource::Epochs(_, gate), _) = &self.inner {
            gate.close();
        }
        // Without a gate the run goes on as a sink: its outputs are thrown
        // away as they come, and none of them waits to be read.
        if let Some(backlog) = &self.backlog {
            backlog.lift();
        }
        // If no thread can be had the outputs stay queued until the run ends.
        if let Some(discard) = self.discard.take() {
            let _ = thread::Builder::new()
                .name("pipe-discard-outputs".to_string())
                .spawn(discard);
        }
    }
}

impl<Out> Iterator for Outputs<Out>
where
    Out: Send + 'static,
{
    type Item = Out;

    fn next(&mut self) -> Option<Out> {
        self.recv()
    }
}

/// What [`Description::start`] returns: where the inputs go, where the
/// outputs come from, and the handle to the run.
pub type Started<In, Out, E = String> = (Feed<In>, Outputs<Out>, Run<In, Out, E>);

/// What a finished run reports ([`Run::finish`]).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Finished {
    /// What the run measured about its stages ([`Pipefitter::profile`]).
    pub profile: Profile,
    /// Whether the run started from a profile ([`Pipefitter::seeded`]).
    pub seeded: bool,
    /// Whether the profile file ([`Description::profile`]) was written:
    /// `None` when no file was asked for or the run measured nothing,
    /// `Some(Ok(()))` when it was written, and `Some(Err(reason))` when
    /// writing failed, which does not fail the run.
    pub profile_saved: Option<Result<(), String>>,
    /// Inputs per message over the run, at the stages that take messages
    /// ([`Finished::batched_stages`]), for a run that could batch
    /// ([`Batching`]): 1 when it never did. `None` for a run in which no
    /// stage could, or with `Batching::Off`.
    pub batch_mean: Option<f64>,
    /// Why a run under `Batching::Auto` could batch no stage: its first
    /// stage is not a function of one item, the builder was used, or under
    /// an in-flight limit a stage after the batched part works by whole
    /// epochs. `None` when some stage could, and with `Batching::Off`.
    pub not_batched: Option<String>,
    /// How many of the pipeline's stages, counted from the first, were given
    /// their inputs in messages that may hold several: every stage when all
    /// are functions of one item, otherwise the stages before the first one
    /// that is not. The stages after them were given single items. `None`
    /// when no stage could be batched, and with `Batching::Off`. It says
    /// what could travel in batches, not that it did: under `Auto` a run
    /// whose inputs are heavy sends them singly all the same
    /// ([`Finished::batch_mean`]).
    pub batched_stages: Option<usize>,
    /// The stage that ended the batched part, by name, and what about it
    /// did, when the batched part is not the whole pipeline. `None` when
    /// every stage is batched or none is.
    pub batching_ended_by: Option<String>,
}

/// A started [`Description`]: the handle to watch it, stop it and finish it.
pub struct Run<In, Out, E = String>
where
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    pipefitter: Option<Box<dyn Engine<E>>>,
    profile_path: Option<PathBuf>,
    run_over: Arc<AtomicBool>,
    watcher: Option<thread::JoinHandle<()>>,
    gate: Option<Arc<Gate>>,
    batcher: Option<Arc<Batcher<In>>>,
    backlog: Option<Arc<Backlog>>,
    not_batched: Option<String>,
    batched_stages: Option<usize>,
    batching_ended_by: Option<String>,
    _marker: PhantomData<fn(In) -> Out>,
}

impl<In, Out, E> Run<In, Out, E>
where
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    fn pipefitter(&self) -> &dyn Engine<E> {
        self.pipefitter.as_deref().expect("the pipeline is there until `finish`")
    }

    /// The pipeline's telemetry ([`Pipefitter::get_telemetry`]). In a run that
    /// batches ([`Batching`]), what it counts per item it counts per
    /// message at the stages that take messages
    /// ([`Run::batched_stages`]) and on the links they read:
    /// `processed_count`, `service_time`, queue lengths.
    pub fn telemetry(&self) -> PipefitterSnapshot {
        self.pipefitter().telemetry()
    }

    /// What the run has measured so far ([`Pipefitter::profile`]), per input
    /// whether or not the run batches.
    pub fn profile(&self) -> Profile {
        self.per_input(self.pipefitter().profile())
    }

    /// A profile of the pipeline, whose figures are per message at the
    /// stages that take messages, as figures per input at every stage.
    fn per_input(&self, profile: Profile) -> Profile {
        match &self.batcher {
            Some(batcher) => between_parts(rescaled(profile, 1.0 / batcher.mean(), batcher.head), batcher.head, 1.0),
            None => profile,
        }
    }

    /// Inputs to a message now, for a run that can batch ([`Batching`]): 1
    /// while it does not. `None` for a run in which no stage can, or with
    /// `Batching::Off`; [`Run::not_batched`] says which.
    pub fn batch_size(&self) -> Option<usize> {
        self.batcher.as_ref().map(|batcher| batcher.size_now())
    }

    /// Why a run under `Batching::Auto` can batch no stage, if it cannot
    /// ([`Finished::not_batched`]).
    pub fn not_batched(&self) -> Option<&str> {
        self.not_batched.as_deref()
    }

    /// How many of the pipeline's stages, counted from the first, are given
    /// their inputs in messages that may hold several
    /// ([`Finished::batched_stages`]).
    pub fn batched_stages(&self) -> Option<usize> {
        self.batched_stages
    }

    /// The stage that ended the batched part and what about it did, when the
    /// batched part is not the whole pipeline
    /// ([`Finished::batching_ended_by`]).
    pub fn batching_ended_by(&self) -> Option<&str> {
        self.batching_ended_by.as_deref()
    }

    /// Whether the run started from a profile ([`Pipefitter::seeded`]).
    pub fn seeded(&self) -> bool {
        self.pipefitter().seeded()
    }

    /// Stops the run at once and discards queued work ([`Pipefitter::abort`]).
    /// [`Feed::send`] then fails and [`Outputs`] ends. As with the pipeline
    /// itself, [`Run::finish`] after an abort returns `Ok` unless a stage
    /// had failed.
    pub fn abort(&self) {
        if let Some(batcher) = &self.batcher {
            batcher.stop(false);
        }
        if let Some(gate) = &self.gate {
            gate.close();
        }
        if let Some(backlog) = &self.backlog {
            backlog.end();
        }
        self.pipefitter().abort();
    }

    /// Inputs in flight now and the limit on them, for a run with an
    /// in-flight limit ([`Description::in_flight`], or the one an ordered
    /// run sizes for itself); `None` for a run without.
    pub fn in_flight(&self) -> Option<(usize, usize)> {
        self.gate.as_ref().map(|gate| gate.now())
    }

    /// What the inputs in flight weigh now and the limit on that, for a run
    /// with [`Description::in_flight_bytes`]; `None` for a run without.
    pub fn in_flight_bytes(&self) -> Option<(u64, u64)> {
        self.gate
            .as_ref()
            .filter(|gate| gate.weighs())
            .map(|gate| gate.bytes_now())
    }

    /// Ends the run and returns its report, or the error that stopped it.
    ///
    /// Call it after [`Outputs`] has ended. Called earlier, it stops the
    /// input first (as [`Pipefitter::shutdown`] does: what is queued still
    /// finishes, and sends through the [`Feed`] fail from then on) and waits
    /// for the work to finish, which needs the outputs to be read, or
    /// dropped, by then.
    ///
    /// When the run measured its stages and a profile file was asked for
    /// ([`Description::profile`]), the file is written here.
    pub fn finish(mut self) -> crate::Result<Finished, E> {
        let pipefitter = self.pipefitter.take().expect("the pipeline is there until `finish`");
        let profile_cell = pipefitter.profile_handle();
        let seeded = pipefitter.seeded();
        if let Some(gate) = &self.gate {
            gate.close();
        }
        match &self.batcher {
            Some(batcher) => {
                // Sends are refused first: a feed that was waiting for room
                // would otherwise send freely once the wait is ended.
                batcher.close();
                // Then the wait is ended, so that a feed waiting with a
                // batch in hand sends it on and lets go of the lock.
                if let Some(backlog) = &self.backlog {
                    backlog.end();
                }
                // Inputs a feed was told were sent are sent, though held
                // for a batch; and before the watcher is told the run is
                // over, because it then shuts the pipeline down and nothing
                // more can be sent.
                batcher.stop(true);
                self.run_over.store(true, Ordering::Release);
                pipefitter.shutdown();
            }
            None => {
                self.run_over.store(true, Ordering::Release);
                pipefitter.shutdown();
                // After the shutdown: a feed that was waiting then finds
                // its send refused, where it would have sent freely.
                if let Some(backlog) = &self.backlog {
                    backlog.end();
                }
            }
        }
        if let Some(watcher) = self.watcher.take() {
            let _ = watcher.join();
        }
        pipefitter.join()?;
        // After the threads have gone: the last workers' measurements are
        // published as the supervisor ends.
        let profile = self.per_input(profile_cell.lock().clone());
        let profile_saved = match &self.profile_path {
            Some(path) if profile.is_measured() => {
                Some(profile.save(path).map_err(|error| error.to_string()))
            }
            _ => None,
        };
        Ok(Finished {
            profile,
            seeded,
            profile_saved,
            batch_mean: self.batcher.as_ref().map(|batcher| batcher.mean()),
            not_batched: self.not_batched.take(),
            batched_stages: self.batched_stages,
            batching_ended_by: self.batching_ended_by.take(),
        })
    }
}

impl<In, Out, E> Drop for Run<In, Out, E>
where
    In: Send + 'static,
    Out: Send + 'static,
    E: Debug + Display + Send + 'static,
{
    fn drop(&mut self) {
        // A run dropped without `finish` is stopped: its threads would
        // otherwise outlive it.
        self.run_over.store(true, Ordering::Release);
        if let Some(batcher) = &self.batcher {
            batcher.stop(false);
        }
        if let Some(gate) = &self.gate {
            gate.close();
        }
        if let Some(backlog) = &self.backlog {
            backlog.end();
        }
        if let Some(pipefitter) = self.pipefitter.take() {
            pipefitter.abort();
            if let Some(watcher) = self.watcher.take() {
                let _ = watcher.join();
            }
            let _ = pipefitter.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_is_not_taken_as_done_on_one_old_sample() {
        // The supervisor has not run since before the inputs were sent, so
        // its figures still show every queue empty.
        let idle = describe::<u64, String>().map("work", |x: u64| Ok(x)).start().unwrap();
        let mut old = idle.2.telemetry();
        drop(idle.0);
        assert_eq!(idle.1.count(), 0);
        idle.2.finish().unwrap();
        (old.shutdown_requested, old.abort_requested) = (false, false);
        old.links.iter_mut().for_each(|link| link.len = 0);
        let snapshot = Arc::new(parking_lot::RwLock::new(old));
        let done = Arc::new(AtomicBool::new(false));
        let waiting = {
            let (snapshot, done) = (Arc::clone(&snapshot), Arc::clone(&done));
            thread::spawn(move || {
                let (ended, over) = (AtomicBool::new(true), AtomicBool::new(false));
                end_of_input(&ended, &over, &snapshot, Duration::from_millis(1), None, None, None);
                done.store(true, Ordering::Release);
            })
        };
        // Ten times as long as the queues have to stay empty for.
        thread::sleep(Duration::from_millis(200));
        assert!(!done.load(Ordering::Acquire), "taken as done with no new sample");
        // New samples show the queues empty too: now it is.
        snapshot.write().samples += SETTLE_SAMPLES;
        waiting.join().unwrap();
    }

    #[test]
    fn the_batch_is_a_quarter_millisecond_of_work_as_a_power_of_two() {
        // Nothing measured, or nonsense: single inputs.
        assert_eq!(batch_for(0.0), 1);
        assert_eq!(batch_for(f64::NAN), 1);
        // 100 µs an input: two and a half would fit, which is not worth it.
        assert_eq!(batch_for(100e-6), 1);
        // Just over 30 µs: under eight fit.
        assert_eq!(batch_for(32e-6), 1);
        assert_eq!(batch_for(31e-6), 8);
        // 3 µs: 83 fit.
        assert_eq!(batch_for(3e-6), 64);
        assert_eq!(batch_for(1e-6), 128);
        // Near nothing: the most.
        assert_eq!(batch_for(1e-9), BATCH_MOST);
    }

    #[test]
    fn a_profile_goes_from_inputs_to_messages_and_back() {
        let names = ["a".to_string(), "b".to_string()];
        let mut profile = Profile::empty("g".to_string(), &names, 3);
        profile.nodes[0].items = 6_400;
        profile.nodes[0].service_secs = 2e-6;
        profile.nodes[0].cpu_secs = 1e-6;
        profile.nodes[0].off_cpu_secs = Some(5e-7);
        profile.links[1].items = 6_400;
        profile.links[1].outputs_per_input = 1.0;
        // The work is the processor time and the time the work itself keeps
        // a worker off the processors, not the time by the clock.
        assert_eq!(work_per_input(&profile, usize::MAX), Some(1.5e-6));
        let mut by_the_clock = profile.clone();
        by_the_clock.nodes[0].cpu_secs = 0.0;
        assert_eq!(work_per_input(&by_the_clock, usize::MAX), Some(2e-6));

        let per_message = rescaled(profile.clone(), 64.0, usize::MAX);
        assert_eq!(per_message.nodes[0].items, 100);
        assert!((per_message.nodes[0].service_secs - 128e-6).abs() < 1e-12);
        assert!((per_message.nodes[0].cpu_secs - 64e-6).abs() < 1e-12);
        assert!((per_message.nodes[0].off_cpu_secs.unwrap() - 32e-6).abs() < 1e-12);
        assert_eq!(per_message.links[1].items, 100);
        assert_eq!(per_message.links[1].outputs_per_input, 1.0);
        assert_eq!(per_message.graph, profile.graph);

        let back = rescaled(per_message, 1.0 / 64.0, usize::MAX);
        assert_eq!(back.nodes[0].items, 6_400);
        assert!((back.nodes[0].service_secs - 2e-6).abs() < 1e-12);
        // A profile with no measurements has no work per input.
        assert_eq!(work_per_input(&Profile::empty("g".to_string(), &names, 3), usize::MAX), None);
    }

    #[test]
    fn a_partly_batched_profile_is_rescaled_stage_by_stage() {
        // Three stages; the first two take messages, the third single items.
        let names = ["a".to_string(), "b".to_string(), "c".to_string()];
        let mut profile = Profile::empty("g".to_string(), &names, 4);
        for (node, micros) in [(0, 1.0), (1, 2.0), (2, 50.0)] {
            profile.nodes[node].items = 6_400;
            profile.nodes[node].service_secs = micros * 1e-6;
            profile.nodes[node].cpu_secs = micros * 1e-6;
            profile.nodes[node].off_cpu_secs = Some(0.0);
        }
        for link in &mut profile.links {
            link.items = 6_400;
            link.outputs_per_input = 1.0;
        }
        // A batch is sized by the work of the stages it travels through.
        assert_eq!(work_per_input(&profile, 2), Some(3e-6));
        assert!((work_per_input(&profile, usize::MAX).unwrap() - 53e-6).abs() < 1e-12);

        let per_message = rescaled(profile.clone(), 64.0, 2);
        // The batched stages: 64 inputs to an item.
        assert_eq!(per_message.nodes[0].items, 100);
        assert!((per_message.nodes[1].service_secs - 128e-6).abs() < 1e-12);
        // The stage after them is as it was.
        assert_eq!(per_message.nodes[2], profile.nodes[2]);
        // The links the batched stages read hold messages; the link between
        // the parts and the output link hold single items.
        assert_eq!(per_message.links[0].items, 100);
        assert_eq!(per_message.links[1].items, 100);
        assert_eq!(per_message.links[2], profile.links[2]);
        assert_eq!(per_message.links[3], profile.links[3]);
        // The link between the parts gets 64 items for each message its
        // producer takes.
        let per_message = between_parts(per_message, 2, 64.0);
        assert_eq!((per_message.links[2].items, per_message.links[2].outputs_per_input), (6_400, 64.0));

        // And back, as a run writes it: per input, whatever the run measured
        // on the link between the parts (here, as in a run whose size
        // changed, not what one size would give).
        let mut measured = per_message;
        measured.links[2].outputs_per_input = 41.5;
        let back = between_parts(rescaled(measured, 1.0 / 64.0, 2), 2, 1.0);
        assert_eq!(back.links, profile.links);
        assert_eq!(back.nodes[0].items, 6_400);
        assert!((back.nodes[1].service_secs - 2e-6).abs() < 1e-12);
        // So it seeds a run at another batch size than it was written at.
        let at_eight = between_parts(rescaled(back.clone(), 8.0, 2), 2, 8.0);
        assert!((at_eight.nodes[0].service_secs - 8e-6).abs() < 1e-12);
        assert_eq!(at_eight.links[2].outputs_per_input, 8.0);
        assert_eq!(at_eight.nodes[2], profile.nodes[2]);
        // A chain batched from end to end has no link between parts.
        assert_eq!(between_parts(back.clone(), usize::MAX, 9.0), back);
        assert_eq!(between_parts(back.clone(), 3, 9.0), back);
    }

    /// A real run: a stage that sleeps 1.5 ms an input, started from a
    /// profile at batches of four and fed as fast as it takes. Just after
    /// the start, the batch size becomes sixteen, so that a message takes
    /// four times what the profile, as it was given to the scaler, says a
    /// message takes. That is when a seeded stage is judged against its
    /// profile: once it has taken its planned workers in one step and run
    /// steadily at them. It must not be taken for a stage that got slower:
    /// a ceiling made up from the larger messages takes half its workers
    /// away at once, to check it.
    ///
    /// The scaler judges by the clock, so on a machine whose timers run late
    /// a step can look as if it had gained nothing: three tries.
    #[test]
    fn a_seeded_waiting_stage_keeps_its_workers_when_the_batch_grows() {
        let mut tries = Vec::new();
        for _ in 0..3 {
            let (before, fewest, trace) = workers_when_the_batch_grows();
            if fewest * 4 >= before * 3 {
                return;
            }
            tries.push(format!("{before} workers after the step, {fewest} at the fewest after it: {trace:?}"));
        }
        panic!("{}", tries.join("\n"));
    }

    /// The workers after the step, the fewest in the time after it, and all
    /// the counts read in that time.
    fn workers_when_the_batch_grows() -> (usize, usize, Vec<usize>) {
        let chain = || {
            describe::<u64, String>()
                .map("wait", |x: u64| {
                    thread::sleep(Duration::from_micros(1_500));
                    Ok(x)
                })
                .batching(Batching::fixed(4))
                .config(PipefitterConfig::default().global_worker_cap(48))
        };
        let profile = chain().train(0..12_000u64).unwrap();
        let wait = profile.node("wait").unwrap();
        assert!(wait.service_secs >= 0.0015, "per input: {} s", wait.service_secs);
        assert!(wait.off_cpu_secs.is_some_and(|secs| secs >= 0.001), "the profile is of a stage that waits: {wait:?}");

        let (mut feed, outputs, run) = chain().seed(&profile).start().unwrap();
        assert!(run.seeded());
        // The batch size changes, and the scaler is told.
        let batcher = run.batcher.as_ref().unwrap();
        batcher.size.store(16, Ordering::Relaxed);
        batcher.tell_scaler();

        let stop = Arc::new(AtomicBool::new(false));
        let feeder = {
            let stop = Arc::clone(&stop);
            thread::spawn(move || {
                let mut x = 0u64;
                while !stop.load(Ordering::Relaxed) && feed.send(x).is_ok() {
                    x += 1;
                }
            })
        };
        let reader = thread::spawn(move || outputs.count());
        let workers = || run.telemetry().nodes[0].active_threads;

        // The step the seeded stage takes on its profile's figures.
        let started = Instant::now();
        while workers() < 24 && started.elapsed() < Duration::from_secs(10) {
            thread::sleep(Duration::from_millis(2));
        }
        let before = workers();
        assert!(before >= 24, "the seeded stage took {before} workers");
        // And the time after it in which it is judged. (Without the scaler
        // being told, on the machine this was written on: 48 workers for
        // 70 ms, then 24 for 150 ms, in 4 runs of 4; told, 48 throughout.)
        let mut fewest = before;
        let mut trace = Vec::new();
        let watched = Instant::now();
        while watched.elapsed() < Duration::from_millis(700) {
            thread::sleep(Duration::from_millis(10));
            let now = workers();
            fewest = fewest.min(now);
            trace.push(now);
        }
        stop.store(true, Ordering::Relaxed);
        feeder.join().unwrap();
        let finished = run.finish().unwrap();
        reader.join().unwrap();
        assert!(finished.batch_mean.unwrap() > 12.0, "messages of sixteen: {:?}", finished.batch_mean);
        (before, fewest, trace)
    }

    #[test]
    fn a_message_gives_back_the_places_of_all_its_inputs() {
        let gate = Gate::new(5, 5, 10);
        // Five inputs of weight 2 in two messages, of three and of two.
        for _ in 0..5 {
            assert!(gate.try_enter(2));
        }
        assert!(!gate.try_enter(2), "the gate is full");
        gate.batch_sent(3);
        gate.batch_sent(2);
        assert_eq!((gate.now(), gate.bytes_now()), ((5, 5), (10, 10)));
        gate.batch_left();
        assert_eq!((gate.now(), gate.bytes_now()), ((2, 5), (4, 10)));
        assert!(gate.try_enter(2));
        gate.batch_left();
        assert_eq!((gate.now(), gate.bytes_now()), ((1, 5), (2, 10)));
        gate.close();
        assert!(!gate.try_enter(1), "a closed gate lets nothing in");
    }
}
