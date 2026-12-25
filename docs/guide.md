# The guide

How each part of Pipefitter works. If you are new to it, start with the [README](../README.md). [Tuning](tuning.md) is about making a pipeline run well, and [Device nodes](device-nodes.md) is the guide to GPUs. The doc comments on [docs.rs](https://docs.rs/pipefitter) give each signature and its exact behaviour.

- [Core ideas](#core-ideas)
- [Which part to use](#which-part-to-use)
  - [By job](#by-job)
  - [By need](#by-need)
  - [What works together](#what-works-together)
  - [Cargo features](#cargo-features)
- [Writing nodes](#writing-nodes)
- [Building graphs](#building-graphs)
- [Feeding and collecting](#feeding-and-collecting)
- [Scaling](#scaling)
- [Starting from an earlier run (profiles)](#starting-from-an-earlier-run-profiles)
- [Ordered results (epoch mode)](#ordered-results-epoch-mode)
- [A pipeline from a description](#a-pipeline-from-a-description)
  - [What to set, and when](#what-to-set-and-when)
  - [Batching in a described pipeline](#batching-in-a-described-pipeline)
- [Stateful nodes](#stateful-nodes)
- [Keyed nodes](#keyed-nodes)
- [Memory budgets](#memory-budgets)
- [External nodes and routing](#external-nodes-and-routing)
- [Device nodes](#device-nodes)
- [Reusable buffers](#reusable-buffers)
- [Errors, panics and cancellation](#errors-panics-and-cancellation)
- [Telemetry](#telemetry)
- [Channel backends](#channel-backends)
- [Checking memory in your own tests](#checking-memory-in-your-own-tests)
- [Not built](#not-built)

## Core ideas

```mermaid
flowchart LR
  input([input]) --> parse --> score --> output([output])
```

- **Node:** one stage. It takes one input at a time and emits zero or more outputs through its `NodeContext`. Each worker running a node has its own state, made by `init` and ended by `cleanup`.
- **Link:** the queue between two nodes. Links are unbounded unless you bound them by count (`bounded_link`), by bytes (`byte_bounded_link`) or through a budget (`charge_link`).
- **Graph:** nodes and links, built with `PipelineGraphBuilder`. A link read by two nodes is a **fork**: each item goes to one of them (work sharing, not broadcast). A link written by two nodes is a **join**.
- **Workers:** threads from one pool. The supervisor moves them between nodes as load changes, within each node's limits.
- **Lifecycle:** `Pipefitter::start`, then send inputs (`sender()`) and read outputs (`receiver()`), then `shutdown()` (stop taking input and finish what is queued) or `abort()` (stop now), then `join()`, which returns the failure that stopped the run, if any. `run_all` does the whole cycle for a finite batch.

## Which part to use

### By job

Each row names an example that is a complete, checked program for that case. Copy it and change the stages.

| Your job | Start from | What it shows |
|---|---|---|
| A chain of stages, and you would rather say what you want (results in order, a limit on what is in flight, a profile) than build it | [`described`](../examples/described.rs) | `describe!` and `Description`: no thread counts, link bounds or shutdown code |
| A finite batch: parse, do expensive work, aggregate, one result at the end | [`batch_aggregate`](../examples/batch_aggregate.rs) | Flow scaling with no thread counts, skipped bad records counted, merged state from `join_merged()`, a report of what ran |
| Large items (images, tiles, buffers) under a memory cap | [`memory_chain`](../examples/memory_chain.rs), then [`large_items`](../examples/large_items.rs) | The budget layout that holds a cap through a chain of stages, charging before allocating, a start that refuses an impossible budget |
| A live source that must not be delayed by a slow pipeline | [`live_feed`](../examples/live_feed.rs) | `try_send` into a bounded input, dropping and counting, a blocking stage, graceful stop and cancel |
| Results that must be identical on every run, from one or several producer threads | [`epoch_sources`](../examples/epoch_sources.rs), [`ordered_results`](../examples/ordered_results.rs) | Epoch mode, one sender per producer, an ordered node, a slow consumer |
| Very many small items through a few plain functions (parse, convert, check) | [`described_batching`](../examples/described_batching.rs) for the figures; any `describe()` chain of `map` stages | A described pipeline batches such inputs by itself |
| Different kinds of item, or two consumers for every item | [`routing`](../examples/routing.rs) | Batching small items, pass-through routing, chained consumers (Pipefitter has no broadcast) |
| A slow blocking call between CPU stages (a remote service, a database) with a limit on calls in flight | [`live_feed`](../examples/live_feed.rs) for the shape; no example of its own | `fixed_threads(limit)` on the calling stage, flow scaling for the rest. For results in input order: epoch mode with one item per epoch and a window well above the limit |
| State per key (per file, per customer, per sensor) | [`keyed_groups`](../examples/keyed_groups.rs) | A keyed node |
| State per key whose order matters, fed by several producers or a stage with several workers (sessions per user from an interleaved stream) | [`epoch_sources`](../examples/epoch_sources.rs) | Epoch mode and an `ordered_node` that keeps a map by key. A keyed node alone has no order per key behind several workers |
| A GPU or other submit-and-poll device as one stage | [`device_node`](../examples/device_node.rs), [the device guide](device-nodes.md) | A device node between CPU stages, budgets around it, a failed device, a stuck device, run-time tuning |
| A stage driven by your own thread or runtime | [`external_node_pipeline`](../examples/external_node_pipeline.rs) | An external node |

### By need

| You need | Use | Section |
|---|---|---|
| A parallel map, results in input order | `parallel_map` | [Feeding and collecting](#feeding-and-collecting) |
| Stages with different, unknown or changing costs | `flow_scaling()` | [Scaling](#scaling) |
| A chain of stages from a description, with order, an in-flight limit and a profile file handled for you | `describe!`, `describe()`, `Description`, `map_stage` | [Described pipelines](#a-pipeline-from-a-description) |
| A pipeline that knows its stages' costs before its first item | `pipefitter.profile()`, `Profile::save`, `builder.seed_profile(..)` | [Profiles](#starting-from-an-earlier-run-profiles) |
| One known bottleneck, the rest kept fed around it | `anchor(..)` (default scaler) | [Scaling](#scaling) |
| Fixed thread counts and the lowest overhead | `fixed_mode()` + `fixed_threads(n)` | [Scaling](#scaling) |
| Identical results at any worker count | `enable_epochs()`, `ordered_node`, `epoch_join` | [Ordered results](#ordered-results-epoch-mode) |
| A sum, histogram or model built across all items | `node_with_state_merge` + `finish_with_merged_state` | [Stateful nodes](#stateful-nodes) |
| Per-key state (per file, per batch, per sensor) | `keyed_node` | [Keyed nodes](#keyed-nodes) |
| Large items without running out of memory | `budget`, `charge_link`, `Pool`, `Cache` | [Memory budgets](#memory-budgets) |
| To skip and count bad items instead of stopping | `on_error(OnError::Skip)` (feature `error-policy`) | [Errors](#errors-panics-and-cancellation) |
| A source that must not stall | `bounded_link` on the input + `try_send` | [Feeding and collecting](#feeding-and-collecting) |
| Your own thread or runtime as one stage | `add_external_node` | [External nodes](#external-nodes-and-routing) |
| A GPU or other submit/poll device, batched with work in flight | `device::spawn` (feature `device`) | [Device nodes](#device-nodes) |
| Split work between two kinds of worker by queue | `add_single_thread_weighted_branch` | [External nodes](#external-nodes-and-routing) |
| See what each stage is doing | `get_telemetry()`, CSV log | [Telemetry](#telemetry), [finding the limit](tuning.md#finding-what-limits-a-run) |

### What works together

Features not listed here combine freely. ✓ works, ✗ refused when the pipeline starts, "per link" means refused only for the same link: a graph may have a flowline link in one place and a budget, a bound or a keyed node in another.

| | Builder | Epoch mode | Flowline links | Flow scaling | Fixed mode |
|---|---|---|---|---|---|
| Plain nodes, forks, joins | ✓ | ✓ | ✓ | ✓ | ✓ |
| State merge / returned state | ✓ | untested | ✓ | ✓ | ✓ |
| External nodes and device nodes | ✓ | ✗ | ✓ | ✓ | ✓ |
| Flowline links | ✓ | ✗ | | ✓ | ✓ |
| Bounded links | ✓ | ✓ | per link | ✓ | ✓ |
| Budgets, weighted links, pools, caches | ✓ | ✓ (pools, caches untested) | per link | ✓ | ✓ |
| Keyed nodes | ✓ | ✓ if each key's items arrive in a fixed order ([details](#ordered-results-epoch-mode)) | per link | ✓ | ✓ |
| Flow scaling / fixed mode | ✓ | ✓ | ✓ | | |

### Cargo features

Nothing below is on by default. A feature that is not enabled is not compiled, and a feature that is enabled but not used by a node adds no measurable cost per item (`scripts/ab_overhead.sh`, which compares two builds on `examples/overhead_bench.rs`). The exception is `flowline`, which costs epoch mode something even when no link uses it ([figures](benchmarks.md#what-each-optional-feature-costs)).

| Feature | Adds |
|---|---|
| `device` | `device::spawn`: run a submit/poll device (a GPU) as a stage through the `Device` trait |
| `control` | `pipefitter.control()`: change a node's worker limits (`set_worker_limits(node, min, max)`, `clear_worker_limits`) and the global worker cap while the pipeline runs |
| `epoch-data` | `EpochSender::set_epoch_data`, `NodeContext::epoch_data_ref` / `epoch_data`, `EpochReceiver::recv_epoch_with_data` / `last_epoch_data` |
| `error-policy` | `on_error(OnError::Skip / Report)`, `error_limit`, `Pipefitter::errors`, `Pipefitter::error_counts` |
| `flowline` | `flowline_link`, a flowline-crate queue for one link |
| `channel-kanal` | kanal channels instead of crossbeam (with `default-features = false`). If anything in the build turns it on beside the default, every pipeline in the program uses kanal. |

## Writing nodes

A node implements `Node`, or is built from closures with `inline_node`:

```rust
use pipefitter::{Node, NodeContext};

struct Resize { width: u32 }

impl Node for Resize {
    type Input = Image;
    type Output = Image;
    type Error = MyError;
    type State = Scratch;             // one per worker

    fn init(&self) -> Result<Scratch, MyError> { Ok(Scratch::new()) }

    fn process(&self, scratch: &mut Scratch, image: Image,
               ctx: &mut NodeContext<Image, MyError>) -> Result<(), MyError> {
        ctx.emit(image.resize_with(self.width, scratch)?);   // emit 0, 1 or many
        Ok(())
    }

    fn cleanup(&self, _scratch: Scratch) -> Result<(), MyError> { Ok(()) }  // optional
}
```

`node("resize", Resize { width: 640 })` names it, and `inline_node(name, init, process)` does the same from closures (`.with_cleanup(..)` adds a cleanup). Then set its threads if you need to ([what the setters mean](tuning.md#let-the-scaler-size-the-stages)). An `inline_node` takes `scalable_threads`, `fixed_threads`, `max_threads`, `with_reusable_output`, `requires` and `on_error` directly; for any other setter (`initial_threads`, `core_affinity`, `max_outputs_per_item`, ..) call `.into_node_spec()` first, a trait method that needs `use pipefitter::IntoNodeSpec;`. A node passed without a name is named after its type, without the paths: `Decode<Vec<u8>>`. Two nodes of one type then share a name, so name them. A node's error type must be the pipeline's error type `E`.

`init` runs on the worker thread after `start` has returned, so an error from `init` comes out of `join`, not `start`. `cleanup` runs when a worker ends normally or is retired by scaling; it does not run after an abort.

## Building graphs

```rust
let mut builder = PipelineGraphBuilder::<Input, MyError>::new();
let input = builder.input();
let a = builder.add_node(input, node("a", A));

// Fork: two nodes read link `a`; each item goes to one of them.
let joined = builder.link();
builder.add_node_to(a, node("fast", Fast).scalable_threads(1, 8), joined);
builder.add_node_to(a, node("careful", Careful).fixed_threads(1), joined);

// Join: both wrote to `joined`; one node reads it.
let output = builder.add_node(joined, node("merge", Merge));
let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output))?;
```

Give every link a reader. The output of a node that is there for its effects alone may go unread, but its items are then kept until the run ends, so let such a node emit nothing. A link that nothing reads and that has a limit (a bound, a byte bound, a budget) is refused at start, because the node that writes it would stop for ever once it is full. `PipefitterConfig::default()` plus setters (`.sample_interval(..)`, `.global_worker_cap(..)`, `.csv_telemetry(..)`) configures the run; prefer the setters to a struct literal, which breaks when a field is added.

`Pipefitter::start` checks the graph and refuses one that breaks a rule, with a message that names the node, link or budget (`PipefitterError::InvalidGraph`).

## Feeding and collecting

- **A finite batch:** `pipefitter.run_all(inputs)` sends every input, collects every output on a second thread (so a bounded output link cannot stall the sends), waits for the queues to empty, shuts down and joins. Outputs come in arrival order. It consumes the pipeline and returns only the outputs: for telemetry during the run, returned state or error counts, write the loop yourself as below. With an external node in the graph, take its handle and start its loop first: `run_all` refuses (`PipefitterError::InvalidGraph`) while a handle has not been taken, because nothing would work off that node's input.
- **In input order:** `pipefitter::parallel_map(inputs, max_threads, f)` for a single function, or [epoch mode](#ordered-results-epoch-mode) for a graph.
- **A source that must not stall:** bound the input (`builder.bounded_link(builder.input(), n)`, or by bytes or a budget) and send with `sender.try_send(x)` or `send_timeout(x, d)`. When the input is full, the item comes back in `TrySendInputError::Full(x)` and the source can drop it, keep only the newest, or try later ([`examples/live_feed.rs`](../examples/live_feed.rs)).
- **A stream:** clone `pipefitter.sender()` into producer threads and `pipefitter.receiver()` into consumer threads. `recv` returns `Err(Closed)` once the pipeline has shut down and drained, or has failed (the cause is what `join` returns). Keep reading the output while you send if any link is bounded, or the sends will wait for space forever.

The loop that `run_all` saves you, for when you need more than the outputs:

```rust
let (sender, receiver) = (pipefitter.sender(), pipefitter.receiver());
let collector = std::thread::spawn(move || {
    let mut outputs = Vec::new();
    while let Ok(output) = receiver.recv() { outputs.push(output); }   // ends when the run is over
    outputs
});
for input in inputs {
    if sender.send(input).is_err() { break; }     // the run has failed; `join` says why
    // pipefitter.get_telemetry() here, or from another thread, to watch the run
}
pipefitter.shutdown();                                 // no more input; queued work still finishes
let outputs = collector.join().unwrap();          // the output closes once everything has drained
let skipped = pipefitter.error_counts();               // read counts before `join`, which consumes `pipefitter`
pipefitter.join()?;                                    // or join_merged() on a PipefitterWithState
```

**Senders and `shutdown()`.** An item whose `send` returned `Ok` is processed, also when `shutdown()` came at the same moment from another thread. A `send` that is waiting for room on a bounded input link when `shutdown()` is called still goes in, because the workers are about to make that room. One that is waiting for a *budget* fails, because nothing says when that budget will have room (`send` drops the item then; `try_send` and `send_timeout` give it back in the error).

Once the output has closed, every count is final, so that is the moment to read `error_counts()` and a last `get_telemetry()`.

While a graceful `shutdown()` drains the queued work, nodes can still be given more workers (never fewer), so a batch sent and shut down straight away still spreads out. A node whose input has ended (the node that reads the pipeline's input, or one whose input link no node has a worker left to write; a link written by an external node counts as that from the shutdown on) is given more only while items are still queued for it: its workers are leaving as they find the queue empty, and a worker minimum set with `set_worker_limits` no longer holds there. In epoch mode and for keyed nodes the drain runs on the workers there were; so it does for a node that reads a flowline link, once that link's writers have finished.

Patterns that need nothing more (`tests/recipes.rs`):

- **A source that runs until the pipeline stops:** a thread that loops on `sender.send(x)` until it fails. A bound on the input holds it to the pipeline's pace, and after `abort()` its next send fails, so it ends with the pipeline.
- **Several kinds of input or output:** an enum each way. In epoch mode, `epoch_sources(n)` gives each source thread its own sender and keeps the merged stream identical at any worker count.

`Pipefitter` has no `Drop` that stops it: a pipeline dropped without `join` keeps its threads running until the process ends. Always `join`.

## Scaling

There are three scalers. Pick one per graph.

- **Flow scaling** (`builder.flow_scaling()`): the one to start with. Every node without `fixed_threads` scales. Each sample, Pipefitter works out from the sources forward how many items per second each node must handle, and from each node's measured time per item how many workers that takes. If the total is more processor time than the machine has, every node's share is cut by the same factor, so the bottleneck gets what it needs and the rest just keep it fed. A node that mostly waits (on I/O, a lock) is charged only the processor time it uses, so it can have more workers than there are cores; the worker cap in this mode is 16 per core. A node is grown one checked step at a time, and stops growing when more workers stop helping. It is the newest of the three; its known weak spot is [a tightly bounded link on a busy machine](tuning.md#what-a-link-bound-costs).
- **Anchor scaling** (the default). Mark the expensive node or nodes `anchor(..)`. Anchors scale up to their maximum, and the nodes around them are scaled to keep them fed and drained. A bounded or flowline link in front of a node does not hide its work from this scaler: while the link is nearly full and the node's workers are at work nearly all the time, the node gets another worker. Tune with `.with_scale_policy(NodeScalePolicy { target_queue_seconds, low_queue_seconds, scale_down_after, underutilized_busy_ratio, .. })`. The worker cap is 2 per core.
- **Fixed** (`builder.fixed_mode()`). No scaling and no periodic sampling. Each node runs its starting worker count. This mode has the least overhead and suits a fixed, known workload or a tight per-tick loop.

**Changing limits while running** (feature `control`). `let control = pipefitter.control();` gives a handle any thread can use. `control.set_worker_limits("score", 2, 6)` keeps a node between 2 and 6 workers whatever its scaler would choose (`min == max` pins it, and a minimum holds workers even on an idle node). The limits stand in for the node's own, so a maximum above the one in the graph lets it grow past that. A node with `fixed_threads` goes down for a lower limit or cap and gets its workers back once that is lifted. `clear_worker_limits` hands the node back to its scaler, and `set_global_worker_cap(n)` changes the cap across the pipeline, for example while another job needs the machine. Changes start at the next sample. A lowered limit retires one worker per sample, each after it finishes the item it holds, so it takes a few samples to hold: in `tests/worker_limits.rs` (5 ms samples), every worker above a lowered cap was gone 5 to 63 ms after the change, and none ran past it afterwards. Static limits hold at all times: no node ran more items at once than its maximum, and the pipeline never more than the global cap. Workers are retired the way the scaler retires them, so keyed nodes hand their keys on and merged state is kept. Fixed mode refuses the handle's requests.

`PipefitterConfig::sample_interval` (default 10 ms) sets how quickly scaling reacts. For short, tick-paced work, use 1–2 ms. `global_worker_cap` caps workers across the whole pipeline. `node(..).core_affinity([2, 3])` pins a node's workers to CPUs (Linux only; elsewhere it does nothing).

Processor time per thread is measured on unix only. Elsewhere, flow scaling treats every node as computing all of the time.

When the worker cap is full and one node is below its target, flow scaling takes as many workers from the node furthest above its own target as the first is short of, in one step. A keyed node, and a node whose state is merged, still give workers up one at a time, because each hands its keys or its state on.

## Starting from an earlier run (profiles)

A pipeline that starts with no history has to find out what its stages cost. Flow scaling does that quickly for stages that compute, and more slowly for a stage that waits (on I/O, a remote call), because it adds workers to such a stage in steps and judges each step before the next. A **profile** removes that search: it is what one run measured about each stage, kept for the next run.

```rust
// A training run, on input that looks like the real input.
let pipefitter = Pipefitter::start(config, build_graph(None))?;
// ... feed the sample, read the outputs ...
let profile = pipefitter.profile();          // before `join`
pipefitter.shutdown();
pipefitter.join()?;
profile.save("thumbnails.profile.json")?;

// Later runs of the same graph.
let profile = Profile::load("thumbnails.profile.json")?;
builder.flow_scaling();
builder.seed_profile(&profile);
let pipefitter = Pipefitter::start(config, builder.finish(output))?;
assert!(pipefitter.seeded());                // false if the profile was not used
```

- **What a profile holds.** For each node: seconds per item by the clock, processor seconds per item, and seconds per item spent off the processors because of the work itself. The clock figure covers the work only; the processor figure covers everything the node's threads did, taking items and waking up included. So for a stage with almost nothing to do, or one that was short of input during the run, the processor figure can be the larger of the two. For each link: items arriving per item its producers process. It is JSON, and the fields are public (`Profile`, `NodeProfile`, `LinkProfile`).
- **What it does not hold: worker counts.** Counts depend on the machine's cores and on what else it is running, so they are planned again at every start, from the profile's figures and the work that actually arrives. The same file serves another machine. A seeded pipeline with no input holds the same workers as a cold one; when work arrives, each seeded node takes its planned count in one step, and keeps doing so while the plan is still rising, until it has held a count steadily. From there it grows like any other node.
- **A stage that more workers do not speed up.** A profile cannot say how far a waiting stage scales (a service that takes eight calls at once looks, per item, like one that takes eight hundred). So a seeded step is judged afterwards: if the stage, once steady, takes more than half again its profile's time per item, the workers that brought nothing are given back in one step, as after a failed step in a cold run. Measured on the machine below with a stage limited to eight 2 ms calls at once: a seeded run held all 158 workers for about 0.2 s, 80 at 0.5 s and 20 from one second on; a cold run peaked at 48 and held 18.
- **A wrong profile is corrected.** A node's own measurements replace the profile's within a sample or two. In `tests/profile.rs` a profile with two stages' figures swapped still put the threads on the right stage within a second.
- **A profile belongs to one graph.** It carries a fingerprint: every node's name with the links it reads and writes. Given to a graph with another fingerprint (a renamed node, a stage added) it is ignored and the run starts cold; so is a profile with no measurements, or one given to a graph without flow scaling. That is not an error: check `pipefitter.seeded()`.
- **What to train on.** Input like the real input: the costs recorded are those of the items the training run saw. The profile is a total over the run, refreshed once per sample, so read it after the work has drained. Samples taken while a node was changing its worker count are left out, so the item counts in a profile are a little below the items sent. Fixed mode records nothing.
- **It changes no limit.** `fixed_threads`, a node's maximum, the worker cap and budgets hold as without one.

What it saved, on one 10-core Apple machine in December 2026 (60,000 items, medians of 5; the profile came from a cold run of 6,000): a chain with a stage that sleeps 2 ms ran in 1.38 s cold, 1.11 s from a profile and 1.09 s at fixed, hand-set worker counts. A chain of stages that only compute ran in 1.40, 1.40 and 1.37 s: there the scaler's own search costs a few hundredths of a second and a profile has little left to save. With the source paced at 1,000 items a second, the seeded run used the same 5 workers as the cold one; at 10,000 a second its peak was 38 against the cold run's 48. See [`examples/profile_start.rs`](../examples/profile_start.rs).

## Ordered results (epoch mode)

Workers finish items in whatever order they finish them. When the order matters (a floating-point sum, frames of a video, ticks of a simulation), epoch mode tags each item and restores the order, so results are bit-identical at any worker count.

```rust
builder.enable_epochs();
let values = builder.add_node(input, node("simulate", Simulate).scalable_threads(1, 8));
let sums = builder.add_node(values, ordered_node("sum", TickSum)); // folds in tag order
let pipefitter = Pipefitter::start(config, builder.finish(sums))?;

let mut sender = pipefitter.epoch_sender()?;        // one per pipeline
let mut receiver = pipefitter.epoch_receiver();     // events in epoch, then tag, order
for tick in 0..ticks {
    for x in inputs(tick) { sender.send(x)?; }
    sender.close_epoch(tick)?;                 // no more items for this tick
}
let (epoch, items) = receiver.recv_epoch()?;
```

- An **epoch** is a group of items that flow through the graph together: one tick, one file, one frame. Items carry `Tag { epoch, seq }`. Outputs inherit the epoch, and the k-th output of input `seq = s` gets seq `s * n + k`, where `n` is the node's `max_outputs_per_item(n)` (default 1).
- `ordered_node(name, node)` has one state shared by all its workers. It applies items in tag order (`.commutative()` allows arrival order) and calls `Node::end_epoch` after each epoch's last item, so the node can emit a per-epoch result. `end_epoch` is also the only place to emit what the node still holds at the end of input (open sessions, a last partial group): `cleanup` gets no context and cannot emit. Send one last epoch and flush in its `end_epoch`; the node has to know which epoch is the last, from a count given to it or from a marker item in that epoch.
- `epoch_join` after a join link puts the items of the joined branches back in tag order. `epoch_join_by_input` orders them by branch first. `add_epoch_zip2/3` pairs one item from each input per epoch.
- Up to `epoch_window(n)` epochs (default 64) are in flight at once, exactly `n`. **With one item per epoch the window is the number of items in the whole graph at once**, so make it larger than the workers of your widest stage plus what should queue in front of it. A stage with 64 workers that each wait on a slow call ran 49 % slower under the default window than under `epoch_window(1024)` (8.4 against 5.65 s): the 64 epochs were spread over three stages and the output, so the 64 workers were never all busy. A full window holds the source back, and the first node then reads `waiting_for_input` although nothing before it is slow; `pipefitter.open_epochs()` at the window size is the sign.
- **Data for a step** (feature `epoch-data`): `sender.set_epoch_data(step)` before an epoch's first item attaches a value to the epoch, such as a timestamp, a pose or a calibration. Any node reads it while handling an item of that epoch: `ctx.epoch_data_ref::<Step>()` borrows it with no lock, and `ctx.epoch_data::<Step>()` returns an `Arc`. An ordered node's `end_epoch` can read it too, and so can the receiver (`recv_epoch_with_data`, `last_epoch_data`), even for an epoch with no items. The data is dropped once the epoch has passed. Against putting an `Arc` of it in every item, `epoch_data_ref` was 6 % faster at 1 worker and 17 % at 4 and 8 (`examples/epoch_data_bench.rs`).
- **Streaming in order:** epoch mode releases whole epochs, so for a stream that should come out in order item by item (frames to an encoder, say), close an epoch after every item. The cost falls on the sending thread, so it shows when that thread is the bottleneck: on 8 workers, one epoch per item was 32 % slower than unordered output with 2.4 µs items and 1.6 % slower with 24 µs items. Epochs of 64 items cost 2 % and 0.3 %, at the price of waiting for the 64th. A reorder buffer in your own code (send `(seq, x)`, hold results until `seq` is next) is as fast as unordered output but has no bound: it held up to 6,017 results. It also breaks when a node emits more or fewer than one output per input (`examples/ordered_stream_bench.rs`, medians of 7 runs).
- **Ending in the middle of an epoch.** `shutdown()` while an epoch is open, or dropping its sender, ends the epoch with the items it has: they are processed and delivered, `end_epoch` runs, and `receiver.was_cut_short(epoch)` says that the source never closed it, so a total over it covers only part. A sender that is dropped counts as having closed its epochs from then on, so the other sources go on without it.
- **Waiting for everything sent so far:** close an epoch and wait for its `EndOfEpoch`. When it arrives, every item sent before the close has come out the end, along with everything it caused.
- **Several sources:** `builder.epoch_sources(3)` lets three threads (one per sensor, say) each take an `epoch_sender()` and feed the same epochs. Each numbers its own items. An epoch closes once every source has closed it, so each source closes every epoch, even an empty one. Items are ordered by seq and then by source, so results stay identical at any worker count. Funnelling the sources through one thread instead would interleave them in arrival order, which changes from run to run. See [`examples/epoch_sources.rs`](../examples/epoch_sources.rs).

Three things to get right:

- **A sender's rank is the order of the `epoch_sender()` calls.** Take every sender on one thread, in a fixed order, and then move each into its producer thread. Calling `epoch_sender()` inside the producer threads compiles, but the ranks then depend on which thread gets there first, and the order of the output can differ from run to run.
- **The window does not hold producers back for a slow consumer.** An epoch leaves the window when it reaches the output link, not when your consumer has read it, and the output link is unbounded unless you bound it. With a consumer that took 25 ms per result, 288,256 of 320,000 readings were in flight at once (75 MiB); with the output link bounded, 17,152 (5.4 MiB). Bound the output link when the consumer can be slower than the pipeline.
- **Epoch size is a trade.** Larger epochs cost less per item and wait longer for their last item; an ordered node holds its epoch whole, so an epoch is also a unit of memory.

See [`examples/ordered_results.rs`](../examples/ordered_results.rs). Epoch mode refuses external nodes, device nodes and flowline links when the pipeline starts.

Weighted, byte-bounded and charged links work in epoch mode, and so do keyed nodes; results stay identical at any worker count (`tests/epoch_resources.rs`). Limits:

- **Budgets and items held back.** An ordered node, an epoch join and the epoch receiver hold items back until their epoch can be released in order. Those items have left their link, so its budget no longer charges them; charging them could deadlock, because later items would fill the budget while the item everything waits for still has to be emitted. Instead, when the link in is weighted and charged, the held items are weighed, and the source opens a new epoch only while the budget's charges, the held bytes and one more epoch of the size seen lately all fit in the budget (and no more epochs than fit are open). The oldest epoch always opens, and an ordered node must hold its epoch whole, so with epochs of steady size memory stays within the budget or one epoch, whichever is larger. The size is an estimate, the largest of the last 8 epochs: when epochs suddenly grow, the epochs already let in at the old size can overshoot once, by at most as many epochs as fitted at that size. In `tests/epoch_resources.rs`, 256 KiB epochs against a 1 MiB budget peaked at 1,024 KiB with 3 to 4 epochs still overlapping. With 3.2 MiB epochs against a 128 KiB budget, epochs went one at a time and memory peaked at 3,200 KiB, one epoch, where the same graph without budgets held 34 MiB (11 epochs). Going one at a time cost throughput there (290 ms against 55 ms), because each epoch waited for its slow first item alone: size a budget to hold a few epochs. Ten 256 KiB epochs followed by ten of 3.2 MiB peaked at 3.4 to 3.9 MiB, against a worst case of 12.8 MiB. The output link counts only while an epoch receiver is in use. `pipefitter.held_epoch_bytes()` gives the bytes held back now and at most.
- A keyed node carries a key's state from item to item, so its results are identical at any worker count only if each key's items reach it in the same order every run. Epoch mode refuses a keyed node unless its input comes from the pipeline input with one epoch source, from an ordered node, or through nodes limited to one worker (`fixed_threads(1)`), or the keyed node is marked `.commutative()` because its results do not depend on that order. The refusal lists all of these remedies; it does not say which condition failed. With several epoch sources, the first condition is the one that no longer holds. With the `control` feature, the nodes that order relies on cannot be given more workers. The keyed node itself may have any number.
- A keyed node that ends a key in `process` emits under that item's tag, so give it `max_outputs_per_item` for the extra outputs. Keys still open at shutdown end in `end_key`, and what they emit comes out untagged (`EpochEvent::Untagged`).

## A pipeline from a description

The builder makes any graph and leaves every choice to you. Most pipelines are a chain of stages, and around the chain their authors write the same things by hand: a count of what is in flight so the source does not run ahead, a map to put results back in order, the shutdown. A **described pipeline** is a chain of stages plus what you want from the run, and Pipefitter writes those parts.

```rust
use pipefitter::{describe, map_stage, node};

pipefitter::describe! {
    /// Lines to checked records.
    struct Records {
        parse:  String => (u64, u32),
        lookup: (u64, u32) => (u64, u32, u32),
        check:  (u64, u32, u32) => Record,
        ordered;                              // results in input order
        profile = "records.profile.json";     // read at the start, written at the end
    }
}

let records = Records {
    parse:  map_stage(|line: String| parse_line(&line)),   // a plain function
    lookup: node("lookup", Lookup { client }),             // a Node holding run-time settings
    check:  node("check", Check { rounds }).scalable_threads(1, 8),
};
let all: Vec<Record> = records.run(lines)?;                 // an iterator in, a vector out
```

The declaration fixes the shape at compile time: the stages' names, the type that passes between each pair, and the goals. The stage values are given at run time, as fields of the struct, so they can hold whatever the program knows by then (paths, clients, settings). Worker counts are never written down: a described pipeline always runs under [flow scaling](#scaling), which sizes each stage for the machine as it is and keeps resizing while the run lasts.

- **Stages.** A field takes anything `add_node` takes for those types: `node(..)`, `inline_node(..)`, `keyed_node(..)`, a `Node` value, with any thread setter; or `map_stage(f)` for a function from one input to one output, and `map_stage_with(init, f)` for one with a state per worker. Each stage is named after its field, whatever name it was built with, so telemetry and profiles use the names in the declaration.
- **The struct as a type.** `Records { .. }` infers its stages' types. Where a type has to be written (the return type of a function that builds the pipeline, a field that holds it), the bare name `Records` means every stage as a `NodeSpec`, which is what `node(..)`, `keyed_node(..)` and `map_stage(..)` return, and what `inline_node(..)` becomes with a thread setter or `.into_node_spec()`.
- **What the compiler checks.** A stage whose input is not the previous stage's output is an error at the later stage's input type. A field given a stage of other types, or left out, is an error where the struct is built.
- **Three ways to run.** `run(inputs)` feeds an iterator and returns the outputs. `start()` returns `(Feed, Outputs, Run)`: `feed.send(item)` takes `&mut self` and there is one feed per run (move it to the thread that feeds; for several producers put a channel in front), `outputs` is an iterator, dropping the feed ends the input, and `run.finish()` waits and returns the error if a stage failed. Keep the `Run`: dropping it stops the pipeline, and `let (feed, outputs, _) = ..` drops it at once. `train(sample)` runs a sample and returns the [profile](#starting-from-an-earlier-run-profiles) it measured.
- **`ordered;`** Outputs come out in the order their inputs went in, however many workers each stage has. A stage may emit several outputs, or none, for an input; they stay together and in place (a stage that emits more than one says how many at most with `max_outputs_per_item(n)`). It is [epoch mode](#ordered-results-epoch-mode) with one epoch per input, so a description with `ordered` (or `in_flight`, which is built the same way) takes plain and keyed stages and refuses what epoch mode refuses.
- **`in_flight = n;`** At most `n` inputs are inside the pipeline at once; `send` waits when it is full. That holds a fast source to the pipeline's pace and bounds its memory by `n` items and what the stages make of them. An input holds its place until the last of its outputs has been read, so outputs waiting for a slow consumer count. Without `ordered` or a limit, the feed is held back while about 8,000 inputs wait in the pipeline's queues together, outputs waiting to be read included (it looks once in 32 sends, so the count is kept to about that, not exactly). With a consumer reading 2,000 outputs a second behind a pipeline that could do millions, such a run held 46 MiB where, before this limit, it reached 8.7 GiB in four seconds. Drop the `Outputs` and the limit is lifted: the run is then a sink, and what comes out is thrown away as it comes. `.backlog_limit(BacklogLimit::Inputs(n))` sets the count, and `BacklogLimit::Unbounded` turns it off for a source that must never wait on its consumer, at the price of holding every unread output in memory; the rustdoc of `BacklogLimit` has a table for choosing.
- **The limit an ordered run sizes for itself.** With `ordered` and no limit given, the run starts with room for two inputs per thread the scaler may use, and grows the limit to about a quarter of a second of work at the fastest pace it has reached (up to a fixed most; it does not shrink; `Run::in_flight()` reads it). The pace is the last stage's own, so a source refilling an empty pipeline, inputs waiting between two stages, and a consumer reading off outputs that had waited for it do not count as pace. It is that large because on a busy machine a small limit is slow: the feed, the workers and the consumer must each get a processor once for every limit's worth of inputs. Give a small limit only when memory needs it ([figures](benchmarks.md#in-flight-limits)).
- **A limit by weight, for large items: `.in_flight_bytes(bytes, weigh)`.** The count above knows nothing of memory, and the one an ordered run sizes for itself may reach thousands of inputs. `weigh` says what one input costs while it is in the pipeline, counting what the stages make from it (Pipefitter cannot tell: a path that a stage decodes into a 40 MiB frame weighs 40 MiB). `send` then also waits while the inputs in flight weigh `bytes` together; one heavier than that goes through alone. It applies beside the count, and `Run::in_flight_bytes()` reads it. It is set on the description (`records.describe().in_flight_bytes(..)`), since it takes a function. Nothing checks the weight against what is allocated; for a bound that is checked, use [budgets](#memory-budgets) with the builder.
- **`profile = path;`** The file is read at the start if it is there and matches the graph, and written when `finish` or `run` ends without an error. A first run therefore starts cold and leaves the file for the second. `Finished::seeded` says whether the file was used, and `Finished::profile_saved` whether it was written.
- **`batching = pipefitter::Batching::Off;`** Whether inputs go through the stages several to a message, and who chooses how many. Left out, Pipefitter measures and decides ([below](#batching-in-a-described-pipeline)).
- **Goals known only at run time.** `records.describe()` returns the `Description` the struct would start, with the declared goals already set; `.in_flight(n)`, `.in_flight_bytes(bytes, weigh)`, `.profile(path)`, `.seed(&profile)`, `.ordered()`, `.batching(..)`, `.fair_share()` and `.config(..)` change them, and `.builder()` reaches the `PipelineGraphBuilder` underneath for what a description has no word for.

Without the macro, the same thing is a chain of calls. This is all `describe!` generates, and it is the form to use when the stages are not known until run time:

```rust
let lengths = pipefitter::describe::<String, String>()        // input type, error type
    .map("trim", |line: String| Ok(line.trim().to_string()))
    .stage(node("measure", Measure { unit }))
    .ordered()
    .run(lines)?;
```

**What a description cannot say yet.** Forks, joins, external and device nodes, memory budgets as a goal, and a final state from `join`. Use the builder for those; profiles work there too.

On one 10-core Apple machine in December 2026, [`examples/described.rs`](../examples/described.rs) (20,000 lines through a stage that sleeps 2 ms, in order) took 0.70 s cold and 0.42 s from the profile a training run of 2,000 lines had left (three runs: 0.69 to 0.70 and 0.42 to 0.45).

### What to set, and when

Every setting has a default that suits most runs: a description that is only its stages is a sound one. Leave a setting out unless its row applies. The same table is in the `pipefitter::describe` module documentation, for a coding agent that writes the description from the crate's docs.

| Setting | Set it when | To what |
|---|---|---|
| `ordered` | The consumer needs outputs in the order of the inputs: it writes them out in sequence, or pairs them with the inputs by position. Not for sums, counts, or outputs that carry their own id. | No value. |
| `in_flight_bytes(bytes, weigh)` | An input, or what a stage makes from it, is large: an image, a frame, a chunk of a file, anything of 100 KiB or more. | `bytes`: the memory the pipeline may hold, from what the machine has to spare. `weigh`: the most bytes one input stands for at any point in the pipeline (the decoded size, not the size of the path that names it). |
| `in_flight(n)` | Something outside the pipeline can only take a known number of inputs at once (handles, sessions). Not to bound memory, and not for order. | At least four times the workers of the widest stage. |
| `profile(path)` | The same pipeline runs again and again on input of the same kind, and a run lasts seconds or more. | A path that stays the same between runs, one per pipeline and kind of input. Train on a sample that takes a second or more first. |
| `backlog_limit(..)` | The source must never wait on a slow consumer, or the consumer reads in bursts and the pipeline should work through its pauses. Only for runs with no `ordered`, `in_flight` or `in_flight_bytes`. | `BacklogLimit::Unbounded` for the first, `BacklogLimit::Inputs(n)` for the second, with `n` the outputs you will hold in memory during the longest pause. |
| `batching(..)` | Each input must be passed on the moment it arrives, or you know the delay an input may wait for company. | See the next section. |
| `fair_share()` | Other work on the machine matters more than this pipeline. | No value. |
| A thread setter on a stage | The stage must never run on two threads at once (`fixed_threads(1)`), or something outside limits how many may run (`max_threads(n)`). Not to make a stage faster. | The outside limit. |

### Batching in a described pipeline

Pipefitter spends about 50 ns handing a message from one stage to the next, and more where workers contend for a link or the run is ordered. For inputs that take 100 µs that is nothing; for inputs that take 100 ns it is most of the run. A described pipeline can send several inputs as one message through its stages that are functions of one item (`map`, `map_with`, `map_stage`, `map_stage_with`, with any thread setter), from its first stage up to the first that is not one: each stage's function is still called once per input, and the outputs still come out one at a time. The last function stage before a stage of another kind takes messages and emits single items, and the rest of the pipeline runs as it does without batching.

By default (`Batching::auto()`) the run decides. It measures the work the batched stages do per input, makes a batch about a quarter of a millisecond of that work (a power of two, at most 1,024 inputs), and does not batch at all when an input takes more than about 30 µs. It looks again ten times a second, so the size follows the work. A run started from a [profile](#starting-from-an-earlier-run-profiles) starts at the size the profile's figures ask for; a cold run sends single inputs for its first 30 ms.

What you can see of it:

- **Latency.** An input may wait for others before it is sent on, for between half the `hold` and all of it; the `hold` is 1 ms unless you give another. A full batch goes at once, and so does a part-filled one when the feed is dropped, when `feed.flush()` is called, or when the in-flight limit is reached.
- **Telemetry counts messages.** A batched stage's `processed_count`, `service_time` and queue lengths are per message. Profiles are always per input, at every stage, so a profile written by a run that batched seeds a run at any batch size, or one that does not batch. `Run::batch_size()` reads the size now, and `Finished::batch_mean` the inputs per message over the run.
- **Epochs are messages, for a stage that looks.** With an in-flight limit (`ordered`, `in_flight`, `in_flight_bytes`) a run that does not batch has one epoch per input, and one that batches has one per message. In a stage after the batched part, `ctx.epoch()` then counts messages and `ctx.tag()` gives an input's place in its message. A stage that takes the epoch for the input's number needs `Batching::Off`.
- **Nothing else.** Order, the in-flight limits and the limit on what waits (which count inputs), errors and outputs are the same with and without.

**Which stages are batched.** The function stages from the first stage up to the first stage that is not one: a `Node`, `inline_node`, `keyed_node` or `ordered_node`, or a function stage with a setting counted per item (an error policy that skips items, a budget need, `max_outputs_per_item`). `Run::batched_stages()` says how many stages are batched and `Run::batching_ended_by()` names the stage that ended the batched part and says why; `Finished` has both. Function stages after such a stage are not batched again: that would need a stage inside the pipeline that sends on a part-filled batch when its time is up, and a stage only runs when it is given an input.

No stage is batched when the first stage is not a function, when `builder()` was used, and when, with an in-flight limit, a stage after the batched part works by whole epochs (an `ordered_node` with `end_epoch`: its epochs would be messages). Under `Auto` the run then goes ahead as it would with `Batching::Off`, and `Finished::not_batched` says why; under `Fixed` it is refused at start, because a size was asked for that no stage can be given. With an in-flight limit, keep a fixed size well under the limit, or the pipeline works on one message at a time.

| The pipeline | Use |
|---|---|
| Nothing special is known | leave it out |
| Each input must be passed on the moment it arrives, even alone (an interactive session, a live feed with a deadline under a millisecond or two) | `Batching::Off` |
| Inputs arrive slowly or in bursts and a result may wait `d` for company (logs, metrics, events) | `Batching::auto().hold(d)`; 5 to 50 ms is usual |
| A finite job where only the total time matters | leave it out; a longer `hold` gains nothing when the source is fast |
| You have measured that one size is best and want it held | `Batching::fixed(n)` |
| A stage must see each input in a message of its own | `Batching::Off` |
| A stage that is not a function takes `ctx.epoch()` for the input's number | `Batching::Off` |

Figures for this are in [Benchmarks](benchmarks.md#batching).

## Stateful nodes

A node's worker state normally ends with that worker. Two ways keep it:

- `node_with_state_merge("count", Count, |into, from| { into.merge(from); Ok(()) })`: when a worker is retired by scaling, its state is merged into a worker that stays.
- `builder.finish_with_state::<Out, State>(output)` or `finish_with_merged_state::<Out, State>(output)` makes a graph that hands the last node's state back. Start it with `PipefitterWithState::start` (not `Pipefitter::start`). Its `join()` returns one state per worker the last node still had, and `join_merged()` returns them merged into one.

Things to know:

- **`State` is written out and not checked at compile time.** It must be the last node's `Node::State`. A wrong type compiles, and `join` then fails with `PipefitterError::Internal`.
- **Only the last node's state comes back.** For a table built by a node in the middle of the graph, hand it out through `cleanup` into something shared (an `Arc<Mutex<_>>`), or make that node emit its result at the end.
- **With `finish_with_state` and a plain `node`, a worker retired by scaling takes its state with it** (it goes to `cleanup`). Use `node_with_state_merge`, or `fixed_threads`, to keep every state.
- **After `abort()` no state is returned:** `join()` gives an empty list and `join_merged()` an error.
- `PipefitterWithState` has no `run_all`: feed and collect with the [loop above](#feeding-and-collecting).

To read a running total while the pipeline runs, have each worker add its count to a shared atomic every few hundred items, and take the rest from `join_merged()` at the end. The total never goes back, never exceeds what was sent, and lags what came out by a few flush intervals: less than one per worker, plus counts merged in from retired workers until the next item. Flush when the count reaches the interval or more, not exactly it, or a merged-in count can step past it and stop the flushes. For an exact total at a point in the stream, use an ordered node's `end_epoch` instead (`tests/recipes.rs`).

See [`examples/batch_aggregate.rs`](../examples/batch_aggregate.rs) and [`examples/accumulator_scaling.rs`](../examples/accumulator_scaling.rs).

## Keyed nodes

`keyed_node(name, node)` takes a `KeyedNode`. Every item with the same key reaches the same worker, which keeps a state per open key:

```rust
impl KeyedNode for Summarise {
    type Input = Reading;  type Output = Summary;  type Error = String;
    type Key = u64;        type KeyState = Running;

    fn key(&self, r: &Reading) -> u64 { r.sensor }
    fn start_key(&self, _: &u64) -> Result<Running, String> { Ok(Running::default()) }
    fn process(&self, _: &u64, s: &mut Running, r: Reading,
               _: &mut NodeContext<Summary, String>) -> Result<KeyStep, String> {
        s.add(r.value);
        Ok(if r.last { KeyStep::End } else { KeyStep::Continue })
    }
    fn end_key(&self, sensor: u64, s: Running,
               ctx: &mut NodeContext<Summary, String>) -> Result<(), String> {
        ctx.emit(s.finish(sensor));
        Ok(())
    }
}
```

Keys map to 1024 buckets, and buckets map to workers. When the worker count changes, only a share of the buckets moves, and the moved keys' open state travels with them. Items of one key sent from one thread are processed in the order they were sent. Items of one key sent by several upstream workers arrive in whatever order those workers emit them. A result that depends on order then has to order its items itself. Epoch mode puts the output in order, not the items a key's state sees, so it accepts a keyed node only when that order is fixed (see [epoch mode](#ordered-results-epoch-mode)). The keyed node must be the only reader of its input link. See [`examples/keyed_groups.rs`](../examples/keyed_groups.rs).

## Memory budgets

A budget is a named, bounded amount of memory. Charges wait while it is full, and the scalers do not add a worker that could not get memory anyway. Read [the layout that holds](tuning.md#memory-the-layout-that-holds) first: which budget each link is charged to decides whether a cap holds.

```rust
let decoded  = builder.budget("decoded", 3 << 30);      // one budget per link of large items
let filtered = builder.budget("filtered", 1 << 30);

builder.weigh_link(decoded_link, |f: &Frame| f.bytes() as u64);   // an item's weight
builder.charge_link(decoded_link, &decoded);    // charged from emit until the consumer's process returns
builder.max_item_bytes(decoded_link, 64 << 20); // refuse to start if one item could never fit
builder.weigh_link(filtered_link, |f: &Frame| f.bytes() as u64);
builder.charge_link(filtered_link, &filtered);
```

`builder.budget_within(&parent, name, bytes)` nests a budget in another, so a charge counts in both. Use it to cap independent parts of a graph under one total. Do not use it to put one stage's input and output links under one parent ([why](tuning.md#memory-the-layout-that-holds)).

What can be charged:

| Mechanism | What it bounds |
|---|---|
| `weigh_link` + `charge_link` | Items on a link, from `emit` until the consuming node's `process` returns. Use `take_input_charge()` to keep the charge with state, and `forward_input_charge()` to pass it on with a re-emitted item. |
| `byte_bounded_link` | The bytes queued on one link. An item heavier than the bound is let in when the link is empty. |
| `budget.reserve(bytes)` | A unit of work's whole working set, all or nothing. Reserve where the work enters the graph, not in the node that finishes it, or reservations can starve the work that would free them. |
| `Pool::new(name, PoolLimits::default().max_buffers(n).buffer_bytes(bytes).charged_to(&b), make)` | Reusable buffers. `acquire` waits when all are out (`try_acquire`, `acquire_timeout`). Give `buffer_bytes`: without it each buffer is charged as 0 bytes. |
| `Cache::new(name, &budget)` with `get_or_make(key, bytes, make)` | A keyed cache. Entries are evicted, least recently used first, when the budget is short. Entries in use are pinned. |
| `budget.charge(bytes)` / `budget.hold(value, bytes)` | Anything else. Dropping the `Charge` gives the bytes back. Wrap shared data in an `Arc` so it is counted once. |

**Charge before you allocate.** A budget counts what is charged, not what is allocated. On a charged link the worker charges an item's expected weight (the smallest of the link's last 16 weights) before `process` runs, and `emit` takes that charge over and resizes it to the item's real weight, so an item is paid for before it is made. With items of steady size, the bound is the budget itself, with three exceptions:

- **A worker whose input is charged to the same budget tree does not wait to pay ahead.** It pays at `emit`, after the item exists.
- **Before a link has carried its first item there is no weight to pay ahead.** Workers take turns until one item has been weighed, so one item is made unpaid, while the budget is still empty. If a node's first four items emit nothing, the turns end and each worker may make one unpaid item.
- **An item larger than the whole budget is let in when the budget is empty**, unless `max_item_bytes` or `requires` made the pipeline refuse to start.

With mixed sizes, an item larger than the recent smallest is charged the rest at `emit`, so memory can exceed the budget by that difference per producing worker, and the budget's own count by up to one output of each node ([who goes first](#memory-budgets)). `Cache::get_or_make`, reservations, pools and a charge taken inside `process` charge first and are exact. [`tests/memory_bound.rs`](../tests/memory_bound.rs) measures this with a counting allocator under all three scalers:

| Mechanism, 8 MiB budget, 1 MiB items | Heap peak, budgeted | Heap peak, unbounded |
|---|---|---|
| Charged link, 4 producers | 8.1–8.2 MiB (9.1–12.1 before items were charged ahead) | 157 MiB |
| Charge first / pool / cache | 8.1–8.2 MiB | 154–158 MiB |

A byte bound (`byte_bounded_link`) counts only the bytes queued on its link. Items being made or processed are outside it, and an item heavier than the whole bound is let in when the link is empty. With items twice an 8 MiB bound and 4 producers, the heap peaked at 32–80 MiB. To cap memory, use a budget.

**Pools and the scaler.** A pool's idle buffers stay charged to its budget, so once the pool is warm the budget shows no room and the scaler will not add workers to a node that uses it. In one run that held a stage at 4 to 5 workers of a possible 7. If a pooled stage stays small while its queue grows, that is the cause; a cache does not have it, because its entries can be reclaimed.

**Who goes first.** Waiting is fair: a request never takes room that an earlier waiter is queued for. An earlier waiter that is also short of a budget the request does not touch (a sibling's) does not hold it back, since it could not go anyway. An `emit` by a worker that holds room in the same budget tree already (its input's charge, or what it paid ahead for this item) is different: others may be waiting for the room it holds, so it does not queue behind them. It takes what is free, waits while anything its node has sent is still charged, and otherwise goes in over the limit. At any time that is at most one output of each node over the capacity.

**When a wait ends.** Every wait ends when its own pipeline aborts. A budget or a pool may be shared by several pipelines: an abort of one ends only the waits of that one. A thread of your own that waits on a shared budget belongs to no pipeline, so its wait ends once every pipeline using that budget has aborted. `budget.cancel()` ends all waits on the budget's whole tree for good; under a running pipeline that loses the items that were waiting, so the run fails.

**Deadlock.** If every worker is held up on budgets, pools or links for `budget_deadlock_timeout` (default 10 s, set with `builder.budget_deadlock_timeout(..)`), the pipeline fails with `PipefitterError::BudgetDeadlock`, whose report names the budgets, who holds them and who waits. A consumer that has read outputs and pauses for longer than that is not a deadlock; a budget full of outputs that nobody has ever read is.

**Sizing from the machine.** `Budget::from_available_memory("total", 0.6, 1 << 30)` sizes a budget at 60% of the memory available now, and never under 1 GiB. Register it with `builder.track_budget(&budget)`. On a machine other programs also use, `budget.follow_available_memory(0.6, floor, ceiling, Duration::from_secs(1))` keeps adjusting it. Each second, capacity becomes 60% of what is available plus what the budget already holds, so the budget shrinks when another program takes memory and grows back when it frees it. `pipefitter::available_memory_bytes()` reads `MemAvailable` on Linux, and free plus inactive pages on macOS. On macOS, freed memory shows up as available after about 2 s.

See [`examples/memory_budget.rs`](../examples/memory_budget.rs) for a small example, [`examples/memory_chain.rs`](../examples/memory_chain.rs) for a chain under a cap, and [`examples/large_items.rs`](../examples/large_items.rs) for a four-stage graph with reservations, a cache and a keyed stage. With `--check`, the last fails if a budget, the live heap or (except with glibc) resident memory is exceeded.

**Memory on Linux.** A budget bounds the memory your pipeline holds. Resident memory can be higher, because glibc's allocator keeps memory that has been freed, most of all large blocks freed on a different thread from the one that made them. On Linux, `large_items` with 128 + 128 MiB budgets held at most 149–189 MiB of live heap, but its resident memory read 232–445 MiB, and once 834 MiB. With `MALLOC_ARENA_MAX=2` or `MALLOC_MMAP_THRESHOLD_=1048576` in the environment, resident memory stayed at 148–230 MiB. Using jemalloc or mimalloc as the global allocator is the other remedy. macOS gives freed memory back and needs neither.

## External nodes and routing

`let (output, token) = builder.add_external_node(input, "gpu")` and later `pipefitter.take_external_node(token)`, makes a stage whose loop you run yourself: on your own thread, in an async runtime, behind a device driver. Pipefitter still owns its links, telemetry, cancellation and shutdown. The external loop calls `recv()` and `send()`, plus `acquire_output()` when it has reusable outputs. For a GPU, a [device node](#device-nodes) is an external node with the loop already written.

`pipefitter.join()` waits until every handle to an external node has been dropped, so a failure the loop reports while it drains at shutdown still reaches `join`. Drop each handle when its loop ends; one still held by the thread that calls `join` makes `join` wait for ever. An external stage that reads the pipeline's input sees `Closed` once `shutdown()` was called and the input is empty, as an ordinary node does. A loop that catches a panic reports it with `fail_panicked(message)` (`join` returns `NodePanicked`), and a handle dropped while its thread panics reports one by itself. A loop that gives up on work past a time limit reports it with `fail_stuck(message)` (`join` returns `NodeStuck`). The budget deadlock watch counts a pipeline worker inside `process` as computing, but cannot see into an external loop: hold `let _busy = node.busy();` around long work that sends nothing, so a full budget upstream is not taken for a deadlock. A guard held forever turns the watch off, so bound that work some other way.

An external node's thread is yours: the scalers do not count it ([threads Pipefitter does not count](tuning.md#threads-pipefitter-does-not-count)), and the telemetry shows only the rates of its links.

**Routing.** Forks share work: a link read by two nodes gives each item to one of them. There is no broadcast and no routing by content.

- **Different kinds of item:** put the kinds in an enum and let each stage pass through the kinds it does not handle. An extra hop costs little next to the work.
- **Two consumers for every item:** chain them, the first handing each item on to the second.
- **Two kinds of worker for the same items, split by load:** `builder.add_single_thread_weighted_branch(link, name, config)` splits a link between two downstream branches. Each item goes to the branch whose queue is least full relative to how fast that branch drains it. A typical use is a device node on one side and scalable CPU workers on the other (`tests/device.rs` has one).

[`examples/routing.rs`](../examples/routing.rs) shows the first two on small events sent in batches, and [`examples/external_node_pipeline.rs`](../examples/external_node_pipeline.rs) an external node.

## Device nodes

Feature `device`. For a GPU, or any device you give work to and check on later, implement `pipefitter::device::Device` and let Pipefitter run the loop. The device code stays in your crate: Pipefitter has no GPU dependency. **[the device guide](device-nodes.md) is the guide**: the contract, how to map CUDA, OpenCL, Vulkan, Metal, wgpu and OpenGL onto it, how to keep the GPU loaded without starving the CPU stages, every setting, the statistics and the risks. Read it before writing one. This section is the outline.

**What you write.** A slot is everything one submission in flight needs (buffers, a stream or command buffer, an event or fence). The loop keeps every slot busy.

| Method | What it does |
|---|---|
| `slots()` | Makes the slots, each sized for `capacity`. Their number is how many submissions stay in flight. |
| `capacity()` | The most units (or weight) in one submission. |
| `unpack(item, units)` | Turns one input from the link into units of work. |
| `submit(slot, units)` | Starts the work and returns without waiting for it. |
| `poll(slot)` | Whether it has finished. Never blocks. |
| `wait(slot, timeout)` | Optional: the device's own timed wait. The default polls every 100 µs. |
| `collect(slot, units, out)` | Reads the results and pushes outputs. |

```rust
let (output, token) = builder.add_external_node::<Lease, Partials>(input, "gpu");
let mut pipefitter = Pipefitter::start(config, builder.finish(output))?;
// One factory per device; each runs on its own device thread.
let factories: Vec<_> = (0..2).map(|index| move || MyGpu::open(index)).collect();
let gpus = pipefitter::device::spawn(
    pipefitter.take_external_node(token),
    factories,
    DeviceConfig { submit_deadline: Some(Duration::from_secs(30)), ..Default::default() },
);
// ... feed, shutdown, read the output until it closes ...
pipefitter.join()?;            // waits for the device threads; returns their errors and panics
let stats = gpus.join();  // per device: fill, idle time, waits, handed back, error
```

[`examples/device_node.rs`](../examples/device_node.rs) is a complete device node on a simulated accelerator, with a failed device, a stuck device and run-time tuning. [`tools/gpu-devices`](../tools/gpu-devices) and [`tools/gpu-bench`](../tools/gpu-bench) hold device nodes on real GPUs; they are separate crates, so Pipefitter's own build needs no GPU.

**What the loop does for you.**

- **Batching to the load.** Whenever a slot is free and units are waiting, it submits up to `capacity` of them. Under load batches are full; under light load they are small and go at once.
- **Work in flight.** Every slot can be in flight at once, so upload, compute and download overlap.
- **Staging.** While every slot is busy it unpacks ahead, so a slot that frees is refilled at once.
- **Exactly once.** Outputs are sent only after `collect` succeeds. With `OnDeviceError::Retire`, a failed device hands its units to the others.
- **Shutdown.** It drains what is waiting and in flight, and never drops a slot the device is still using.
- **Tuning.** With `Sizing::Tune`, each device searches while it runs for the batch size that gives the highest rate. On an RTX 4080 SUPER it found the best size on a job with a real cache cliff and did not move on flat jobs ([results](../tools/gpu-bench/RESULTS.md)).

**The risks, in short** (the guide has each in full):

- **A kernel that never finishes holds the run for ever** unless `submit_deadline` is set. Set it whenever the graph has budgets.
- **Memory a device node holds is outside every budget,** and GPU memory is not counted at all. Charge the link into a device node and the link out of it to two separate budgets: one budget on both sides deadlocks under a fast producer.
- **Nothing ends a device thread that is stuck inside a driver call**, the deadline included. One run hung for ten minutes in a driver's teardown. Destroy driver objects that device threads share only after the threads have been joined.
- **What starves a GPU is host work, not a lack of cores.** Device threads are not in the scaler's count and need no cores held back: a cap on workers never helped on a real GPU. The limits that did show were copies and per-unit work on the device thread, and a CPU stage after the device that could not keep up.
- **Two device threads on one GPU defeat the tuner** (measured: stuck at 10 % of the best rate), and **kernels shorter than about half a millisecond are invisible to it**. In both cases nothing reports it.
- **`busy_micros` alone does not mean the device is the limit.** Read it with `fill` and the GPU's own utilisation.
- **A device node is blank in `get_telemetry()`.** Read `stats()` on the handle.
- **Epoch mode refuses device nodes.**

For a device call that simply blocks until it is done, a plain node with a few workers is enough; flow scaling charges it only the processor time it uses.

## Reusable buffers

`.with_reusable_output(|| Vec::with_capacity(n))` on a node gives it a free list of output buffers. `ctx.acquire_output()` returns a `BufferLease` that goes back to the list when the consumer drops it, and the type's `Recycle` impl clears it. This free list never waits: when it is empty, it makes a new buffer. For a bounded set of buffers, use a [`Pool`](#memory-budgets).

## Errors, panics and cancellation

`join()` (and `run_all`, `parallel_map`) return `PipefitterError<E>`: the first failure of the run. What follows from it, such as the error of a wait that the stop cut short, is not reported. When a node failed, `error.user_error()` / `error.into_user_error()` gives back the node's own `E`, and `error.source_name()` names where it came from (`"score/pipe-worker-3"`). Other variants cover an invalid graph, a panic (`NodePanicked`, with the node and the epoch), an external or device node stuck past its time limit (`NodeStuck`), and `BudgetDeadlock`.

The first error stops the pipeline, unless the node has an error policy (feature `error-policy`): `node(..).on_error(OnError::Skip)` drops an item whose `process` returned an error and carries on, and `OnError::Report` also sends a `NodeError { node, worker, epoch, error }` to `pipefitter.errors()`, a receiver that ends when the run has. For a keyed node the policy covers `end_key` too, also for the keys that end at shutdown. `.error_limit(n)` stops the pipeline at the error after the first `n` (a count, not a rate: for "stop above 5 % bad" on a stream of unknown length, count in your own node). `join` then returns that item's own error and does not mention the limit, so print your own line if the reader should know. After such a stop the count can read a few above `n`, one for each worker that failed before the stop took effect. Also, `pipefitter.error_counts()` returns a `pipefitter::ErrorCount { node, skipped, unreported }` per node. Read the counts before `join`, which consumes the pipeline; they are final once the output has closed. A skipped item in epoch mode still closes its epoch. Panics, and errors from `init`, `cleanup` or a merge, always stop the pipeline, and ordered nodes refuse a policy. Without the policy, the usual way to keep going is an output type of `Result<T, E>` that every later node passes on; the policy saves that plumbing and counts the errors in one place.

Every `process`, `init`, `cleanup` and merge call runs under `catch_unwind`, so a panicking node fails the pipeline instead of hanging it.

**Stopping.** `shutdown()` stops input and lets queued work finish. `abort()` stops at once: it cancels this pipeline's waits on links, budgets and pools, and drops the items queued for nodes, an external node's included (outputs already on the output link can still be read). A node whose `process` runs for a long time can check `ctx.is_aborting()` (or `ctx.is_shutting_down()`) and return early. There is no need to pass a cancel flag of your own into each node. **`join()` after `abort()` returns `Ok(())` when no node failed**: an abort you asked for is not an error, so keep your own record of why you stopped. In [`examples/live_feed.rs`](../examples/live_feed.rs), `abort()` to the return of `join()` took about 25 ms with a blocking stage in the graph.

`join` waits for ever if an external node's handle is never dropped, if the output link is bounded, full and nobody reads it, or if a `process` call never returns.

## Telemetry

`pipefitter.get_telemetry()` returns a `PipefitterSnapshot`, refreshed once per sample interval:

```rust
let snapshot = pipefitter.get_telemetry();
if let Some(score) = snapshot.node("score") {
    println!("{} workers, busy {:.0}%, {:?} in process, {:?} waiting for input",
        score.active_threads, 100.0 * score.busy_ratio,
        score.time.computing, score.time.waiting_for_input);
}
```

[Finding what limits a run](tuning.md#finding-what-limits-a-run) says how to read it. The fields that matter most:

| Field | What it is |
|---|---|
| `node.active_threads` | Workers on the node now. 0 once its work has drained, so sample it during the run. Always 0 for an external or device node. |
| `node.desired_workers` | What the scaler is aiming for. `active_threads` follows it. |
| `node.time` | Worker time since the start, split into `computing` (wall-clock time inside `process`), `waiting_for_input`, `blocked_on_output`, `blocked_on_budget`, `blocked_on_pool`, `waiting_for_key_handoff`, with the wait per budget and per pool by name. |
| `node.busy_ratio` | The share of the last sample not spent waiting for input. Blocked time counts as busy, so a high value does not mean the node is the limit. |
| `node.service_time` | Wall-clock time per item inside `process`, smoothed. |
| `node.backlog_seconds` | How long one worker would need to work off the input queue. |
| `node.processed_count` | Inputs finished, including skipped ones. |
| `node.scaling_state` | Whether the scaler may change the node, and if not why (for example `MemoryBound`). |
| `link.len`, `link.bytes`, `link.trend` | Items and weight queued now, and whether the queue grows or drains. |
| `link.arrival_rate`, `link.drain_rate` | Items per second in and out, smoothed. |
| `snapshot.budget(name)`, `pools`, `caches` | Use against capacity, peaks, waits. |
| `snapshot.total_active_workers`, `global_worker_cap` | Workers over all nodes, and the cap. |
| `snapshot.process_rss_bytes` | The process's resident memory. |

`PipefitterConfig::default().csv_telemetry(TelemetryLogConfig::new("run.csv"))` writes the same data to a CSV file. The file must not exist yet: `Pipefitter::start` fails with `PipefitterError::Telemetry` rather than overwrite an earlier run's, so give each run a name of its own. It starts with a version line (`# pipefitter-telemetry-log-v2`) and a JSON manifest that names every column's node or link and metric. `pipefitter::telemetry_log::TelemetryLog::read("run.csv")` reads it back: `log.node_column("score", "active_threads")` finds a column and `log.numbers(column)` gives its values. To look at a log, open [`tools/csv-viewer.html`](../tools/csv-viewer.html) in a browser and choose the file; the page loads its plotting library from a CDN.

## Channel backends

Links use crossbeam channels by default. Switch to kanal with `--no-default-features --features channel-kanal`. Idle workers sleep with either; only a kanal channel of capacity 0 makes a receiver that waits with a timeout spin. The `flowline` feature adds `builder.flowline_link(link, FlowlineLinkConfig { .. })`, an MPMC queue from the [flowline](https://github.com/alexipeck/flowline) crate, for single links ([`examples/scaling_pipeline_flowline.rs`](../examples/scaling_pipeline_flowline.rs)). Its workers fetch items several at a time, and one that runs out takes over what a busy one holds. It has no bound, so what waits in it is limited only by a budget or an in-flight limit elsewhere in the graph. In [`examples/flowline_bench.rs`](../examples/flowline_bench.rs) a flowline link took between half the time of a standard link and the same (on a 10-core Mac 0.45 to 1.07 times, on a Linux laptop 0.50 to 1.00 times), and the longer the work per item, the smaller the difference. Measure your own graph before you choose.

`Pipe` is a smaller, separate primitive: a fixed number of workers, each folding the messages it receives into its own storage and returning it at the end.

## Checking memory in your own tests

`pipefitter::testing` counts the heap exactly, so a test can check that a pipeline stays within its budget on any operating system:

```rust
use pipefitter::testing::{CountingAllocator, HeapWatch};

#[global_allocator]
static HEAP: CountingAllocator = CountingAllocator::new();

#[test]
fn stays_within_budget() {
    let watch = HeapWatch::start();
    run_my_pipeline_with_a_64_mib_budget();
    watch.finish().assert_within(64 << 20 /* plus your slack */, "my pipeline");
}
```

The counters are process-wide, so run checked pipelines one at a time.

## Not built

- **One process.** Multi-machine execution, durable work units and restart are designed but not built.
- **Naming the bottleneck.** The telemetry gives the numbers; you read them ([how](tuning.md#finding-what-limits-a-run)). Processor time per stage is measured but not yet in the snapshot, and device nodes are not in the snapshot.
- **Budgets for GPU memory or decoder sessions.** A `Budget` counts anything, but nothing reads those devices, and what a device node holds is outside every budget.
- **Broadcast and routing by content.** Forks share work ([recipes](#external-nodes-and-routing)).
- **Automatic link bounds.** You choose them.
- **Stage fusion.** Adjacent light stages are not run in one node. With automatic batching it would gain nothing clear. With `Batching::Off`, unordered near-empty stages and ordered stages of about a microsecond ran quicker written as one function ([figures](benchmarks.md#stage-fusion-measured-not-built)).
- **Batching past the first stage that is not a function.** A described pipeline batches by itself up to its first `Node`, `inline_node` or keyed stage; from there on, and in a graph made with the builder, items travel singly unless you send `Vec`s.
- **An order per key behind several workers.** A keyed node with several upstream workers has no defined order per key outside epoch mode.
- **Forks, joins, external and device nodes in a description.** `describe!` and `describe()` cover chains; other graphs use the builder.
- **Windows and the browser.** Processor time per thread, which flow scaling uses, is measured on unix only. Core affinity works on Linux only. Nothing has been run on Windows or WebAssembly.
