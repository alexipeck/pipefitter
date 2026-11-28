# Piper

Piper is a Rust library for building node-based data pipelines.

- `Pipe` is the fixed-width worker primitive for accumulator-style workloads.
- `Piper` is the managed pipeline harness with live outputs, graph-based fork/join execution, dynamic anchor-based worker scaling, pull-based telemetry, optional CSV telemetry, graceful shutdown, abort, and reusable internal buffer leases.
- `pipeline!` is re-exported from the runtime crate and generates a typed pipeline wrapper from either linear node sugar or named graph edges.

Forks are MPMC work-sharing fan-out: each item emitted onto a forked link is consumed by one downstream branch, not broadcast to every branch. Joins are merged streams where multiple upstream nodes send the same type into one downstream link.

Dynamic pipelines can mark one or more heavy nodes with `anchor(...)`. Use `scalable_threads(initial, max)` for scalable anchors, `fixed_threads(n)` for fixed control points that the manager tunes around but never resizes, and `with_scale_policy(NodeScalePolicy { ... })` for finer queue and scaling thresholds. Piper scales scalable anchors up to their configured maximum and scales surrounding nodes to keep anchors fed and drained.

Stateful nodes that need to preserve worker-local state across scale-down can be declared with `node_with_state_merge("name", node, merge_fn)`. The merge function combines a retiring worker's state into a still-active worker between input items. Scalable nodes without a merge function keep the existing behavior: a retired worker runs `cleanup(state)`, and that worker-local state is discarded unless user code saved it there.

Pipelines can also opt into returning the final managed node's state on shutdown with `return_state = StateType;`. The final node still emits normal outputs. For non-mergeable final nodes, `join()` returns `Vec<StateType>`. For final nodes declared with `node_with_state_merge(...)`, `join()` returns the worker states and `join_merged()` returns one merged state.

## Fork/join graph pipeline

Graph pipelines declare every node by name in `nodes = { ... }`, then wire them with `graph = { ... }` edges. The full runnable version lives in [examples/fork_join_pipeline.rs](examples/fork_join_pipeline.rs).

```mermaid
flowchart LR
  input --> prepare
  prepare --> heavy_hash
  prepare --> fixed_hash
  heavy_hash --> normalize
  fixed_hash --> normalize
  normalize --> output
```

```rust
use piper::{PiperConfig, anchor, node, pipeline, NodeExt};

pipeline! {
    pub struct ForkJoinPipeline {
        type Input = Batch;
        type Output = BatchLease;
        type Error = ExampleError;

        config = config();
        nodes = {
            prepare = Prepare.with_reusable_output(|| Vec::<u64>::with_capacity(BATCH_SIZE)),
            heavy_hash = anchor(HeavyHash)
                .scalable_threads(max_parallelism().div_ceil(2).max(1), max_parallelism())
                .with_reusable_output(|| Vec::<u64>::with_capacity(BATCH_SIZE)),
            fixed_hash = anchor(FixedHash)
                .fixed_threads(2)
                .with_reusable_output(|| Vec::<u64>::with_capacity(BATCH_SIZE)),
            normalize = node("normalize", Normalize),
        };
        graph = {
            input -> prepare;
            prepare -> [heavy_hash, fixed_hash];
            [heavy_hash, fixed_hash] -> normalize;
            normalize -> output;
        };
    }
}

let piper = ForkJoinPipeline::start()?;
```

### Graph syntax

| Rule | Meaning |
|------|---------|
| `nodes = { name = expr, ... }` | Each graph node is a named node expression (`Node`, `node(...)`, `anchor(...)`, etc.). |
| `graph = { a -> b; ... }` | Semicolon-separated directed edges. |
| `input` / `output` | Reserved pipeline endpoints (not node names). |
| `source -> [a, b, c]` | **Fork**: work-sharing fan-out (each item goes to one branch). |
| `[a, b, c] -> dest` | **Join**: merged input link for `dest`. |
| Every node | Must appear on both an incoming and outgoing edge. |

Fork edges are MPMC work-sharing fan-out: each item is consumed by one downstream branch, not broadcast to every branch. Join edges merge multiple upstream nodes into one downstream link.

To add more parallel branches, add a key in `nodes`, list it in the fork bracket, and list it in the matching join bracket (for example `prepare -> [a, b, c]` and `[a, b, c] -> merge`).

```bash
cargo run --release --example fork_join_pipeline
```

See [examples/fork_join_pipeline.rs](examples/fork_join_pipeline.rs) for `Node` implementations, buffer leases, telemetry, and concurrent output draining. For linear `nodes = [ ... ]` sugar without a graph, see [examples/pipeline_api_styles.rs](examples/pipeline_api_styles.rs).

For a stateful accumulator that auto-scales, merges worker-local state during scale-down, and returns the final merged state from `join_merged()`, run:

```bash
cargo run --release --example accumulator_scaling
```

## Feeder MPMC links

With the `feeder` feature enabled, `PipelineGraphBuilder::feeder_link(...)` can mark any graph link as a feeder-backed MPMC queue, including links adjacent to external nodes and the public pipeline `input` / `output` endpoints. See [examples/scaling_pipeline_feeder.rs](examples/scaling_pipeline_feeder.rs) and [examples/fork_join_feeder.rs](examples/fork_join_feeder.rs).

## External node pipeline

Use `external_node(Input, Output)` when Piper should own the graph, channels, telemetry, cancellation, and shutdown while user code owns the worker loop. For reusable leased outputs, chain `.with_reusable_output(factory)` on the macro declaration or call `PipelineGraphBuilder::add_external_node_with_reusable_output` / `add_external_node_to_with_reusable_output` when building the graph manually. External workers acquire buffers with `external.acquire_output()` the same way managed nodes use `ctx.acquire_output()`.

```rust
external_hash = external_node(Batch, BufferLease<Vec<u64>>)
    .with_reusable_output(|| Vec::with_capacity(BATCH_SIZE)),

// worker loop
let mut output = external.acquire_output();
output.extend(hash_batch(&batch, ROUNDS));
external.send(output)?;
```

The runnable example in [examples/external_node_pipeline.rs](examples/external_node_pipeline.rs) forks prepared batches to one managed hash branch and one external hash branch, then joins both branches back into a managed normalize node.

```bash
cargo run --release --example external_node_pipeline
```

## Epoch mode, panics, bounded links, affinity and fixed mode

All of this is opt-in; graphs that use none of it behave as before.

### Tags and stoppers

Epoch mode lets several groups of items ("epochs", one simulation tick each, for example) flow through one graph at once without mixing, with results that are bit-identical whatever the worker count or interleaving. Enable it with `builder.enable_epochs()`. Using `ordered_node`, `epoch_join` or a zip enables it too.

```rust
let mut builder = PipelineGraphBuilder::<f64, MyError>::new();
builder.enable_epochs();
let input = builder.input();
let a = builder.add_node(input, node("work", Work).scalable_threads(1, 8));
let sums = builder.add_node(a, ordered_node("sum", EpochSum));
let piper = Piper::start(config, builder.finish(sums))?;

let mut sender = piper.epoch_sender()?;        // one per pipeline
let mut receiver = piper.epoch_receiver();     // ordered output
for tick in 0..ticks {
    for x in inputs(tick) {
        sender.send(x)?;                       // Tag { epoch: tick, seq: 0, 1, ... }
    }
    sender.close_epoch(tick)?;                 // the stopper
}
let (epoch, items) = receiver.recv_epoch()?;   // epoch 0, items in seq order
```

- Items carry `Tag { epoch, seq }`. Nodes read it with `ctx.tag()` / `ctx.epoch()`. Outputs inherit the input's epoch. The k-th output of an input with seq `s` gets seq `s * n + k`, where `n` is the node's `max_outputs_per_item(n)` (default 1; emitting more is an error). On a join link it is then folded with the producer index, so seqs stay unique. `ctx.emit_with_seq(out, seq)` sets the seq explicitly.
- `close_epoch(k)` is the stopper. Epochs start at 0 and close in order. Stoppers are per-link, per-epoch atomic counters (items in flight minus producer closes), not messages, so they work across forks, joins and scaling. A node closes epoch k downstream only after every one of its workers has finished every item of k. Up to `epoch_window(n)` epochs (default 64) are in flight at once; the sender waits beyond that.
- `EpochReceiver` yields `EpochEvent::Item { tag, value }` in `(seq, producer)` order, then `EpochEvent::EndOfEpoch { epoch }`, epochs in increasing order. The plain `receiver()` still works and skips the end-of-epoch markers.
- Untagged items (the plain `sender()`) still flow as before in an epoch-mode graph.
- The tag lives in the same allocation as the item, so a tagged item allocates nothing extra. The hot path uses atomics only.
- Not supported in epoch mode (rejected at `start`): external nodes and feeder links.

### Epoch nodes

| Constructor | Behaviour |
|---|---|
| `ordered_node(name, node)` | One state shared by all workers. Epochs are applied in increasing order, and items within an epoch in `(seq, producer)` order (`.commutative()` allows arrival order). `Node::end_epoch(state, epoch, ctx)` (a default no-op on the `Node` trait) runs after each epoch's last item, so the node can emit a per-epoch result. Its outputs get seq `END_EPOCH_SEQ_BASE + k`. With `finish_with_state`, `join()` returns the single state. |
| `epoch_join::<T, E>(name)` | Placed after a join link (`[a, b] -> j`). Releases epoch k once every producer closed it, sorted by `(seq, producer index)` and renumbered `0..n`. Seq comes first so the order does not depend on which branch of a work-sharing fork took an item. |
| `epoch_join_by_input::<T, E>(name)` | The same, sorted by `(producer index, seq)`, for joins of different streams. The producer index is the producing node's rank in graph order. |
| `builder.add_epoch_zip2(a, b, name)` / `add_epoch_zip3(a, b, c, name)` | Emits `(A, B)` / `(A, B, C)` once per epoch from exactly one item of each input (anything else is a `PiperError::Epoch`). Each input must be the output of one managed node and feed nothing else. |

Branches of a fork that later join must use the same `max_outputs_per_item`, so their seqs agree.

Notes:

- **Where release work runs.** An epoch is released inline by whichever thread completes it on the input link. That can be a worker of the node itself, a worker of an upstream node, or the thread calling `close_epoch`. So `ordered_node`'s `process`/`end_epoch` for a released epoch, and an `epoch_join`/zip release, can run on that thread. Their `core_affinity` and worker count do not govern that work. With a bounded link downstream, do not close epochs and drain the output on the same thread.
- **Seq values after a join.** The order of items is the same on every run. But after a join link, the seq values of a plain node's outputs fold in the producer index, so they depend on which fork branch delivered each item. `epoch_join` renumbers them `0..n`; do that before anything that keys on `ctx.tag()`.

### Panics

Every `process`, `init`, `cleanup`, merge and `end_epoch` call runs under `catch_unwind`. A panic shuts the pipeline down, and `join()` returns `PiperError::NodePanicked { node, worker, epoch, message }`. Before this change a panic left `join()` hanging.

### Scaling floor

Auto-scaling never retires a node's last worker, so a node with an open epoch always keeps a worker to finish it. Scaling is otherwise unchanged.

### Bounded links

`builder.bounded_link(link, capacity)` gives a link a capacity. Senders block while it is full, which gives backpressure, and they give up on abort. Links are unbounded by default. If the output link is bounded, keep draining it: a graceful `join()` waits for the graph to drain, so with a full output and no reader it waits forever.

### Core affinity

`node(...).core_affinity([2, 3])` pins every worker running that node to those CPUs, using `sched_setaffinity` on Linux; on other systems it does nothing. Workers are pooled, so a worker pins itself each time it is assigned to the node and clears the pin when it moves to a node without affinity.

### Fixed mode

`builder.fixed_mode()` turns off auto-scaling and spare parked workers. It also stops the supervisor's periodic sampling: the supervisor sleeps until a worker event or a shutdown. Each node runs its starting worker count. Combine it with `fixed_threads(n)` for the lowest overhead. Because nothing is sampled, telemetry rates and queue trends stay at zero, and a weighted branch routes on queue lengths that are never updated.

### Flow scaling (experimental)

`builder.flow_scaling()` switches the graph to a scaler that needs no anchor. Every node without `fixed_threads` scales, and the worker counts of all nodes are worked out together each sample:

1. From the sources forward, how many items per second each node would have to process, using each node's measured outputs per input. Queued items count as demand.
2. From the outputs backward, so that no node is asked to feed a limited node (`max_threads`, `fixed_threads`) faster than it can take.
3. Each node's demand becomes a worker count from its measured time per item.
4. If that needs more than the budget, every node's demand is cut by one common factor until it fits. The bottleneck gets what it needs and the rest get just enough to keep it fed.

The budget is processor time (one core's worth per core), not threads. A cheap node that holds a thread but uses 3% of a core is charged 3%, and a node that mostly waits on I/O can be given many more threads than there are cores. `PiperConfig::global_worker_cap` still applies, and defaults to 16 per core in this mode.

A node that waits is grown one step at a time, and each step is checked: if more workers did not make it faster (the service behind it is saturated, say), the node gets a ceiling for a while. Before the ceiling is believed, half of the node's workers are taken away again to see whether it really is no slower without them.

What stays the same: `fixed_threads`, `max_threads`, `initial_threads`, state merge on scale-down, epoch mode, weighted branches (one worker) and external nodes. An `anchor(..)` marker has no effect in this mode. The mode is not available through the `pipeline!` macro.

Limits to know about:

- Processor time per thread is measured on unix only. Elsewhere every node is treated as computing all of its time, so a waiting node gets no more threads than there are cores.
- Items that take longer than a scheduler time slice cannot be told apart from waiting when the machine is crowded.
- A node whose workers queue for one lock is not reliably caught. In the benchmark's `locked` workload the lock is unfair, the starved workers rarely finish an item, and the node is treated as computing: it gets up to its share of the processor budget (about as many workers as the default scaler gives it) where one worker would do.
- Growing a waiting node takes a few checked steps, about 0.3 s to reach 80 threads in the benchmark.
- Measured on one 10-core macOS machine only. The numbers are in `docs/journal/LEDGER.md`; `examples/scaler_bench.rs` reruns them.

```bash
cargo run --release --example scaler_bench -- two_heavy flow
```

### Benchmark

```bash
cargo run --release --example epoch_bench
```

This runs a 3-stage graph with 1 and with 8 workers per stage, untagged and tagged. It reports throughput (items/s) and round-trip p50/p99.
