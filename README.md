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

`builder.fixed_mode()` turns off auto-scaling and spare parked workers. It also stops the supervisor's periodic sampling: the supervisor sleeps until a worker event or a shutdown. Each node runs its starting worker count. Combine it with `fixed_threads(n)` for the lowest overhead. Because nothing is sampled, telemetry rates and queue trends stay at zero, and a weighted branch routes on queue lengths that are never updated. Each node's processed count and its time split are still collected.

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

### Budgets (experimental)

A budget is a named, bounded amount of memory. `builder.budget("frames", bytes)` makes one, and `builder.budget_within(&total, "frames", bytes)` makes one inside another: a charge counts in the budget it names and in every budget above it, and whichever is full holds the charge back.

What can be charged:

- **Items on a link.** `builder.weigh_link(link, |item| bytes)` (or `weighted_link` for types that implement `Weighted`) gives items a weight. `builder.byte_bounded_link(link, max_bytes)` then bounds the bytes queued, and `builder.charge_link(link, &budget)` charges each item from the moment it is emitted until the node that takes it has processed it. An emit waits while there is no room. An item heavier than a whole bound or budget is let in when that bound or budget is empty, so it is neither refused nor stuck.
- **Reservations.** `budget.reserve(bytes)` takes all of it or waits; nothing is held while waiting. Reserve where a unit of work enters the graph, not in the node that finishes it, or the reservations can starve the work that would free them. `charge.resize(bytes)` grows or shrinks one.
- **Pools.** `Pool::new(name, PoolLimits::default().max_buffers(n), factory)` hands out buffers and waits when all are out (`acquire`, `try_acquire`, `acquire_timeout`). A pool `charged_to(&budget)` keeps each buffer charged while it exists. `with_reusable_output` is unchanged: it makes a buffer whenever none is waiting.
- **Caches.** `Cache::new(name, &budget)` is a keyed cache whose entries are evicted, least recently used first, when a request on its budget would otherwise wait. An entry somebody holds is pinned.
- **Anything else.** `budget.charge(bytes)` returns a `Charge`; dropping it gives the bytes back. `budget.hold(value, bytes)` ties a charge to a value, so data shared in an `Arc` is counted once.

Who owns an item's charge: by default it is released when the consuming node's `process` returns. A node that keeps the item calls `take_input_charge()` and holds the `Charge` with it; a node that re-emits the item calls `forward_input_charge()` before `emit`, and the charge moves to the output instead of being taken twice. `Charge::split` and `Charge::merge` follow items that are split or merged.

Waiting is fair: a request never takes room from a budget an earlier waiter is held up on. Every wait ends when the pipeline aborts.

The scalers keep within budgets. A node held up on a budget or pool is reported as `NodeScalingState::MemoryBound` and is not grown; nor is a node when the budgets lack room for what one more worker is expected to hold (the most one worker was seen to hold recently). Under flow scaling the budget is one more limit in the plan, and a node held up on one is shrunk to the workers the budget keeps busy.

The pipeline refuses to start when a declared need cannot fit (`NodeSpec::requires(&budget, bytes)`, `builder.max_item_bytes(link, bytes)`). If every worker is held up on budgets, pools or links for `builder.budget_deadlock_timeout(..)` (default 10 s) with a request waiting, the pipeline fails with `PiperError::BudgetDeadlock`, whose report names the budgets, the holders and the waiters.

Telemetry (`get_telemetry()` and the CSV log): per budget capacity, charged, reserved, peak and wait; per link bytes queued; per pool and cache their counts; per node `time`, the split of its workers' time into computing, waiting for input, blocked on output, blocked on a budget (by name), blocked on a pool (by name) and waiting for a key handoff; and the process's resident memory next to the bytes charged.

Limits to know about:

- Not available in epoch mode or on feeder links (the pipeline refuses to start), nor through the `pipeline!` macro.
- A weight is read once, when the item is sent, and travels with the item. A weight function that is wrong shows only as the gap between charged bytes and resident memory.
- Memory is counted when it is charged. Charge before allocating (`Cache::get_or_make`, a reservation) or the allocation is uncounted until then.
- Nodes are attributed by index up to 128; later nodes and threads outside the pipeline share one "outside" entry in the holder and wait tables.
- The deadlock watch sees only the pipeline's own workers. If the only thing that could release a budget is an external node or a thread outside the pipeline, and it takes longer than the timeout while every worker waits, the pipeline is failed with a deadlock report. Raise the timeout for such graphs.
- A link's bounds are fixed when the pipeline starts. A budget's capacity can be changed while it runs (`set_capacity`): charges already held stay, and a lower capacity only holds back new ones.
- Budgets set from the machine's free memory, GPU memory and decoder sessions are not built.

### Keyed nodes (experimental)

`keyed_node(name, node)` takes a `KeyedNode`: a node with state per key. Its input link becomes a partitioned link, on which every item with the same key reaches the same worker.

```rust
impl KeyedNode for Reduce {
    type Input = Chunk;
    type Output = BatchResult;
    type Error = String;
    type Key = u64;
    type KeyState = BatchBuffer;

    fn key(&self, chunk: &Chunk) -> u64 { chunk.batch }
    fn start_key(&self, _batch: &u64) -> Result<BatchBuffer, String> { Ok(BatchBuffer::new()) }
    fn process(&self, _batch: &u64, buffer: &mut BatchBuffer, chunk: Chunk,
               _ctx: &mut NodeContext<BatchResult, String>) -> Result<KeyStep, String> {
        buffer.add(chunk);
        Ok(if buffer.is_complete() { KeyStep::End } else { KeyStep::Continue })
    }
    fn end_key(&self, batch: u64, buffer: BatchBuffer,
               ctx: &mut NodeContext<BatchResult, String>) -> Result<(), String> {
        ctx.emit(buffer.finish(batch));
        Ok(())
    }
}
```

`start_key` is called once before a key's first item and `end_key` once after `process` returns `KeyStep::End` (keys still open at shutdown are ended then). Keys map to 1024 buckets (`partition`, by default a fixed hash of the key) and a table maps buckets to workers, each of which has its own queue.

A keyed node scales like any other. When its worker count changes, only the new or leaving worker's share of buckets moves, and the states of their open keys move with them: the old worker gives them up when it reaches a marker placed behind the items it was already sent, and the new worker waits at a marker placed ahead of the later ones. Items of one key from one producing thread are always processed in the order they were sent, so with a single producing thread results are the same at any worker count. When the link is fed by a node with several workers, the order of a key's items is whatever order those workers emit them in, as on any link; a keyed node whose result depends on order then has to order its items itself (epoch mode, the usual remedy, does not work with keyed links yet).

Limits: the keyed node must be the only reader of its input link; not available in epoch mode, on feeder links or through the macro; a key with far more work than the others still lands on one worker. Preferring the worker that holds a key's cache (with stealing), broadcast and multicast are not built.

```bash
cargo run --release --example budget_bench -- run --frames-mib 256 --candidates-mib 256
```

### Benchmark

```bash
cargo run --release --example epoch_bench
```

This runs a 3-stage graph with 1 and with 8 workers per stage, untagged and tagged. It reports throughput (items/s) and round-trip p50/p99.
