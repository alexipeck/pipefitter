# Pipefitter

Pipefitter runs a graph of processing stages on threads. While it runs, it decides how many workers each stage gets and how much each may hold in memory.

You write each stage as a plain function or a small trait implementation and connect the stages into a graph. Pipefitter then:

- **sizes every stage from its measured cost**, adding workers where the bottleneck is and removing them where they sit idle;
- **keeps memory within budgets you set**, so that stages handling large items (images, audio, point clouds, raster tiles) slow down instead of running out of memory;
- **can give results in a defined order**, identical at any worker count;
- **sends every item with the same key to the same worker**, for per-key state;
- **runs a GPU as one stage**, batching work into it and keeping several submissions in flight;
- **reports where the time goes** for each stage: inside your code, waiting for input, blocked on output, blocked on memory.

Pipefitter is a library for one process on one machine. Running across several machines is not built yet ([status](#traps-and-limits)).

**Use it when** a job has several stages with different costs, the right thread count per stage is not obvious or changes during the run, or items are big enough that memory matters. **You may not need it** for a single uniform `map` over a slice that is already in memory: [rayon](https://crates.io/crates/rayon) does that with less ceremony. (`pipefitter::parallel_map` exists for the case where that map is one step of a Pipefitter program.)

## How to read this

Whether you are a person or a model writing a pipeline for someone:

1. Read [Quick start](#quick-start) and [Core ideas](#core-ideas).
2. Find your case in [Pick a starting point](#pick-a-starting-point) and open the example it names. Every example is a complete program, and most check their own result.
3. Read [Making it run well](#making-it-run-well) before choosing thread counts, link bounds or budgets. A pipeline that gives the right answer on the first run is easy; one that runs well takes the measurements described there.
4. Read [Traps and limits](#traps-and-limits). Each item there has cost someone a run.
5. For a GPU stage, read [docs/device-nodes.md](docs/device-nodes.md) in full first.

Every public item has a doc comment (`cargo doc --open --features device,control,error-policy,epoch-data`). The [Guide](#guide) below explains how the parts fit together; the doc comments give each signature and its exact behaviour.

## Contents

- [Quick start](#quick-start)
- [Core ideas](#core-ideas)
- [Pick a starting point](#pick-a-starting-point): [by scenario](#by-scenario) · [by feature](#by-feature) · [what works together](#what-works-together) · [cargo features](#optional-cargo-features)
- [Making it run well](#making-it-run-well): [scaling](#let-the-scaler-size-the-stages) · [link bounds](#what-a-link-bound-costs) · [small items](#make-items-worth-their-overhead) · [memory](#memory-the-layout-that-holds) · [cores](#threads-pipefitter-does-not-count) · [finding the limit](#finding-what-limits-a-run)
- [Guide](#guide): [nodes](#writing-nodes) · [graphs](#building-graphs) · [feeding and collecting](#feeding-and-collecting) · [scaling](#scaling) · [profiles](#starting-from-an-earlier-run-profiles) · [ordered results](#ordered-results-epoch-mode) · [described pipelines](#a-pipeline-from-a-description) · [state](#stateful-nodes) · [keyed nodes](#keyed-nodes) · [memory budgets](#memory-budgets) · [external nodes and routing](#external-nodes-and-routing) · [device nodes](#device-nodes) · [buffers](#reusable-buffers) · [errors](#errors-panics-and-cancellation) · [telemetry](#telemetry) · [channel backends](#channel-backends)
- [Checking memory in your own tests](#checking-memory-in-your-own-tests)
- [Examples](#examples)
- [Performance](#performance)
- [Traps and limits](#traps-and-limits)
- [Licence](#licence)

## Quick start

Pipefitter is not on crates.io yet. Depend on it from Git, pinned to a revision:

```toml
[dependencies]
pipefitter = { git = "https://github.com/alexipeck/piper", rev = "<commit>" }
```

Take the newest commit of `master` for the revision; [CHANGELOG.md](CHANGELOG.md) says what changed since an earlier one. Pipefitter needs Rust 1.95 or later and is tested on Linux and macOS.

[Optional features](#optional-cargo-features) are named in the same line, here device nodes and the choice of kanal over crossbeam channels:

```toml
pipefitter = { git = "https://github.com/alexipeck/piper", rev = "<commit>", features = ["device"] }
pipefitter = { git = "https://github.com/alexipeck/piper", rev = "<commit>", default-features = false, features = ["channel-kanal"] }
```

The quickest way in is a parallel map, with results returned in input order:

```rust
let squares = pipefitter::parallel_map(0..1_000u64, 8, |x| Ok::<_, String>(x * x))?;
assert_eq!(squares[10], 100);
```

A pipeline with two stages, where the expensive stage gets as many workers as it needs:

```rust
use pipefitter::{NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig, inline_node};

let mut builder = PipelineGraphBuilder::<String, String>::new();
builder.flow_scaling(); // size each stage from its measured cost

let parse = inline_node(
    "parse",
    || -> Result<(), String> { Ok(()) },             // per-worker state
    |_: &mut (), line: String, ctx: &mut NodeContext<u64, String>| {
        ctx.emit(line.trim().parse::<u64>().map_err(|e| e.to_string())?);
        Ok(())
    },
)
.scalable_threads(1, 2);                             // start with 1 worker, at most 2

let score = inline_node(
    "score",
    || -> Result<(), String> { Ok(()) },
    |_: &mut (), value: u64, ctx: &mut NodeContext<u64, String>| {
        ctx.emit(expensive(value));
        Ok(())
    },
)
.scalable_threads(1, 16);

let input = builder.input();
let parsed = builder.add_node(input, parse);
let output = builder.add_node(parsed, score);

let pipefitter = Pipefitter::start(PipefitterConfig::default(), builder.finish(output))?;
let scores: Vec<u64> = pipefitter.run_all(lines)?; // send all, drain, join
```

When a stage returns an error or panics, the run stops: `run_all` returns that error, with the node's name, instead of the outputs. With `Pipefitter::start` and your own sending and receiving, `send` and `recv` then return errors and `join()` says what failed, so always call `join()`. A stage can also [skip or report a failed item](#optional-cargo-features) and go on (`error-policy`).

Run [`examples/quickstart.rs`](examples/quickstart.rs) to see it, along with the expensive stage growing its worker count:

```bash
cargo run --release --example quickstart
```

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

## Pick a starting point

### By scenario

Each row names an example that is a complete, checked program for that case. Copy it and change the stages.

| Your job | Start from | What it shows |
|---|---|---|
| A chain of stages, and you would rather say what you want (results in order, a limit on what is in flight, a profile) than build it | [`described`](examples/described.rs) | `describe!` and `Description`: no thread counts, link bounds or shutdown code |
| A finite batch: parse, do expensive work, aggregate, one result at the end | [`batch_aggregate`](examples/batch_aggregate.rs) | Flow scaling with no thread counts, skipped bad records counted, merged state from `join_merged()`, a report of what ran |
| Large items (images, tiles, buffers) under a memory cap | [`memory_chain`](examples/memory_chain.rs), then [`large_items`](examples/large_items.rs) | The budget layout that holds a cap through a chain of stages, charging before allocating, a start that refuses an impossible budget |
| A live source that must not be delayed by a slow pipeline | [`live_feed`](examples/live_feed.rs) | `try_send` into a bounded input, dropping and counting, a blocking stage, graceful stop and cancel |
| Results that must be identical on every run, from one or several producer threads | [`epoch_sources`](examples/epoch_sources.rs), [`ordered_results`](examples/ordered_results.rs) | Epoch mode, one sender per producer, an ordered node, a slow consumer |
| Very many small items through a few plain functions (parse, convert, check) | [`described_batching`](examples/described_batching.rs) for the figures; any `describe()` chain of `map` stages | A described pipeline batches such inputs by itself |
| Different kinds of item, or two consumers for every item | [`routing`](examples/routing.rs) | Batching small items, pass-through routing, chained consumers (Pipefitter has no broadcast) |
| A slow blocking call between CPU stages (a remote service, a database) with a limit on calls in flight | [`live_feed`](examples/live_feed.rs) for the shape; no example of its own | `fixed_threads(limit)` on the calling stage, flow scaling for the rest. For results in input order: epoch mode with one item per epoch and a window well above the limit |
| State per key (per file, per customer, per sensor) | [`keyed_groups`](examples/keyed_groups.rs) | A keyed node |
| State per key whose order matters, fed by several producers or a stage with several workers (sessions per user from an interleaved stream) | [`epoch_sources`](examples/epoch_sources.rs) | Epoch mode and an `ordered_node` that keeps a map by key. A keyed node alone has no order per key behind several workers |
| A GPU or other submit-and-poll device as one stage | [`device_node`](examples/device_node.rs), [docs/device-nodes.md](docs/device-nodes.md) | A device node between CPU stages, budgets around it, a failed device, a stuck device, run-time tuning |
| A stage driven by your own thread or runtime | [`external_node_pipeline`](examples/external_node_pipeline.rs) | An external node |

### By feature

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
| See what each stage is doing | `get_telemetry()`, CSV log | [Telemetry](#telemetry), [finding the limit](#finding-what-limits-a-run) |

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

### Optional cargo features

Nothing below is on by default. A feature that is not enabled is not compiled, and a feature that is enabled but not used by a node adds no measurable cost per item (`scripts/ab_overhead.sh`, which compares two builds on `examples/overhead_bench.rs`). The exception is `flowline`, which costs epoch mode something even when no link uses it ([figures](#what-each-optional-feature-costs)).

| Feature | Adds |
|---|---|
| `device` | `device::spawn`: run a submit/poll device (a GPU) as a stage through the `Device` trait |
| `control` | `pipefitter.control()`: change a node's worker limits (`set_worker_limits(node, min, max)`, `clear_worker_limits`) and the global worker cap while the pipeline runs |
| `epoch-data` | `EpochSender::set_epoch_data`, `NodeContext::epoch_data_ref` / `epoch_data`, `EpochReceiver::recv_epoch_with_data` / `last_epoch_data` |
| `error-policy` | `on_error(OnError::Skip / Report)`, `error_limit`, `Pipefitter::errors`, `Pipefitter::error_counts` |
| `flowline` | `flowline_link`, a flowline-crate queue for one link |
| `channel-kanal` | kanal channels instead of crossbeam (with `default-features = false`). If anything in the build turns it on beside the default, every pipeline in the program uses kanal. |

## Making it run well

A first pipeline usually gives the right answer. Whether it also uses the machine well depends on a few choices that nothing checks for you. This section says what each choice trades and how to see, from the telemetry, that one is wrong.

### Let the scaler size the stages

Call `builder.flow_scaling()` and give no thread counts, or only a maximum where a stage must not take the whole machine. Flow scaling measures each node's time per item and its outputs per input, works out from the sources forward how many workers each node needs, and shares the machine's processor time when the total is more than there is.

What the thread setters mean, since the names mislead:

| Setter | Starts with | May grow to |
|---|---|---|
| none | 1 worker | the pipeline's worker cap |
| `scalable_threads(start, max)` | `start` | `max`. The scaler may also go below `start`, down to 1: it is not a minimum. |
| `max_threads(n)` | half the machine's cores (or `n` if smaller) | `n` |
| `initial_threads(n)` | `n` | the machine's cores |
| `fixed_threads(n)` | `n` | never changes |

Use `fixed_threads(1)` for a stage that must not run on two threads at once. Use a maximum for a stage that holds something scarce per worker (a connection, a large scratch buffer). A node's maximum is a hard limit on how many of its `process` calls run at once, so it is also how to respect a limit set elsewhere (a service that takes at most 64 calls: `fixed_threads(64)`, or `scalable_threads(1, 64)`). A stage that only waits (a blocking call that uses no processor time) costs nothing at its maximum: give it `fixed_threads(n)` so it does not spend the start of the run growing.

Flow scaling has one known weak spot: behind a tightly bounded link on a machine short of processor time, it reads the low rate as low demand and settles on too few workers ([next section](#what-a-link-bound-costs)).

### What a link bound costs

A bound on a link is backpressure. It holds the producer to the consumer's pace and caps what is queued, which is what keeps memory and latency in check. Without any bound, a fast source fills memory with queued items.

The cost is in the hand-over. When a bounded queue fills, the sender sleeps until a receiver makes room; when it empties, the receiver sleeps until a sender adds an item. Each wake-up takes the operating system some time. If the queue holds less work than one wake-up lasts, both sides spend most of their time asleep, waiting for each other, and throughput falls to about the bound divided by the wake-up delay, whatever the stages could do.

On an idle machine wake-ups are fast and this does not show. On a busy one it does: a graph with its input bounded to 64 small items ran in 1.1 s alone and in 18 to 33 s beside ten processes using the processors, while the same graph with a larger bound or none ran in 1.5 s there. Flow scaling made it worse by shrinking the stage to between one and two workers. A test on a quiet machine will not show the problem.

There is no right number: it depends on what moves through the link.

- **Think of a bound as time, not as a count.** A bound holds `bound ÷ items per second` of work. That should be much longer than a thread wake-up on a loaded machine, which can be a millisecond or more. For items that take microseconds each, that means a bound in the thousands; for items that take a second each, two is plenty.
- **For large items, bound by bytes or by a budget** (`byte_bounded_link`, `charge_link`), not by a small count. The limit you care about is memory.
- **Bound the input link of a pipeline fed faster than it can run**, and the output link when the consumer is slower than the pipeline. The links between nodes usually need no bound of their own when those two are bounded and the scaler is on.

**How to see a bound that is too tight.** In the telemetry, the node after the link reads mostly `waiting_for_input` and the node (or your producer thread) before it is mostly blocked sending, both at once, while the link's `len` hovers around half its bound and the process uses few cores. Either stage alone looks idle. Raise the bound and the run speeds up.

### Make items worth their overhead

An item costs about 50 ns to pass through a stage. Below about a microsecond of work per item that overhead dominates: send a `Vec` of items instead of single items. With three near-empty stages, one `u64` per item ran at 50 ns per item, a `Vec` of 64 at 2.4 ns and a `Vec` of 1,024 at 0.5 ns ([`examples/batching_bench.rs`](examples/batching_bench.rs)). [`examples/routing.rs`](examples/routing.rs) does this for 16-byte events.

A [described pipeline](#a-pipeline-from-a-description) does this by itself through its leading stages that are plain functions: it measures the work per input and sends several inputs as one message when that work is small ([batching](#batching-in-a-described-pipeline)). A graph made with the builder does not; there the `Vec` is yours to make.

### Memory: the layout that holds

To keep a chain of stages under a memory cap:

1. **Give each link that carries large items a budget of its own** (`builder.budget`, `weigh_link`, `charge_link`), and split the cap between them yourself.
2. **Do not put the input link and the output link of one stage under one budget or one parent budget** if the cap has to hold. A worker pays for its output before it makes it, and waits if there is no room. But when the input it holds is charged to the same budget tree, that wait could last for ever: the queued inputs can fill the budget, and only this stage takes them off. So such a worker makes its output unpaid and pays at `emit`. There it waits only as long as something its node has sent earlier is still charged, because that room is sure to come back; when nothing is, the output goes in over the limit. The run keeps moving at any budget size, and memory runs over: by up to one item per worker while the outputs are being made (which the budget does not see), and by up to one output per node in what the budget itself counts, so its `peak()` can read above its capacity.
3. **A node's first item is made unpaid.** Until a link has carried its first item, Pipefitter does not know what an item weighs. Workers that start together (fixed mode) take turns until it does, so one item is unpaid, not one per worker. If a node's first four items emit nothing the workers stop taking turns, and each may then make one unpaid item.
4. **Or charge inside `process` before allocating** (`budget.charge(bytes)`, and keep the `Charge` in the item). This is exact with any layout and any thread count, at the price of a few lines in each node.
5. **Declare the largest item** with `builder.max_item_bytes(link, bytes)` or `NodeSpec::requires(&budget, bytes)`, so that a budget smaller than one item is refused at start. Undeclared, an item larger than an empty budget is let in, and memory exceeds the budget by the difference; the run says nothing, and the only sign is that budget's `peak()` reading above its capacity.
6. **For small items, weigh more than the item.** A queued item also holds Pipefitter's own record of it (the message, its tag, the link's bookkeeping), which no weight function sees. For large items this is noise. For a 24-byte event it was most of the memory: 2.5 million queued events weighed 57.6 MiB by `size_of` and held 414 MiB on the heap, about 160 bytes each, in epoch mode. A budget fed such weights reads within its limit while the heap is several times over. Add an allowance per item to the weight (the trial that found this used `size_of::<T>() + 136`), or batch small items into `Vec`s, and check the result with the [counting allocator](#checking-memory-in-your-own-tests). The allowance is a measured figure for one layout, not a constant of the library.

Measured on 16 MiB items through three stages with budgets summing to 240 MiB (heap peak, counting allocator): one parent budget over both links, 256.6 MiB; separate budgets with seven fixed workers on the middle stage, 256.3 MiB; separate budgets under flow scaling, 240.4 to 240.5 MiB; charging inside `process`, 240.4 to 240.6 MiB. [`examples/memory_chain.rs`](examples/memory_chain.rs) shows the layout that held and the charge-first form, and checks its heap peak.

**Splitting the cap.** Pipefitter has no rule or setting that splits a cap for you; count buffers. A worker of a stage whose input and output links are both charged holds one item of each while it works, so:

- The smallest cap a chain can run in is one input item plus one output item of its largest such stage (16 MiB items: budgets of 16 + 16 MiB ran; every split of 24 MiB was refused at start once the item size was declared).
- A budget on a link gives room for that many items, and the stage between two budgets can run at most as many workers as the smaller of the two has items. In one trial with 15 buffers of 16 MiB over two links, 8 + 7 ran fastest of the four splits tried (7 + 8, 9 + 6 and 6 + 9 were about 6, 9 and 17 % slower, on a machine where repeats differed by several per cent), and all four held the cap. A likely reason for giving the link before the stage one more: the workers of the stage before it each pay for an item ahead. Measure your own chain; the split is cheap to vary.
- Keep the total one item under a hard cap: budgets summing to exactly 256 MiB peaked at 256.6 to 256.7 MiB on the heap.

Leave some slack under a hard cap: a budget counts what is charged, not what your code allocates beside it (scratch space, the allocator's own overhead, and on Linux memory the allocator keeps after a free; see [memory on Linux](#memory-budgets)).

### Threads Pipefitter does not count

The scalers size Pipefitter's workers to the machine's cores. They do not count your producer and consumer threads, an external node's thread, or a device node's threads. Usually that needs nothing from you: the operating system shares the cores, and a thread that mostly waits takes little.

Do not cap the workers to hold cores back for a GPU's device threads. Measured on three machines with real GPUs (before flow scaling took more than its share of a busy machine, see below; not measured again since, and `fair_share()` is the setting to try first if a device thread is short of its core), a device thread used 0.1 to 0.6 of a core and got it whatever the CPU stages were doing. A cap (`global_worker_cap`) did not raise the rate in any run, and where the CPU stages were the limit it lowered it by what the removed workers would have done ([device guide](docs/device-nodes.md#not-starving-the-rest-of-the-program)). Consider a cap only for a thread of yours that needs a whole core to itself, after measuring that it is short of one. Then check the stages again: under a cap, flow scaling gave nearly all the workers to the stage in front of a device node and too few to the one behind it.

A stage that mostly waits (on I/O, a lock, a remote call) can have many more workers than cores: flow scaling charges it only the processor time it uses.

**Beside other work, flow scaling takes more than its threads' share.** When something else is using the processors, each of the pipeline's threads gets only a share of a core, and more threads get a larger share. Flow scaling measures this (its computing workers' time on items by the clock against the processor time they got, leaving out what its own threads cost each other), multiplies its processor budget by the shortfall (at most fourfold), tries that for about 0.6 s, and keeps it only if the pipeline then gets at least 5 % more work done. It goes back when the machine is quiet. What it gains it takes from the other work. `snapshot.processor_budget_factor` reads the multiplier: above 1 it is why a run holds more computing workers than the machine has cores. Measured on one 10-core Apple machine in December 2026, a three-stage computing chain:

| Other busy threads | Keeping to its share (`fair_share()`) | Default | Workers on the heavy stage |
|---|---|---|---|
| none | 41,000 items/s | 41,000 | 9 |
| 3 | 32,600 | 33,300 | 9 → 9.6 |
| 10 | 22,100 | 27,400 | 9 → 14 |
| 40 | 8,400 | 17,400 | 9 → 24 |

Call `builder.fair_share()` when the other work matters more than the pipeline: threads of your own in the same process that need whole cores, a second pipeline, or a machine you share. A stage that waits is not counted, and a stage whose workers queue for a lock of their own looks the same as one held off its processors, which is what the trial is for: more threads bring it nothing, the larger budget is given up, and it is tried again after 5 s, then 10 s, up to once a minute.

### Finding what limits a run

Pipefitter does not name the bottleneck for you. Read it from `pipefitter.get_telemetry()` **while the pipeline runs** (after the queues drain, worker counts read 0). For each node, `time` splits its workers' time since the start:

| A node reads mostly | It means | Look at |
|---|---|---|
| `computing`, with items queued on its input link (`len`, `trend`) | This node is the limit. If it is at its maximum workers, raise the maximum or make the stage cheaper. | `active_threads`, `desired_workers`, its `max_thread_count` |
| `waiting_for_input` | The limit is before it: an earlier node, or your source. | The node before, and so on back |
| `blocked_on_output` | The limit is after it: a later node, or your consumer not reading fast enough. | The node after, and so on forward |
| `blocked_on_budget` or `blocked_on_pool` | Memory is the limit. `time.budgets` and `time.pools` say which. | `snapshot.budget(name)`: `charged` against `capacity`, and its `wait` and `waits` |

Walk from the node that waits toward what it waits for; where the waiting turns into `computing` is the limit. When two neighbours both wait on each other, the link between them is bound too tightly ([above](#what-a-link-bound-costs)).

In epoch mode a full window also reads as a slow source: the first node waits for input while the source is held back. Compare `pipefitter.open_epochs()` with the window ([epoch mode](#ordered-results-epoch-mode)).

In a chain under budgets, the node with the most `blocked_on_budget` is not always the one that needs more memory. In a decode, filter, reduce chain with a budget on each of the two large links, `decode` showed nearly all the budget waiting and `filter` showed `waiting_for_input`, yet giving the first budget more was slower: the limit was the pair of buffers each `filter` worker holds, so the count of buffers in the smaller budget set the rate. Read a budget wait as "the cap is the limit" and then count buffers ([splitting the cap](#memory-the-layout-that-holds)).

Four things the split cannot tell you today:

- **`computing` is wall-clock time inside `process`, not processor time.** A stage that sleeps, blocks on I/O or waits on a lock inside `process` reads as computing. A stage that only slept 300 µs per item read 45 % computing. You have to know which of your stages wait.
- **A machine out of processor time looks like every stage being busy.** When more workers want to run than there are cores, each stage's `computing` grows with time spent waiting for a core, and no stage stands out. Compare the process's processor use with the core count (`top`, or `getrusage`): at the core count, the machine is the limit, and the fix is cheaper stages or fewer of them, not more workers.
- **A device node is blank in the snapshot.** Its numbers are in the handle `device::spawn` returns (`stats()`): see [device nodes](#device-nodes).
- **Fixed mode does not sample.** The time split still fills in, but rates, `busy_ratio`, `service_time` and `desired_workers` stay at zero or one.

[`examples/live_feed.rs`](examples/live_feed.rs) prints this table once a second, and `batch_aggregate` prints a report at the end.

## Guide

### Writing nodes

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

`node("resize", Resize { width: 640 })` names it, and `inline_node(name, init, process)` does the same from closures (`.with_cleanup(..)` adds a cleanup). Then set its threads if you need to ([what the setters mean](#let-the-scaler-size-the-stages)). An `inline_node` takes `scalable_threads`, `fixed_threads`, `max_threads`, `with_reusable_output`, `requires` and `on_error` directly; for any other setter (`initial_threads`, `core_affinity`, `max_outputs_per_item`, ..) call `.into_node_spec()` first, a trait method that needs `use pipefitter::IntoNodeSpec;`. A node passed without a name is named after its type, without the paths: `Decode<Vec<u8>>`. Two nodes of one type then share a name, so name them. A node's error type must be the pipeline's error type `E`.

`init` runs on the worker thread after `start` has returned, so an error from `init` comes out of `join`, not `start`. `cleanup` runs when a worker ends normally or is retired by scaling; it does not run after an abort.

### Building graphs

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

### Feeding and collecting

- **A finite batch:** `pipefitter.run_all(inputs)` sends every input, collects every output on a second thread (so a bounded output link cannot stall the sends), waits for the queues to empty, shuts down and joins. Outputs come in arrival order. It consumes the pipeline and returns only the outputs: for telemetry during the run, returned state or error counts, write the loop yourself as below. With an external node in the graph, take its handle and start its loop first: `run_all` refuses (`PipefitterError::InvalidGraph`) while a handle has not been taken, because nothing would work off that node's input.
- **In input order:** `pipefitter::parallel_map(inputs, max_threads, f)` for a single function, or [epoch mode](#ordered-results-epoch-mode) for a graph.
- **A source that must not stall:** bound the input (`builder.bounded_link(builder.input(), n)`, or by bytes or a budget) and send with `sender.try_send(x)` or `send_timeout(x, d)`. When the input is full, the item comes back in `TrySendInputError::Full(x)` and the source can drop it, keep only the newest, or try later ([`examples/live_feed.rs`](examples/live_feed.rs)).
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

### Scaling

There are three scalers. Pick one per graph.

- **Flow scaling** (`builder.flow_scaling()`): the one to start with. Every node without `fixed_threads` scales. Each sample, Pipefitter works out from the sources forward how many items per second each node must handle, and from each node's measured time per item how many workers that takes. If the total is more processor time than the machine has, every node's share is cut by the same factor, so the bottleneck gets what it needs and the rest just keep it fed. A node that mostly waits (on I/O, a lock) is charged only the processor time it uses, so it can have more workers than there are cores; the worker cap in this mode is 16 per core. A node is grown one checked step at a time, and stops growing when more workers stop helping. It is the newest of the three; its known weak spot is [a tightly bounded link on a busy machine](#what-a-link-bound-costs).
- **Anchor scaling** (the default). Mark the expensive node or nodes `anchor(..)`. Anchors scale up to their maximum, and the nodes around them are scaled to keep them fed and drained. A bounded or flowline link in front of a node does not hide its work from this scaler: while the link is nearly full and the node's workers are at work nearly all the time, the node gets another worker. Tune with `.with_scale_policy(NodeScalePolicy { target_queue_seconds, low_queue_seconds, scale_down_after, underutilized_busy_ratio, .. })`. The worker cap is 2 per core.
- **Fixed** (`builder.fixed_mode()`). No scaling and no periodic sampling. Each node runs its starting worker count. This mode has the least overhead and suits a fixed, known workload or a tight per-tick loop.

**Changing limits while running** (feature `control`). `let control = pipefitter.control();` gives a handle any thread can use. `control.set_worker_limits("score", 2, 6)` keeps a node between 2 and 6 workers whatever its scaler would choose (`min == max` pins it, and a minimum holds workers even on an idle node). The limits stand in for the node's own, so a maximum above the one in the graph lets it grow past that. A node with `fixed_threads` goes down for a lower limit or cap and gets its workers back once that is lifted. `clear_worker_limits` hands the node back to its scaler, and `set_global_worker_cap(n)` changes the cap across the pipeline, for example while another job needs the machine. Changes start at the next sample. A lowered limit retires one worker per sample, each after it finishes the item it holds, so it takes a few samples to hold: in `tests/worker_limits.rs` (5 ms samples), every worker above a lowered cap was gone 5 to 63 ms after the change, and none ran past it afterwards. Static limits hold at all times: no node ran more items at once than its maximum, and the pipeline never more than the global cap. Workers are retired the way the scaler retires them, so keyed nodes hand their keys on and merged state is kept. Fixed mode refuses the handle's requests.

`PipefitterConfig::sample_interval` (default 10 ms) sets how quickly scaling reacts. For short, tick-paced work, use 1–2 ms. `global_worker_cap` caps workers across the whole pipeline. `node(..).core_affinity([2, 3])` pins a node's workers to CPUs (Linux only; elsewhere it does nothing).

Processor time per thread is measured on unix only. Elsewhere, flow scaling treats every node as computing all of the time.

When the worker cap is full and one node is below its target, flow scaling takes as many workers from the node furthest above its own target as the first is short of, in one step. A keyed node, and a node whose state is merged, still give workers up one at a time, because each hands its keys or its state on.

### Starting from an earlier run (profiles)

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

What it saved, on one 10-core Apple machine in December 2026 (60,000 items, medians of 5; the profile came from a cold run of 6,000): a chain with a stage that sleeps 2 ms ran in 1.38 s cold, 1.11 s from a profile and 1.09 s at fixed, hand-set worker counts. A chain of stages that only compute ran in 1.40, 1.40 and 1.37 s: there the scaler's own search costs a few hundredths of a second and a profile has little left to save. With the source paced at 1,000 items a second, the seeded run used the same 5 workers as the cold one; at 10,000 a second its peak was 38 against the cold run's 48. See [`examples/profile_start.rs`](examples/profile_start.rs).

### Ordered results (epoch mode)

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
- **Several sources:** `builder.epoch_sources(3)` lets three threads (one per sensor, say) each take an `epoch_sender()` and feed the same epochs. Each numbers its own items. An epoch closes once every source has closed it, so each source closes every epoch, even an empty one. Items are ordered by seq and then by source, so results stay identical at any worker count. Funnelling the sources through one thread instead would interleave them in arrival order, which changes from run to run. See [`examples/epoch_sources.rs`](examples/epoch_sources.rs).

Three things to get right:

- **A sender's rank is the order of the `epoch_sender()` calls.** Take every sender on one thread, in a fixed order, and then move each into its producer thread. Calling `epoch_sender()` inside the producer threads compiles, but the ranks then depend on which thread gets there first, and the order of the output can differ from run to run.
- **The window does not hold producers back for a slow consumer.** An epoch leaves the window when it reaches the output link, not when your consumer has read it, and the output link is unbounded unless you bound it. With a consumer that took 25 ms per result, 288,256 of 320,000 readings were in flight at once (75 MiB); with the output link bounded, 17,152 (5.4 MiB). Bound the output link when the consumer can be slower than the pipeline.
- **Epoch size is a trade.** Larger epochs cost less per item and wait longer for their last item; an ordered node holds its epoch whole, so an epoch is also a unit of memory.

See [`examples/ordered_results.rs`](examples/ordered_results.rs). Epoch mode refuses external nodes, device nodes and flowline links when the pipeline starts.

Weighted, byte-bounded and charged links work in epoch mode, and so do keyed nodes; results stay identical at any worker count (`tests/epoch_resources.rs`). Limits:

- **Budgets and items held back.** An ordered node, an epoch join and the epoch receiver hold items back until their epoch can be released in order. Those items have left their link, so its budget no longer charges them; charging them could deadlock, because later items would fill the budget while the item everything waits for still has to be emitted. Instead, when the link in is weighted and charged, the held items are weighed, and the source opens a new epoch only while the budget's charges, the held bytes and one more epoch of the size seen lately all fit in the budget (and no more epochs than fit are open). The oldest epoch always opens, and an ordered node must hold its epoch whole, so with epochs of steady size memory stays within the budget or one epoch, whichever is larger. The size is an estimate, the largest of the last 8 epochs: when epochs suddenly grow, the epochs already let in at the old size can overshoot once, by at most as many epochs as fitted at that size. In `tests/epoch_resources.rs`, 256 KiB epochs against a 1 MiB budget peaked at 1,024 KiB with 3 to 4 epochs still overlapping. With 3.2 MiB epochs against a 128 KiB budget, epochs went one at a time and memory peaked at 3,200 KiB, one epoch, where the same graph without budgets held 34 MiB (11 epochs). Going one at a time cost throughput there (290 ms against 55 ms), because each epoch waited for its slow first item alone: size a budget to hold a few epochs. Ten 256 KiB epochs followed by ten of 3.2 MiB peaked at 3.4 to 3.9 MiB, against a worst case of 12.8 MiB. The output link counts only while an epoch receiver is in use. `pipefitter.held_epoch_bytes()` gives the bytes held back now and at most.
- A keyed node carries a key's state from item to item, so its results are identical at any worker count only if each key's items reach it in the same order every run. Epoch mode refuses a keyed node unless its input comes from the pipeline input with one epoch source, from an ordered node, or through nodes limited to one worker (`fixed_threads(1)`), or the keyed node is marked `.commutative()` because its results do not depend on that order. The refusal lists all of these remedies; it does not say which condition failed. With several epoch sources, the first condition is the one that no longer holds. With the `control` feature, the nodes that order relies on cannot be given more workers. The keyed node itself may have any number.
- A keyed node that ends a key in `process` emits under that item's tag, so give it `max_outputs_per_item` for the extra outputs. Keys still open at shutdown end in `end_key`, and what they emit comes out untagged (`EpochEvent::Untagged`).

### A pipeline from a description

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
- **The limit an ordered run sizes for itself.** With `ordered` and no limit given, the run starts with room for two inputs per thread the scaler may use, and grows the limit to about a quarter of a second of work at the fastest pace it has reached (up to a fixed most; it does not shrink; `Run::in_flight()` reads it). The pace is the last stage's own, so a source refilling an empty pipeline, inputs waiting between two stages, and a consumer reading off outputs that had waited for it do not count as pace. It is that large because a small limit is slow on a machine whose threads wait for a processor, ordered or not: the feed, the workers and the consumer must each be given a processor once for every limit's worth of inputs, so the pace becomes the limit divided by how long they wait. On one 10-core Apple machine in December 2026, 0.18 ms of work per input, beside ten busy threads: 28,000 inputs a second with no limit given, ordered and unordered alike; with a limit of 4,096 or 1,024 the same; with 256, 19,000 to 21,000; with 64, 10,000; with 16, 7,500 to 10,600. Order is a small part of that: with the same window held outside the pipeline and fixed worker counts, unordered output did 2,300 a second at a window of 16 where ordered did 2,100 to 2,400, 5,000 against 4,500 at 64, 15,500 against 13,200 at 256, and 28,000 against 25,500 at 1,024. On the quiet machine all of them did 41,000 to 44,000. On a 20-thread Linux laptop beside twenty busy threads: 47,000 at 4,096, 38,000 to 42,000 at 1,024, 26,000 at 256, 11,000 to 12,600 at 64, where no limit did 47,000 to 48,000; and alone, 75,000 with no limit, 68,000 at 64 and 52,000 at 16. So give a small limit only when memory needs it (large items), and expect that cost on a busy machine: a limit worth less than about a tenth of a second of the pipeline's pace costs throughput there.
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

On one 10-core Apple machine in December 2026, [`examples/described.rs`](examples/described.rs) (20,000 lines through a stage that sleeps 2 ms, in order) took 0.70 s cold and 0.42 s from the profile a training run of 2,000 lines had left (three runs: 0.69 to 0.70 and 0.42 to 0.45).

#### What to set, and when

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

#### Batching in a described pipeline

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

On one 10-core Apple machine in December 2026, in use by other programs at the time, three `map` stages, nanoseconds per input by the clock ([`examples/described_batching.rs`](examples/described_batching.rs), medians of 3 runs of a fraction of a second to a few seconds, each started cold):

| Work per stage | Off | Auto | Best fixed size | Ordered: off | Ordered: auto | Ordered: best fixed |
|---|---|---|---|---|---|---|
| near none | 134 | 35 | 26 | 283 | 43 | 41 |
| 100 ns | 224 | 76 | 63 | 381 | 82 | 88 |
| 1 µs | 828 | 574 | 594 | 1,204 | 676 | 623 |
| 5 µs | 3,474 | 3,394 | 2,703 | 4,165 | 3,091 | 2,457 |
| 20 µs | 10,263 | 11,391 | 9,853 | 10,773 | 11,267 | 9,964 |

At 20 µs a stage `Auto` does not batch, so its column there is the same pipeline as `Off`, and the difference between them is the spread of the measurement: from 5 µs up, repeated runs of one configuration differed by a quarter or more on that machine. Read those two rows as "no clear difference". A run started from a profile skips the cold start: 2 million inputs through 100 ns stages took 0.65 s with batching off, 0.19 s automatic from cold and 0.15 s automatic from a profile.

With the third stage an `inline_node` doing the same work (`SHAPE=head`: two stages batched, one not), on the same machine, busy at the time, three single cold runs of each configuration taken in turn, lowest to highest: near-empty stages 120 to 153 ns per input with batching off against 67 to 82 automatic, and ordered 295 to 324 against 144 to 154; 100 ns stages 190 to 301 against 138 to 148, and ordered 355 to 394 against 186 to 210. The stage that is not batched still costs a message per input, so a batched head gains less than a pipeline batched from end to end.

With a paced source and a hold of 1 ms, the time from `send` to the output being read had a median of 0.5 to 0.7 ms and a 99th percentile of 1.5 to 2.5 ms, against 0.02 ms and 0.3 ms with batching off (and up to 9 ms at the 99th percentile in one run with batching off, the machine being busy). With a hold of 20 ms the median was 12 ms.

#### Stage fusion: measured, not built

Stage fusion would run adjacent `map` stages in one node, so that an input crosses one thread instead of one per stage. Pipefitter does not do it. Before building it, the most it could gain was measured: the same chain as its stages apart, and as one `map` whose function calls the stages' functions one after another, which is what a fused node does with nothing added for the fusing itself (`cargo run --release --example described_batching -- fusion`).

Three equal stages, nanoseconds per input by the clock, as median (least to most) of 5 runs each, the two forms taking turns, on the same 10-core Apple machine in December 2026. Other programs were running, more of them towards the end (the rows are in the order measured, and the load average went from 9 to over 100). Each run starts cold and lasts 0.7 s or more.

| Work per stage | Order | Batching | Stages apart | One stage by hand |
|---|---|---|---|---|
| near none | any | off | 122 (117 to 138) | 114 (83 to 115) |
| near none | any | auto | 7.2 (6.9 to 10.4) | 7.3 (5.5 to 15.7) |
| near none | ordered | off | 311 (280 to 388) | 313 (282 to 380) |
| near none | ordered | auto | 13.2 (13.0 to 15.0) | 11.9 (11.1 to 16.2) |
| 100 ns | any | off | 187 (178 to 207) | 186 (184 to 196) |
| 100 ns | any | auto | 42.6 (33.1 to 74.1) | 48.6 (37.6 to 63.4) |
| 100 ns | ordered | off | 412 (401 to 837) | 426 (415 to 687) |
| 100 ns | ordered | auto | 35.3 (33.8 to 41.7) | 46.6 (40.7 to 50.9) |
| 1 µs | any | off | 577 (541 to 657) | 560 (461 to 888) |
| 1 µs | any | auto | 470 (429 to 527) | 468 (419 to 539) |
| 1 µs | ordered | off | 770 (736 to 863) | 681 (607 to 686) |
| 1 µs | ordered | auto | 543 (525 to 581) | 552 (499 to 587) |
| 5 µs | any | off | 2,423 (2,282 to 2,821) | 2,323 (2,186 to 2,685) |
| 5 µs | any | auto | 2,769 (2,227 to 3,253) | 2,603 (2,184 to 3,296) |
| 5 µs | ordered | off | 2,337 (2,211 to 4,033) | 2,226 (2,019 to 2,643) |
| 5 µs | ordered | auto | 2,037 (2,023 to 2,076) | 2,019 (1,989 to 2,285) |
| 20 µs | any | off | 8,684 (7,873 to 17,236) | 11,583 (8,375 to 14,876) |
| 20 µs | any | auto | 10,862 (8,859 to 14,645) | 8,759 (8,013 to 15,170) |
| 20 µs | ordered | off | 9,261 (8,535 to 13,929) | 8,076 (7,889 to 15,541) |
| 20 µs | ordered | auto | 8,416 (8,271 to 14,801) | 9,236 (7,972 to 14,649) |

Three rows have spreads that do not overlap, or overlap by a nanosecond. There are three more readings from while the mode was being written: two with fewer inputs per run (the near-empty and 100 ns rows then lasted 0.2 to 0.5 s), and one of an earlier form of the mode that had only some of the cases. What they gave is beside each row.

- **Batching off, near-empty stages, unordered:** one stage took 6 % less time here. In the two readings with shorter runs it took a third less (149 against 100 and 141 against 96, the spreads apart both times).
- **Batching off, 1 µs stages, ordered:** one stage took an eighth less. Two of the other readings agreed (742 against 631, 700 against 585) and one showed no difference (887 against 878).
- **Automatic batching, 100 ns stages, ordered:** one stage was a third *slower*. Two of the other readings also had it slower, by a sixth (41.6 against 48.6, 42.4 against 48.5), and one showed no difference (78 against 81).

Every other row is inside its spread, and that includes the default at near-empty stages: in the readings with shorter runs one stage was up to a fifth quicker there, which was the cold start (an automatic run sends single inputs for its first 30 ms, and single inputs are where a hop costs most); in runs of 0.7 s and more it is gone. With automatic batching a hop between stages is already shared by all the inputs of a message, so there is little left for fusion to remove: at 100 ns a stage the three stages apart ran at 35 to 43 ns per input, and the work alone is 300 ns, which is 30 ns per input on all 10 cores.

Workers, as the most seen in all nodes together: for near-empty stages with automatic batching the one stage had 2 or 3 where the three stages had 6 to 10, except in one unordered reading where it reached 10. With batching off and ordered output the one stage (near-empty, 100 ns or 1 µs) went to 43, 72, 83 and 133 workers in four of the rows read, on 10 cores, where the three stages apart stayed at 13 to 21. That is flow scaling adding workers to one very light node, not anything fusion does, and it is in the rows where one stage gained nothing or lost; it has not been looked into, and it did not happen in every reading (`-- fusion 0`, `-- fusion 100ns` and `-- fusion 1us`, the rows `ordered off fused`).

A stage that waits beside one that computes, and a heavy stage beside a near-empty one, from the same reading (unordered, automatic batching, which batched nothing here; runs of one to two seconds; the busiest part of the reading):

| Stages | Stages apart | One stage by hand |
|---|---|---|
| sleeps 1 ms, then 50 µs of work | 17,396 (11,631 to 22,375) | 13,442 (12,052 to 17,806) |
| 50 µs of work, then sleeps 1 ms | 14,513 (11,214 to 18,770) | 14,207 (11,159 to 14,351) |
| near none, sleeps 1 ms, near none | 10,752 (10,571 to 13,342) | 11,719 (10,565 to 29,341) |
| 50 µs of work, then near none | 10,280 (8,951 to 12,045) | 9,515 (8,046 to 11,375) |

Both forms of the waiting chains ran at the pipeline's worker cap (160 workers). No difference shows, and in an earlier reading with runs of half a second none did either (22,464 against 22,631 for the first row). So fusing a waiting stage with a computing one neither helped nor did harm that these runs could show.

Fusion was therefore not built. What it could gain at most is confined to pipelines with `Batching::Off`: unordered near-empty stages, and ordered stages of about a microsecond. For the default it gains nothing clear, and at 100 ns a stage with ordered output it lost. A caller whose chain is one of those two cases gets all of the gain today by writing the stages as one function. The measurement is of this machine only, and of a machine that was in use: it was not run on Linux, nor on a quiet machine, nor beside a known load.

### Stateful nodes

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

See [`examples/batch_aggregate.rs`](examples/batch_aggregate.rs) and [`examples/accumulator_scaling.rs`](examples/accumulator_scaling.rs).

### Keyed nodes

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

Keys map to 1024 buckets, and buckets map to workers. When the worker count changes, only a share of the buckets moves, and the moved keys' open state travels with them. Items of one key sent from one thread are processed in the order they were sent. Items of one key sent by several upstream workers arrive in whatever order those workers emit them. A result that depends on order then has to order its items itself. Epoch mode puts the output in order, not the items a key's state sees, so it accepts a keyed node only when that order is fixed (see [epoch mode](#ordered-results-epoch-mode)). The keyed node must be the only reader of its input link. See [`examples/keyed_groups.rs`](examples/keyed_groups.rs).

### Memory budgets

A budget is a named, bounded amount of memory. Charges wait while it is full, and the scalers do not add a worker that could not get memory anyway. Read [the layout that holds](#memory-the-layout-that-holds) first: which budget each link is charged to decides whether a cap holds.

```rust
let decoded  = builder.budget("decoded", 3 << 30);      // one budget per link of large items
let filtered = builder.budget("filtered", 1 << 30);

builder.weigh_link(decoded_link, |f: &Frame| f.bytes() as u64);   // an item's weight
builder.charge_link(decoded_link, &decoded);    // charged from emit until the consumer's process returns
builder.max_item_bytes(decoded_link, 64 << 20); // refuse to start if one item could never fit
builder.weigh_link(filtered_link, |f: &Frame| f.bytes() as u64);
builder.charge_link(filtered_link, &filtered);
```

`builder.budget_within(&parent, name, bytes)` nests a budget in another, so a charge counts in both. Use it to cap independent parts of a graph under one total. Do not use it to put one stage's input and output links under one parent ([why](#memory-the-layout-that-holds)).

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

With mixed sizes, an item larger than the recent smallest is charged the rest at `emit`, so memory can exceed the budget by that difference per producing worker, and the budget's own count by up to one output of each node ([who goes first](#memory-budgets)). `Cache::get_or_make`, reservations, pools and a charge taken inside `process` charge first and are exact. [`tests/memory_bound.rs`](tests/memory_bound.rs) measures this with a counting allocator under all three scalers:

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

See [`examples/memory_budget.rs`](examples/memory_budget.rs) for a small example, [`examples/memory_chain.rs`](examples/memory_chain.rs) for a chain under a cap, and [`examples/large_items.rs`](examples/large_items.rs) for a four-stage graph with reservations, a cache and a keyed stage. With `--check`, the last fails if a budget, the live heap or (except with glibc) resident memory is exceeded.

**Memory on Linux.** A budget bounds the memory your pipeline holds. Resident memory can be higher, because glibc's allocator keeps memory that has been freed, most of all large blocks freed on a different thread from the one that made them. On Linux, `large_items` with 128 + 128 MiB budgets held at most 149–189 MiB of live heap, but its resident memory read 232–445 MiB, and once 834 MiB. With `MALLOC_ARENA_MAX=2` or `MALLOC_MMAP_THRESHOLD_=1048576` in the environment, resident memory stayed at 148–230 MiB. Using jemalloc or mimalloc as the global allocator is the other remedy. macOS gives freed memory back and needs neither.

### External nodes and routing

`let (output, token) = builder.add_external_node(input, "gpu")` and later `pipefitter.take_external_node(token)`, makes a stage whose loop you run yourself: on your own thread, in an async runtime, behind a device driver. Pipefitter still owns its links, telemetry, cancellation and shutdown. The external loop calls `recv()` and `send()`, plus `acquire_output()` when it has reusable outputs. For a GPU, a [device node](#device-nodes) is an external node with the loop already written.

`pipefitter.join()` waits until every handle to an external node has been dropped, so a failure the loop reports while it drains at shutdown still reaches `join`. Drop each handle when its loop ends; one still held by the thread that calls `join` makes `join` wait for ever. An external stage that reads the pipeline's input sees `Closed` once `shutdown()` was called and the input is empty, as an ordinary node does. A loop that catches a panic reports it with `fail_panicked(message)` (`join` returns `NodePanicked`), and a handle dropped while its thread panics reports one by itself. A loop that gives up on work past a time limit reports it with `fail_stuck(message)` (`join` returns `NodeStuck`). The budget deadlock watch counts a pipeline worker inside `process` as computing, but cannot see into an external loop: hold `let _busy = node.busy();` around long work that sends nothing, so a full budget upstream is not taken for a deadlock. A guard held forever turns the watch off, so bound that work some other way.

An external node's thread is yours: the scalers do not count it ([threads Pipefitter does not count](#threads-pipefitter-does-not-count)), and the telemetry shows only the rates of its links.

**Routing.** Forks share work: a link read by two nodes gives each item to one of them. There is no broadcast and no routing by content.

- **Different kinds of item:** put the kinds in an enum and let each stage pass through the kinds it does not handle. An extra hop costs little next to the work.
- **Two consumers for every item:** chain them, the first handing each item on to the second.
- **Two kinds of worker for the same items, split by load:** `builder.add_single_thread_weighted_branch(link, name, config)` splits a link between two downstream branches. Each item goes to the branch whose queue is least full relative to how fast that branch drains it. A typical use is a device node on one side and scalable CPU workers on the other (`tests/device.rs` has one).

[`examples/routing.rs`](examples/routing.rs) shows the first two on small events sent in batches, and [`examples/external_node_pipeline.rs`](examples/external_node_pipeline.rs) an external node.

### Device nodes

Feature `device`. For a GPU, or any device you give work to and check on later, implement `pipefitter::device::Device` and let Pipefitter run the loop. The device code stays in your crate: Pipefitter has no GPU dependency. **[docs/device-nodes.md](docs/device-nodes.md) is the guide**: the contract, how to map CUDA, OpenCL, Vulkan, Metal, wgpu and OpenGL onto it, how to keep the GPU loaded without starving the CPU stages, every setting, the statistics and the risks. Read it before writing one. This section is the outline.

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

[`examples/device_node.rs`](examples/device_node.rs) is a complete device node on a simulated accelerator, with a failed device, a stuck device and run-time tuning. [`tools/gpu-devices`](tools/gpu-devices) and [`tools/gpu-bench`](tools/gpu-bench) hold device nodes on real GPUs; they are separate crates, so Pipefitter's own build needs no GPU.

**What the loop does for you.**

- **Batching to the load.** Whenever a slot is free and units are waiting, it submits up to `capacity` of them. Under load batches are full; under light load they are small and go at once.
- **Work in flight.** Every slot can be in flight at once, so upload, compute and download overlap.
- **Staging.** While every slot is busy it unpacks ahead, so a slot that frees is refilled at once.
- **Exactly once.** Outputs are sent only after `collect` succeeds. With `OnDeviceError::Retire`, a failed device hands its units to the others.
- **Shutdown.** It drains what is waiting and in flight, and never drops a slot the device is still using.
- **Tuning.** With `Sizing::Tune`, each device searches while it runs for the batch size that gives the highest rate. On an RTX 4080 SUPER it found the best size on a job with a real cache cliff and did not move on flat jobs ([results](tools/gpu-bench/RESULTS.md)).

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

### Reusable buffers

`.with_reusable_output(|| Vec::with_capacity(n))` on a node gives it a free list of output buffers. `ctx.acquire_output()` returns a `BufferLease` that goes back to the list when the consumer drops it, and the type's `Recycle` impl clears it. This free list never waits: when it is empty, it makes a new buffer. For a bounded set of buffers, use a [`Pool`](#memory-budgets).

### Errors, panics and cancellation

`join()` (and `run_all`, `parallel_map`) return `PipefitterError<E>`: the first failure of the run. What follows from it, such as the error of a wait that the stop cut short, is not reported. When a node failed, `error.user_error()` / `error.into_user_error()` gives back the node's own `E`, and `error.source_name()` names where it came from (`"score/pipe-worker-3"`). Other variants cover an invalid graph, a panic (`NodePanicked`, with the node and the epoch), an external or device node stuck past its time limit (`NodeStuck`), and `BudgetDeadlock`.

The first error stops the pipeline, unless the node has an error policy (feature `error-policy`): `node(..).on_error(OnError::Skip)` drops an item whose `process` returned an error and carries on, and `OnError::Report` also sends a `NodeError { node, worker, epoch, error }` to `pipefitter.errors()`, a receiver that ends when the run has. For a keyed node the policy covers `end_key` too, also for the keys that end at shutdown. `.error_limit(n)` stops the pipeline at the error after the first `n` (a count, not a rate: for "stop above 5 % bad" on a stream of unknown length, count in your own node). `join` then returns that item's own error and does not mention the limit, so print your own line if the reader should know. After such a stop the count can read a few above `n`, one for each worker that failed before the stop took effect. Also, `pipefitter.error_counts()` returns a `pipefitter::ErrorCount { node, skipped, unreported }` per node. Read the counts before `join`, which consumes the pipeline; they are final once the output has closed. A skipped item in epoch mode still closes its epoch. Panics, and errors from `init`, `cleanup` or a merge, always stop the pipeline, and ordered nodes refuse a policy. Without the policy, the usual way to keep going is an output type of `Result<T, E>` that every later node passes on; the policy saves that plumbing and counts the errors in one place.

Every `process`, `init`, `cleanup` and merge call runs under `catch_unwind`, so a panicking node fails the pipeline instead of hanging it.

**Stopping.** `shutdown()` stops input and lets queued work finish. `abort()` stops at once: it cancels this pipeline's waits on links, budgets and pools, and drops the items queued for nodes, an external node's included (outputs already on the output link can still be read). A node whose `process` runs for a long time can check `ctx.is_aborting()` (or `ctx.is_shutting_down()`) and return early. There is no need to pass a cancel flag of your own into each node. **`join()` after `abort()` returns `Ok(())` when no node failed**: an abort you asked for is not an error, so keep your own record of why you stopped. In [`examples/live_feed.rs`](examples/live_feed.rs), `abort()` to the return of `join()` took about 25 ms with a blocking stage in the graph.

`join` waits for ever if an external node's handle is never dropped, if the output link is bounded, full and nobody reads it, or if a `process` call never returns.

### Telemetry

`pipefitter.get_telemetry()` returns a `PipefitterSnapshot`, refreshed once per sample interval:

```rust
let snapshot = pipefitter.get_telemetry();
if let Some(score) = snapshot.node("score") {
    println!("{} workers, busy {:.0}%, {:?} in process, {:?} waiting for input",
        score.active_threads, 100.0 * score.busy_ratio,
        score.time.computing, score.time.waiting_for_input);
}
```

[Finding what limits a run](#finding-what-limits-a-run) says how to read it. The fields that matter most:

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

`PipefitterConfig::default().csv_telemetry(TelemetryLogConfig::new("run.csv"))` writes the same data to a CSV file. The file must not exist yet: `Pipefitter::start` fails with `PipefitterError::Telemetry` rather than overwrite an earlier run's, so give each run a name of its own. It starts with a version line (`# pipefitter-telemetry-log-v2`) and a JSON manifest that names every column's node or link and metric. `pipefitter::telemetry_log::TelemetryLog::read("run.csv")` reads it back: `log.node_column("score", "active_threads")` finds a column and `log.numbers(column)` gives its values. To look at a log, open [`tools/csv-viewer.html`](tools/csv-viewer.html) in a browser and choose the file; the page loads its plotting library from a CDN.

### Channel backends

Links use crossbeam channels by default. Switch to kanal with `--no-default-features --features channel-kanal`. Idle workers sleep with either; only a kanal channel of capacity 0 makes a receiver that waits with a timeout spin. The `flowline` feature adds `builder.flowline_link(link, FlowlineLinkConfig { .. })`, an MPMC queue from the [flowline](https://github.com/alexipeck/feeder) crate, for single links ([`examples/scaling_pipeline_flowline.rs`](examples/scaling_pipeline_flowline.rs)). Its workers fetch items several at a time, and one that runs out takes over what a busy one holds. It has no bound, so what waits in it is limited only by a budget or an in-flight limit elsewhere in the graph. In [`examples/flowline_bench.rs`](examples/flowline_bench.rs) a flowline link took between half the time of a standard link and the same (on a 10-core Mac 0.45 to 1.07 times, on a Linux laptop 0.50 to 1.00 times), and the longer the work per item, the smaller the difference. Measure your own graph before you choose.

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

## Examples

Most examples check their own result and exit non-zero if the check fails; the benchmarks and the shortest examples only print.

| Example | Shows |
|---|---|
| [`quickstart`](examples/quickstart.rs) | `parallel_map`, a two-stage pipeline, `run_all`, watching a node scale |
| [`batch_aggregate`](examples/batch_aggregate.rs) | A batch job: skipped bad lines, flow scaling with no thread counts, merged state, a run report (feature `error-policy`) |
| [`memory_chain`](examples/memory_chain.rs) | A chain of stages under a memory cap: a budget per link, charge-first, refusal at start |
| [`memory_budget`](examples/memory_budget.rs) | A charged link: heap peak with and without a budget |
| [`large_items`](examples/large_items.rs) | Budgets, reservations, a cache and a keyed stage, with `--check`, deadlock and abort modes |
| [`live_feed`](examples/live_feed.rs) | A source that must not stall: `try_send`, a blocking stage, a telemetry table, graceful stop and cancel (feature `error-policy`) |
| [`epoch_sources`](examples/epoch_sources.rs) | Epoch mode with four producer threads: identical checksums at 1 and 8 workers, and a slow consumer |
| [`ordered_results`](examples/ordered_results.rs) | Epoch mode: bit-identical sums with 1 and 8 workers |
| [`routing`](examples/routing.rs) | Batching small items, pass-through routing by kind, two consumers for every item |
| [`keyed_groups`](examples/keyed_groups.rs) | A keyed node with per-key state |
| [`device_node`](examples/device_node.rs) | A device node on a simulated accelerator: budgets around it, `Retire`, `submit_deadline`, `Sizing::Tune` (feature `device`) |
| [`described`](examples/described.rs) | A chain declared with `describe!`: run on an iterator, trained, started from its profile, fed and read as it goes |
| [`described_batching`](examples/described_batching.rs) | Benchmark: a described pipeline of three functions with batching off, automatic and fixed, unordered and ordered, over six costs per stage; with `-- fusion`, the same stages apart against one stage that calls them all |
| [`profile_start`](examples/profile_start.rs) | A training run, a saved profile, a start from it against a cold start |
| [`accumulator_scaling`](examples/accumulator_scaling.rs) | State merge on scale-down, `join_merged` |
| [`fork_join_pipeline`](examples/fork_join_pipeline.rs) | Forks, joins, reusable buffers, CSV telemetry |
| [`external_node_pipeline`](examples/external_node_pipeline.rs) | A stage driven by your own thread |
| [`scaling_pipeline`](examples/scaling_pipeline.rs) | Anchor scaling under changing load |
| [`scaler_bench`](examples/scaler_bench.rs), [`channel_bench`](examples/channel_bench.rs), [`epoch_bench`](examples/epoch_bench.rs), [`pipe_baselines`](examples/pipe_baselines.rs) | Benchmarks behind the numbers below, and baselines for `Pipe` |

```bash
cargo run --release --example <name>
cargo run --release --features device --example device_node -- base
```

## Performance

These were measured on one 10-core Apple machine in November and December 2026. Rerun the examples on your own hardware.

- **Overhead per item:** 40–50 ns through a one-stage graph (two link hops) with items streaming as fast as they can, at 1×1, 4×1 and 1×4 producers × consumers (`channel_bench`, crossbeam, 2 Dec 2026). Budgets, weights and keys have their own link types, so graphs that do not use them do not pay for them.
- **Budgets:** `large_items` at 150 groups of 10 × 25 MiB items. With no budget it ran at 459 items/s and peaked at 659 MiB resident. Budgets of 256 + 256 MiB gave 367 items/s and 317 MiB. Budgets of 64 + 64 MiB gave 50 items/s and 77 MiB, with no deadlock.
- **Small items:** below about 1 µs of work per item, Pipefitter's own cost per item dominates; send items in batches instead. With three near-empty stages, one `u64` per item ran at 50 ns per item, a `Vec` of 64 at 2.4 ns and a `Vec` of 1,024 at 0.5 ns. Fusing the three stages into one node saved 18 % at 1 worker and 29 % at 4, much less than batching, and it costs each stage its own scaling (`batching_bench`, medians of 5 runs). Pipefitter does not fuse stages, and a graph made with the builder does not batch by itself. A described pipeline of plain functions does ([batching](#batching-in-a-described-pipeline)), and with that batching fusing its stages gains nothing clear ([measured](#stage-fusion-measured-not-built)).
- **Routing by content:** forks share work, so a link cannot send one kind of item to one node and another kind to another. Put both kinds in an enum and let each stage pass through the kinds it does not handle; an extra hop costs little next to the ends of the pipeline (three stages ran about as fast as one fused stage above). To split between a GPU node and CPU workers by load, use the weighted branch.
- **Epochs:** `epoch_bench` reports throughput and round-trip p50/p99 for tagged and untagged items at 1 and 8 workers.

### What each optional feature costs

A feature you do not enable is not compiled. The tables show what enabling one costs per item, on graphs whose nodes do no work, so Pipefitter's own cost is all there is to see (`overhead_bench`, ns per item on default features, then the change in the median over 20 interleaved rounds). The A/A column runs the default build against itself: its spread, up to about ±5 % here and more on the multi-threaded cases, is the noise. Regenerate both tables with `scripts/feature_matrix.sh`.

Compiled in and not used, against default features:

| Case | Default | A/A | `error-policy` | `control` | `epoch-data` | All three | `flowline` | kanal backend |
|---|---|---|---|---|---|---|---|---|
| `chain1` (one node) | 45 ns | +0 % | +3 % | +1 % | +1 % | +1 % | +4 % | +118 % |
| `chain3` (three nodes) | 53 ns | +0 % | +0 % | +4 % | +1 % | −1 % | +2 % | +161 % |
| `wide4` (4 × 4 threads) | 60 ns | +1 % | +2 % | +3 % | −1 % | +2 % | +0 % | +23 % |
| `scaled` (default scaler) | 49 ns | −4 % | +6 % | −4 % | +5 % | −0 % | +3 % | +50 % |
| `epoch1` (epoch mode) | 35 ns | +1 % | +0 % | +1 % | +2 % | +2 % | +12 % | +391 % |
| `keyed4` (keyed node) | 85 ns | −6 % | −7 % | −3 % | −6 % | −8 % | +2 % | +15 % |
| `weigh1` (weighted link) | 171 ns | +1 % | −14 % | +1 % | −20 % | −0 % | +0 % | −7 % |
| `charge1` (charged link) | 261 ns | +1 % | +2 % | +1 % | +2 % | +2 % | +2 % | +2 % |

In use, against all three compiled in and not used (`OVERHEAD_USE`): `on_error(Skip)` on every node, worker limits set through `control()` on `scaled`, and data attached to every epoch and read for every item on `epoch1`:

| Case | Compiled, unused | A/A | Error policy set | Limits set | Epoch data read | All in use |
|---|---|---|---|---|---|---|
| `chain1` | 47 ns | −1 % | −2 % | −1 % | −1 % | −2 % |
| `chain3` | 54 ns | −1 % | −1 % | +1 % | +1 % | +2 % |
| `wide4` | 58 ns | +5 % | +3 % | +1 % | +3 % | +3 % |
| `scaled` | 47 ns | +1 % | +3 % | +2 % | +2 % | +2 % |
| `epoch1` | 37 ns | −4 % | +5 % | +6 % | +10 % | +10 % |
| `keyed4` | 78 ns | +0 % | −1 % | +2 % | −0 % | +0 % |
| `weigh1` | 172 ns | +1 % | −0 % | −0 % | +0 % | +1 % |
| `charge1` | 263 ns | +2 % | +1 % | +1 % | +1 % | +1 % |

What the tables say:

- The three optional features cost nothing measurable while unused, alone or together. That held only once `emit` was kept small enough to stay inlined: before, with all three compiled in, `epoch1` was 19 % slower and `wide4` 9 % slower, because the extra code made the compiler stop inlining `emit` into `process`. A program's own code, several node types calling `emit` for example, could tip the same decision, so `emit` now keeps only the untagged send inline and calls out for the rest.
- In use, only reading epoch data for every item shows, at about 3.5 ns per item; setting an error policy or worker limits costs nothing per item.
- `weigh1` moves by up to 20 % between builds that run the same code, in both directions, and `keyed4` by up to 8 %: those cases are sensitive to where the compiler places code, so read their columns as noise.
- `flowline` compiled in costs epoch mode about 12 %, though no flowline link is used.
- The kanal backend is 2 to 5 times slower than crossbeam on these near-empty graphs, most of all in epoch mode. With a few microseconds of work per item, the difference would be a few percent (arithmetic, not measured).

**One codegen unit is slower.** `codegen-units = 1` (with or without `lto = "fat"`) made the node cases about 4 to 30 % slower (the weighted and charged links, whose cost is elsewhere, about 2 %). What matters is the setting for the package that holds Pipefitter and the benchmark (the generic worker loop is compiled into the benchmark): setting it for crossbeam alone changed nothing, and `lto = "fat"` with the default 16 units changed nothing. The two binaries differ in what is inlined, for example `LinkSender::send` stays a call. They also differ in timing: in profiles of `chain1`, the one-unit build spent about twice as many samples in crossbeam's `read`, which spins while a slot is still being written. My reading of those two profiles is that the worker catches up with the producer more often, so the cost is in how the two threads hand items over more than in instructions; I did not find a change in Pipefitter that removes it. It is a few nanoseconds per item, so with a microsecond of work per item it would be under 1 % (arithmetic, not measured).

## Traps and limits

Pipefitter is at 0.1. Its API can still change, and changes are listed in [CHANGELOG.md](CHANGELOG.md). Tested with crossbeam, kanal and flowline links on macOS and Linux (Arch, x86_64), and in CI on Ubuntu and macOS (the `device` feature there with a simulated device; the real GPUs are tested by hand).

**Traps.** Each of these compiles and runs, and gives a worse result than you expect.

| Trap | What to do |
|---|---|
| A small bound on a link makes a run many times slower on a busy machine, and not on an idle one | [Think of a bound as time](#what-a-link-bound-costs); bound large items by bytes |
| One budget, or one parent budget, over a stage's input and output links lets memory run past it | [A budget per link](#memory-the-layout-that-holds), or charge inside `process` |
| An item larger than an empty budget is let in | Declare `max_item_bytes` or `requires` |
| `Pool` without `buffer_bytes` charges each buffer as 0 bytes | Give `buffer_bytes` |
| `scalable_threads(a, b)`: `a` is where the node starts, not a minimum | [The setters](#let-the-scaler-size-the-stages) |
| `max_threads(n)` alone starts the node at half the machine's cores | Use `scalable_threads(1, n)` |
| `time.computing` includes sleeping and blocking inside `process` | [Finding the limit](#finding-what-limits-a-run) |
| Worker counts read 0 after the run has drained | Sample `get_telemetry()` during the run |
| `join()` after `abort()` returns `Ok(())` | Keep your own record of why you stopped |
| `error_counts()` cannot be called after `join()` | Read it once the output has closed, before `join` |
| A pipeline dropped without `join` keeps running | Always `join` |
| `let (feed, outputs, _) = pipeline.start()?` drops the `Run`, which stops the run at once | Bind it: `let (feed, outputs, run)` |
| A second run with the same CSV log path fails at start | A file name per run |
| `finish_with_state::<Out, State>` with the wrong `State` compiles and fails at `join` | Check it against the last node's `Node::State` |
| Epoch senders taken inside producer threads get their ranks in a random order | Take them all on one thread first |
| The epoch window does not hold producers back for a slow consumer | Bound the output link |
| One budget on both sides of a device node deadlocks under a fast producer | Two separate budgets |
| A stuck GPU kernel holds the run for ever | Set `submit_deadline` |
| The device tuner ends `Holding` with no probes and no reason | [Device guide: risks](docs/device-nodes.md#failures-hangs-and-other-risks) |
| A described pipeline's `Outputs` left unread while the feed is still sending, as in a loop that sends everything and reads afterwards: the feed waits for ever. With `ordered` or `in_flight` it waits at the in-flight limit (dropping `Outputs` ends the wait with an error); without them at the backlog limit, about 8,000 inputs by default (dropping `Outputs` lifts it) | Read `Outputs` on one thread and feed on another, or use `run(inputs)`; for a source that must never wait on its consumer, `BacklogLimit::Unbounded` |
| A small `in_flight` limit makes an ordered run many times slower on a busy machine, and not on an idle one | [Let an ordered run size its own limit](#a-pipeline-from-a-description); set one only for large items |
| A profile file named in a description is not written when the run fails | Check `Finished::profile_saved`; train with `train(sample)` |
| `use pipefitter::*` brings in `pipefitter::Result`, which shadows `std::result::Result` | Import the names you use |

**Not built.**

- **One process.** Multi-machine execution, durable work units and restart are designed but not built.
- **Naming the bottleneck.** The telemetry gives the numbers; you read them ([how](#finding-what-limits-a-run)). Processor time per stage is measured but not yet in the snapshot, and device nodes are not in the snapshot.
- **Budgets for GPU memory or decoder sessions.** A `Budget` counts anything, but nothing reads those devices, and what a device node holds is outside every budget.
- **Broadcast and routing by content.** Forks share work ([recipes](#external-nodes-and-routing)).
- **Automatic link bounds.** You choose them.
- **Stage fusion.** Adjacent light stages are not run in one node. With automatic batching it would gain nothing clear. With `Batching::Off`, unordered near-empty stages and ordered stages of about a microsecond ran quicker written as one function ([figures](#stage-fusion-measured-not-built)).
- **Batching past the first stage that is not a function.** A described pipeline batches by itself up to its first `Node`, `inline_node` or keyed stage; from there on, and in a graph made with the builder, items travel singly unless you send `Vec`s.
- **An order per key behind several workers.** A keyed node with several upstream workers has no defined order per key outside epoch mode.
- **Forks, joins, external and device nodes in a description.** `describe!` and `describe()` cover chains; other graphs use the builder.
- **Windows and the browser.** Processor time per thread, which flow scaling uses, is measured on unix only. Core affinity works on Linux only. Nothing has been run on Windows or WebAssembly.

## Licence

Pipefitter is available under either the [Apache License 2.0](LICENSE-APACHE) or the [MIT licence](LICENSE-MIT), at your choice.

Unless you state otherwise, any contribution you intentionally submit for inclusion in Pipefitter, as defined in the Apache-2.0 licence, is licensed under both as above, without additional terms or conditions.
