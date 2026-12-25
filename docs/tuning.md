# Tuning

A first pipeline usually gives the right answer. Whether it also uses the machine well depends on a few choices that nothing checks for you. This page says what each one trades, and how to see from the telemetry that one is wrong. The [traps](#traps) at the end are worth reading before your first real run.

- [Let the scaler size the stages](#let-the-scaler-size-the-stages)
- [What a link bound costs](#what-a-link-bound-costs)
- [Make items worth their overhead](#make-items-worth-their-overhead)
- [Memory: the layout that holds](#memory-the-layout-that-holds)
- [Threads Pipefitter does not count](#threads-pipefitter-does-not-count)
- [Finding what limits a run](#finding-what-limits-a-run)
- [Traps](#traps)

## Let the scaler size the stages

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

## What a link bound costs

A bound on a link is backpressure. It holds the producer to the consumer's pace and caps what is queued, which is what keeps memory and latency in check. Without any bound, a fast source fills memory with queued items.

The cost is in the hand-over. When a bounded queue fills, the sender sleeps until a receiver makes room; when it empties, the receiver sleeps until a sender adds an item. Each wake-up takes the operating system some time. If the queue holds less work than one wake-up lasts, both sides spend most of their time asleep, waiting for each other, and throughput falls to about the bound divided by the wake-up delay, whatever the stages could do.

On an idle machine wake-ups are fast and this does not show. On a busy one it does: a graph with its input bounded to 64 small items ran in 1.1 s alone and in 18 to 33 s beside ten processes using the processors, while the same graph with a larger bound or none ran in 1.5 s there. Flow scaling made it worse by shrinking the stage to between one and two workers. A test on a quiet machine will not show the problem.

There is no right number: it depends on what moves through the link.

- **Think of a bound as time, not as a count.** A bound holds `bound ÷ items per second` of work. That should be much longer than a thread wake-up on a loaded machine, which can be a millisecond or more. For items that take microseconds each, that means a bound in the thousands; for items that take a second each, two is plenty.
- **For large items, bound by bytes or by a budget** (`byte_bounded_link`, `charge_link`), not by a small count. The limit you care about is memory.
- **Bound the input link of a pipeline fed faster than it can run**, and the output link when the consumer is slower than the pipeline. The links between nodes usually need no bound of their own when those two are bounded and the scaler is on.

**How to see a bound that is too tight.** In the telemetry, the node after the link reads mostly `waiting_for_input` and the node (or your producer thread) before it is mostly blocked sending, both at once, while the link's `len` hovers around half its bound and the process uses few cores. Either stage alone looks idle. Raise the bound and the run speeds up.

## Make items worth their overhead

An item costs about 50 ns to pass through a stage. Below about a microsecond of work per item that overhead dominates: send a `Vec` of items instead of single items. With three near-empty stages, one `u64` per item ran at 50 ns per item, a `Vec` of 64 at 2.4 ns and a `Vec` of 1,024 at 0.5 ns ([`examples/batching_bench.rs`](../examples/batching_bench.rs)). [`examples/routing.rs`](../examples/routing.rs) does this for 16-byte events.

A [described pipeline](guide.md#a-pipeline-from-a-description) does this by itself through its leading stages that are plain functions: it measures the work per input and sends several inputs as one message when that work is small ([batching](guide.md#batching-in-a-described-pipeline)). A graph made with the builder does not; there the `Vec` is yours to make.

## Memory: the layout that holds

To keep a chain of stages under a memory cap:

1. **Give each link that carries large items a budget of its own** (`builder.budget`, `weigh_link`, `charge_link`), and split the cap between them yourself.
2. **Do not put the input link and the output link of one stage under one budget or one parent budget** if the cap has to hold. A worker pays for its output before it makes it, and waits if there is no room. But when the input it holds is charged to the same budget tree, that wait could last for ever: the queued inputs can fill the budget, and only this stage takes them off. So such a worker makes its output unpaid and pays at `emit`. There it waits only as long as something its node has sent earlier is still charged, because that room is sure to come back; when nothing is, the output goes in over the limit. The run keeps moving at any budget size, and memory runs over: by up to one item per worker while the outputs are being made (which the budget does not see), and by up to one output per node in what the budget itself counts, so its `peak()` can read above its capacity.
3. **A node's first item is made unpaid.** Until a link has carried its first item, Pipefitter does not know what an item weighs. Workers that start together (fixed mode) take turns until it does, so one item is unpaid, not one per worker. If a node's first four items emit nothing the workers stop taking turns, and each may then make one unpaid item.
4. **Or charge inside `process` before allocating** (`budget.charge(bytes)`, and keep the `Charge` in the item). This is exact with any layout and any thread count, at the price of a few lines in each node.
5. **Declare the largest item** with `builder.max_item_bytes(link, bytes)` or `NodeSpec::requires(&budget, bytes)`, so that a budget smaller than one item is refused at start. Undeclared, an item larger than an empty budget is let in, and memory exceeds the budget by the difference; the run says nothing, and the only sign is that budget's `peak()` reading above its capacity.
6. **For small items, weigh more than the item.** A queued item also holds Pipefitter's own record of it (the message, its tag, the link's bookkeeping), which no weight function sees. For large items this is noise. For a 24-byte event it was most of the memory: 2.5 million queued events weighed 57.6 MiB by `size_of` and held 414 MiB on the heap, about 160 bytes each, in epoch mode. A budget fed such weights reads within its limit while the heap is several times over. Add an allowance per item to the weight (the trial that found this used `size_of::<T>() + 136`), or batch small items into `Vec`s, and check the result with the [counting allocator](guide.md#checking-memory-in-your-own-tests). The allowance is a measured figure for one layout, not a constant of the library.

Measured on 16 MiB items through three stages with budgets summing to 240 MiB (heap peak, counting allocator): one parent budget over both links, 256.6 MiB; separate budgets with seven fixed workers on the middle stage, 256.3 MiB; separate budgets under flow scaling, 240.4 to 240.5 MiB; charging inside `process`, 240.4 to 240.6 MiB. [`examples/memory_chain.rs`](../examples/memory_chain.rs) shows the layout that held and the charge-first form, and checks its heap peak.

**Splitting the cap.** Pipefitter has no rule or setting that splits a cap for you; count buffers. A worker of a stage whose input and output links are both charged holds one item of each while it works, so:

- The smallest cap a chain can run in is one input item plus one output item of its largest such stage (16 MiB items: budgets of 16 + 16 MiB ran; every split of 24 MiB was refused at start once the item size was declared).
- A budget on a link gives room for that many items, and the stage between two budgets can run at most as many workers as the smaller of the two has items. In one trial with 15 buffers of 16 MiB over two links, 8 + 7 ran fastest of the four splits tried (7 + 8, 9 + 6 and 6 + 9 were about 6, 9 and 17 % slower, on a machine where repeats differed by several per cent), and all four held the cap. A likely reason for giving the link before the stage one more: the workers of the stage before it each pay for an item ahead. Measure your own chain; the split is cheap to vary.
- Keep the total one item under a hard cap: budgets summing to exactly 256 MiB peaked at 256.6 to 256.7 MiB on the heap.

Leave some slack under a hard cap: a budget counts what is charged, not what your code allocates beside it (scratch space, the allocator's own overhead, and on Linux memory the allocator keeps after a free; see [memory on Linux](guide.md#memory-budgets)).

## Threads Pipefitter does not count

The scalers size Pipefitter's workers to the machine's cores. They do not count your producer and consumer threads, an external node's thread, or a device node's threads. Usually that needs nothing from you: the operating system shares the cores, and a thread that mostly waits takes little.

Do not cap the workers to hold cores back for a GPU's device threads. Measured on three machines with real GPUs (before flow scaling took more than its share of a busy machine, see below; not measured again since, and `fair_share()` is the setting to try first if a device thread is short of its core), a device thread used 0.1 to 0.6 of a core and got it whatever the CPU stages were doing. A cap (`global_worker_cap`) did not raise the rate in any run, and where the CPU stages were the limit it lowered it by what the removed workers would have done ([device guide](device-nodes.md#not-starving-the-rest-of-the-program)). Consider a cap only for a thread of yours that needs a whole core to itself, after measuring that it is short of one. Then check the stages again: under a cap, flow scaling gave nearly all the workers to the stage in front of a device node and too few to the one behind it.

A stage that mostly waits (on I/O, a lock, a remote call) can have many more workers than cores: flow scaling charges it only the processor time it uses.

**Beside other work, flow scaling takes more than its threads' share.** When something else is using the processors, each of the pipeline's threads gets only a share of a core, and more threads get a larger share. Flow scaling measures this (its computing workers' time on items by the clock against the processor time they got, leaving out what its own threads cost each other), multiplies its processor budget by the shortfall (at most fourfold), tries that for about 0.6 s, and keeps it only if the pipeline then gets at least 5 % more work done. It goes back when the machine is quiet. What it gains it takes from the other work. `snapshot.processor_budget_factor` reads the multiplier: above 1 it is why a run holds more computing workers than the machine has cores. Measured on one 10-core Apple machine in December 2026, a three-stage computing chain:

| Other busy threads | Keeping to its share (`fair_share()`) | Default | Workers on the heavy stage |
|---|---|---|---|
| none | 41,000 items/s | 41,000 | 9 |
| 3 | 32,600 | 33,300 | 9 → 9.6 |
| 10 | 22,100 | 27,400 | 9 → 14 |
| 40 | 8,400 | 17,400 | 9 → 24 |

Call `builder.fair_share()` when the other work matters more than the pipeline: threads of your own in the same process that need whole cores, a second pipeline, or a machine you share. A stage that waits is not counted, and a stage whose workers queue for a lock of their own looks the same as one held off its processors, which is what the trial is for: more threads bring it nothing, the larger budget is given up, and it is tried again after 5 s, then 10 s, up to once a minute.

## Finding what limits a run

Pipefitter does not name the bottleneck for you. Read it from `pipefitter.get_telemetry()` **while the pipeline runs** (after the queues drain, worker counts read 0). For each node, `time` splits its workers' time since the start:

| A node reads mostly | It means | Look at |
|---|---|---|
| `computing`, with items queued on its input link (`len`, `trend`) | This node is the limit. If it is at its maximum workers, raise the maximum or make the stage cheaper. | `active_threads`, `desired_workers`, its `max_thread_count` |
| `waiting_for_input` | The limit is before it: an earlier node, or your source. | The node before, and so on back |
| `blocked_on_output` | The limit is after it: a later node, or your consumer not reading fast enough. | The node after, and so on forward |
| `blocked_on_budget` or `blocked_on_pool` | Memory is the limit. `time.budgets` and `time.pools` say which. | `snapshot.budget(name)`: `charged` against `capacity`, and its `wait` and `waits` |

Walk from the node that waits toward what it waits for; where the waiting turns into `computing` is the limit. When two neighbours both wait on each other, the link between them is bound too tightly ([above](#what-a-link-bound-costs)).

In epoch mode a full window also reads as a slow source: the first node waits for input while the source is held back. Compare `pipefitter.open_epochs()` with the window ([epoch mode](guide.md#ordered-results-epoch-mode)).

In a chain under budgets, the node with the most `blocked_on_budget` is not always the one that needs more memory. In a decode, filter, reduce chain with a budget on each of the two large links, `decode` showed nearly all the budget waiting and `filter` showed `waiting_for_input`, yet giving the first budget more was slower: the limit was the pair of buffers each `filter` worker holds, so the count of buffers in the smaller budget set the rate. Read a budget wait as "the cap is the limit" and then count buffers ([splitting the cap](#memory-the-layout-that-holds)).

Four things the split cannot tell you today:

- **`computing` is wall-clock time inside `process`, not processor time.** A stage that sleeps, blocks on I/O or waits on a lock inside `process` reads as computing. A stage that only slept 300 µs per item read 45 % computing. You have to know which of your stages wait.
- **A machine out of processor time looks like every stage being busy.** When more workers want to run than there are cores, each stage's `computing` grows with time spent waiting for a core, and no stage stands out. Compare the process's processor use with the core count (`top`, or `getrusage`): at the core count, the machine is the limit, and the fix is cheaper stages or fewer of them, not more workers.
- **A device node is blank in the snapshot.** Its numbers are in the handle `device::spawn` returns (`stats()`): see [device nodes](guide.md#device-nodes).
- **Fixed mode does not sample.** The time split still fills in, but rates, `busy_ratio`, `service_time` and `desired_workers` stay at zero or one.

[`examples/live_feed.rs`](../examples/live_feed.rs) prints this table once a second, and `batch_aggregate` prints a report at the end.

## Traps

Each of these compiles and runs, and gives a worse result than you expect.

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
| The device tuner ends `Holding` with no probes and no reason | [Device guide: risks](device-nodes.md#failures-hangs-and-other-risks) |
| A described pipeline's `Outputs` left unread while the feed is still sending, as in a loop that sends everything and reads afterwards: the feed waits for ever. With `ordered` or `in_flight` it waits at the in-flight limit (dropping `Outputs` ends the wait with an error); without them at the backlog limit, about 8,000 inputs by default (dropping `Outputs` lifts it) | Read `Outputs` on one thread and feed on another, or use `run(inputs)`; for a source that must never wait on its consumer, `BacklogLimit::Unbounded` |
| A small `in_flight` limit makes an ordered run many times slower on a busy machine, and not on an idle one | [Let an ordered run size its own limit](guide.md#a-pipeline-from-a-description); set one only for large items |
| A profile file named in a description is not written when the run fails | Check `Finished::profile_saved`; train with `train(sample)` |
| `use pipefitter::*` brings in `pipefitter::Result`, which shadows `std::result::Result` | Import the names you use |
