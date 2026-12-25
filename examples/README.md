# Examples

Most examples check their own result and exit non-zero if the check fails; the benchmarks and the shortest examples only print. To find the one closest to your job, see [By job](../docs/guide.md#by-job) in the guide.

```bash
cargo run --release --example <name>
cargo run --release --features device --example device_node -- base
```

| Example | Shows |
|---|---|
| [`quickstart`](quickstart.rs) | `parallel_map`, a two-stage pipeline, `run_all`, watching a node scale |
| [`batch_aggregate`](batch_aggregate.rs) | A batch job: skipped bad lines, flow scaling with no thread counts, merged state, a run report (feature `error-policy`) |
| [`memory_chain`](memory_chain.rs) | A chain of stages under a memory cap: a budget per link, charge-first, refusal at start |
| [`memory_budget`](memory_budget.rs) | A charged link: heap peak with and without a budget |
| [`large_items`](large_items.rs) | Budgets, reservations, a cache and a keyed stage, with `--check`, deadlock and abort modes |
| [`live_feed`](live_feed.rs) | A source that must not stall: `try_send`, a blocking stage, a telemetry table, graceful stop and cancel (feature `error-policy`) |
| [`epoch_sources`](epoch_sources.rs) | Epoch mode with four producer threads: identical checksums at 1 and 8 workers, and a slow consumer |
| [`ordered_results`](ordered_results.rs) | Epoch mode: bit-identical sums with 1 and 8 workers |
| [`routing`](routing.rs) | Batching small items, pass-through routing by kind, two consumers for every item |
| [`keyed_groups`](keyed_groups.rs) | A keyed node with per-key state |
| [`device_node`](device_node.rs) | A device node on a simulated accelerator: budgets around it, `Retire`, `submit_deadline`, `Sizing::Tune` (feature `device`) |
| [`described`](described.rs) | A chain declared with `describe!`: run on an iterator, trained, started from its profile, fed and read as it goes |
| [`described_batching`](described_batching.rs) | Benchmark: a described pipeline of three functions with batching off, automatic and fixed, unordered and ordered, over six costs per stage; with `-- fusion`, the same stages apart against one stage that calls them all |
| [`profile_start`](profile_start.rs) | A training run, a saved profile, a start from it against a cold start |
| [`accumulator_scaling`](accumulator_scaling.rs) | State merge on scale-down, `join_merged` |
| [`fork_join_pipeline`](fork_join_pipeline.rs) | Forks, joins, reusable buffers, CSV telemetry |
| [`external_node_pipeline`](external_node_pipeline.rs) | A stage driven by your own thread |
| [`scaling_pipeline`](scaling_pipeline.rs) | Anchor scaling under changing load |
| [`scaler_bench`](scaler_bench.rs), [`channel_bench`](channel_bench.rs), [`epoch_bench`](epoch_bench.rs), [`pipe_baselines`](pipe_baselines.rs) | Benchmarks, and baselines for `Pipe` |
| [`scaling_pipeline_flowline`](scaling_pipeline_flowline.rs), [`fork_join_flowline`](fork_join_flowline.rs) | The scaling and the fork and join pipelines on Flowline links (feature `flowline`) |
| [`batching_bench`](batching_bench.rs), [`flowline_bench`](flowline_bench.rs), [`overhead_bench`](overhead_bench.rs), [`ordered_stream_bench`](ordered_stream_bench.rs), [`epoch_data_bench`](epoch_data_bench.rs) | Benchmarks of batches, Flowline links, the optional features, streaming in order and epoch data |
