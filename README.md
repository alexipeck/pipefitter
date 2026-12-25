# Pipefitter

Run a graph of processing stages on threads, without choosing thread counts.

You write each stage as a function or a small trait and connect the stages. While the pipeline runs, Pipefitter measures what each stage costs, moves workers to where they are needed, and keeps memory within budgets you set.

```toml
[dependencies]
pipefitter = "0.1"
```

It needs Rust 1.95 or later, and is tested on Linux and macOS.

## Example

A parallel map, with results in input order:

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let squares = pipefitter::parallel_map(0..1_000u64, 8, |x| Ok::<_, String>(x * x))?;
    assert_eq!(squares[10], 100);
    Ok(())
}
```

Two stages, where the expensive one gets as many workers as it turns out to need:

```rust
use pipefitter::{NodeContext, PipelineGraphBuilder, Pipefitter, PipefitterConfig, inline_node};

fn expensive(value: u64) -> u64 {
    (0..10_000).fold(value, |hash, n| hash.wrapping_mul(31).wrapping_add(n))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut builder = PipelineGraphBuilder::<String, String>::new();
    builder.flow_scaling(); // size each stage from its measured cost

    let parse = inline_node(
        "parse",
        || Ok(()), // state for each worker: none here
        |_: &mut (), line: String, ctx: &mut NodeContext<u64, String>| {
            ctx.emit(line.trim().parse().map_err(|_| format!("not a number: {line}"))?);
            Ok(())
        },
    );
    let score = inline_node(
        "score",
        || Ok(()),
        |_: &mut (), value: u64, ctx: &mut NodeContext<u64, String>| {
            ctx.emit(expensive(value));
            Ok(())
        },
    );

    let input = builder.input();
    let parsed = builder.add_node(input, parse);
    let output = builder.add_node(parsed, score);

    let pipeline = Pipefitter::start(PipefitterConfig::default(), builder.finish(output))?;
    let lines = (0..1_000).map(|n| n.to_string());
    let scores = pipeline.run_all(lines)?; // send all, collect, shut down, join
    assert_eq!(scores.len(), 1_000);
    Ok(())
}
```

If a stage returns an error or panics, the run stops and `run_all` says which stage it was and why.

## What it does

- **Scales every stage by itself.** It adds workers at the bottleneck and takes them away where they sit idle.
- **Keeps memory bounded.** Give large items a budget, and stages wait instead of running out of memory.
- **Gives results in a defined order** when you ask, identical at any number of workers.
- **Keeps state per key.** Every item with the same key goes to the same worker.
- **Runs a GPU as a stage.** It batches work into the device and keeps several submissions in flight.
- **Shows where the time goes**, for each stage: computing, waiting for input, blocked on output, or blocked on memory.
- **Starts from an earlier run.** A saved profile spares the next run the search for the right worker counts.

## Is it for you?

**Yes**, if a job has several stages with different costs, if the right thread count is not obvious or changes during the run, or if items are big enough that memory matters.

**Probably not**, if you have:

- **One function over a slice in memory:** [rayon](https://crates.io/crates/rayon) is simpler.
- **Mostly network requests:** an async runtime such as [tokio](https://crates.io/crates/tokio) suits them better.
- **Work for several machines:** Pipefitter runs in one process.
- **Stages of well under a microsecond:** passing an item on costs about 50 ns, so send them in batches.

## Documentation

| | |
|---|---|
| [Guide](docs/guide.md) | How each part works, with a table from what you need to what to use |
| [Examples](examples/README.md) | Complete programs to copy from, listed by job |
| [Tuning](docs/tuning.md) | Making a pipeline run well, finding what limits it, and the traps |
| [Device nodes](docs/device-nodes.md) | GPUs: CUDA, OpenCL, Vulkan, Metal, wgpu and OpenGL, with the risks |
| [Benchmarks](docs/benchmarks.md) | What Pipefitter itself costs, and the figures behind the advice |
| [API reference](https://docs.rs/pipefitter) | Every type and function |

Before your first real run, read the [traps](docs/tuning.md#traps). Each one compiles and runs, and gives a worse result than you expect.

## Cargo features

| Feature | Adds |
|---|---|
| `device` | GPUs and other devices you submit work to, as a stage |
| `error-policy` | Skip or report items that fail, instead of stopping |
| `control` | Change worker limits while the pipeline runs |
| `epoch-data` | A value attached to each group of ordered items |
| `flowline` | Links that use the [Flowline](https://crates.io/crates/flowline) queue, for many small items |
| `channel-kanal` | kanal channels instead of crossbeam's (with `default-features = false`). Slower in our benchmarks, so measure first |

All are off by default. Turned on and not used, they cost nothing measurable, except that `flowline` slows runs with ordered results by about 12 % ([figures](docs/benchmarks.md#what-each-optional-feature-costs)).

## Status

Version 0.1: the API can still change, and the [changelog](CHANGELOG.md) says how. Not built are running across machines, broadcast to several stages, and budgets for GPU memory ([the full list](docs/guide.md#not-built)). Nothing has been tested on Windows.

## Licence

Pipefitter is available under either the [Apache License 2.0](LICENSE-APACHE) or the [MIT licence](LICENSE-MIT), at your choice.

Unless you state otherwise, any contribution you intentionally submit for inclusion in Pipefitter, as defined in the Apache-2.0 licence, is licensed under both as above, without additional terms or conditions.
