# Device nodes on real GPUs

Pipefitter device nodes for several GPU APIs, all running one job through one harness, so that they can be checked and compared the same way. They are the reference code for [`docs/device-nodes.md`](../../docs/device-nodes.md), and the source of its measurements ([`RESULTS.md`](RESULTS.md)).

Nothing here is part of Pipefitter's build: Pipefitter has no GPU dependency, and these crates are outside its workspace (see `exclude` in the repository's `Cargo.toml`). Each is built on its own.

| Directory | What it is | Needs |
|---|---|---|
| [`harness`](harness) | The job, the pipeline around the device node, the checks and the measurements. Its `sim` example is a stand-in backend with no GPU. | Nothing |
| [`cuda`](cuda) | CUDA's driver API through `cudarc`, with the kernel compiled at run time by NVRTC | The CUDA driver and NVRTC libraries at run time (the crate builds without them). Set the `cuda-…` feature in its `Cargo.toml` to the toolkit installed |
| [`opencl`](opencl) | OpenCL through `opencl3` | An OpenCL driver at run time (no headers to build) |
| [`vulkan`](vulkan) | Vulkan compute through `ash` | A Vulkan driver at run time (no SDK to build; the SPIR-V is checked in) |
| [`metal`](metal) | Metal compute through `objc2-metal` | macOS on Apple silicon |
| [`wgpu`](wgpu) | wgpu (WebGPU) with a WGSL shader; package `gpu-wgpu` | Any backend wgpu has for the machine (run on Metal) |
| [`opengl`](opengl) | OpenGL compute shaders in an EGL context with no window, through `glow` and `khronos-egl` | libEGL with the device platform extensions and OpenGL 4.3 at run time (Linux; not macOS) |
| [`remote.sh`](remote.sh) | Copies the checkout to another machine over ssh, builds one crate there and runs it | ssh and rsync |

An older CUDA device node with jobs that exercise the run-time tuner is in [`../gpu-bench`](../gpu-bench).

## Running one

```bash
cd tools/gpu-devices/metal            # or cuda, opencl, vulkan, opengl, wgpu
cargo run --release -- raw secs=5     # a bare loop over the device code: the ceiling
cargo run --release -- pipe secs=5    # the same device as a Pipefitter device node

cd tools/gpu-devices/harness          # no GPU needed
cargo run --release --example sim -- pipe secs=3 rounds=8
```

On a machine reached over ssh (nothing is ever deleted there):

```bash
tools/gpu-devices/remote.sh <ssh-host> <remote-dir> vulkan pipe secs=5
```

**The job.** A unit is `words` 32-bit words, and the kernel replaces every word with `rounds` rounds of a 32-bit mix. `rounds` sets how long a kernel runs and `words` how much is copied each way, so one job covers a compute-bound device, a copy-bound one and one with kernels too short to matter:

| Name used in the results | Arguments | What limits it |
|---|---|---|
| compute | `words=64 rounds=1024` | Many small units: the GPU or the device thread, depending on the card |
| heavy | `capacity=4096 words=1024 rounds=8192` (scale to the card) | The GPU: a kernel lasts milliseconds |
| transfer | `words=1024 rounds=4` | The copies: 16 MiB each way a submission |
| fast | `capacity=256 words=64 rounds=16` | The loop: kernels well under 100 µs |

**Modes.** `raw` keeps every slot of one device in flight with full batches, with no Pipefitter. `pipe` is a source, a CPU stage (`prepare`), the device node and a CPU stage (`check`), under flow scaling.

**Options** (`name=value`; the defaults and the rest are in the harness's crate documentation): `secs`, `capacity`, `slots`, `words`, `rounds`, `devices` (device threads), `prep` (CPU work per word in `prepare`: raise it to make the CPU stages want every core), `cap` (a global worker cap), `wait=default|native`, `tune=1`, `spin=1` (`raw` only: poll without waiting). A name the harness does not know is handed to the backend: `buffers=direct` and `card=<name>` for Vulkan; `memory=pinned|plain|wc|wc-in`, `streams=slot|shared` and `sync=…` for CUDA; `card=<name>`, `buffers=direct|staged|subdata` and `flush=submit|wait|none` for OpenGL; `loops=trusted`, `upload=copy`, `buffers=direct` and `device=own` for wgpu; `fault=last` and `fault=stale` for `sim`. Each crate's own documentation says what its switches measure.

**What a run prints.** The rate; whether the sampled results were right and (in `pipe`) every unit came out exactly once; per device the batches by fill and the shares of time with nothing in flight, every slot busy and sending; the time in `submit` and `collect`; the device thread's processor time; the worker counts of the CPU stages; the GPU's utilisation, memory and power (from `nvidia-smi`, or `ioreg` on macOS, where the utilisation is only believable for sustained load). The last line starts `RESULT` and holds the same as `name=value` pairs.

## Adding a backend

1. A binary crate beside the others, depending on `gpu-harness = { path = "../harness" }` and `pipefitter = { path = "../../..", features = ["device"] }`.
2. Implement `pipefitter::device::Device` with `In = Vec<Unit>`, `Unit = Unit`, `Out = gpu_harness::Out`, `Error = String`, and the one method of `gpu_harness::Backend`, `read`, which copies a finished slot's words out. `collect` is four lines, the same in every backend (the `Backend` trait's documentation shows them).
3. Write the kernel in the API's shading language. It must give exactly what `gpu_harness::hash` gives; the harness checks it against the CPU.
4. `main` calls `gpu_harness::main("<name>", |spec| YourDevice::open(spec))`. The closure is the device node's factory: it runs once on each device thread. Anything the device threads share, and that must outlive them, is made in `main` before that call and dropped after it, as the Vulkan crate does.
5. Honour `spec.native_wait` if the API has a wait with a timeout, and read switches of your own with `spec.option("name")`.

Then follow "Checking your device node" in the guide: `raw` first, then `pipe` with the defaults, then the slot counts, the waits and two device threads.

## What the harness cannot tell you

- `polls` counts the loop's calls to `poll`, not the polls inside a default `wait`.
- In `raw` the process's processor time includes the thread that recomputes sampled units.
- Its CPU stages are cheap on purpose. A real pipeline's stages are not, and the stage after the device is what most often holds a fast GPU back.
- The GPU figures are those of the first NVIDIA card `nvidia-smi` lists (or the Mac's GPU), whatever card the backend opened. For another card they mean nothing.
- With `devices=2` the `RESULT` line's `thread_cores` and time shares are means over the device threads, and its call times are the last device's.
- `remote.sh` passes no environment variables to the run.
- Failure paths (a failed `submit`, a lost device, a submission that never finishes) are not exercised by the stock backends.
