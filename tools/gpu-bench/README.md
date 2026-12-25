# pipefitter-gpu-bench

Synthetic CUDA jobs that drive Pipefitter device nodes on a real GPU. Not part of Pipefitter's build (its own workspace): Pipefitter itself has no GPU dependency.

Needs an NVIDIA GPU, the CUDA driver, and NVRTC (CUDA toolkit 13). Kernels are compiled at run time, so no `nvcc` is needed at build time.

```bash
cargo build --release
./target/release/pipefitter-gpu-bench calibrate job=cliff
```

## The jobs

Each differs in shape, not only in size. A sample of units (`check_every`) is recomputed on the host by checker threads, off the device thread (samples they cannot keep up with are dropped and counted as unchecked), and the harness checks that every unit comes out exactly once.

Results on an RTX 4080 SUPER: [RESULTS.md](RESULTS.md).

| Job | What a unit does | Shape of the cost |
|---|---|---|
| `compute` | 128 threads × 32,768 dependent integer hashes | Flat with three streams: 2.26 µs a unit at any batch size (RTX 4080 SUPER), 270–290 W. |
| `burn` | 256 threads × 65,536 × 8 FP32 FMA chains | Flat out: 45 TFLOP/s, 99 % utilisation, 265 W. |
| `cliff` | Each unit adds 16 KiB to a table the batch shares, then follows 512 dependent random reads across it | A real L2 cliff: 1.07M units/s at 1,024 a batch, 107k at 8,192 (capacity). The best size is far below capacity. |
| `stream` | A payload of 1 to 64 KiB (weight = KiB) copied in, summed, copied back | PCIe-bound, about 23 GB/s each way with three slots; tests weights. |
| `tiny` | 64 threads × 64 hashes, capacity 64 | Kernels of 20 to 40 µs: the loop, not the GPU, is the limit (3.2M units/s). |
| `march` | A warp of rays marched through a 256³ voxel grid | Branchy, divergent, random reads; full batches best (6.5M units/s, half that below 4,096). |

## Commands

- `calibrate job=..`: times batches of every ladder size straight on the device, with 1 and 3 in flight. The ground truth.
- `run job=.. sizing=fixed|tune|spread supply=..`: one run through a device node, with a progress line every few seconds and a summary.
- `sweep job=..`: `Fixed` at every ladder step, then `Tune` from capacity, and how close it came to the best.
- `burn secs=..`: a raw load source with no Pipefitter, used for interference.

Supply is segments joined by `+`: `sat@30` (as fast as the node takes it), `rate:60000@90` (a steady trickle), `bursts:2400:20@150` (2,400 units every 20 ms). Other settings: `slots`, `devices`, `lease`, `consumer=<units/s>`, `fail_at=<n>` (Retire), `deadline_ms`, `interfere=<start>:<secs>`, `window_ms`, `dead_band`, `capacity`, `iters`, `hops`, `words`, `max_kib`; see `src/run.rs` and `src/main.rs`.

`campaign.sh` runs the whole set and writes `results/<name>.log`. It skips an experiment if anything else is using the GPU.
