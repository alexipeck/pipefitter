# Results: device nodes on an RTX 4080 SUPER

2026-12-12. NVIDIA GeForce RTX 4080 SUPER (16 GiB, compute 8.9), driver 620.85, CUDA 13.5 NVRTC, 32-core host. Pipefitter `next` with unit weights and run-time tuning. Default `TuneConfig` (500 ms windows, 32 completions, 5 % dead band), 3 slots (streams), inputs of 64 units, unless stated. Logs: `results/` on the machine that ran them (`campaign.sh`).

No run lost, duplicated or miscomputed a unit: every unit was checked exactly once, and a sample of results (millions of units in all) was recomputed on the host with no mismatch.

## Ground truth and where `Tune` went

`Fixed` at every step of the tuner's ladder (15 s each, saturated), then `Tune` from capacity (180 s).

| Job | Shape measured | Best fixed | `Tune` |
|---|---|---|---|
| `cliff` | 107k units/s at 8,192 → 1.07M at 1,024 (10×) | 512 (1,024 within 0.2 %) | Climbed 8,192 → 1,024 in six moves and about 70 s, no reversal or void, settled. 74 % of the best over the whole run, all of it the climb. |
| `compute` | Flat: 434k–438k units/s at every step | (tie) | Six probes, no move. 100.6 %. |
| `stream` | Flat at 22 GB/s each way (PCIe), weights 1–64 KiB | (tie) | Seven probes, no move, one drift. 95 % (the rate fell from 22.7 to 19.2 GB/s late in the run, the same for every setting). |
| `tiny` | Full best: 3.1M units/s at 64, 0.57M at 4 | 64 | Never probed: the loop, not the GPU, is the limit (GPU 22 % busy), so the busy gate holds. Correct, but blind. |
| `march` | Full best: 6.5M at 4,096, 3.5M below | 4,096 | Never probed, as `tiny` (GPU 54 %). |
| `burn` | 45 TFLOP/s FP32, 98–99 % busy, 258 W | (tie) | No move. Pipefitter holds the GPU as fully as a raw loop. |

**Real window noise is far below what the simulation assumed.** Held windows on `cliff` stayed within 0.5 % (1,078k to 1,083k units/s), `compute` within 0.1 %, `stream` within about 2.5 %. The simulation used 2 to 5 %. So on a dedicated GPU the 5 % dead band, not noise, sets what the tuner can see: it will not move for a gain under 5 % a step.

**What watching costs once settled:** a probe about every 35 s (dwell growing), each with two measured windows at a neighbour (eight windows in all with those that settle after a change); on `cliff` about 0.5 % of throughput.

## Modes (job `cliff`, `Tune`)

| Run | What happened |
|---|---|
| Steady trickle, 60k units/s | No probe in 90 s (GPU 16 % busy). |
| Saturated, then a 100k units/s trickle, then saturated | Climbed to 1,024 in the first phase, held through the trickle, still there after. |
| A second process burning the GPU from 100 s to 160 s | Throughput halved during it; two drifts noticed, the target stayed at 1,024 (the best size did not change), full rate back after. |
| A consumer reading 150k units/s, output link 64 batches | Three moves (8,192 → 2,896) while the output link was filling and the device was still the limit, then no more once the consumer held it back (GPU 36 %). |
| Two devices, device 0 fails its 300th collect (`Retire`) | 17,379 units handed back, none lost; device 1 kept tuning (8,192 → 2,048 in the time left). |
| **Two device threads sharing the one GPU** | **Stuck at 8,192 (10 % of the best).** See below. |

## Spreading

Bursts that would not fill every slot (`cliff` 2,400 units every 20 ms at capacity 4,096; `stream` 600 payloads every 12 ms; `march` 3,000 units every 4 ms). In all three the first probe turned spreading on and every later probe kept it: mean turnaround 2.4× (`cliff`), 1.9× (`stream`) and 2.2× (`march`) shorter with the burst shared across three streams.

## Findings

1. **On one device per GPU, the tuner does what it was built for.** It found a real L2 cliff and the best step, did not move on flat jobs, did not probe when supply or the consumer was the limit, held through contention, and kept tuning after a failure.
2. **Two devices on one GPU defeat it.** Each device tunes its own target, one probe at a time per node; but the devices share the GPU, here its L2. When one device tries a smaller batch the other still runs batches of 8,192 that fill L2, so the probe shows no gain (and in its own rate even a loss, as the other device takes more of the GPU). Neither ever moves. Per-device tuners assume the devices are independent; devices that are streams or contexts on one GPU are not. A node-wide target for devices on one physical GPU would fix it.
3. **Fast kernels are invisible to it.** With kernels of 20 to 500 µs (`tiny`, `march`) the loop is the limit, the GPU is partly idle, and the busy gate never opens. Here full batches were best anyway, so nothing was lost; a fast kernel with a cliff would not be found.
4. **The climb is slow from far away.** Windows close after 32 completions, so at a bad setting (75 ms a batch) a window takes about 2.4 s and the first probe comes after about 20 s. Six moves took about 70 s. Fine for long runs; for runs of a minute, start nearer the expected size or shorten the window.
5. **The dead band, not noise, limits it on a quiet GPU** (above). A smaller dead band would see smaller gains; on a shared or thermally limited GPU the noise term widens it again.
