# Device nodes on real GPUs: results

Measurements behind [`docs/device-nodes.md`](../../docs/device-nodes.md), made with the crates in this directory. One run of 8 seconds per row unless it says otherwise, so differences of a few percent between rows mean nothing; where a comparison is close, the runs were repeated in the order A, B, A, B and all are listed.

| Hardware | API | Notes |
|---|---|---|
| Apple M4, 10 cores, macOS | Metal, wgpu 31.0.1 on its Metal backend | Quiet machine. GPU utilisation is from `ioreg` and is only believable for sustained load. |
| NVIDIA RTX 3080 Ti Laptop GPU, 20 cores, Linux, driver 620.85.02 | CUDA, OpenCL, Vulkan | Quiet machine |
| NVIDIA RTX 4080 SUPER, 32 cores, Linux, driver 620.85.02 | Vulkan, OpenGL | Shared machine: load average 22 to 40 from other work throughout, so host-limited rows there are noisy |

The jobs (see the [README](README.md)): **compute** is 4,096 units of 64 words with 1,024 rounds; **heavy** is sized so that a kernel lasts milliseconds and the GPU is the limit (4,096 units of 1,024 words with 8,192 rounds on the laptop card, 8,192 × 512 × 4,096 on the RTX 4080 SUPER, 4,096 × 256 × 1,024 on the M4); **transfer** is 4,096 units of 1,024 words with 4 rounds, 16 MiB each way a submission; **fast** is 256 units of 64 words with 16 rounds, kernels well under 100 µs. `raw` is a bare loop over the device code with no Pipefitter; `pipe` is the device node between two CPU stages.

Columns: "every slot busy", "nothing in flight" and "sending" are shares of the run from `DeviceStats` (`busy_micros`, `idle_micros`, `send_micros`). "Device thread" is that thread's processor time, measured by the harness around the device calls. "Load" is the machine's one-minute load average before the run.

## What the runs show

**The pipeline against the bare loop.** Where the GPU is the limit the pipeline reaches it: heavy ran at 98 to 99 % of the bare loop on every card with the GPU at 99 to 100 %, and on the M4 so did compute (3.19 against 3.20 million units a second). Where the host is the limit it does not: transfer through the pipeline ran at 54 to 76 % of the bare loop with the device thread at 0.87 to 0.99 of a core, and OpenCL compute (22.5 million units a second in the bare loop) at 36 to 46 % with the device thread at 0.87 to 0.94.

**Slots.** One slot against two on the heavy job: 93 k against 100 k (Vulkan, laptop card), 176 k against 214 k (OpenCL, laptop card), 526 k against 832 k (Vulkan, RTX 4080 SUPER), 707 k against 824 k (Metal). Three and six gave what two gave. On compute, where a kernel lasts under a millisecond, three gave 12 % more than two (Vulkan, laptop card).

**Waiting.** With kernels of milliseconds the default wait and the API's own gave the same rate everywhere. With the fast job: Vulkan's `vkWaitForFences` gave 21 to 27 % more than the default through the pipeline (7.34 to 7.74 against 6.04 to 6.33 million) and in the bare loop 9.18 against 3.68 million, close to a loop that never sleeps (9.28 million) at 0.6 of a core instead of a whole one. Metal's wait built on `addCompletedHandler` gave 45 % more (3.71 against 2.55 million). OpenCL's wait built on `clSetEventCallback` gave 24 to 29 % *less* on fast and 27 to 39 % less on compute in the A-B-A-B runs (67 % less in an earlier single run).

**Two device threads on one GPU.** Transfer: +23 % (Metal), +33 to 37 % (wgpu), +16 % (OpenCL), +17 % (CUDA), +26 % (OpenGL), +8 % (Vulkan, laptop card), +22 % (Vulkan, RTX 4080 SUPER). Heavy: no change (Metal, Vulkan) or 11 % less (OpenCL). Compute: no gain outside noise (OpenCL, and Vulkan on the laptop card where the GPU is already the limit).

**A cap on workers** (`cap`, with `prep=32` so that the CPU stages want every core). M4: 488 k and 491 k with no cap, 435 k and 431 k with a cap of 9, 400 k and 398 k with a cap of 8; the device thread used 0.16 of a core in all six. Laptop card: 193 k and 206 k with no cap, 208 k and 181 k with 19, 205 k and 205 k with 18. RTX 4080 SUPER: 769 k and 797 k, 341 k and 778 k, 704 k and 803 k (a shared machine; the 341 k run is not explained). No cap helped.

**The tuner** (heavy, 30 s). OpenCL: `Settled`, 2 probes, no move. Vulkan on the laptop card: `Settled`, 1 probe, no move. Vulkan on the RTX 4080 SUPER: `Holding`, no probe, with the GPU at 94 % and "every slot busy" at 70 %, under the tuner's 95 % gate. The job has no better batch size than a full one, so not moving is right; not probing on the last card is the gate.

**One kernel, two APIs, one card.** On the RTX 3080 Ti Laptop GPU the same kernel ran at 219 k units a second on the heavy job under OpenCL and 101 k under Vulkan, both with the GPU at 100 % and drawing 130 W. The cause was not looked for. Do not take a rate from one API as the card's limit.

**Vulkan buffers.** With the shader reading and writing the host-visible buffers directly (`buffers=direct`) instead of device-local copies, compute in the bare loop ran at 11.9 against 9.0 million units a second on the laptop card; heavy and transfer were unchanged.

**CUDA host memory** (laptop card). From ordinary memory `submit` took 22 ms a call against 1.8 ms on the heavy job, the wait for its own kernel: 167 k against 208 to 212 k units a second, the one-slot rate, with the device thread at 0.99 of a core against 0.2. Transfer in the bare loop: 0.65 against 1.14 million. Write-combined page-locked memory both ways: 50 k against 1.14 million, because the host reads the results from it. Write-combined for the upload only: 1.32 against 1.14 million.

**CUDA streams and waits.** One stream for all slots: 192 k against 208 to 212 k (heavy), 13.1 against 17.7 to 18.2 million (compute, bare loop). `cuEventSynchronize` as the wait: the same rate, the device thread at 0.99 of a core under `CU_CTX_SCHED_AUTO` and under `CU_CTX_SCHED_BLOCKING_SYNC`, and 0.19 with the event created with `CU_EVENT_BLOCKING_SYNC` (the default wait: 0.20). The wait built on `cuLaunchHostFunc`: 8.37 and 8.43 against 7.15 and 8.39 million on fast, inside the spread.

**The same kernel under CUDA and OpenCL** on the laptop card ran at the same rate on the heavy job (212 to 215 k against 215 to 219 k).

**OpenGL, two drivers.** `glClientWaitSync` as the wait on NVIDIA's driver: the same rate on heavy (252 k) with the device thread at 0.89 of a core against 0.25. Without `glFlush`: no change on NVIDIA's (19.2 against 19.7 and 20.0 million, compute, bare loop); on Mesa's for an integrated AMD GPU 0.84 against 1.18 million, twice each. `glGetBufferSubData` instead of a persistent mapping on NVIDIA's: `collect` took 14 ms against 1.9 ms and heavy fell from 252 k to 188 k. One slot against two: 194 k against 250 k.

**wgpu against native Metal** (M4, in turn). Through the pipeline: compute 1.89 against 3.14 million, heavy 231 k against 409 k, transfer 1.05 against 1.74 million, fast 1.94 against 2.46 million. With wgpu's loop-bounding check off (`loops=trusted`): compute 2.99 million in the bare loop against 1.88 with it and 3.21 for Metal; heavy 364 k through the pipeline. wgpu's own wait on fast: 2.63 and 2.68 against 1.94 and 1.94 million with the default wait, the device thread at 0.49 of a core against 0.35 (Metal's built wait: 3.72 against 2.46). Upload through `write_buffer` instead of `write_buffer_with`: 1.31 against 1.45 and 1.50 million (transfer, bare loop). Mapping the storage buffer itself: 1.59 million. Two device threads sharing one wgpu device: 1.39 against 1.02 and 1.05 million on transfer, 211 k against 211 to 231 k on heavy.

## Measured while each crate was written

These used temporary variants of the crates, which are not kept. They were run by the agent that wrote each crate, on the hardware above, and are not rerun here. The OpenCL, Vulkan and Metal rows used the first version of the harness (whose checking stage was heavier, so its `pipe` rates on compute are lower than those below); the CUDA, OpenGL and wgpu rows used the present one.

| API | What was changed | Result |
|---|---|---|
| OpenCL | No `clFlush` after the enqueues | 13.60 against 13.84 million units a second: no difference. An event completed with no further OpenCL call. |
| OpenCL | Plain host memory instead of mapped `CL_MEM_ALLOC_HOST_PTR` buffers (transfer) | 0.78 against 1.17 million in the bare loop, 0.51 against 0.72 million in the pipeline; the process used 1.97 cores against 1.00 |
| OpenCL | One command queue for all slots instead of one a slot | 13.15 against 13.84 million (compute), 196 k against 217 k (heavy), 1.16 against 1.17 million (transfer) |
| OpenCL | `clWaitForEvents` as the wait | The same rate; the device thread used 1.00 of a core against 0.33 |
| OpenCL | Card memory against slots (heavy, 16 MiB each way) | 259, 323, 387 and 579 MiB in use at 1, 2, 3 and 6 slots: 64 MiB a slot (confirmed in the runs below) |
| Vulkan | Download buffer without `HOST_CACHED` (transfer) | 76 k against 2.54 million units a second in the bare loop; `collect` took 53 ms for 16 MiB |
| Vulkan | A logical device per device thread, destroyed by its thread | Two runs of three with two devices hung at exit inside the driver. With one logical device made before the threads and destroyed after they were joined, 12 runs of 12 ended. |
| Vulkan | Other cards | The same code gave correct results on a discrete and an integrated AMD GPU under Mesa's RADV (untimed) |
| CUDA | A `submit` made to fail part-way through a run; a submission made never to finish | The run ended 1.8 s in with the submit's error. The stalled one ended with `NodeStuck` 30.0 s after the stall (the `submit_deadline`), and the process exited about 6 s later. |
| CUDA | `cuEventSynchronize` under `CU_CTX_SCHED_SPIN` and `CU_CTX_SCHED_YIELD` | The device thread at a whole core, as under the two flags in the runs below |
| OpenGL | Mesa (a discrete AMD card): `glClientWaitSync` as the wait | It slept: 0.11 of a core against 0.12 for the default wait |
| OpenGL | Mesa: `GL_SYNC_FLUSH_COMMANDS_BIT` in the wait instead of `glFlush` | As slow as no flush (2.5 against 4.2 million in a bare loop) |
| OpenGL | Mesa: `glGetBufferSubData` | Did not wait (0.35 ms) and was the fastest form in a bare loop |
| OpenGL | NVIDIA, quieter machine (load 6 to 12): fast through the pipeline, default wait against `glClientWaitSync` | 8.7 to 9.8 against 10.6 to 10.8 million |
| OpenGL | A failed `submit`; a submission that never finishes | The run ended 3.1 s in with the submit's error. `NodeStuck` at the 30 s deadline, and a clean exit about 6 s later. |
| wgpu | `poll` reads the flag without calling `device.poll` | Hung with three submissions in flight until the 30 s `submit_deadline` |
| wgpu | No `unmap` in `collect`, or one read-back buffer for all slots | The next `queue.submit` was refused: "Buffer … is still mapped" |
| wgpu | One submission never given to `queue.submit` | No hang: its mapping completed at the next poll, `collect` returned the slot's previous results, and the run went on at full rate with wrong data |
| wgpu | No error handler; a handler | A validation error panicked; with the handler it was an `Err` |
| wgpu | `@workgroup_size(64)` | The transfer job needs 65,536 workgroups in one dispatch, one over the limit, which the adapter would not raise |
| wgpu | A device each for two device threads instead of one shared | The same rate; both ended cleanly (2 runs of 2, and 5 of 5 shared) |
| wgpu | A failed `submit`; a submission that never finishes | The run ended in under a second with the error. `NodeStuck` at 30.0 s; the run took 36 s. |
| Metal | No `commit` | The bare loop never ended; the pipeline ended with `NodeStuck` when the 30 s `submit_deadline` passed |
| Metal | No autorelease pool around `submit` (fast, 30 s) | The process grew from 19 to 63 MiB; with the pool it stayed at 16 MiB. A pool around `collect` as well changed nothing. |
| Metal | 70 slots against 60 | `submit` took 3.9 ms on average against 37 µs: a queue hands out 64 command buffers and then blocks |
| Metal | `dispatchThreadgroups` instead of `dispatchThreads` | 3.17 against 3.20 million: no difference |

## Every run

The run names say the job, the mode and what was varied. `prep` is CPU work per word in the stage before the device, and `cap` a global worker cap.

### Metal, Apple M4

| Run | Slots | Devices | Wait | Units/s | GPU % | Every slot busy % | Nothing in flight % | Sending % | Mean batch | Device thread (cores) | Process (cores) | Load |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| compute-raw | 3 | 1 | default | 3.20 M | 100 | – | – | – | – | 0.06 | 0.2 | 2.28 |
| compute-pipe | 3 | 1 | default | 3.19 M | 99 | 95.0 | 0.0 | 0.0 | 4094 | 0.13 | 0.8 | 2.23 |
| heavy-raw | 3 | 1 | default | 814 k | 100 | – | – | – | – | 0.06 | 0.2 | 2.11 |
| heavy-pipe | 3 | 1 | default | 803 k | 100 | 95.1 | 0.0 | 0.0 | 4087 | 0.14 | 0.6 | 1.94 |
| transfer-raw | 3 | 1 | default | 3.49 M | 67 | – | – | – | – | 0.99 | 1.0 | 2.26 |
| transfer-pipe | 3 | 1 | default | 1.90 M | 4 | 0.2 | 29.3 | 0.0 | 4082 | 0.99 | 4.0 | 2.96 |
| fast-raw | 3 | 1 | default | 2.73 M | 0 | – | – | – | – | 0.09 | 0.3 | 3.42 |
| fast-raw-spin | 3 | 1 | spin | 3.52 M | 2 | – | – | – | – | 1.00 | 1.3 | 3.35 |
| fast-pipe | 3 | 1 | default | 2.55 M | 4 | 90.6 | 2.0 | 0.0 | 256 | 0.13 | 0.6 | 3.32 |
| fast-pipe-native | 3 | 1 | native | 3.71 M | 32 | 87.0 | 2.7 | 0.1 | 256 | 0.17 | 0.9 | 3.11 |
| heavy-pipe-slots1 | 1 | 1 | default | 707 k | 88 | 96.7 | 4.2 | 0.0 | 4091 | 0.11 | 0.5 | 2.84 |
| heavy-pipe-slots2 | 2 | 1 | default | 824 k | 100 | 95.1 | 0.0 | 0.0 | 4091 | 0.14 | 0.6 | 2.69 |
| heavy-pipe-slots6 | 6 | 1 | default | 823 k | 100 | 95.7 | 0.0 | 0.0 | 4080 | 0.11 | 0.6 | 2.35 |
| heavy-raw-slots1 | 1 | 1 | default | 755 k | 94 | – | – | – | – | 0.05 | 0.2 | 2.44 |
| transfer-pipe-devices2 | 3 | 2 | default | 2.33 M | 43 | 27.0 | 19.1 | 0.1 | 4056 | 0.88 | 7.2 | 2.32 |
| heavy-pipe-devices2 | 3 | 2 | default | 817 k | 100 | 97.4 | 0.1 | 0.0 | 4079 | 0.07 | 0.6 | 4.43 |
| heavy-pipe-prep16-cap0, prep 16 | 3 | 1 | default | 814 k | 100 | 92.5 | 0.1 | 0.2 | 4030 | 0.18 | 6.0 | 4.21 |
| heavy-pipe-prep16-cap9, prep 16, cap 9 | 3 | 1 | default | 817 k | 100 | 92.2 | 0.0 | 0.1 | 4063 | 0.21 | 5.7 | 3.96 |
| heavy-pipe-prep16-cap8, prep 16, cap 8 | 3 | 1 | default | 814 k | 100 | 91.8 | 0.0 | 0.1 | 4054 | 0.21 | 5.4 | 4.21 |
| heavy-pipe-prep16-cap0, prep 16 | 3 | 1 | default | 809 k | 100 | 92.7 | 0.1 | 0.2 | 4015 | 0.18 | 6.0 | 3.88 |
| heavy-pipe-prep16-cap9, prep 16, cap 9 | 3 | 1 | default | 798 k | 100 | 92.0 | 0.1 | 0.2 | 4029 | 0.20 | 5.7 | 5.06 |
| heavy-pipe-prep16-cap8, prep 16, cap 8 | 3 | 1 | default | 807 k | 100 | 92.5 | 0.0 | 0.0 | 4050 | 0.20 | 5.4 | 5.10 |
| heavy-pipe-prep32-cap0, prep 32 | 3 | 1 | default | 488 k | 65 | 72.0 | 5.5 | 0.1 | 2207 | 0.16 | 9.6 | 4.93 |
| heavy-pipe-prep32-cap9, prep 32, cap 9 | 3 | 1 | default | 435 k | 62 | 58.1 | 3.1 | 19.3 | 509 | 0.16 | 9.0 | 5.98 |
| heavy-pipe-prep32-cap8, prep 32, cap 8 | 3 | 1 | default | 400 k | 71 | 63.0 | 3.6 | 20.7 | 404 | 0.16 | 8.2 | 6.67 |
| heavy-pipe-prep32-cap0, prep 32 | 3 | 1 | default | 491 k | 66 | 71.7 | 5.6 | 0.4 | 2210 | 0.17 | 9.6 | 7.27 |
| heavy-pipe-prep32-cap9, prep 32, cap 9 | 3 | 1 | default | 431 k | 68 | 58.8 | 3.4 | 18.9 | 489 | 0.16 | 9.0 | 8.45 |
| heavy-pipe-prep32-cap8, prep 32, cap 8 | 3 | 1 | default | 398 k | 71 | 63.8 | 3.5 | 20.8 | 395 | 0.16 | 8.2 | 8.77 |

### wgpu beside native Metal, Apple M4

Rows marked `api=wgpu` are the wgpu crate (wgpu 31.0.1, Metal backend) and `api=native-Metal` the Metal crate, run in turn. Heavy here is 4,096 units of 1,024 words with 512 rounds, a kernel of about 20 ms under wgpu. `loops=`, `upload=` and `buffers=` are the wgpu crate's own switches.

| Run | Slots | Devices | Wait | Units/s | GPU % | Every slot busy % | Nothing in flight % | Sending % | Mean batch | Device thread (cores) | Process (cores) | Load |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| compute raw (api=wgpu) | 3 | 1 | default | 1.88 M | 100 | – | – | – | – | 0.10 | 0.2 | 2.17 |
| compute raw (api=native-Metal) | 3 | 1 | default | 3.21 M | 100 | – | – | – | – | 0.06 | 0.2 | 1.92 |
| compute pipe (api=wgpu) | 3 | 1 | default | 1.89 M | 98 | 93.5 | 0.0 | 0.0 | 4094 | 0.15 | 0.6 | 2.17 |
| compute pipe (api=native-Metal) | 3 | 1 | default | 3.14 M | 99 | 94.3 | 0.0 | 0.0 | 4095 | 0.14 | 0.8 | 2.29 |
| compute raw (loops=trusted api=wgpu) | 3 | 1 | default | 2.99 M | 100 | – | – | – | – | 0.15 | 0.4 | 2.02 |
| heavy raw (api=wgpu) | 3 | 1 | default | 232 k | 99 | – | – | – | – | 0.15 | 0.3 | 2.18 |
| heavy raw (api=native-Metal) | 3 | 1 | default | 407 k | 99 | – | – | – | – | 0.11 | 0.3 | 2.00 |
| heavy pipe (api=wgpu) | 3 | 1 | default | 231 k | 100 | 93.6 | 0.0 | 0.0 | 4064 | 0.17 | 0.5 | 1.77 |
| heavy pipe (api=native-Metal) | 3 | 1 | default | 409 k | 100 | 98.1 | 0.0 | 0.0 | 4068 | 0.14 | 0.7 | 1.71 |
| heavy pipe (loops=trusted api=wgpu) | 3 | 1 | default | 364 k | 100 | 91.5 | 0.1 | 0.0 | 4074 | 0.25 | 0.8 | 1.67 |
| transfer raw (api=wgpu) | 3 | 1 | default | 1.50 M | 69 | – | – | – | – | 0.99 | 1.1 | 1.57 |
| transfer raw (api=native-Metal) | 3 | 1 | default | 3.62 M | 75 | – | – | – | – | 1.00 | 1.0 | 1.52 |
| transfer pipe (api=wgpu) | 3 | 1 | default | 1.05 M | 58 | 0.2 | 0.1 | 0.0 | 4086 | 0.99 | 2.6 | 2.06 |
| transfer pipe (api=native-Metal) | 3 | 1 | default | 1.74 M | 61 | 0.3 | 28.5 | 0.1 | 4084 | 0.99 | 3.7 | 2.45 |
| transfer raw (upload=copy api=wgpu) | 3 | 1 | default | 1.31 M | 69 | – | – | – | – | 0.98 | 1.1 | 2.98 |
| transfer raw (buffers=direct api=wgpu) | 3 | 1 | default | 1.58 M | 72 | – | – | – | – | 0.99 | 1.1 | 3.51 |
| transfer raw (api=wgpu) | 3 | 1 | default | 1.45 M | 71 | – | – | – | – | 0.98 | 1.1 | 3.70 |
| transfer pipe (api=wgpu) | 3 | 2 | default | 1.39 M | 69 | 0.9 | 0.6 | 0.0 | 4084 | 0.96 | 5.5 | 3.89 |
| transfer pipe (api=wgpu) | 3 | 1 | default | 1.02 M | 62 | 2.1 | 0.1 | 0.1 | 4087 | 0.98 | 2.6 | 4.11 |
| heavy pipe (api=wgpu) | 3 | 2 | default | 211 k | 100 | 96.2 | 0.6 | 0.0 | 4015 | 0.10 | 0.5 | 4.10 |
| fast raw (api=wgpu) | 3 | 1 | default | 1.86 M | 80 | – | – | – | – | 0.31 | 0.7 | 3.63 |
| fast raw (spin=1 api=wgpu) | 3 | 1 | spin | 2.59 M | 98 | – | – | – | – | 0.97 | 1.5 | 3.47 |
| fast pipe (api=wgpu) | 3 | 1 | default | 1.93 M | 59 | 78.3 | 7.5 | 0.0 | 256 | 0.35 | 1.0 | 3.67 |
| fast pipe (api=wgpu) | 3 | 1 | native | 2.63 M | 96 | 82.0 | 0.9 | 0.3 | 256 | 0.49 | 1.5 | 3.18 |
| fast pipe (api=wgpu) | 3 | 1 | default | 1.94 M | 56 | 77.8 | 7.3 | 0.1 | 256 | 0.36 | 1.1 | 3.23 |
| fast pipe (api=wgpu) | 3 | 1 | native | 2.68 M | 97 | 82.0 | 0.8 | 0.3 | 256 | 0.49 | 1.5 | 3.21 |
| fast pipe (api=native-Metal) | 3 | 1 | default | 2.46 M | 32 | 90.2 | 2.0 | 0.0 | 256 | 0.14 | 0.6 | 3.71 |
| fast pipe (api=native-Metal) | 3 | 1 | native | 3.72 M | 75 | 86.6 | 2.4 | 0.1 | 256 | 0.18 | 0.9 | 3.45 |
| heavy pipe (api=wgpu) | 3 | 1 | native | 211 k | 100 | 93.4 | 1.1 | 0.0 | 4057 | 0.15 | 0.5 | 3.25 |
| heavy pipe (api=wgpu) | 1 | 1 | default | 188 k | 93 | 99.3 | 8.5 | 0.0 | 4073 | 0.14 | 0.4 | 2.91 |
| heavy pipe (api=wgpu) | 2 | 1 | default | 209 k | 99 | 97.6 | 1.1 | 0.0 | 4075 | 0.16 | 0.5 | 2.63 |

### OpenCL, RTX 3080 Ti Laptop GPU

| Run | Slots | Devices | Wait | Units/s | GPU % | Every slot busy % | Nothing in flight % | Sending % | Mean batch | Device thread (cores) | Process (cores) | Load |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| compute-raw | 3 | 1 | default | 22.51 M | 98 | – | – | – | – | 1.00 | 1.7 | 0.93 |
| compute-pipe | 3 | 1 | default | 8.07 M | 37 | 18.5 | 7.5 | 0.1 | 4088 | 0.87 | 3.3 | 1.10 |
| heavy-raw | 3 | 1 | default | 219 k | 100 | – | – | – | – | 0.14 | 1.0 | 1.31 |
| heavy-pipe | 3 | 1 | default | 215 k | 99 | 96.8 | 0.0 | 0.3 | 4023 | 0.17 | 1.4 | 1.37 |
| transfer-raw | 3 | 1 | default | 1.37 M | 79 | – | – | – | – | 1.00 | 1.0 | 1.46 |
| transfer-pipe | 3 | 1 | default | 1.02 M | 66 | 0.2 | 0.1 | 0.0 | 3694 | 0.99 | 2.5 | 1.55 |
| fast-raw | 3 | 1 | default | 16.52 M | 72 | – | – | – | – | 1.00 | 1.1 | 1.50 |
| fast-raw-spin | 3 | 1 | spin | 16.11 M | 74 | – | – | – | – | 1.00 | 1.1 | 1.51 |
| fast-pipe | 3 | 1 | default | 9.21 M | 44 | 18.0 | 11.9 | 0.1 | 256 | 0.96 | 3.8 | 1.43 |
| heavy-pipe-slots1 | 1 | 1 | default | 176 k | 85 | 97.9 | 6.8 | 0.0 | 4062 | 0.14 | 1.2 | 1.47 |
| heavy-pipe-slots2 | 2 | 1 | default | 214 k | 97 | 97.2 | 0.1 | 0.4 | 4030 | 0.17 | 1.5 | 1.63 |
| heavy-pipe-slots6 | 6 | 1 | default | 212 k | 95 | 95.6 | 0.0 | 0.3 | 4005 | 0.17 | 1.4 | 1.84 |
| compute-pipe-slots1 | 1 | 1 | default | 5.91 M | 44 | 80.8 | 18.4 | 0.2 | 4094 | 0.52 | 2.2 | 1.79 |
| compute-pipe-slots2 | 2 | 1 | default | 9.76 M | 63 | 47.6 | 9.8 | 0.2 | 4094 | 0.83 | 3.5 | 1.88 |
| compute-pipe-slots6 | 6 | 1 | default | 10.63 M | 53 | 0.0 | 9.6 | 0.2 | 4091 | 0.94 | 4.0 | 1.98 |
| transfer-pipe-devices2 | 3 | 2 | default | 1.19 M | 78 | 5.5 | 9.6 | 0.0 | 3961 | 0.97 | 4.2 | 2.37 |
| heavy-pipe-devices2 | 3 | 2 | default | 191 k | 97 | 96.2 | 0.0 | 0.4 | 3944 | 0.10 | 1.4 | 2.34 |
| heavy-pipe-prep32-cap0, prep 32 | 3 | 1 | default | 193 k | 96 | 89.9 | 1.8 | 1.9 | 3185 | 0.21 | 16.9 | 2.21 |
| heavy-pipe-prep32-cap19, prep 32, cap 19 | 3 | 1 | default | 208 k | 96 | 94.3 | 0.2 | 1.0 | 3974 | 0.22 | 16.8 | 6.05 |
| heavy-pipe-prep32-cap18, prep 32, cap 18 | 3 | 1 | default | 205 k | 97 | 93.6 | 0.4 | 1.7 | 3660 | 0.21 | 17.1 | 8.42 |
| heavy-pipe-prep32-cap18, prep 32, cap 18 | 3 | 1 | default | 205 k | 96 | 94.4 | 0.2 | 1.6 | 3947 | 0.21 | 16.9 | 9.19 |
| heavy-pipe-prep32-cap19, prep 32, cap 19 | 3 | 1 | default | 181 k | 84 | 80.8 | 0.9 | 10.6 | 3044 | 0.24 | 17.6 | 10.84 |
| heavy-pipe-prep32-cap0, prep 32 | 3 | 1 | default | 206 k | 98 | 92.3 | 0.4 | 0.3 | 3572 | 0.23 | 17.9 | 12.46 |
| heavy-pipe-native | 3 | 1 | native | 207 k | 97 | 96.5 | 0.0 | 0.3 | 4012 | 0.16 | 2.5 | 13.22 |
| fast-pipe-native | 3 | 1 | native | 6.51 M | 37 | 0.0 | 17.6 | 0.1 | 256 | 0.97 | 4.7 | 11.89 |
| compute-pipe-native | 3 | 1 | native | 2.65 M | 12 | 67.8 | 3.1 | 0.0 | 4073 | 0.33 | 2.3 | 11.06 |
| heavy-pipe-tune | 3 | 1 | default | 210 k | 99 | 98.1 | 0.0 | 0.1 | 3862 | 0.17 | 1.4 | 9.74 |
| compute-pipe-again | 3 | 1 | default | 10.18 M | 52 | 19.7 | 9.3 | 0.2 | 4090 | 0.93 | 3.8 | 6.00 |
| fast-pipe-default | 3 | 1 | default | 8.29 M | 47 | 5.2 | 3.4 | 0.1 | 256 | 0.97 | 4.4 | 3.48 |
| fast-pipe-native | 3 | 1 | native | 6.30 M | 37 | 0.0 | 22.7 | 0.2 | 256 | 0.98 | 4.7 | 3.80 |
| fast-pipe-default | 3 | 1 | default | 8.41 M | 46 | 6.0 | 3.4 | 0.1 | 256 | 0.97 | 4.3 | 3.83 |
| fast-pipe-native | 3 | 1 | native | 6.32 M | 35 | 0.0 | 21.8 | 0.2 | 256 | 0.97 | 4.6 | 3.92 |
| fast-pipe-default | 3 | 1 | default | 8.71 M | 45 | 11.4 | 6.6 | 0.2 | 256 | 0.97 | 4.1 | 3.71 |
| fast-pipe-native | 3 | 1 | native | 6.65 M | 38 | 0.0 | 19.3 | 0.1 | 256 | 0.97 | 4.7 | 3.60 |
| compute-pipe-default | 3 | 1 | default | 8.71 M | 46 | 18.0 | 8.7 | 0.1 | 4087 | 0.90 | 3.6 | 3.88 |
| compute-pipe-native | 3 | 1 | native | 5.34 M | 25 | 45.9 | 6.2 | 0.1 | 4087 | 0.58 | 3.4 | 3.73 |
| compute-pipe-default | 3 | 1 | default | 10.45 M | 56 | 18.1 | 9.0 | 0.2 | 4072 | 0.94 | 3.9 | 3.71 |
| compute-pipe-native | 3 | 1 | native | 7.58 M | 42 | 29.4 | 7.6 | 0.2 | 4064 | 0.78 | 4.4 | 3.51 |
| fast-raw-native | 3 | 1 | native | 10.49 M | 56 | – | – | – | – | 0.99 | 2.5 | 3.55 |
| compute-pipe-devices2 | 3 | 2 | default | 10.47 M | 56 | 14.6 | 8.7 | 0.1 | 4090 | 0.89 | 5.3 | 3.46 |
| compute-pipe-devices1 | 3 | 1 | default | 10.09 M | 53 | 17.5 | 9.3 | 0.2 | 4090 | 0.94 | 4.0 | 3.44 |
| compute-pipe-devices2 | 3 | 2 | default | 10.41 M | 55 | 14.4 | 8.6 | 0.1 | 4082 | 0.89 | 5.3 | 3.41 |

### CUDA, RTX 3080 Ti Laptop GPU

`memory=`, `streams=` and `sync=` are the CUDA crate's own switches: ordinary or write-combined host memory, one stream for all slots, and `cuEventSynchronize` as the wait.

| Run | Slots | Devices | Wait | Units/s | GPU % | Every slot busy % | Nothing in flight % | Sending % | Mean batch | Device thread (cores) | Process (cores) | Load |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| compute raw | 3 | 1 | default | 18.21 M | 97 | – | – | – | – | 1.00 | 1.5 | 0.55 |
| compute pipe | 3 | 1 | default | 10.99 M | 61 | 21.9 | 10.7 | 0.2 | 4083 | 0.96 | 3.8 | 0.70 |
| heavy raw | 3 | 1 | default | 215 k | 100 | – | – | – | – | 0.17 | 1.0 | 0.89 |
| heavy pipe | 3 | 1 | default | 212 k | 98 | 96.7 | 0.0 | 0.3 | 4015 | 0.20 | 1.5 | 0.98 |
| transfer raw | 3 | 1 | default | 1.13 M | 73 | – | – | – | – | 1.00 | 1.0 | 1.57 |
| transfer pipe | 3 | 1 | default | 851 k | 56 | 0.0 | 0.3 | 0.0 | 3933 | 0.99 | 2.3 | 1.48 |
| fast raw | 3 | 1 | default | 15.53 M | 80 | – | – | – | – | 1.00 | 1.1 | 1.64 |
| fast pipe | 3 | 1 | default | 8.10 M | 37 | 19.3 | 12.1 | 0.1 | 256 | 0.95 | 3.4 | 1.59 |
| transfer raw (memory=plain) | 3 | 1 | default | 653 k | 42 | – | – | – | – | 1.00 | 1.0 | 1.95 |
| transfer pipe (memory=plain) | 3 | 1 | default | 600 k | 41 | 0.0 | 79.8 | 0.0 | 4056 | 0.99 | 1.9 | 1.80 |
| heavy pipe (memory=plain) | 3 | 1 | default | 167 k | 81 | 0.0 | 93.7 | 0.0 | 4021 | 0.99 | 2.0 | 1.82 |
| transfer raw (memory=wc) | 3 | 1 | default | 50 k | 3 | – | – | – | – | 1.00 | 1.0 | 1.84 |
| transfer raw (memory=wc-in) | 3 | 1 | default | 1.32 M | 80 | – | – | – | – | 1.00 | 1.0 | 1.71 |
| transfer raw | 3 | 1 | default | 1.14 M | 74 | – | – | – | – | 1.00 | 1.0 | 1.81 |
| heavy pipe (streams=shared) | 3 | 1 | default | 192 k | 97 | 96.7 | 0.0 | 0.2 | 3998 | 0.20 | 1.4 | 1.69 |
| compute raw (streams=shared) | 3 | 1 | default | 13.09 M | 94 | – | – | – | – | 0.58 | 1.0 | 1.73 |
| compute raw | 3 | 1 | default | 17.68 M | 96 | – | – | – | – | 1.00 | 1.6 | 1.55 |
| heavy pipe (sync=auto) | 3 | 1 | default | 209 k | 96 | 97.4 | 0.0 | 0.3 | 4021 | 0.99 | 2.2 | 1.50 |
| heavy pipe (sync=blocking) | 3 | 1 | default | 209 k | 96 | 97.4 | 0.0 | 0.2 | 4017 | 0.99 | 2.3 | 1.58 |
| heavy pipe (sync=event) | 3 | 1 | default | 208 k | 96 | 96.0 | 0.0 | 0.3 | 4013 | 0.19 | 1.4 | 1.72 |
| heavy pipe | 3 | 1 | default | 208 k | 96 | 96.7 | 0.0 | 0.3 | 4022 | 0.20 | 1.4 | 1.66 |
| transfer pipe | 3 | 2 | default | 994 k | 77 | 0.9 | 15.2 | 0.0 | 3874 | 0.98 | 3.9 | 2.08 |
| transfer pipe | 3 | 1 | default | 853 k | 57 | 0.1 | 0.3 | 0.0 | 3766 | 0.99 | 2.3 | 2.62 |
| heavy pipe | 3 | 2 | default | 209 k | 97 | 96.4 | 0.0 | 0.4 | 3961 | 0.11 | 1.5 | 2.73 |
| heavy pipe | 1 | 1 | default | 167 k | 83 | 97.7 | 7.7 | 0.0 | 4033 | 0.16 | 1.2 | 2.39 |
| heavy pipe | 2 | 1 | default | 208 k | 96 | 97.3 | 0.0 | 0.0 | 4037 | 0.19 | 1.4 | 2.25 |
| compute raw | 1 | 1 | default | 6.13 M | 45 | – | – | – | – | 0.34 | 0.7 | 2.21 |
| compute raw | 2 | 1 | default | 14.73 M | 93 | – | – | – | – | 0.72 | 1.2 | 2.19 |
| fast pipe | 3 | 1 | native | 8.37 M | 50 | 14.0 | 12.3 | 0.3 | 256 | 0.97 | 4.5 | 2.64 |
| fast pipe | 3 | 1 | default | 7.15 M | 34 | 18.4 | 12.2 | 0.1 | 256 | 0.94 | 3.4 | 3.08 |
| fast pipe | 3 | 1 | native | 8.43 M | 49 | 15.0 | 13.1 | 0.4 | 256 | 0.97 | 4.5 | 3.15 |
| fast pipe | 3 | 1 | default | 8.39 M | 40 | 17.2 | 11.8 | 0.2 | 256 | 0.96 | 3.7 | 3.43 |
| transfer raw (memory=wc) | 3 | 1 | default | 61 k | 4 | – | – | – | – | 1.00 | 1.0 | 0.41 |
| transfer raw | 3 | 1 | default | 1.39 M | 80 | – | – | – | – | 1.00 | 1.0 | 0.59 |
| fast raw | 3 | 1 | default | 17.47 M | 78 | – | – | – | – | 1.00 | 1.1 | 0.80 |
| fast raw (spin=1) | 3 | 1 | spin | 17.54 M | 79 | – | – | – | – | 1.00 | 1.1 | 0.90 |
| compute raw | 1 | 1 | default | 6.68 M | 49 | – | – | – | – | 0.31 | 0.6 | 0.99 |
| compute raw (spin=1) | 1 | 1 | spin | 9.10 M | 68 | – | – | – | – | 1.00 | 1.3 | 0.99 |

### Vulkan, RTX 3080 Ti Laptop GPU

| Run | Slots | Devices | Wait | Units/s | GPU % | Every slot busy % | Nothing in flight % | Sending % | Mean batch | Device thread (cores) | Process (cores) | Load |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| compute-raw | 3 | 1 | default | 9.00 M | 99 | – | – | – | – | 0.29 | 1.2 | 1.24 |
| compute-pipe | 3 | 1 | default | 8.59 M | 95 | 45.9 | 1.0 | 0.2 | 4093 | 0.79 | 3.6 | 1.21 |
| heavy-raw | 3 | 1 | default | 101 k | 100 | – | – | – | – | 0.09 | 1.0 | 1.25 |
| heavy-pipe | 3 | 1 | default | 100 k | 100 | 98.0 | 0.0 | 0.3 | 3933 | 0.10 | 1.3 | 1.23 |
| transfer-raw | 3 | 1 | default | 1.52 M | 100 | – | – | – | – | 0.90 | 1.5 | 1.44 |
| transfer-pipe | 3 | 1 | default | 1.16 M | 79 | 0.5 | 0.2 | 0.0 | 4083 | 0.99 | 2.7 | 2.00 |
| fast-raw | 3 | 1 | default | 3.68 M | 37 | – | – | – | – | 0.31 | 0.4 | 2.16 |
| fast-raw-spin | 3 | 1 | spin | 9.28 M | 82 | – | – | – | – | 1.00 | 1.6 | 1.98 |
| fast-pipe | 3 | 1 | default | 5.27 M | 49 | 43.5 | 6.4 | 0.1 | 256 | 0.65 | 2.4 | 2.22 |
| heavy-pipe-slots1 | 1 | 1 | default | 93 k | 91 | 98.7 | 4.1 | 0.0 | 4027 | 0.10 | 0.9 | 2.45 |
| heavy-pipe-slots2 | 2 | 1 | default | 100 k | 100 | 99.0 | 0.0 | 0.0 | 3981 | 0.09 | 1.2 | 2.30 |
| heavy-pipe-slots6 | 6 | 1 | default | 98 k | 100 | 96.0 | 0.0 | 0.5 | 3883 | 0.11 | 1.4 | 2.18 |
| compute-pipe-slots1 | 1 | 1 | default | 4.87 M | 52 | 82.4 | 13.9 | 0.1 | 4094 | 0.43 | 2.0 | 2.08 |
| compute-pipe-slots2 | 2 | 1 | default | 7.69 M | 84 | 53.6 | 3.7 | 0.2 | 4094 | 0.73 | 3.2 | 1.99 |
| compute-pipe-slots6 | 6 | 1 | default | 8.69 M | 99 | 51.1 | 0.1 | 0.2 | 4090 | 0.86 | 4.1 | 2.30 |
| transfer-pipe-devices2 | 3 | 2 | default | 1.25 M | 92 | 5.6 | 6.0 | 0.0 | 3912 | 0.98 | 4.8 | 2.71 |
| heavy-pipe-devices2 | 3 | 2 | default | 98 k | 100 | 97.5 | 0.0 | 0.0 | 3864 | 0.06 | 1.4 | 2.97 |
| heavy-pipe-native | 3 | 1 | native | 98 k | 100 | 97.8 | 0.0 | 0.2 | 3930 | 0.10 | 1.3 | 2.90 |
| fast-pipe-native | 3 | 1 | native | 7.71 M | 68 | 12.8 | 4.5 | 0.1 | 256 | 0.95 | 3.8 | 2.54 |
| compute-pipe-native | 3 | 1 | native | 8.59 M | 97 | 52.3 | 0.2 | 0.2 | 4092 | 0.82 | 4.0 | 2.76 |
| heavy-pipe-tune | 3 | 1 | default | 98 k | 100 | 98.8 | 0.0 | 0.0 | 3853 | 0.10 | 1.1 | 2.70 |
| fast-pipe-default | 3 | 1 | default | 6.04 M | 56 | 28.8 | 6.9 | 0.1 | 256 | 0.79 | 2.9 | 2.62 |
| fast-pipe-native | 3 | 1 | native | 7.74 M | 70 | 10.2 | 2.6 | 0.2 | 256 | 0.96 | 4.2 | 2.54 |
| fast-pipe-default | 3 | 1 | default | 6.08 M | 57 | 27.1 | 7.5 | 0.1 | 256 | 0.80 | 3.0 | 3.16 |
| fast-pipe-native | 3 | 1 | native | 7.34 M | 64 | 15.9 | 6.2 | 0.2 | 256 | 0.95 | 3.8 | 3.31 |
| fast-pipe-default | 3 | 1 | default | 6.33 M | 59 | 29.9 | 5.9 | 0.1 | 256 | 0.80 | 3.1 | 3.33 |
| fast-pipe-native | 3 | 1 | native | 7.66 M | 66 | 14.9 | 4.6 | 0.1 | 256 | 0.95 | 3.8 | 3.50 |
| compute-pipe-default | 3 | 1 | default | 7.92 M | 87 | 36.8 | 3.0 | 0.2 | 4094 | 0.80 | 3.4 | 3.54 |
| compute-pipe-native | 3 | 1 | native | 8.22 M | 92 | 47.2 | 1.4 | 0.2 | 4088 | 0.81 | 3.6 | 3.76 |
| compute-pipe-default | 3 | 1 | default | 8.32 M | 93 | 44.9 | 1.2 | 0.2 | 4090 | 0.83 | 3.9 | 3.56 |
| compute-pipe-native | 3 | 1 | native | 8.38 M | 96 | 46.4 | 0.7 | 0.2 | 4094 | 0.83 | 4.0 | 3.68 |
| fast-raw-native | 3 | 1 | native | 9.18 M | 82 | – | – | – | – | 0.60 | 1.2 | 3.67 |
| compute-pipe-devices2 | 3 | 2 | default | 8.23 M | 92 | 31.1 | 4.1 | 0.1 | 4090 | 0.72 | 4.7 | 3.32 |
| compute-pipe-devices1 | 3 | 1 | default | 8.53 M | 98 | 49.3 | 0.3 | 0.2 | 4092 | 0.85 | 4.2 | 3.46 |
| compute-pipe-devices2 | 3 | 2 | default | 8.09 M | 91 | 29.5 | 4.2 | 0.1 | 4086 | 0.73 | 4.7 | 3.56 |
| heavy-raw-direct (buffers=direct) | 3 | 1 | default | 102 k | 97 | – | – | – | – | 0.08 | 1.1 | 4.01 |
| heavy-pipe-direct (buffers=direct) | 3 | 1 | default | 101 k | 100 | 97.7 | 0.0 | 0.2 | 3950 | 0.09 | 1.4 | 3.93 |
| compute-raw-direct (buffers=direct) | 3 | 1 | default | 11.91 M | 99 | – | – | – | – | 0.37 | 1.4 | 3.79 |
| transfer-pipe-direct (buffers=direct) | 3 | 1 | default | 1.12 M | 46 | 0.0 | 22.8 | 0.0 | 4002 | 0.99 | 2.9 | 3.44 |

### Vulkan, RTX 4080 SUPER (shared machine)

| Run | Slots | Devices | Wait | Units/s | GPU % | Every slot busy % | Nothing in flight % | Sending % | Mean batch | Device thread (cores) | Process (cores) | Load |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| compute-raw | 3 | 1 | default | 11.64 M | 64 | – | – | – | – | 0.40 | 0.8 | 24.49 |
| compute-pipe | 3 | 1 | default | 5.70 M | 33 | 19.6 | 9.6 | 12.0 | 3999 | 0.57 | 2.1 | 26.03 |
| heavy-raw | 3 | 1 | default | 874 k | 100 | – | – | – | – | 0.29 | 0.9 | 28.49 |
| heavy-pipe | 3 | 1 | default | 859 k | 100 | 83.4 | 0.2 | 0.3 | 8118 | 0.46 | 2.4 | 29.57 |
| transfer-raw | 3 | 1 | default | 1.56 M | 49 | – | – | – | – | 0.99 | 1.0 | 28.67 |
| transfer-pipe | 3 | 1 | default | 981 k | 34 | 0.4 | 21.6 | 0.1 | 3753 | 0.87 | 2.9 | 30.19 |
| fast-raw | 3 | 1 | default | 2.95 M | 23 | – | – | – | – | 0.28 | 0.4 | 29.01 |
| fast-raw-spin | 3 | 1 | spin | 10.37 M | 61 | – | – | – | – | 0.91 | 1.2 | 29.65 |
| fast-pipe | 3 | 1 | default | 3.66 M | 25 | 16.5 | 10.9 | 25.4 | 255 | 0.52 | 1.5 | 30.78 |
| heavy-pipe-slots1 | 1 | 1 | default | 526 k | 58 | 93.6 | 22.3 | 0.3 | 8115 | 0.31 | 1.2 | 32.42 |
| heavy-pipe-slots2 | 2 | 1 | default | 832 k | 95 | 84.8 | 1.3 | 0.2 | 8165 | 0.50 | 2.1 | 30.38 |
| heavy-pipe-slots6 | 6 | 1 | default | 866 k | 100 | 83.2 | 0.1 | 0.2 | 8152 | 0.50 | 2.5 | 29.36 |
| compute-pipe-slots1 | 1 | 1 | default | 4.23 M | 28 | 76.2 | 16.8 | 4.3 | 4088 | 0.45 | 1.6 | 25.56 |
| compute-pipe-slots2 | 2 | 1 | default | 7.77 M | 40 | 42.9 | 11.2 | 5.0 | 4041 | 0.68 | 2.7 | 24.07 |
| compute-pipe-slots6 | 6 | 1 | default | 5.94 M | 36 | 1.2 | 10.3 | 14.6 | 3907 | 0.58 | 2.2 | 24.02 |
| transfer-pipe-devices2 | 3 | 2 | default | 1.20 M | 43 | 0.5 | 20.1 | 0.1 | 4079 | 0.84 | 4.4 | 23.98 |
| heavy-pipe-devices2 | 3 | 2 | default | 861 k | 100 | 87.6 | 1.0 | 0.3 | 8051 | 0.28 | 2.6 | 23.85 |
| heavy-pipe-prep32-cap0, prep 32 | 3 | 1 | default | 769 k | 88 | 61.0 | 2.6 | 0.6 | 4933 | 0.35 | 22.8 | 25.06 |
| heavy-pipe-prep32-cap31, prep 32, cap 31 | 3 | 1 | default | 341 k | 39 | 28.2 | 14.5 | 3.9 | 783 | 0.17 | 11.3 | 29.94 |
| heavy-pipe-prep32-cap30, prep 32, cap 30 | 3 | 1 | default | 704 k | 79 | 61.3 | 5.0 | 3.9 | 3897 | 0.30 | 20.9 | 34.02 |
| heavy-pipe-prep32-cap30, prep 32, cap 30 | 3 | 1 | default | 803 k | 91 | 62.4 | 2.3 | 2.5 | 6101 | 0.40 | 23.5 | 35.32 |
| heavy-pipe-prep32-cap31, prep 32, cap 31 | 3 | 1 | default | 778 k | 89 | 60.5 | 3.1 | 1.9 | 5927 | 0.40 | 22.9 | 35.37 |
| heavy-pipe-prep32-cap0, prep 32 | 3 | 1 | default | 797 k | 92 | 63.7 | 2.8 | 0.4 | 6400 | 0.38 | 23.4 | 35.48 |
| heavy-pipe-native | 3 | 1 | native | 856 k | 94 | 81.6 | 0.3 | 0.2 | 8129 | 0.45 | 2.3 | 39.33 |
| fast-pipe-native | 3 | 1 | native | 1.85 M | 12 | 20.9 | 15.0 | 26.9 | 253 | 0.38 | 0.9 | 36.83 |
| compute-pipe-native | 3 | 1 | native | 3.64 M | 27 | 14.7 | 15.6 | 5.9 | 3907 | 0.59 | 1.6 | 36.81 |
| heavy-pipe-tune | 3 | 1 | default | 806 k | 94 | 69.9 | 1.4 | 0.3 | 8180 | 0.52 | 2.0 | 46.35 |

### OpenGL, RTX 4080 SUPER (shared machine, load 22 to 33) and an integrated AMD GPU under Mesa

The machine was busy throughout, so the rows whose limit is the device thread (compute, transfer, fast) read well under what the card can do; the heavy rows, where the GPU is the limit, are not affected. `card=AMD` rows ran on the integrated GPU, whose utilisation is not read. `buffers=` and `flush=` are the OpenGL crate's own switches.

| Run | Slots | Devices | Wait | Units/s | GPU % | Every slot busy % | Nothing in flight % | Sending % | Mean batch | Device thread (cores) | Process (cores) | Load |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| compute raw | 3 | 1 | default | 19.72 M | 73 | – | – | – | – | 0.68 | 1.2 | 26.34 |
| compute pipe | 3 | 1 | default | 6.52 M | 26 | 10.7 | 10.5 | 11.7 | 4000 | 0.65 | 2.7 | 25.06 |
| heavy raw | 3 | 1 | default | 254 k | 100 | – | – | – | – | 0.20 | 1.1 | 24.66 |
| heavy pipe | 3 | 1 | default | 252 k | 100 | 96.1 | 0.1 | 0.0 | 4072 | 0.25 | 1.8 | 23.63 |
| transfer raw | 3 | 1 | default | 1.42 M | 41 | – | – | – | – | 0.98 | 1.0 | 25.80 |
| transfer pipe | 3 | 1 | default | 772 k | 26 | 0.6 | 21.9 | 0.1 | 4072 | 0.86 | 2.5 | 25.18 |
| fast raw | 3 | 1 | default | 10.29 M | 46 | – | – | – | – | 0.75 | 0.9 | 27.49 |
| fast pipe | 3 | 1 | default | 2.67 M | 20 | 10.5 | 8.3 | 28.6 | 252 | 0.46 | 1.6 | 27.51 |
| fast raw (spin=1) | 3 | 1 | spin | 12.78 M | 57 | – | – | – | – | 0.86 | 1.1 | 27.07 |
| heavy pipe | 3 | 1 | native | 252 k | 99 | 96.2 | 0.1 | 0.1 | 4085 | 0.89 | 2.4 | 28.18 |
| heavy pipe | 3 | 1 | default | 252 k | 100 | 95.8 | 0.1 | 0.1 | 4036 | 0.25 | 1.8 | 29.58 |
| fast pipe | 3 | 1 | native | 3.25 M | 18 | 8.1 | 9.2 | 27.6 | 253 | 0.53 | 1.8 | 31.61 |
| fast pipe | 3 | 1 | default | 2.15 M | 16 | 14.1 | 6.9 | 29.0 | 240 | 0.40 | 1.3 | 29.59 |
| fast pipe | 3 | 1 | native | 2.61 M | 16 | 15.0 | 7.6 | 28.0 | 250 | 0.46 | 1.5 | 30.70 |
| fast pipe | 3 | 1 | default | 2.78 M | 21 | 18.6 | 7.1 | 26.7 | 250 | 0.43 | 1.5 | 32.72 |
| compute raw (flush=none) | 3 | 1 | default | 19.21 M | 72 | – | – | – | – | 0.68 | 1.2 | 30.61 |
| compute raw | 3 | 1 | default | 20.01 M | 76 | – | – | – | – | 0.71 | 1.2 | 28.75 |
| transfer raw (buffers=subdata) | 3 | 1 | default | 587 k | 23 | – | – | – | – | 0.99 | 1.0 | 27.89 |
| transfer raw (buffers=staged) | 3 | 1 | default | 1.61 M | 57 | – | – | – | – | 0.99 | 1.0 | 28.81 |
| transfer raw | 3 | 1 | default | 1.21 M | 35 | – | – | – | – | 0.98 | 1.0 | 27.15 |
| heavy pipe (buffers=subdata) | 3 | 1 | default | 188 k | 82 | 73.8 | 6.4 | 0.1 | 4073 | 0.71 | 1.9 | 26.49 |
| heavy pipe | 1 | 1 | default | 194 k | 76 | 97.8 | 11.6 | 0.0 | 4050 | 0.19 | 1.4 | 28.75 |
| heavy pipe | 2 | 1 | default | 250 k | 100 | 96.1 | 0.1 | 0.0 | 4041 | 0.24 | 1.8 | 27.33 |
| transfer pipe | 3 | 2 | default | 983 k | 36 | 0.0 | 22.3 | 0.0 | 3968 | 0.90 | 4.3 | 29.54 |
| transfer pipe | 3 | 1 | default | 780 k | 26 | 0.2 | 21.0 | 0.1 | 3900 | 0.86 | 2.5 | 27.85 |
| heavy pipe | 3 | 2 | default | 235 k | 100 | 95.7 | 0.2 | 0.3 | 3976 | 0.14 | 1.8 | 26.41 |
| heavy pipe | 3 | 1 | default | 252 k | 100 | 96.5 | 0.1 | 0.3 | 4034 | 0.25 | 1.8 | 25.59 |
| default job raw (card=AMD) | 3 | 1 | default | 1.18 M | – | – | – | – | – | 0.27 | 0.3 | 24.99 |
| default job raw (card=AMD flush=none) | 3 | 1 | default | 841 k | – | – | – | – | – | 0.16 | 0.2 | 24.00 |
| default job raw (card=AMD) | 3 | 1 | default | 1.18 M | – | – | – | – | – | 0.26 | 0.3 | 22.92 |
| default job raw (card=AMD flush=none) | 3 | 1 | default | 837 k | – | – | – | – | – | 0.16 | 0.2 | 22.61 |
| default job pipe (card=AMD) | 3 | 1 | native | 1.12 M | – | 70.4 | 1.8 | 0.1 | 4088 | 0.52 | 1.4 | 21.75 |
| default job pipe (card=AMD) | 3 | 1 | default | 1.12 M | – | 72.6 | 1.1 | 0.1 | 4087 | 0.51 | 1.3 | 22.68 |
