# Writing a device node for a GPU

A device node runs a GPU (or any device you give work to and check on later) as one stage of a Pipefitter pipeline. This guide is for whoever writes the `Device` implementation, a person or a model. Read the first six sections for any GPU; then the section for your API.

1. [When to use a device node](#when-to-use-a-device-node)
2. [The contract](#the-contract): what Pipefitter calls and what each call may do
3. [Six questions that map any GPU API onto it](#six-questions-for-any-gpu-api)
4. [Keeping the GPU loaded](#keeping-the-gpu-loaded)
5. [How to see whether it worked](#how-to-see-whether-it-worked)
6. [Not starving the rest of the program](#not-starving-the-rest-of-the-program)
7. [Failures, hangs and other risks](#failures-hangs-and-other-risks)
8. One section per API: [CUDA](#cuda) · [OpenCL](#opencl) · [Vulkan](#vulkan) · [Metal](#metal) · [wgpu (WebGPU)](#wgpu-webgpu) · [OpenGL](#opengl) · [WebGL and the browser](#webgl-and-the-browser) · [other APIs](#other-apis)
9. [Checking your device node](#checking-your-device-node)
10. Reference: [how the loop works](#reference-how-the-loop-works) · [settings](#reference-settings) · [tuning at run time](#reference-tuning-at-run-time) · [the statistics](#reference-the-statistics)

Pipefitter has no GPU dependency. The device code lives in your crate, and Pipefitter only calls it. The API reference is the `pipefitter::device` module documentation. Working code to copy:

| Code | What it is |
|---|---|
| [`examples/device_node.rs`](../examples/device_node.rs) | A complete device node on a simulated accelerator. Runs anywhere. |
| [`tools/gpu-devices/cuda`](../tools/gpu-devices/cuda), [`opencl`](../tools/gpu-devices/opencl), [`vulkan`](../tools/gpu-devices/vulkan), [`metal`](../tools/gpu-devices/metal), [`opengl`](../tools/gpu-devices/opengl), [`wgpu`](../tools/gpu-devices/wgpu) | Device nodes on real GPUs, one crate per API, all running the same job through the same harness |
| [`tools/gpu-bench`](../tools/gpu-bench) | An older CUDA device node with jobs that test the tuner. Copy its jobs, not its memory handling: it uses the wrapper's write-combined pinned memory and compiles for one card's architecture (see [CUDA](#cuda)). |

**What was measured, and on what.** Every number in this guide comes from a run on real hardware unless it says *simulated*. A statement marked *not run* is believed and untested.

| API | Hardware | State |
|---|---|---|
| CUDA | NVIDIA RTX 3080 Ti Laptop GPU, 20 processor cores; an older node on the RTX 4080 SUPER (`tools/gpu-bench`) | Ran |
| OpenCL | NVIDIA RTX 3080 Ti Laptop GPU, 20 processor cores | Ran |
| Vulkan | NVIDIA RTX 4080 SUPER, 32 cores, with other work on the machine; the RTX 3080 Ti Laptop GPU; also correct on a discrete and an integrated AMD GPU (untimed) | Ran |
| Metal | Apple M4, 10 cores | Ran |
| OpenGL (EGL, no window) | NVIDIA RTX 4080 SUPER with other work on the machine; an integrated AMD GPU under Mesa | Ran |
| wgpu | Apple M4 (Metal backend), beside the native Metal node | Ran |

The measurements are in [`tools/gpu-devices/RESULTS.md`](../tools/gpu-devices/RESULTS.md). They are from one driver each. Where a rule comes from an API's specification and the driver tested did not need it, the text says so.

## When to use a device node

| Your device call | Use |
|---|---|
| Blocks until the work is done, and you want one call at a time per thread | A plain node with a few workers. Flow scaling charges it only the processor time it uses. |
| Returns at once and finishes later (a GPU queue, a stream, a command buffer) | A device node (`pipefitter::device::spawn`, feature `device`). |
| Has its own event loop or async runtime that must own the thread | An external node (`add_external_node`), with your loop calling `recv` and `send`. |

A device node gives you, without writing the loop: batching to a capacity, several submissions in flight at once, staging so a free slot is refilled at once, shutdown that waits for work in flight, a deadline for stuck work, and handing a failed device's work to the others.

## The contract

One thread per device (`pipe-device-0`, `pipe-device-1`, ...) runs a loop. Your factory runs on that thread, and the device and its slots are made, used and dropped there, so they need not be `Send`. That suits GPU APIs whose contexts belong to a thread.

| Call | When the loop calls it | What it must do | What it must not do |
|---|---|---|---|
| factory | Once, on the device thread | Open what this thread needs: context, queue, compiled kernel | Return before the device is usable. No device of the node starts until every factory has returned. |
| `slots()` | Once | Make every reusable thing one submission needs (buffers, command buffer, event or fence). How many you return is how many submissions stay in flight. | Size them for less than `capacity`: slots are never resized. |
| `capacity()` | Once | The most units (or weight) in one submission | Change later |
| `unpack(item, units)` | For every input, on any device's thread | Turn one input into units | Use `self` (it has none), or make units that only mean something on one device |
| `submit(slot, units)` | A slot is free and units are waiting | Copy the units into the slot and queue the upload, the kernel and the download. Then make sure the work has been handed to the device (the flush, below). | Wait for the work. Keep a pointer into `units`. |
| `poll(slot)` | Often | Say whether the slot's work has finished. True for a slot with nothing in flight. | Block |
| `wait(slot, timeout)` | Every slot is busy, or on the way out | Block until the slot's work has finished or the timeout passes | Block for longer than `timeout`, or spin a core |
| `collect(slot, units, out)` | `poll` or `wait` said finished | Read the results and push outputs | Wait on anything except the device |

Rules that follow from how the loop works:

- **`submit` returns at once.** While `submit` runs, nothing else happens on this device: no slot is collected and none is refilled. A `submit` that waits for the work turns several slots into one.
- **A slot owns its host memory.** `units` may be moved after `submit` returns, and an asynchronous upload reads its source later. Copy into memory the slot owns, and upload from there.
- **A slot knows whether it has work in flight.** Keep a flag (or an `Option`) in the slot, set after the submit call succeeded and cleared in `collect`. The API's own object often cannot say: a Vulkan fence that was reset before a submit that failed never signals, and `poll` must be true for a slot with nothing in flight or shutdown waits for it.
- **Outputs are sent only if `collect` returns `Ok`.** That is what makes a retried unit come out exactly once.
- **Push one output per submission**, not one per unit, when the next stage can take a batch. Each output is a send on the link. (*Simulated:* one output per unit kept every slot busy only 89 % of the time, against 99 % with one per submission, and at 89 % the tuner never measures.)
- **Results come out per unit, not per input.** One input's units can be split across submissions and devices. Carry an id in each unit.
- **Slots are dropped before the device**, both on the device thread. A slot that needs the device to free itself can hold a shared pointer to it (`Rc`), as the Vulkan and OpenCL crates do.

## Six questions for any GPU API

Answer these and the `Device` implementation follows.

| Question | It decides |
|---|---|
| 1. What does one submission in flight need that no other may touch? | The `Slot` type |
| 2. Which calls queue work without waiting for it, and does the API hold queued work back until a flush? | `submit` |
| 3. Which call says "finished?" without blocking? | `poll` |
| 4. Is there a wait that takes a timeout, and does it sleep or spin? | Whether to override `wait` |
| 5. Which objects belong to one thread, or need a lock when shared? And which must outlive every thread that used them? | What the factory makes, what is made before `spawn`, and what two device threads can share |
| 6. How does the API report a failed or lost device? | What `submit`, `poll` and `collect` return as `Err` |

The answers for each API, in short (the sections below give the detail):

| API | Slot | Queue the work | Hand it over (flush) | `poll` | Timed wait | Thread rule |
|---|---|---|---|---|---|---|
| CUDA | A stream, an event, pinned host buffers, device buffers | `cuMemcpyHtoDAsync`, `cuLaunchKernel`, `cuMemcpyDtoHAsync` on the stream, then `cuEventRecord` | Not needed | `cuEventQuery` | None (`cuEventSynchronize` has no timeout): keep the default | The context is made current on the device thread |
| OpenCL | A command queue, a kernel object, pinned host buffers, `cl_mem` buffers, the last event | Non-blocking `clEnqueueWriteBuffer`, `clEnqueueNDRangeKernel`, non-blocking `clEnqueueReadBuffer` | `clFlush` (the specification allows a driver to hold work until then) | `clGetEventInfo(CL_EVENT_COMMAND_EXECUTION_STATUS)` | None (`clWaitForEvents` has no timeout, and spins on NVIDIA): keep the default | Objects are thread-safe, but a kernel object's arguments are shared state |
| Vulkan | A command buffer, a fence, a descriptor set, mapped host-visible buffers, device-local buffers | Record the command buffer | `vkQueueSubmit` with the fence | `vkGetFenceStatus` | `vkWaitForFences` takes a timeout and sleeps: override `wait` | One logical device for the process, made before `spawn` and destroyed after the join. A pool per thread, and a lock around `vkQueueSubmit`. |
| Metal | Input and output `MTLBuffer`s; the command buffer of the submission in flight | A new command buffer with a compute encoder | **`commit`** (nothing runs without it) | `MTLCommandBuffer.status` | None (`waitUntilCompleted` has no timeout): the default, or one built on `addCompletedHandler` for very short kernels | Objects are thread-safe; `submit` needs an autorelease pool |
| wgpu | Input, output and read-back buffers, a bind group, a "mapped" flag, the submission index | `queue.write_buffer_with`, an encoder with a compute pass and a copy | `queue.submit`, then `map_async` on the read-back buffer | `device.poll(PollType::Poll)`, then read the flag | `device.poll(PollType::Wait { .. })`: it slept on Metal, override `wait` | `Device` and `Queue` are `Send + Sync` and can be shared |
| OpenGL | Input and output buffer objects (persistently mapped), a sync object | Bind the slot's buffers, `glDispatchCompute`, `glMemoryBarrier`, `glFenceSync` | `glFlush` (for the rate: 29 % on Mesa, nothing on NVIDIA) | `glClientWaitSync` with a zero timeout | `glClientWaitSync` takes a timeout, but spun on NVIDIA's driver: measure before overriding | A context is current on one thread; the EGL display is the process's |

## Keeping the GPU loaded

A GPU is loaded when it always has the next submission queued before it finishes the current one. Pipefitter's loop does that if the device code lets it, and if the host side can keep up. On the cards measured, a job whose kernel lasts milliseconds ran through the pipeline at 98 to 100 % of what a bare loop over the same device code reached, with the GPU at 99 to 100 %. Jobs with short kernels or large copies did not, and the reason was always on the host: see rules 6 and 7.

1. **Return two or three slots, never one.** With one slot the GPU is idle from the moment its work finishes until the loop has collected it, packed the next batch and submitted it. What that costs is the host's turnaround as a share of the kernel's time. Measured on GPU-limited jobs, one slot against two: 93 k against 100 k units a second with 40 ms kernels (Vulkan, RTX 3080 Ti Laptop), 176 k against 214 k with 19 ms kernels (OpenCL, same card, GPU at 85 % against 97 %), 707 k against 824 k with 5 ms kernels (Metal), 526 k against 832 k with 9 ms kernels and larger copies (Vulkan, RTX 4080 SUPER, GPU at 58 % against 95 %). A third slot added nothing to those jobs, and 10 to 20 % where a kernel lasted under a millisecond. Six added nothing to a GPU-limited job, and each slot costs host and card memory. Start with three, and measure.
2. **Never wait in `submit`.** No synchronous copy, no "finish", no "synchronize", no blocking map. Each API section lists the calls to avoid.
3. **Hand the work over.** In Metal nothing runs before `commit`: a submission that is never committed never finishes and never reports an error. In wgpu work that is never given to `queue.submit` is worse: its mapping completes anyway and `collect` reads stale results. OpenCL and OpenGL allow a driver to hold queued commands until a flush (`clFlush`, `glFlush`). NVIDIA's OpenCL started the work without one, but the call costs about a microsecond: keep it. Under OpenGL the flush changed nothing on NVIDIA's driver and was worth 29 % on Mesa's.
4. **Keep `poll` cheap.** It is called for every busy slot each time the loop comes round.
5. **Choose `wait` by how long a kernel lasts.** The default polls and sleeps 100 µs in turn (the sleep ran nearer 250 µs in practice). For kernels of a millisecond or more it costs nothing: rates with the default and with the API's own wait were the same on every card, and the polling took about a tenth of a core. For kernels shorter than the sleep, the sleep is the limit: a bare loop that never slept ran up to 3.5 times as fast, at a whole core (and no faster where three slots already kept the loop from ever waiting: CUDA, 17.5 million either way). A wait that the driver ends the moment the work finishes can win most of that back without the core: 21 to 27 % more through the pipeline with Vulkan's `vkWaitForFences`, and 45 % more on Metal with a wait built from `addCompletedHandler`. A built one can also lose: on NVIDIA's OpenCL the wait built from `clSetEventCallback` made the short jobs a quarter to two thirds *slower*. An API's own wait need not sleep either: `glClientWaitSync` spun a whole core on NVIDIA's driver and slept on Mesa's, and CUDA's `cuEventSynchronize` spins unless the event was created to block. So: override `wait` when the API has a wait with a timeout and you have seen it sleep on your driver (Vulkan's did, and wgpu's on Metal); build one only for kernels under about a quarter of a millisecond; and measure it against the default both ways. Better still, make batches large enough that a kernel lasts a millisecond. Never sleep until the expected finish time instead (*simulated:* that woke late with every slot finished and cost 28 %).
6. **Do as little as possible on the device thread.** One thread runs `unpack`, `submit`, `collect` and the freeing of collected units, one after another. Whatever they do on the host is serial, and it is the first thing to become the limit when kernels are short. Copy bytes there and nothing else:
   - Parsing, packing into the layout the kernel reads, and decoding results belong in the CPU nodes before and after, which Pipefitter scales across cores.
   - In `collect`, take a reusable buffer with `out.acquire()` (the stage is added with `add_external_node_with_reusable_output`), read the results into it and push it. A `Vec` made for every unit in `collect` took 681 µs for 4,096 units on the device thread, eight times what `submit` took.
   - Count the cost per unit. On the RTX 3080 Ti a job of 4,096 small units a submission ran at 22 million units a second in a bare loop and 8 to 10 million through the pipeline, with the device thread at 0.9 of a core and the GPU at 37 to 52 %. At those rates the device thread has about 100 ns for each unit. Make a unit larger (a block of records, not one record) when records are that small.
7. **Copies are host work too.** A submission that moves 16 MiB each way spends 2 to 3.5 ms of the device thread in `submit` and `collect`, and for such a job the device thread was the limit on all three cards, at 0.9 to 1.0 of a core, with the GPU under 70 %. Two things help: pinned or host-cached transfer memory (each API section says how; the wrong memory type made a download 33 times slower on Vulkan), and a second device thread for the same GPU, which raised that job 8 to 23 %.
8. **Size the stage after the device for the GPU, not for a core.** A GPU can do the work of hundreds of cores. A CPU stage that does even a few percent of the kernel's work per unit cannot keep up, the device node blocks sending, and the GPU idles. In the first version of the harness a checking stage that repeated 1/32 of the kernel's work needed 23 workers and held an RTX 4080 SUPER at 24 %. Look at `send_micros`.
9. **Let the fill rule size the batches.** Whenever a slot is free and units are waiting, the loop submits up to `capacity` of them. Under load batches are full; under light load they are small and go at once. Set `capacity` to the largest batch your buffers allow and do not wait for full batches yourself. `linger` exists for input that trickles in when a launch is costly.
10. **Keep staging on.** While every slot is busy the loop unpacks ahead into a queue shared by the node's devices (`stage`, by default one capacity), so a slot that frees is refilled at once and in full even when the link in front holds little.
11. **Feed it.** The stage in front must make units at least as fast as the device takes them. If it does not, the device's `fill` shows small batches and `idle_micros` grows: give that stage more workers or make it cheaper.

## How to see whether it worked

Read the device's `stats()` together, never one counter alone, with two things Pipefitter does not give you: the GPU's own utilisation (`nvidia-smi`, `intel_gpu_top`, `radeontop`; on macOS Activity Monitor's GPU history, since the figure `ioreg` gives read 0 % for whole runs of bursty work) and the device thread's processor time (`top -H`, or a clock around your calls as the harness in `tools/gpu-devices` does).

Ask in this order:

1. **Is the GPU at 90 % or more, with batches full?** Then the device is the limit, and the GPU is loaded. Stop.
2. **Is `send_micros` a large share of the run (20 % or more)?** The stage after the device is the limit (rule 8).
3. **Is the device thread near a whole core?** It is the limit (rules 6 and 7). Batches are still full, but the slots are mostly not all busy, because the thread cannot refill them as fast as the GPU empties them.
4. **Are batches small, or is `idle_micros` large with the device thread doing little?** Supply is the limit (rule 11).
5. **Is "every slot busy" high and the GPU still well under 90 %?** Too few slots (rule 1): busy time counts a slot whose work has finished and is waiting to be collected.

What those cases read in the measured runs (shares of the run's time; these are examples, not thresholds):

| Case | Batches | Every slot busy | Nothing in flight | Sending | Device thread, of a core | GPU |
|---|---|---|---|---|---|---|
| The device is the limit, kernels of 5 to 40 ms | Full | 83 to 98 % | 0 | Under 1 % | 0.1 to 0.5 | 94 to 100 % |
| The device is the limit, kernels of 0.4 ms | Full | 37 to 47 % | 1 to 3 % | Under 1 % | 0.8 | 87 to 93 % |
| One slot | Full | 94 to 99 % | 4 to 22 % | Under 1 % | 0.1 to 0.3 | 58 to 88 % |
| The device thread is the limit (16 MiB copies each way, or very short kernels) | Full | 0 to 30 % | 0 to 30 % | Under 1 % | 0.87 to 0.99 | 34 to 78 % |
| `submit` waits for the work (CUDA from pageable memory) | Full | 0 % | 80 to 94 % | Under 1 % | 0.99 | 41 to 81 % |
| The default wait's sleep is the limit (kernels far under 100 µs, wgpu on Metal) | Full | 78 % | 7 % | Under 1 % | 0.35 | 57 % |
| The stage after the device is the limit | Full or nearly | Falling | Small | 19 to 45 % | Low | Low |
| Supply is the limit | Partly full | Falling | Growing | Small | Low | Low |

Three things about `busy_micros` ("every slot busy") follow from the table:

- **It is high with one slot whatever the GPU is doing**, so it does not show that the device is the limit.
- **It is low on a loaded GPU when kernels are short**: with three slots and kernels under a millisecond the loop is always collecting one of them. "Nothing in flight" near zero is the better sign that the GPU always has work.
- **It is added when a slot is collected**, so a device whose work never finishes reads 0 % busy.
- **It runs ahead of the device when supply is the limit.** On a simulated accelerator that counted its own working time, with CPU stages that could not keep up, "every slot busy" read 59 to 84 % while the accelerators worked 37 to 64 % of their slot-time (*a trial agent's run, simulated*). Partly full batches and a process at the machine's core count are the signs of that case, not the busy share.

The tuner (if on) measures only in windows where every slot was busy 95 % of the time. It therefore holds without probing in every case but the first, and sometimes in the first: one loaded run read 83 % busy with the GPU at 100 %. Nothing in the statistics says that this is why.

## Not starving the rest of the program

A pipeline with a GPU stage also has CPU stages, and the program around it has other work.

**Do not hold cores back for the device threads.** A device thread with the default `wait` used 0.1 to 0.6 of a core when the GPU was the limit (most of it copying), and the operating system gave it that whatever the CPU stages were doing. Capping the workers (`PipefitterConfig::global_worker_cap`) to leave cores free did not raise the rate beyond run-to-run noise in any run on three machines, and where the CPU stages were the limit it lowered it by what the removed workers would have done: 489 k units a second with no cap on 10 cores, 433 k with a cap of 9, 399 k with a cap of 8. Under a cap, flow scaling also gave the stage in front nearly all the workers, and the device node spent up to 45 % of its time blocked sending to the stage behind it. Leave the cap alone.

**What does take processor time beside the workers:**

| What | How much (measured) | What to do |
|---|---|---|
| A device thread, default `wait`, kernels of a millisecond or more | 0.1 to 0.6 of a core: about 0.1 for the polling, the rest its copies | Nothing |
| A device thread that is the limit (short kernels, large copies) | A whole core | Rules 6 and 7 above |
| A blocking wait that spins (`clWaitForEvents` on NVIDIA) | A whole core, for the same rate | Do not use it as `wait` |
| The driver's own threads | 0.3 to 0.5 of a core in the Vulkan runs. A whole core more for OpenCL uploads from pageable memory, and for delivering OpenCL event callbacks. | Use pinned memory; keep the default `wait` on OpenCL |

Neither Pipefitter nor its scaler counts any of these. The telemetry's processor figures are the workers' only.

**Memory the device node holds is outside every budget.** A link's charge ends when the device node receives the item. After that the node holds, per device: one batch being gathered, one input's leftover units, `slots × capacity` units in flight (once as units and once as their copy in the slot), and the outputs between `collect` and the send. One more capacity of units is staged in the queue the devices share. Work this out from your unit size and leave that much room beside the budgets. Charge the link into the device node and the link out of it to two **separate** budgets: with one budget on both sides, a fast producer fills it with inputs, the device node cannot send its outputs, and the run ends in `BudgetDeadlock`.

**GPU memory and pinned memory are not counted at all.** Nothing in Pipefitter reads the card. `devices × slots × capacity × (bytes in + bytes out per unit)` is allocated in `slots()` and must fit the card beside whatever else uses it. Transfer buffers come on top: with OpenCL's pinned buffers the card's memory in use was twice that product (64 MiB a slot for 16 MiB each way), because the driver counts them as card memory. Page-locked host memory cannot be swapped, and is taken from the operating system for the life of the slots.

**Other users of the GPU.** A desktop's compositor and other programs use the same card. A device node shares it with them like any other program; the tuner notices the change as drift and holds.

## Failures, hangs and other risks

Read this before relying on a device node in a long run.

- **A kernel that never finishes holds the device for ever** unless `submit_deadline` is set. With a deadline, a slot that stays the oldest in flight for longer is a device failure, and `join` returns `PipefitterError::NodeStuck`. Set it always. A Metal submission that was never committed ended this way after the deadline; without one the run would never end.
- **Nothing ends a device thread that is stuck inside a driver call.** The deadline, `abort()` and shutdown are all checked by the loop between calls. If `submit`, `poll`, `wait`, `collect` or the device's `Drop` never returns, the thread never returns, and `join` waits for it. A run with two Vulkan devices hung for ten minutes this way, inside `vkDestroyDevice`, with a 30 s deadline set. For a long-running service, watch the device's `stats()` from another thread and end the process if `completed` stops moving.
- **Destroy shared driver objects after the device threads have ended.** That hang was two threads each destroying their own Vulkan logical device as they finished. Make what the threads share before `spawn`, give each factory a handle, and drop the last handle after `DeviceNodeHandle::join` has returned. What a factory makes for its own thread (pools, streams, queues, slots) is dropped on that thread, and that is fine.
- **A slot that is still busy after `settle_timeout` is leaked**, and so is the device: freeing memory the GPU is still writing would be worse. A leak lasts for the life of the process. Restart the process after one. The same happens to a slot whose `wait` returns an error on the way out, because nothing then says that its memory is safe to free.
- **`OnDeviceError::Retire` only helps with a second device.** A failed device hands its units to the others. With one device, or when every device fails, the run fails. A unit that was in `max_failures` failing batches fails the run, so one bad unit cannot retire every device.
- **A panic in device code always fails the run**, under `Retire` too. Return `Err` for anything the API reports; do not `unwrap` driver results. Some bindings panic for you (`opencl3` panics in `Drop` if a release fails; wgpu panics on a validation error unless told otherwise).
- **A lost device is an error from `poll`.** Map the API's "device lost" and "out of memory" results to `Err` in `submit`, `poll` and `collect`. If `submit` fails after queueing part of its work, it must wait for that part before returning the error. Once the API says the device is lost and its work has ended, return the error once and `Ok(true)` from `poll` and `wait` from then on: the slots and the device are then freed. With an error every time they are leaked.
- **`wait` must return `Ok(true)` at once for a slot with nothing in flight.** After a failed `submit` the loop waits on that slot before dropping it. A fence that was reset and never submitted is never signalled: without a flag for "in flight" the wait lasts `settle_timeout`, and the slot and device are leaked.
- **Two device threads on one GPU defeat the tuner.** Each device tunes its own batch size, but devices that are streams or contexts on one card share it. On an RTX 4080 SUPER two such devices stayed at the capacity they started with, 10 % of the best rate, where one device found the best size. Use one device thread per physical GPU when tuning, or `Sizing::Fixed`.
- **Two device threads on one GPU help only when the device thread is the limit.** They raised a copy-heavy job 8 to 37 %. Where the GPU was the limit they changed nothing or cost 7 to 11 %.
- **The tuner cannot see kernels shorter than about half a millisecond.** With kernels of 20 to 500 µs the loop is the limit, not the GPU, so the tuner's gate never opens and it never probes. Nothing reports that. Make batches larger so a kernel lasts longer.
- **The tuner is slow from far away and blind to small gains.** From a capacity eight times too large it took about 70 s and six moves. It does not move for a gain under 5 % a step. For short runs start near the expected size or shorten the window.
- **The tuner says nothing when it is not measuring.** A run that ends `Holding` with no probes either had nothing to gain or never passed the gate (every slot busy 95 % of the time and three quarters of the batches full). The stats do not say which.
- **A device node does not appear in `get_telemetry()`.** Its numbers are in the handle's `stats()`.
- **Epoch mode refuses device nodes**, as it refuses external nodes.

The measurements behind the tuner items are in [`tools/gpu-bench/RESULTS.md`](../tools/gpu-bench/RESULTS.md).

## CUDA

*Ran on an RTX 3080 Ti Laptop GPU (driver 620.85, CUDA 13.2) with the driver API through the `cudarc` crate: [`tools/gpu-devices/cuda`](../tools/gpu-devices/cuda). An older device node with jobs that test the tuner, run on an RTX 4080 SUPER, is in [`tools/gpu-bench`](../tools/gpu-bench). It was written before these measurements and does two things this section warns against (`cudarc`'s `alloc_pinned` for both host buffers, and `compute_89` as the architecture); its results move four bytes a unit back, so the tuner findings stand, but do not copy those two choices.*

| Piece | CUDA |
|---|---|
| Factory | Make the card's context current on the device thread, compile or load the module and look up the kernel functions. `cudarc`'s `CudaContext::new` retains the card's primary context (`cuDevicePrimaryCtxRetain`), so two device threads on one card share one context; the driver counts the holders. |
| Slot | One stream (`cuStreamCreate` with `CU_STREAM_NON_BLOCKING`), one event, a page-locked host buffer each way (`cuMemHostAlloc` with flags 0, or `cuMemAllocHost`) and a device buffer each way, all sized for `capacity`. |
| `submit` | Copy the units into the page-locked input buffer. On the slot's stream: `cuMemcpyHtoDAsync`, `cuLaunchKernel`, `cuMemcpyDtoHAsync`. Then `cuEventRecord(event, stream)`. There is no flush: each call hands its work to the card. |
| `poll` | `cuEventQuery`: success means finished, `CUDA_ERROR_NOT_READY` means not yet, anything else is an error. Keep an in-flight flag in the slot as well. |
| `wait` | Keep the default. `cuEventSynchronize` and `cuStreamSynchronize` take no timeout. |
| `collect` | Read the page-locked output buffer. |

- **Use page-locked host memory, or `submit` waits for its own kernel.** From ordinary (pageable) memory the asynchronous copies were not asynchronous: with kernels of 19 ms `submit` took 22 ms a call against 1.8 ms, so three slots worked as one. Where the GPU was the limit the rate fell from 208 to 167 thousand units a second (the one-slot rate), the GPU from 96 to 81 %, and the device thread rose from 0.2 of a core to a whole one. On a job that moves 16 MiB each way it fell from 1.14 to 0.65 million. The statistics then read like nothing else in [the table](#how-to-see-whether-it-worked): batches full, "nothing in flight" 80 to 94 %, "every slot busy" 0 %, the device thread at a whole core. The sign is a `submit` that lasts as long as a kernel.
- **Never read write-combined memory.** `cuMemHostAlloc` takes a flag, `CU_MEMHOSTALLOC_WRITECOMBINED`, for memory the host only writes. Reading 16 MiB of results from it took 66 ms against 1.3 ms, and the transfer job ran at 50 to 61 thousand units a second against 1.14 to 1.39 million. `cudarc`'s own `alloc_pinned` gives exactly this memory, so do not use it for the download buffer. For the upload buffer alone it was the faster memory (1.32 against 1.14 million in a bare loop).
- **One stream per slot.** Work on one stream runs in order; work on different streams may overlap. One stream for all slots gave 192 against 208 to 212 thousand where the GPU was the limit, and 13.1 against 17.7 to 18.2 million in a bare loop over short kernels. It made no difference to the copy-heavy job. A stream per slot also gives the error path something to wait on: if `submit` fails part-way, call `cuStreamSynchronize` on the slot's stream before returning the error.
- **Calls that wait, to avoid in `submit`:** the synchronous copies (`cuMemcpyHtoD`, `cuMemcpyDtoH`), `cuCtxSynchronize`, `cuStreamSynchronize`, `cuEventSynchronize`. Wrappers add waits of their own: `cudarc`'s `PinnedHostSlice` calls `cuEventSynchronize` whenever it is read, written or dropped, and its first `new_stream` calls `cuCtxSynchronize` (*read in its source, not run*). The reference crate takes only the context from the wrapper and calls the driver for streams, events, memory and copies.
- **`cuEventSynchronize` spins unless the event says otherwise.** Used as the wait, it held the device thread at 0.99 of a core against 0.2 for the default wait, at the same rate, whatever the context's scheduling flag (`CU_CTX_SCHED_AUTO` and `CU_CTX_SCHED_BLOCKING_SYNC` both ran). It slept only when the event had been created with `CU_EVENT_BLOCKING_SYNC`. Either way it takes no timeout, so the loop cannot look at its other slots meanwhile: keep the default wait.
- **A wait with a timeout can be built, and is not worth having.** `cuLaunchHostFunc` queued behind the event record, with a counter and a condition variable, sleeps until the submission has finished (the crate's `wait=native`). With kernels of 19 ms it changed nothing; with kernels under a millisecond it was inside the spread between runs (8.4 and 8.4 against 7.1 and 8.4 million).
- **Compile for the card you have.** A module built for one card's architecture (`--gpu-architecture=compute_89`, say) is refused by an older card. Leave the option out, or take it from the device.
- **An event that was never recorded queries as complete** (*NVIDIA's documentation; not run*), so the event alone could answer `poll` for an empty slot. The flag costs nothing and does not depend on it.
- **Dropping the context.** Tearing a context down with work still in flight was *not run*. Pipefitter leaks the device rather than dropping it when a slot is stuck, and the driver destroys a primary context only when its last holder has released it.
- **Several GPUs:** one factory per GPU, each making that card's context current on its own thread.

## OpenCL

*Ran on an RTX 3080 Ti Laptop GPU (NVIDIA's OpenCL 3.0) through the `opencl3` crate: [`tools/gpu-devices/opencl`](../tools/gpu-devices/opencl). Not run on any other vendor's driver, or on macOS.*

| Piece | OpenCL |
|---|---|
| Factory | Pick the platform and device, create a context for this device thread, build the program (keep the build log for the error). |
| Slot | A command queue, a `cl_kernel` object of its own, and for each direction two buffers: the `cl_mem` the kernel uses, and a second `cl_mem` made with `CL_MEM_ALLOC_HOST_PTR` and mapped once, which is the pinned host memory. Plus the event of the last command queued. |
| `submit` | Copy the units into the pinned input memory. `clEnqueueWriteBuffer` with `blocking_write = CL_FALSE`, set the count with `clSetKernelArg`, `clEnqueueNDRangeKernel`, `clEnqueueReadBuffer` with `blocking_read = CL_FALSE` keeping its event. Then `clFlush` on the slot's queue. |
| `poll` | `clGetEventInfo(event, CL_EVENT_COMMAND_EXECUTION_STATUS)`: `CL_COMPLETE` means finished, a negative value is an error. |
| `wait` | Keep the default. |
| `collect` | Read the pinned output memory, then release the event. |

- **`clFlush`.** The specification lets a driver hold queued commands until a flush, a finish or a blocking call. NVIDIA's driver did not: without the flush the rate was the same (13.6 against 13.8 million units a second) and an event completed with no further call. Keep the flush; it costs about a microsecond.
- **Pinned transfers, and how.** Per slot and direction, make a second buffer with `CL_MEM_ALLOC_HOST_PTR`, map it once in `slots()` with a blocking `clEnqueueMapBuffer` for reading and writing, and use the mapped pointer as the host pointer of the non-blocking write and read. Unmap it when the slot is dropped. Against plain host memory this gave 1.17 against 0.78 million units a second on a job that moves 16 MiB each way. With plain memory the non-blocking calls still return at once; what it costs is a driver thread using a second core, and slower copies on the device thread.
- **The host pointer must stay valid.** A non-blocking write or read uses the host pointer after the call returns. It must point into the slot, never into `units`.
- **One command queue per slot** lets the driver overlap one slot's transfer with another's kernel. It was a modest gain over one queue for all slots: 5 to 11 %. It also gives the error path something to wait on: if `submit` fails part-way, `clFinish` on the slot's own queue waits for what was queued.
- **A kernel object per slot.** Kernel arguments are state on the kernel object, captured when the kernel is enqueued. With an object per slot the buffers and constants are set once in `slots()`, and only the count in `submit`.
- **Events.** Each enqueue call can return an event, and every one returned must be released. One event is enough for `poll`, the download's, because the slot's queue runs in order. (`opencl3`'s wrappers release on drop, and panic if the release fails.)
- **Global work size.** Before OpenCL 2.0 the global size must be a multiple of the local size: round up, and have the kernel return for indices past the count.
- **Calls that wait, to avoid in `submit`:** `clFinish`, `clWaitForEvents`, `clEnqueueMapBuffer` with `blocking_map`, and the blocking forms of read and write.
- **Do not use `clWaitForEvents` as `wait`.** It has no timeout, and on NVIDIA it spins: the device thread used a whole core against 0.33 for the same rate.
- **Do not build a wait on `clSetEventCallback` either**, on NVIDIA. It is correct if written with care (the callback runs on a driver thread, possibly inside `clSetEventCallback` itself or after the slot has moved on, so its data must own its own reference and the answer must still come from the event's status). But the driver spends a core delivering callbacks, and the short jobs ran a quarter to two thirds slower with it than with the default (run in the order default, callback, default, callback). The crate keeps it behind `wait=native` so that the measurement can be repeated.
- **Card memory.** The pinned buffers count as card memory: 64 MiB a slot for 16 MiB each way.
- **Several device threads:** the crate gives each its own context. Sharing one context was *not run*.
- **macOS** still ships OpenCL 1.2 but has deprecated it: use Metal there.

## Vulkan

*Ran on an RTX 4080 SUPER and an RTX 3080 Ti Laptop GPU (NVIDIA's driver) through the `ash` crate: [`tools/gpu-devices/vulkan`](../tools/gpu-devices/vulkan). The same code gave correct results on a discrete and an integrated AMD GPU under Mesa's RADV, untimed. Not run under the validation layers.*

| Piece | Vulkan (compute) |
|---|---|
| Before `spawn` | One instance, one logical device with a compute queue, and the compute pipeline (SPIR-V from GLSL or another shading language), shared by every device thread behind an `Arc` and destroyed after the device threads have been joined. |
| Factory | A command pool (with `RESET_COMMAND_BUFFER`) and a descriptor pool of the thread's own. |
| Slot | A command buffer, a fence, a descriptor set bound once to the slot's buffers, a host-visible buffer each way (mapped once and left mapped), on a discrete card a device-local buffer each way, and an "in flight" flag. |
| `submit` | Copy the units into the mapped upload buffer. Record the command buffer again (the count differs from batch to batch): copy to the device-local buffer, bind the pipeline and descriptor set, push constants (the count), `vkCmdDispatch`, copy back, with the barriers below. `vkResetFences`, then `vkQueueSubmit` with the fence, holding the queue's lock for that one call. Set the flag. |
| `poll` | True if the flag is clear. Otherwise `vkGetFenceStatus`: `VK_SUCCESS` means finished, `VK_NOT_READY` not yet, `VK_ERROR_DEVICE_LOST` is an error. |
| `wait` | **Override it:** `vkWaitForFences` with the timeout in nanoseconds returns `VK_SUCCESS` or `VK_TIMEOUT`. It sleeps, and wakes when the fence signals: with kernels well under 100 µs it gave 21 to 27 % more than the default wait through the pipeline, and in a bare loop nearly the rate of a loop that never sleeps, at 0.6 of a core. With kernels of milliseconds it changed nothing. |
| `collect` | Read the mapped download buffer, clear the flag. |

- **One logical device for the process.** With an instance and a logical device per device thread, each destroyed by its thread, two device threads finishing together deadlocked inside the driver in two runs of three (`vkDestroyDevice` on one thread against the other thread's exit). Making the device before `spawn` and destroying it after the join ended cleanly in every later run. (A device per thread that is destroyed after the join was *not run*.)
- **External synchronisation.** A `VkQueue`, a `VkCommandPool` and a `VkDescriptorPool` must not be used from two threads at once. Give each device thread its own pools, and hold a lock around `vkQueueSubmit` only.
- **Which card.** A machine may list an integrated GPU and several cards in any order. "The first device" is not safe: choose by type and memory, or by name.
- **No separate flush.** `vkQueueSubmit` hands the work over.
- **The download buffer must be `HOST_CACHED`.** Ask for `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` first and fall back to the first two. Reading uncached mapped memory from the CPU is very slow: without the flag the copy-heavy job ran 33 times slower (53 ms to read 16 MiB).
- **`HOST_COHERENT`.** Every implementation has a memory type that is host-visible and coherent. Asking for it means no `vkFlushMappedMemoryRanges` after writing and no `vkInvalidateMappedMemoryRanges` before reading.
- **Barriers.** Between the copy in and the dispatch (transfer write to shader read), between the dispatch and the copy out (shader write to transfer read), and after the last write to the host (to `HOST_READ` at stage `HOST`): a signalled fence says the work has finished, not that the host may read what it wrote. Host writes made before `vkQueueSubmit` need none. The last barrier is from the specification; leaving it out made no visible difference on the driver tested.
- **The fence and a failed submit.** The fence is reset before `vkQueueSubmit`. If the submit fails, the fence never signals, so `poll` must answer from the slot's flag, not from the fence alone.
- **Dispatch limits.** `maxComputeWorkGroupCount` is only guaranteed to be 65,535 per dimension. Check a full slot against it, and against `maxStorageBufferRange`, when the device is opened.
- **Staged or direct buffers.** On an integrated GPU the shader can use the host-visible buffers directly and the two copies go. On the two discrete cards tested, direct was also faster for this kernel, which reads each word once and writes it once: 15 and 32 % on the job of many small units in a bare loop, and on the heavy job 15 % on one card and nothing on the other. A kernel that reads its input many times pays for each read across the bus. Try both (`buffers=direct`).
- **Submissions on one queue run in order.** Several slots still help: the next submission is queued while the host copies the last one out.
- **Do not take one API's rate as the card's limit.** On the laptop card the same kernel did 219 k units a second on the heavy job under OpenCL and 101 k under Vulkan, both with the GPU at 100 % and at the same power. The cause was not looked for.
- **Calls that wait, to avoid in `submit`:** `vkQueueWaitIdle`, `vkDeviceWaitIdle`, `vkWaitForFences`.

## Metal

*Ran on an Apple M4 through the `objc2-metal` crate: [`tools/gpu-devices/metal`](../tools/gpu-devices/metal). Not run on a Mac with a discrete GPU.*

| Piece | Metal |
|---|---|
| Factory | `MTLCreateSystemDefaultDevice`, a command queue, and the compute pipeline state. `newLibraryWithSource:options:error:` compiles the shader when the device opens, so no build step is needed. |
| Slot | An input and an output `MTLBuffer` (shared storage on Apple silicon), and the command buffer of the submission in flight. |
| `submit` | Inside an autorelease pool: copy the units into the input buffer's `contents`, make a **new** command buffer (they are used once), encode a compute pass (pipeline state, the two buffers, the constants with `setBytes`, `dispatchThreads`), end encoding, then **`commit`**. Keep the command buffer in the slot. |
| `poll` | True if the slot has no command buffer. Otherwise its `status`: `completed` means finished, `error` is an error (its `error` property says why). |
| `wait` | Keep the default, unless kernels last under about a quarter of a millisecond. |
| `collect` | Read the output buffer's `contents`, and drop the command buffer. |

- **`commit` is the flush, and nothing reports its absence.** Without it the status never reaches completed and no error appears. Through the pipeline the run ended with `NodeStuck` when `submit_deadline` passed.
- **`submit` needs an autorelease pool** (`objc2::rc::autoreleasepool`). The device thread has no run loop, so the command buffer and encoder that Metal returns autoreleased are never freed: without a pool the process grew by about 165 bytes a submission, 19 to 63 MiB in half a minute. `collect` needs one only if it calls something that returns an object.
- **Shared storage needs no upload.** On Apple silicon the CPU and the GPU see the same memory, so writing `contents` is the upload and reading it is the download. Do not read an output buffer before its command buffer has completed.
- **`dispatchThreads` takes any count** and makes the last threadgroup smaller, so no rounding up is needed. `dispatchThreadgroups` ran at the same rate.
- **A queue hands out at most 64 command buffers** that have not finished, and blocks for the next. With 70 slots `submit` waited for the work (mean 3.9 ms against 37 µs with 60). A device with more slots needs `newCommandQueueWithMaxCommandBufferCount`.
- **A wait built from `addCompletedHandler`** (added before `commit`, waking a condition variable) is worth having only for very short kernels: 45 % more on a job whose kernels last well under 100 µs, nothing at 5 ms, and at 1 ms the same rate for twice the device thread's processor time. The handler can run after `status` already reads completed and the slot has been submitted again, so the wait must count submissions and handler calls, not set a flag.
- **Thread safety.** The device, the queue and buffers may be used from any thread; a command buffer and its encoder belong to the thread encoding them. Two device threads, each with its own queue on the one `MTLDevice`, ran correctly.
- **Calls that wait, to avoid in `submit`:** `waitUntilCompleted`, `waitUntilScheduled`.
- **Bindings.** `objc2-metal` puts every type behind a cargo feature named after its header; the crate's `Cargo.toml` lists the ones a compute device node needs.
- **Macs with a discrete GPU** need managed or private storage and an explicit synchronise step; *not run*.

## wgpu (WebGPU)

*Ran on an Apple M4 through wgpu 31.0.1's Metal backend, beside the native Metal node on the same machine: [`tools/gpu-devices/wgpu`](../tools/gpu-devices/wgpu). Not run on its Vulkan, Direct3D 12 or OpenGL backends, or in a browser.* wgpu is the native Rust implementation of the WebGPU API, so one device node covers several systems, at a cost against the native API that is measured below. Its calls have changed shape between versions: pin a version and read that version's documentation. What follows is 31.0.1.

| Piece | wgpu |
|---|---|
| Before `spawn`, or by the first factory | Instance, adapter, one `Device` and its `Queue`, the compute pipeline from a WGSL shader. They are `Send + Sync` handles that every device thread can share. Ask for the limits a full slot needs, and set an error handler. |
| Slot | An input buffer (`STORAGE | COPY_DST`), an output buffer (`STORAGE | COPY_SRC`), a read-back buffer (`MAP_READ | COPY_DST`), a small uniform buffer for the count, a bind group, a flag the mapping callback sets, and the `SubmissionIndex` of the submission in flight. |
| `submit` | `queue.write_buffer_with` for the input, packing the units straight into the staging memory it hands out; `queue.write_buffer` for the count. An encoder with a compute pass (`dispatch_workgroups`) and `copy_buffer_to_buffer` from the output to the read-back buffer. `queue.submit`, keeping the index it returns, **then** `map_async` on the read-back buffer with a callback that sets the flag. |
| `poll` | `device.poll(PollType::Poll)`, which never blocks and is what runs the callbacks, then read the flag. |
| `wait` | Override it: `device.poll(PollType::Wait { submission_index, timeout })`. `Err(PollError::Timeout)` means not yet. |
| `collect` | Copy out of the mapped range, drop the view, then `unmap` the read-back buffer. |

- **What wgpu costs against the native API** (same kernel, same machine, both through the pipeline). Where the GPU is the limit: 231 against 409 thousand units a second, and 1.89 against 3.14 million on the compute job, both with the GPU at 98 to 100 %. Nearly all of that is one safety check (next point). On the job that moves 16 MiB each way: 1.05 against 1.74 million, because `submit` took 3.1 ms against 1.6 ms. wgpu copies the upload twice, into staging memory and from there to the buffer on the GPU, where native Metal writes the buffer the kernel reads.
- **Loop bounding costs 40 % on a kernel that is all loop.** wgpu's shader translator adds a counter to every loop so that a stranger's shader cannot hang the GPU. With your own shader you can turn it off: `create_shader_module_trusted` with `force_loop_bounding: false` (an `unsafe` call: you promise the loops end). Compute then ran at 2.99 against 1.88 million, close to native Metal's 3.21, and the GPU-limited job at 364 against 231 thousand. The reference crate keeps this as `loops=trusted` and leaves the check on by default.
- **Callbacks run only inside wgpu calls.** A `poll` that only reads the flag never turns true while every slot is busy: the run hung until the `submit_deadline` (*agent's run*). Call `device.poll(PollType::Poll)` first.
- **Override `wait`: wgpu's own sleeps** (on Metal). With kernels of 20 ms it changed nothing (211 thousand either way). With kernels far shorter than the default wait's sleep it gave 36 to 38 % more through the pipeline (2.63 and 2.68 against 1.94 and 1.94 million) for 0.49 of a core against 0.35, and the GPU read 96 % against 57 %. That short-kernel run with the default wait fits no row of [the table](#how-to-see-whether-it-worked): batches full, every slot busy 78 %, nothing in flight 7 %, the device thread at a third of a core, the GPU half idle. The sleep is the limit (rule 5).
- **`map_async` goes after `queue.submit`, and each slot needs its own read-back buffer.** A buffer the queue has work for is mapped when that work has finished, which is the "finished" signal. A mapped buffer cannot be the target of a submission's copy, so `collect` must `unmap` it: without that the slot's next submission was refused ("buffer is still mapped", *agent's run*).
- **Work that is never submitted does not hang; it finishes wrongly.** If `queue.submit` is left out, the mapping completes at the next poll and `collect` reads whatever the buffer held before (*agent's run*). No deadline catches this. Rule 3's "never finishes" is Metal's behaviour, not wgpu's.
- **`write_buffer_with`, not `write_buffer`,** for the upload: packing into host memory and then `write_buffer` copies once more, and was 10 to 13 % slower on the 16 MiB job (1.31 against 1.45 and 1.50 million in a bare loop).
- **Errors go to a handler, not to return values, and with no handler wgpu panics.** Install `device.on_uncaptured_error` and keep the first error; read it after `slots` (creating a buffer or a bind group returns nothing) and after `queue.submit`. A lost device refuses later calls without reporting an error, and its callback (`set_device_lost_callback`) runs only at a later poll (*seen after `device.destroy()`, a stand-in for a real loss*). A driver error inside `device.poll` panics whatever handler is set (*read in wgpu's source, not run*).
- **Limits are the defaults unless you ask**, whatever the card can do: 128 MiB in a storage binding, 256 MiB in a buffer, 65,535 workgroups per dimension of a dispatch. Raise the first two in `required_limits`. The third could not be raised on this adapter, so the workgroup size sets the largest slot: at `@workgroup_size(64)` a 16 MiB submission needs one workgroup too many (*agent's run*); use 256, or dispatch in two dimensions.
- **Two device threads can share one `Device` and `Queue`.** They ended cleanly in every run, at the same rate as a device each (*agent's run*), and gave 33 to 37 % more on the copy-heavy job (1.39 against 1.02 and 1.05 million) and nothing where the GPU was the limit. Drop the last handle on the main thread after the join, as the crate does. With one shared error handler, an error fails both device threads.
- **Mapping the storage buffer itself** (`Features::MAPPABLE_PRIMARY_BUFFERS`, wgpu on a desktop only, not WebGPU in a browser) saves the copy to the read-back buffer: 1.59 against 1.45 and 1.50 million on the 16 MiB job. On a card with memory of its own it would make the kernel write host-visible memory (*not run*).
- **WGSL has no 64-bit integers.** Pack a 64-bit value as two `u32`.
- **One slot against two:** 188 against 209 thousand where the GPU was the limit (GPU 93 % against 99 %).

## OpenGL

*Ran on an RTX 4080 SUPER (NVIDIA's driver 620.85, OpenGL 4.3 context) on a machine busy with other work, and on an integrated AMD GPU under Mesa 26.3, through the `glow` and `khronos-egl` crates: [`tools/gpu-devices/opengl`](../tools/gpu-devices/opengl).* Compute shaders need OpenGL 4.3 or OpenGL ES 3.1. macOS stops at OpenGL 4.1 and has no compute shaders: use Metal there.

OpenGL was the API where the two drivers disagreed most. Three of the choices below go one way on NVIDIA's driver and the other on Mesa's, so measure them on the driver you ship on; the reference crate keeps a switch for each.

| Piece | OpenGL |
|---|---|
| Before `spawn` | Choose the card and initialise its EGL display, once for the process. With no window system that is the EGL device platform (`eglQueryDevicesEXT`, then `eglGetPlatformDisplay` with `EGL_PLATFORM_DEVICE_EXT`), which is also the only platform where the program chooses the card. |
| Factory | On the device thread: `eglBindAPI(EGL_OPENGL_API)`, create a context (4.3 core profile), make it current with no surface (`EGL_KHR_surfaceless_context`). Compile and link the compute program, bind it, and set the uniforms that never change. |
| Slot | An input and an output buffer object, each persistently mapped (`glBufferStorage` and `glMapBufferRange` with `GL_MAP_PERSISTENT_BIT`; OpenGL 4.4 or `ARB_buffer_storage`), and the sync object of the submission in flight. |
| `submit` | Copy the units into the mapped input. Bind the slot's two buffers as shader storage and set the count uniform. `glDispatchCompute`, `glMemoryBarrier`, `glFenceSync`, then `glFlush`. Read `glGetError` once at the end. |
| `poll` | `glClientWaitSync(sync, 0, 0)`: `GL_ALREADY_SIGNALED` or `GL_CONDITION_SATISFIED` means finished, `GL_TIMEOUT_EXPIRED` not yet, `GL_WAIT_FAILED` is an error. |
| `wait` | Keep the default unless you have measured `glClientWaitSync` with a timeout on your driver (below). |
| `collect` | Read the mapped output, then `glDeleteSync` and clear the slot's sync object. |

- **Whether `glClientWaitSync` sleeps is the driver's choice.** On NVIDIA's driver it spun: with kernels of 16 ms the device thread used 0.89 of a core against 0.25 for the default wait, at the same rate (252 thousand units a second both). On Mesa's it slept (*agent's run on a discrete AMD card*: 0.11 against 0.12 of a core; in mine, on an integrated AMD GPU, the two waits gave the same rate and thread time). With very short kernels the spinning wait gave more on NVIDIA (*agent's run on a quieter machine*: 10.6 to 10.8 against 8.7 to 9.8 million), which is rule 5: a wait that does not sleep suits kernels shorter than the sleep.
- **`glFlush`: keep it, for the rate.** The specification lets a driver hold queued commands, and a wait on an unflushed fence hang. No fence failed to signal on either driver without it. On NVIDIA's the rate was the same (19.2 against 19.7 to 20.0 million in a bare loop). On Mesa's a bare loop ran 29 % slower without it (0.84 against 1.18 million, twice each), and asking for the flush in the wait instead (`GL_SYNC_FLUSH_COMMANDS_BIT`) was as slow as none (*agent's run on a discrete AMD card*).
- **How results come back.** A persistent mapping needs `glBufferStorage`; without it there is only `glBufferSubData` up and `glGetBufferSubData` down. On NVIDIA's driver `glGetBufferSubData` waited although the fence had signalled, for the other slots' work queued behind this one's: `collect` took 14 ms against 1.9 ms, the device thread went from 0.25 to 0.7 of a core, and the rate where the GPU was the limit fell from 252 to 188 thousand. In a bare loop over 16 MiB each way it moved half as much (0.59 against 1.2 to 1.6 million). On Mesa's it did not wait and was the fastest form (*agent's run on a discrete AMD card*). Copying through separate mapped transfer buffers (`glCopyBufferSubData`) against mapping the shader's own buffers was inside the spread between runs.
- **`glMemoryBarrier` must name how the results will be read:** `GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT` for a mapping, `GL_BUFFER_UPDATE_BARRIER_BIT` for `glGetBufferSubData` or a copy. NVIDIA's driver gave right results with no barrier (*agent's run*); it is still what the specification requires.
- **A context is current on one thread.** Pipefitter makes, uses and drops the device on its own thread, which is what OpenGL needs. Two device threads are two contexts. Release the context (`eglMakeCurrent` with none), destroy it and call `eglReleaseThread` when the device is dropped.
- **The EGL display belongs to the process, not the thread.** `eglGetPlatformDisplay` gives every caller the same display and `eglTerminate` ends it for all of them. Initialise it before `spawn` and terminate it after the device threads have been joined, the same rule as [Vulkan's logical device](#vulkan). Two device threads ended cleanly in every run this way.
- **EGL defaults that bite.** The bound API is per thread and starts as OpenGL ES. `eglChooseConfig` defaults to a window surface and OpenGL ES: give `EGL_SURFACE_TYPE` and `EGL_RENDERABLE_TYPE`. The device list can hold a software renderer and a device that fails `eglInitialize`: skip both, and let the user name the card.
- **What is context state and what is not.** The bound program stays bound, and a uniform's value stays with its program: set them once. The shader-storage bindings differ from slot to slot: set them in every `submit`.
- **Errors are a flag, not a return value.** Read `glGetError` at the end of `submit`. If it reports one, call `glFinish` before returning the error, because what was queued still uses the slot's buffers.
- **Commands of one context run in order.** Several slots still keep the next submission queued: one slot gave 194 against 250 thousand with two, GPU 76 % against 100 %.
- **Calls that wait, to avoid in `submit`:** `glFinish`, `glGetBufferSubData`, `glMapBuffer` on a buffer whose work has not finished.
- **Two device threads on one card** gave 0.98 against 0.78 million on the copy-heavy job and cost 7 % where the GPU was the limit (235 against 252 thousand).
- **Bindings can panic** (*read, not run*): `glow` when no context is current, `khronos-egl` on an EGL error code it does not know.
- *Not run:* a pbuffer context where surfaceless is missing, a lost context (`GL_CONTEXT_LOST`), a mapping without `GL_MAP_COHERENT_BIT`.

## WebGL and the browser

Not applicable today. Pipefitter runs on operating-system threads, and a device node is a thread that blocks on a queue. In a browser a page's main thread may not block, and Pipefitter has not been built or tested for WebAssembly. WebGL 2 also has no compute shaders. For WebGPU-style code on a desktop or server, use [wgpu](#wgpu-webgpu) natively.

## Other APIs

The six questions apply to any device with a queue: Direct3D 12 compute (command lists and fences), SYCL and oneAPI (events), HIP on AMD cards (the CUDA model), video encoders and decoders, FPGAs and network accelerators. None of these has been run with Pipefitter.

## Checking your device node

1. **Correctness first.** Recompute a sample of results on the host, and count that every unit comes out exactly once. Include the first and the last unit of a batch, and a batch that is not a multiple of the kernel's group size. Submit different data to a slot each time, or a slot read before its work finished passes unnoticed.
2. **The ceiling.** Drive the device code with a plain loop and full batches, with no pipeline. That is the most it can do.
3. **Through the pipeline with cheap CPU stages.** The rate should be near the ceiling, batches full, every slot busy. If not, read [the table](#how-to-see-whether-it-worked): the cause is usually host work on the device thread.
4. **With the real CPU stages.** Read `fill`, `idle_micros`, `busy_micros` and `send_micros` to see which side is the limit, and check the GPU's utilisation with the system's tool.
5. **The failure paths.** Make `submit` return an error, make one submission never finish, and end a run with two devices several times, and see that each ends the way you expect.

[`tools/gpu-devices`](../tools/gpu-devices) has a harness that does steps 1 to 4 for any `Device` over its job (its `README.md` says how to add a backend and run it on another machine), and the device nodes this guide's API sections were checked with.

## Reference: how the loop works

### Inputs, units and slots

What the link carries (`In`, say a lease of 512 tasks) and what a slot holds (`Unit`, one task) can differ. `unpack` turns each input into units as it arrives; the input is then dropped, so a pooled input goes back to its pool at once while its units are still in flight. A submission is packed with units from any number of inputs, up to `capacity`. Units can carry a weight (bytes, rays, work), and then `capacity` is in weight.

| Method | Rules |
|---|---|
| `slots()` | At least one. Allocate each at full `capacity`: slots are never resized, so buffer reuse is never broken. |
| `capacity()` | Read once, at start. Devices of one node may differ; every unit must fit the smallest. No device unpacks until every factory of the node has returned, so the smallest is known whatever the start order, and start-up takes as long as the slowest factory (one that never returns holds the node until `abort()`). |
| `weight(unit)` (optional) | How much of a slot one unit takes, in the measure of `capacity`. Default 1. No `self`, cheap and pure: it may be called more than once per unit. A unit heavier than the smallest capacity, or of weight 0, fails the run when unpacked (a unit that takes nothing would let a batch and the shared queue grow without bound: give it weight 1 and raise `capacity`). |
| `max_units()` (optional) | A second limit, for a slot with a fixed number of unit entries beside a weight limit (a task array and a byte buffer). Default `None`. |
| `unpack(item, units)` | `units.push(..)` or `units.extend(..)`. No `self`: it may run on any device's thread, and a unit may go to any device, so a unit must stand alone (no handles or indices that mean something on one device only). Put any context it needs in the input. A panic here fails the run. For a device whose input is its unit: `type Unit = Self::In;` and `units.push(item)`. |
| `submit(slot, units)` | Must not keep pointers into `units` after it returns: copy them into the slot. If it returns `Err`, it must first wait for anything it already queued. |
| `poll(slot)` | Must not block. Must be true for a slot with nothing in flight. |
| `wait(slot, timeout)` | The default polls every 100 µs. |
| `collect(slot, units, out)` | `units` are the ones given to `submit`, in the same order. `out.push(..)` queues an output and `out.acquire()` takes a reusable buffer. Outputs are sent only if it returns `Ok`. |

`spawn` turns a device's error into the pipeline's through `From`; `spawn_with(.., |device, error| ..)` maps it yourself, for example to name the device. `spawn` takes a `Vec` of one closure type, so build the factories with `map` and `collect`: a `vec![..]` of two closures that capture different things does not compile.

### The fill rule

Whenever a slot is free and units are waiting, the loop submits up to `capacity` of them at once (up to the tuner's target with `Sizing::Tune`). It never holds a free slot idle to fill a batch, unless `linger` is set. Under load batches fill to capacity; under light load they are small, and the device would otherwise be idle. So batch size follows the load at run time. `capacity` is the ceiling, fixed by the buffers you allocate. With weights, units are taken in order: a batch always takes its first unit, and closes when the next would take it past the target (or past `max_units`), so a unit as heavy as the target goes alone.

### Staging

While every slot is busy, the loop keeps receiving and unpacking until `stage` weight is waiting (default: one target, which is `capacity` unless tuned), so a slot that frees is refilled at once and to capacity. Waiting units sit in one queue shared by every device of the node, so a free device can always take them, including the remainder of an input bigger than a batch. An idle device notices units a busy one staged within `idle_wait` (5 ms), and at the end of input within `wait_slice` (20 ms). With a link in front holding only two 64-unit inputs, a 256-unit slot and a device that costs the same per submission however full, staging gave full batches instead of half-full ones and halved the run time (`measure_staging` in `tests/device.rs`, fake devices). With a deep link it changed nothing. `Some(0)` turns it off.

### Shutdown and slots

At shutdown the loop drains everything waiting and in flight. When every slot is busy it calls `wait` on the oldest slot for at most `wait_slice` (20 ms) at a time, then checks for abort and polls the rest. If a later slot has lately finished before an older one, the wait is at most 200 µs, so a fast slot is refilled while a slow one runs. Before a slot is dropped the loop waits for the device to finish with it, on every way out: end of input, abort, an error, a panic. A slot still busy after `settle_timeout` (5 s in all) is leaked rather than freed, and so is the device (in one CUDA wrapper, dropping the last runtime value tears down the context the work runs in). Both show in the stats. A leak lasts for the life of the process, so restart it after one.

### Failures

A device error or panic fails the pipeline by default. With `OnDeviceError::Retire`, a device whose factory, `submit`, `poll`, `wait` or `collect` returns an error, or that passes `submit_deadline`, stops, and every unit it held, waiting or in flight, goes back to the shared queue at once (before its stuck slots are waited for), and the other devices take them. Outputs are sent only after `collect` succeeds, so no unit is lost or emitted twice. Only the units of the call that failed count against them; a unit that was in `max_failures` (2) failing batches fails the run, so one bad unit retires at most one device. A device that runs out of work at the end stays until every other device has too, so a failure during the final drain still has somewhere to go. A device whose factory returns an error counts as failed. A panic anywhere in device code, the factory included, always fails the run, even under `Retire`: it is a bug, and another device would run the same code. A failed device hands its units on at once but then waits up to `settle_timeout` for a stuck slot, and `pipefitter.join()` waits for it, so `join` can return up to that long after the other devices finish. A panic in `unpack` always fails the run: the input is gone, so its units cannot be retried.

### Stuck devices

Without a deadline, a kernel that never finishes keeps the device waiting until `abort()`, and `pipefitter.join()` waits for it. That holds with budgets too: the budget deadlock watch counts a device with work in flight as computing. `submit_deadline` makes a slot that has been the oldest in flight for longer than that, and is still not finished when polled, a device failure (the clock starts when the slot becomes the oldest, so time queued behind other slots does not count). The slot and device are leaked only if the slot is still busy after `settle_timeout`. When it fails the run, `join` returns `PipefitterError::NodeStuck`, with a message naming the deadline. A unit that hangs every device fails the run after `max_failures` deadlines.

The same deadline catches a submission that was never handed to the device, such as a Metal command buffer that was never committed: nothing reports an error, the status never changes, and the run ends with `NodeStuck` when the deadline passes.

### Memory and the deadlock watch

A device node's inputs leave the link, and any budget charge on it, when they are received. What a device node holds beyond that is bounded: `stage` weight in the shared queue (with spreading tuned, up to free slots × target while a batch is planned), plus per device one batch being gathered (up to `capacity`) and one input's leftover units, plus `slots × capacity` in flight per device, each kept once by the loop and once in the slot, plus the outputs of a collected slot until they are sent. A weighted branch does not see these units.

While a device is being made (its factory and `slots`), during `unpack`, and from the start of `submit` until no slot is in flight, the device node holds a busy guard (`ExternalNode::busy`), so the budget deadlock watch counts it as computing and does not fail the run while a budget upstream is full during a long kernel or a blocking `submit`. The guard is dropped while the loop is blocked sending output, so a real deadlock downstream is still reported. The guard is also held during `collect`: a `collect` that waits on a `Pool` or a budget, rather than on the device, can hide a real deadlock there.

## Reference: settings

`DeviceConfig`, with its defaults:

| Field | Default | What it does |
|---|---|---|
| `linger` | 0 | After the first unit of a batch, how long to wait for more before submitting a batch smaller than `capacity`. Raise it only when a fuller batch is worth the latency and input trickles in. |
| `stage` | `None` (one target) | Weight to unpack ahead while every slot is busy. `Some(0)` turns staging off. |
| `idle_wait` | 5 ms | How long to block on the input when there is nothing to do; bounds how quickly an abort is noticed. |
| `wait_slice` | 20 ms | How long one `wait` may block before the loop checks for abort and polls the other slots. |
| `settle_timeout` | 5 s | On the way out, how long to wait for busy slots before leaking them. |
| `submit_deadline` | `None` | How long a slot may stay the oldest in flight before it counts as a device failure. Set it. |
| `on_error` | `Fail` | `Fail` stops the pipeline on a device error; `Retire` stops only that device and hands its units to the others. |
| `max_failures` | 2 | With `Retire`: a unit that was in this many failing batches fails the run. |
| `sizing` | `Fixed` | `Fixed` fills to `capacity`; `Tune(TuneConfig)` searches at run time. |

**Choosing settings for your data.**

| Your data | `Unit` | `capacity` | `stage` | `linger` | `on_error` |
|---|---|---|---|---|---|
| Leases of many small, equal tasks (say up to 512 tasks per launch) | the task | what one launch handles well; measure | default | 0 | `Retire` |
| One large item per launch (an image, a tile) | the item | 1 | default | 0 | either |
| Small items, latency matters | the item | small | `Some(0)` | 0, or a little | `Fail` |
| Items that trickle in, launches costly | either | large | default | a few ms | either |
| Units of very different cost | the unit | by the worst case | default | 0 | either |
| Units of very different size (variable-length records, tiles of several sizes) | the unit, with `weight` | in weight, by the slot's buffers | default | 0 | either |
| A slot with a fixed task array and a byte buffer | the task, weighted by bytes | the buffer's bytes | default | 0 | either |
| A device whose best batch size you do not know, or that changes with load | the unit | the largest your buffers allow | default | 0 | either; and `sizing: Sizing::Tune(..)` |
| Bursts that would not fill every slot, on a device that runs slots at the same time | the unit | as above | default | 0 | either; and `Tune` with `spread: true` |

`linger` waits that long after the first waiting unit for a fuller batch: with one item every 200 µs, 5 ms of linger raised the mean batch from under 4 to over 8 items in `tests/device.rs`.

## Reference: tuning at run time

`sizing: Sizing::Tune(TuneConfig::default())` lets each device find, while it runs, how much to submit at once. The fill rule already sizes batches to the load; the tuner chooses the ceiling below `capacity` when a smaller one is faster: when the cost per unit rises past some size (occupancy, a cache running out), or when that changes during the run (another job on the GPU, a change in the data). It is opt-in.

**What it did on a real card** (RTX 4080 SUPER, [`tools/gpu-bench/RESULTS.md`](../tools/gpu-bench/RESULTS.md)):

| Job | What the tuner did |
|---|---|
| A real cache cliff (10 times faster at an eighth of capacity) | Found the best size in six moves and about 70 s, within 0.2 % of the best fixed size |
| Three jobs where the size makes no difference | Probed, did not move |
| Supply or the consumer as the limit | Did not probe |
| A second process on the GPU for a minute | Held its size, noted two drifts |
| A device failing under `Retire` | The other device kept tuning; no unit lost |
| Two device threads on the one GPU | **Stayed at capacity, 10 % of the best rate** |
| Kernels of 20 to 500 µs | **Never probed** |

- *What it measures.* Weight completed per second, over windows of at least 500 ms and 32 completions that end on a completion, and only windows where every slot was busy for 95 % of the time and at least three quarters of the batches were full against the target: then the device is the limit, so its rate says something about the size. (Busy alone is not enough: with the fill rule a freed slot takes whatever has arrived, so a device on one queue is busy at any steady load.) When supply or the next stage is the limit the tuner holds, because the size makes no difference then. Work submitted before a change of target makes a window unclean, and the first clean window after a change is skipped.
- *How it moves.* The target moves on fixed steps of a half octave (`capacity`, `capacity/√2`, `capacity/2`, ...) down to `floor` (default `capacity/16`). It starts at `capacity`, holds for 8 counting windows, then compares one neighbouring step in four windows ordered A, B, B, A, and moves only if B beats A in both pairs by 5 % plus the measured window-to-window noise. After a move it tries the next step the same way at once; after a probe that changes nothing it holds twice as long (up to 64 windows). A probe that the load interrupts goes back and counts for nothing; a B window under 70 % of A is cut short. If the rate drifts away from the held rate it looks again. Four reversals within sixteen probes freeze it for 64 windows. Noise above twice the dead band (at least 10 %) holds it as `TooNoisy`. A step up at which the device outruns its supply, so that its windows no longer count, is still taken when even so it was clearly faster. One device of a node probes at a time.
- *What it costs.* On the real card, once settled: a probe about every 35 s, each four windows long and two of them at a neighbouring size (with the windows that settle after each change, eight), about 0.5 % of throughput on the job with the cliff. Window-to-window noise there was 0.1 to 2.5 %, so on a quiet GPU it is the 5 % dead band, not noise, that sets the smallest gain the tuner moves for. In simulation (`tune_report` in `src/device/tune.rs`), on a device where full batches are best, watching cost at most 0.64 % of throughput on average.
- *What it cannot do.* It does not climb a slope gentler than the dead band per step, and it cannot cross a plateau: where the next step was 8 % faster and the best size 38 % faster, a simulated device never moved in 22 s. It is slow from far away, because a window needs 32 completions: at a bad size a window can take seconds. For a run of a minute, start nearer the expected size (a smaller `capacity`) or shorten `window`.
- *Buffers.* Slots stay allocated at `capacity` and are never resized; the tuner only uses part of each. Allocate for the largest size you would accept.
- *Spreading.* With `spread: true`, a second tuner decides, at moderate load, whether to share the waiting work across free slots when it would not fill them all (600 units and three free slots of 512: 200 each, rather than 512 and 88). It applies only when at least two slots are free and the waiting weight is under free slots × target, so never under saturation. It measures the mean time from submit to done of those submissions and keeps spreading only if that is clearly shorter. On the real card it turned spreading on for all three bursty jobs, with the mean turnaround 1.9 to 2.4 times shorter. On one queue with a large cost per submission it is not shorter (`tests/device.rs`). It optimises the mean: a small input arriving just after a spread burst finds every slot busy and waits longer.
- *Reading it.* `target`, and `tuning` / `spreading` in `DeviceStats`: the state (`Holding`, `Probing`, `Settled`, `TooNoisy`, `Frozen`), the setting, the last window's rate, counts of probes, moves, reversals, void and cut probes and drifts, and the last 16 decisions with their four window rates. There is no count of windows the gate rejected: a run that ends `Holding` with no probes either had nothing to gain or never passed the gate.
- *Settings.* `TuneConfig` has the window, the dead band, the dwell (at least 3 windows, from which the noise is measured) and its maximum, the floor and the spreading minimum. Shorter windows react faster and are noisier; keep a window at least a few submissions long.

## Reference: the statistics

`stats()` on the handle gives live counters per device, and `join()` the final ones:

| Counter | What it tells you |
|---|---|
| `fill` | Submissions by how much weight they took against the target (under 25/50/75/100 %, full). Mostly full under load: the device takes all it is given. Mostly small: supply is the limit. |
| `idle_micros` | Time with nothing in flight while input was open. |
| `busy_micros` | Time with every slot busy. A slot is busy from when it is taken until its results are collected, so finished work waiting for the loop counts, and the time is added when a slot is collected (a slot that never finishes adds none). Never read it alone. |
| `waits`, `wait_micros` | Blocking in `wait` with every slot busy. While staging is wanted the loop waits on the input instead, so these undercount. |
| `send_micros` | Time sending outputs. Large: the stage after the device is the limit. |
| `received`, `submitted`, `completed`, `in_flight`, `pending`, `queued` | Inputs unpacked, units submitted and emitted, units in flight, gathered by this device, and waiting in the shared queue. `submitted_weight` and `queued_weight` are the same in weight. |
| `submissions` | Calls to `submit`. `submitted / submissions` is the mean batch. |
| `target`, `tuning`, `spreading` | What submissions fill towards now, and the tuners' state and decisions (with `Sizing::Tune`). |
| `handed_back`, `failed`, `error`, `leaked_slots`, `leaked_device` | Failures. |

The statistics do not include the device thread's own processor time or the GPU's utilisation. Measure the first around your `Device` calls (as the harness in `tools/gpu-devices` does) and read the second from the system.
