# Benchmarks

The figures behind the advice in the [guide](guide.md) and in [Tuning](tuning.md). They come from the examples in this repository, most of them on one 10-core Apple machine in November and December 2026 that other programs were using too. Compare the columns of a row rather than figures from different runs, and rerun the examples on your own hardware before you rely on one.

- [Overview](#overview)
- [What each optional feature costs](#what-each-optional-feature-costs)
- [Batching](#batching)
- [In-flight limits](#in-flight-limits)
- [Stage fusion: measured, not built](#stage-fusion-measured-not-built)

## Overview

- **Overhead per item:** 40–50 ns through a one-stage graph (two link hops) with items streaming as fast as they can, at 1×1, 4×1 and 1×4 producers × consumers (`channel_bench`, crossbeam, 2 Dec 2026). Budgets, weights and keys have their own link types, so graphs that do not use them do not pay for them.
- **Budgets:** `large_items` at 150 groups of 10 × 25 MiB items. With no budget it ran at 459 items/s and peaked at 659 MiB resident. Budgets of 256 + 256 MiB gave 367 items/s and 317 MiB. Budgets of 64 + 64 MiB gave 50 items/s and 77 MiB, with no deadlock.
- **Small items:** below about 1 µs of work per item, Pipefitter's own cost per item dominates; send items in batches instead. With three near-empty stages, one `u64` per item ran at 50 ns per item, a `Vec` of 64 at 2.4 ns and a `Vec` of 1,024 at 0.5 ns. Fusing the three stages into one node saved 18 % at 1 worker and 29 % at 4, much less than batching, and it costs each stage its own scaling (`batching_bench`, medians of 5 runs). Pipefitter does not fuse stages, and a graph made with the builder does not batch by itself. A described pipeline of plain functions does ([batching](guide.md#batching-in-a-described-pipeline)), and with that batching fusing its stages gains nothing clear ([measured](#stage-fusion-measured-not-built)).
- **Epochs:** `epoch_bench` reports throughput and round-trip p50/p99 for tagged and untagged items at 1 and 8 workers.

## What each optional feature costs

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

**One codegen unit is slower.** `codegen-units = 1` (with or without `lto = "fat"`) made the node cases about 4 to 30 % slower (the weighted and charged links, whose cost is elsewhere, about 2 %). What matters is the setting for the package that holds Pipefitter and the benchmark (the generic worker loop is compiled into the benchmark): setting it for crossbeam alone changed nothing, and `lto = "fat"` with the default 16 units changed nothing. It is a few nanoseconds per item, so with a microsecond of work per item it would be under 1 % (arithmetic, not measured).

## Batching

Of a described pipeline; how it works is in the [guide](guide.md#batching-in-a-described-pipeline).

On one 10-core Apple machine in December 2026, in use by other programs at the time, three `map` stages, nanoseconds per input by the clock ([`examples/described_batching.rs`](../examples/described_batching.rs), medians of 3 runs of a fraction of a second to a few seconds, each started cold):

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

## In-flight limits

What a limit on the inputs in flight costs, in inputs per second, with 0.18 ms of work per input. Beside other work, a limit worth less than about a tenth of a second of the pipeline's pace costs throughput.

| Limit | 10-core Mac beside ten busy threads | 20-thread Linux laptop beside twenty busy threads |
|---|---|---|
| none given | 28,000 | 47,000 to 48,000 |
| 4,096 | 28,000 | 47,000 |
| 1,024 | 28,000 | 38,000 to 42,000 |
| 256 | 19,000 to 21,000 | 26,000 |
| 64 | 10,000 | 11,000 to 12,600 |
| 16 | 7,500 to 10,600 | |

On the quiet Mac every limit gave 41,000 to 44,000. On the quiet laptop it was 75,000 with no limit, 68,000 at 64 and 52,000 at 16.

Keeping the order is a small part of this. With the same window held outside the pipeline and fixed worker counts, on the busy Mac:

| Window | Unordered | Ordered |
|---|---|---|
| 16 | 2,300 | 2,100 to 2,400 |
| 64 | 5,000 | 4,500 |
| 256 | 15,500 | 13,200 |
| 1,024 | 28,000 | 25,500 |

## Stage fusion: measured, not built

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

Three rows show a difference beyond the spread, and three earlier readings mostly agree with them:

- **Batching off, near-empty stages, unordered:** one stage took 6 % less time here, and a third less in two readings with shorter runs.
- **Batching off, 1 µs stages, ordered:** one stage took an eighth less. Two of three other readings agreed.
- **Automatic batching, 100 ns stages, ordered:** one stage was a third *slower*. Two of three other readings also had it slower, by a sixth.

With automatic batching all the inputs of a message share the hop between stages, so little is left for fusion to remove.

A stage that waits beside one that computes, and a heavy stage beside a near-empty one, from the same reading (unordered, automatic batching, which batched nothing here; runs of one to two seconds; the busiest part of the reading):

| Stages | Stages apart | One stage by hand |
|---|---|---|
| sleeps 1 ms, then 50 µs of work | 17,396 (11,631 to 22,375) | 13,442 (12,052 to 17,806) |
| 50 µs of work, then sleeps 1 ms | 14,513 (11,214 to 18,770) | 14,207 (11,159 to 14,351) |
| near none, sleeps 1 ms, near none | 10,752 (10,571 to 13,342) | 11,719 (10,565 to 29,341) |
| 50 µs of work, then near none | 10,280 (8,951 to 12,045) | 9,515 (8,046 to 11,375) |

No difference shows, here or in an earlier reading.

Fusion was therefore not built. What it could gain at most is confined to pipelines with `Batching::Off`: unordered near-empty stages, and ordered stages of about a microsecond. For the default it gains nothing clear, and at 100 ns a stage with ordered output it lost. A caller whose chain is one of those two cases gets all of the gain today by writing the stages as one function. It was measured on this one machine, while it was in use, and not on Linux.
