//! End-to-end check that a budgeted pipeline stays within its memory budget.
//!
//! `tests/budgets.rs` checks each mechanism's own accounting: a budget's
//! charged bytes, a link's queued bytes. This file checks the claim a user
//! cares about: the heap of the whole process does not rise past the budget
//! (plus a small, stated slack) while large items flow through a graph.
//!
//! The heap is counted exactly by `pipefitter::testing::CountingAllocator`, so the
//! result does not depend on the operating system or the page cache. Each
//! mechanism is run under the default scaler, flow scaling and fixed mode at
//! two budgets. An unbounded control of each graph must rise far past the
//! same limit, which shows the test can fail.
//!
//! Runs are serial: the counters are process-wide.

use pipefitter::testing::{CountingAllocator, HeapReport, HeapWatch};
use pipefitter::{
    Budget, Cache, Charge, IntoNodeSpec, KeyStep, KeyedNode, NodeContext, NodeSpec,
    PipelineGraph, PipelineGraphBuilder, Pipefitter, PipefitterConfig, Pool, PoolLimits, anchor,
    inline_node, keyed_node,
};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

#[global_allocator]
static HEAP: CountingAllocator = CountingAllocator::new();

const MIB: u64 = 1 << 20;
/// The size of one large item.
const ITEM: usize = MIB as usize;
/// Items sent per run: far more than any budget here holds.
const ITEMS: u64 = 160;
/// Slack for the pipeline's own allocations (threads' bookkeeping, queues,
/// telemetry), independent of item sizes. Measured at 0.1 to 0.2 MiB.
const OVERHEAD: u64 = MIB;
/// Most workers any producing node gets in these graphs.
const MAX_PRODUCERS: u64 = 4;
/// What the consumer spends on each item, so that work queues up.
const CONSUME: Duration = Duration::from_micros(800);

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Scaler {
    /// Anchor-based scaling, the default.
    Default,
    Flow,
    Fixed,
}

const SCALERS: [Scaler; 3] = [Scaler::Default, Scaler::Flow, Scaler::Fixed];
const BUDGETS_MIB: [u64; 2] = [8, 24];

fn builder(scaler: Scaler) -> PipelineGraphBuilder<u64, String> {
    let mut builder = PipelineGraphBuilder::<u64, String>::new();
    match scaler {
        Scaler::Default => {}
        Scaler::Flow => {
            builder.flow_scaling();
        }
        Scaler::Fixed => {
            builder.fixed_mode();
        }
    }
    builder
}

fn producer_threads<In: Send + 'static, Out: Send + 'static>(spec: NodeSpec<In, Out, String>, scaler: Scaler) -> NodeSpec<In, Out, String> {
    match scaler {
        Scaler::Fixed => spec.fixed_threads(MAX_PRODUCERS as usize),
        _ => spec.scalable_threads(1, MAX_PRODUCERS as usize),
    }
}

/// The consumer is the slow node. Under the default scaler it is the anchor.
fn consumer_threads<In: Send + 'static, Out: Send + 'static>(
    spec: NodeSpec<In, Out, String>,
    scaler: Scaler,
) -> NodeSpec<In, Out, String> {
    match scaler {
        Scaler::Default => anchor::<_, String>(spec).scalable_threads(1, 2),
        Scaler::Flow => spec.scalable_threads(1, 2),
        Scaler::Fixed => spec.fixed_threads(1),
    }
}

fn config() -> PipefitterConfig {
    PipefitterConfig {
        sample_interval: Duration::from_millis(5),
        poll_interval: Duration::from_millis(2),
        global_worker_cap: Some(32),
        csv_telemetry: None,
    }
}

fn spin(duration: Duration) {
    let until = Instant::now() + duration;
    let mut acc = 1u64;
    while Instant::now() < until {
        acc = std::hint::black_box(acc.wrapping_mul(0x9e37_79b1_85eb_ca87) ^ 3);
    }
}

/// A large item with every page written.
fn make_item(seed: u64, bytes: usize) -> Vec<u8> {
    vec![(seed % 251) as u8 + 1; bytes]
}

fn consume(data: &[u8]) -> u64 {
    spin(CONSUME);
    data.iter().step_by(4096).map(|byte| *byte as u64).sum::<u64>() + data.len() as u64
}

/// Runs `graph` on `items` seeds under a heap watch and checks that every
/// item came out.
fn run(graph: PipelineGraph<u64, u64, String>, items: u64) -> HeapReport {
    let watch = HeapWatch::start();
    let pipefitter = Pipefitter::start(config(), graph).expect("pipeline starts");
    let sender = pipefitter.sender();
    let feeder = thread::spawn(move || {
        for seed in 0..items {
            if sender.send(seed).is_err() {
                break;
            }
        }
    });
    let receiver = pipefitter.receiver();
    let mut received = 0;
    while received < items {
        receiver.recv().expect("every item comes out");
        received += 1;
    }
    feeder.join().unwrap();
    drop(receiver);
    pipefitter.shutdown();
    pipefitter.join().expect("pipeline ends cleanly");
    watch.finish()
}

fn check(report: HeapReport, limit: u64, what: &str) {
    eprintln!("{what}: {report}, limit {:.1} MiB", limit as f64 / MIB as f64);
    report.assert_within(limit as usize, what);
}

fn control(report: HeapReport, limit: u64, what: &str) {
    eprintln!("{what} (unbounded control): {report}");
    assert!(
        report.growth() as u64 > 2 * limit,
        "{what}: the unbounded control rose only {report}; the test could not tell a bound from none"
    );
}

// ---------------------------------------------------------------------------
// Case 1: items on a charged link.
//
// The producer makes an item, then emits it on a link that charges a budget.
// The worker charges the item's expected weight (the smallest of the link's
// recent weights) before `process` runs, and `emit` takes that charge over,
// so an item is paid for before it is made: the limit is the budget itself.
// Before this, each producing worker could hold one uncharged item while it
// waited to emit.

fn charged_link_graph(scaler: Scaler, budget: Option<u64>) -> PipelineGraph<u64, u64, String> {
    let mut builder = builder(scaler);
    let budget = budget.map(|bytes| builder.budget("items", bytes));
    let make = inline_node(
        "make",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), seed: u64, ctx: &mut NodeContext<Vec<u8>, String>| {
            ctx.emit(make_item(seed, ITEM));
            Ok(())
        },
    )
    .into_node_spec();
    let take = inline_node(
        "take",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), item: Vec<u8>, ctx: &mut NodeContext<u64, String>| {
            ctx.emit(consume(&item));
            Ok(())
        },
    )
    .into_node_spec();
    let input = builder.input();
    let items = builder.add_node(input, producer_threads(make, scaler));
    if let Some(budget) = &budget {
        builder.weigh_link(items, |item: &Vec<u8>| item.capacity() as u64);
        builder.charge_link(items, budget);
    }
    let output = builder.add_node(items, consumer_threads(take, scaler));
    builder.finish(output)
}

#[test]
fn charged_link_stays_within_budget() {
    let _serial = serial();
    for scaler in SCALERS {
        for budget_mib in BUDGETS_MIB {
            let budget = budget_mib * MIB;
            let report = run(charged_link_graph(scaler, Some(budget)), ITEMS);
            let limit = budget + OVERHEAD;
            check(report, limit, &format!("charged link, {scaler:?}, {budget_mib} MiB"));
        }
    }
    let limit = BUDGETS_MIB[0] * MIB + MAX_PRODUCERS * ITEM as u64 + OVERHEAD;
    control(run(charged_link_graph(Scaler::Fixed, None), ITEMS), limit, "charged link");
}

/// The charged link in fixed mode, with `slow` of the four producers held up
/// before they make their first item. All four start before any item has been
/// weighed, so none can pay ahead for its first item; the slow ones finish
/// theirs after the others have filled the budget.
fn slow_first_items_graph(slow: u64, budget: u64) -> PipelineGraph<u64, u64, String> {
    let mut builder = builder(Scaler::Fixed);
    let budget = builder.budget("items", budget);
    let started = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let make = inline_node(
        "make",
        || -> Result<(), String> { Ok(()) },
        move |_: &mut (), seed: u64, ctx: &mut NodeContext<Vec<u8>, String>| {
            if started.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < slow {
                thread::sleep(Duration::from_millis(20));
            }
            ctx.emit(make_item(seed, ITEM));
            Ok(())
        },
    )
    .into_node_spec();
    let take = inline_node(
        "take",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), item: Vec<u8>, ctx: &mut NodeContext<u64, String>| {
            ctx.emit(consume(&item));
            Ok(())
        },
    )
    .into_node_spec();
    let input = builder.input();
    let items = builder.add_node(input, make.fixed_threads(MAX_PRODUCERS as usize));
    builder.weigh_link(items, |item: &Vec<u8>| item.capacity() as u64);
    builder.charge_link(items, &budget);
    let output = builder.add_node(items, take.fixed_threads(1));
    builder.finish(output)
}

/// Before any item has been weighed a worker cannot pay ahead. Workers that
/// start together then must not each make an unpaid first item.
#[test]
fn first_items_of_workers_that_start_together_stay_within_budget() {
    let _serial = serial();
    for slow in [1, 2, 3] {
        let budget = BUDGETS_MIB[0] * MIB;
        let report = run(slow_first_items_graph(slow, budget), ITEMS);
        check(report, budget + OVERHEAD, &format!("charged link, {slow} slow first items"));
    }
}

// ---------------------------------------------------------------------------
// Case 2: charge first, then allocate.
//
// The producer charges the item's bytes before it makes the item, and the
// charge travels with the item until the consumer drops it. Nothing is
// uncounted, so the limit is the budget itself.

struct Held {
    data: Vec<u8>,
    _charge: Option<Charge>,
}

fn charge_first_graph(scaler: Scaler, budget: Option<u64>) -> PipelineGraph<u64, u64, String> {
    let mut builder = builder(scaler);
    let budget: Option<Budget> = budget.map(|bytes| builder.budget("items", bytes));
    let make = inline_node(
        "make",
        || -> Result<(), String> { Ok(()) },
        move |_: &mut (), seed: u64, ctx: &mut NodeContext<Held, String>| {
            let charge = match &budget {
                Some(budget) => Some(budget.charge(ITEM as u64).map_err(|e| e.to_string())?),
                None => None,
            };
            ctx.emit(Held {
                data: make_item(seed, ITEM),
                _charge: charge,
            });
            Ok(())
        },
    )
    .into_node_spec();
    let take = inline_node(
        "take",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), item: Held, ctx: &mut NodeContext<u64, String>| {
            ctx.emit(consume(&item.data));
            Ok(())
        },
    )
    .into_node_spec();
    let input = builder.input();
    let items = builder.add_node(input, producer_threads(make, scaler));
    let output = builder.add_node(items, consumer_threads(take, scaler));
    builder.finish(output)
}

#[test]
fn charge_before_allocating_stays_within_budget() {
    let _serial = serial();
    for scaler in SCALERS {
        for budget_mib in BUDGETS_MIB {
            let budget = budget_mib * MIB;
            let report = run(charge_first_graph(scaler, Some(budget)), ITEMS);
            check(report, budget + OVERHEAD, &format!("charge first, {scaler:?}, {budget_mib} MiB"));
        }
    }
    let limit = BUDGETS_MIB[0] * MIB + OVERHEAD;
    control(run(charge_first_graph(Scaler::Fixed, None), ITEMS), limit, "charge first");
}

// ---------------------------------------------------------------------------
// Case 3: a bounded pool.
//
// Buffers come from a pool that is charged while each buffer exists and that
// makes no more than the budget holds. A buffer goes back to the pool when
// the consumer drops its lease.

fn pool_graph(scaler: Scaler, budget: Option<u64>) -> PipelineGraph<u64, u64, String> {
    let mut builder = builder(scaler);
    let limits = match budget {
        Some(bytes) => {
            let budget = builder.budget("buffers", bytes);
            PoolLimits::default().buffer_bytes(ITEM as u64).max_bytes(bytes).charged_to(&budget)
        }
        None => PoolLimits::opportunistic(),
    };
    let pool = Pool::new("buffers", limits, || vec![0u8; ITEM]);
    builder.track_pool(&pool);
    let make = inline_node(
        "make",
        || -> Result<(), String> { Ok(()) },
        move |_: &mut (), seed: u64, ctx: &mut NodeContext<pipefitter::PoolLease<Vec<u8>>, String>| {
            let mut buffer = pool.acquire().map_err(|e| e.to_string())?;
            buffer.fill((seed % 251) as u8 + 1);
            ctx.emit(buffer);
            Ok(())
        },
    )
    .into_node_spec();
    let take = inline_node(
        "take",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), buffer: pipefitter::PoolLease<Vec<u8>>, ctx: &mut NodeContext<u64, String>| {
            ctx.emit(consume(&buffer));
            Ok(())
        },
    )
    .into_node_spec();
    let input = builder.input();
    let items = builder.add_node(input, producer_threads(make, scaler));
    let output = builder.add_node(items, consumer_threads(take, scaler));
    builder.finish(output)
}

#[test]
fn bounded_pool_stays_within_budget() {
    let _serial = serial();
    for scaler in SCALERS {
        for budget_mib in BUDGETS_MIB {
            let budget = budget_mib * MIB;
            let report = run(pool_graph(scaler, Some(budget)), ITEMS);
            check(report, budget + OVERHEAD, &format!("pool, {scaler:?}, {budget_mib} MiB"));
        }
    }
    let limit = BUDGETS_MIB[0] * MIB + OVERHEAD;
    control(run(pool_graph(Scaler::Fixed, None), ITEMS), limit, "pool");
}

// ---------------------------------------------------------------------------
// Case 4: a cache under pressure.
//
// Items are looked up by key in a cache charged to the budget; neighbouring
// seeds share keys, so some lookups hit. Entries are charged before they are
// made, and evicted when the budget is short. An entry held downstream stays
// charged until it is dropped.

fn cache_graph(scaler: Scaler, budget: Option<u64>) -> PipelineGraph<u64, u64, String> {
    let mut builder = builder(scaler);
    let cache = budget.map(|bytes| {
        let budget = builder.budget("cache", bytes);
        let cache = Cache::<u64, Vec<u8>>::new("items", &budget);
        builder.track_cache(&cache);
        cache
    });
    let make = inline_node(
        "make",
        || -> Result<(), String> { Ok(()) },
        move |_: &mut (), seed: u64, ctx: &mut NodeContext<Arc<Vec<u8>>, String>| {
            let key = seed / 2;
            let item = match &cache {
                Some(cache) => cache
                    .get_or_make(&key, ITEM as u64, || -> Result<_, pipefitter::BudgetError> {
                        Ok(make_item(key, ITEM))
                    })
                    .map_err(|e| e.to_string())?,
                None => Arc::new(make_item(key, ITEM)),
            };
            ctx.emit(item);
            Ok(())
        },
    )
    .into_node_spec();
    let take = inline_node(
        "take",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), item: Arc<Vec<u8>>, ctx: &mut NodeContext<u64, String>| {
            ctx.emit(consume(&item));
            Ok(())
        },
    )
    .into_node_spec();
    let input = builder.input();
    let items = builder.add_node(input, producer_threads(make, scaler));
    let output = builder.add_node(items, consumer_threads(take, scaler));
    builder.finish(output)
}

#[test]
fn cache_under_pressure_stays_within_budget() {
    let _serial = serial();
    for scaler in SCALERS {
        for budget_mib in BUDGETS_MIB {
            let budget = budget_mib * MIB;
            let report = run(cache_graph(scaler, Some(budget)), ITEMS);
            check(report, budget + OVERHEAD, &format!("cache, {scaler:?}, {budget_mib} MiB"));
        }
    }
    let limit = BUDGETS_MIB[0] * MIB + OVERHEAD;
    control(run(cache_graph(Scaler::Fixed, None), ITEMS), limit, "cache");
}

// ---------------------------------------------------------------------------
// Case 5: keyed groups with reservations.
//
// Each group of PARTS items is admitted with a reservation for its result
// buffer; its parts travel on a charged link to a keyed node that fills the
// buffer and emits when the group is complete. Budget `work` holds both: a
// part of it for buffers, the rest for parts in flight.

const PARTS: u64 = 4;

struct Ticket {
    group: u64,
    reservation: Mutex<Option<Charge>>,
}

struct Part {
    ticket: Arc<Ticket>,
    data: Vec<u8>,
}

struct Combine;

struct GroupState {
    buffer: Vec<u8>,
    seen: u64,
    _reservation: Option<Charge>,
}

impl KeyedNode for Combine {
    type Input = Part;
    type Output = u64;
    type Error = String;
    type Key = u64;
    type KeyState = GroupState;

    fn key(&self, part: &Part) -> u64 {
        part.ticket.group
    }

    fn start_key(&self, _group: &u64) -> Result<GroupState, String> {
        Ok(GroupState {
            buffer: Vec::new(),
            seen: 0,
            _reservation: None,
        })
    }

    fn process(
        &self,
        _group: &u64,
        state: &mut GroupState,
        part: Part,
        _ctx: &mut NodeContext<u64, String>,
    ) -> Result<KeyStep, String> {
        if state.seen == 0 {
            // The reservation covers the buffer from here on.
            state._reservation = part.ticket.reservation.lock().unwrap().take();
            state.buffer.reserve_exact(ITEM * PARTS as usize);
        }
        spin(CONSUME);
        state.buffer.extend_from_slice(&part.data);
        state.seen += 1;
        Ok(if state.seen == PARTS { KeyStep::End } else { KeyStep::Continue })
    }

    fn end_key(&self, group: u64, state: GroupState, ctx: &mut NodeContext<u64, String>) -> Result<(), String> {
        ctx.emit(group + state.buffer.iter().step_by(4096).map(|b| *b as u64).sum::<u64>());
        Ok(())
    }
}

fn keyed_graph(scaler: Scaler, budget: Option<u64>) -> PipelineGraph<u64, u64, String> {
    let mut builder = builder(scaler);
    let group_bytes = ITEM as u64 * PARTS;
    let budgets = budget.map(|bytes| {
        let work = builder.budget("work", bytes);
        let parts_share = (bytes / 4).max(2 * ITEM as u64);
        let parts = builder.budget_within(&work, "parts", parts_share);
        let buffers = builder.budget_within(&work, "buffers", bytes - parts_share);
        (parts, buffers)
    });
    let buffers = budgets.as_ref().map(|(_, buffers)| buffers.clone());
    let admit = inline_node(
        "admit",
        || -> Result<(), String> { Ok(()) },
        move |_: &mut (), group: u64, ctx: &mut NodeContext<(Arc<Ticket>, u64), String>| {
            let reservation = match &buffers {
                Some(buffers) => Some(buffers.reserve(group_bytes).map_err(|e| e.to_string())?),
                None => None,
            };
            let ticket = Arc::new(Ticket {
                group,
                reservation: Mutex::new(reservation),
            });
            for index in 0..PARTS {
                ctx.emit((Arc::clone(&ticket), group * PARTS + index));
            }
            Ok(())
        },
    )
    .into_node_spec()
    .fixed_threads(1);
    let make = inline_node(
        "make",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), (ticket, seed): (Arc<Ticket>, u64), ctx: &mut NodeContext<Part, String>| {
            ctx.emit(Part {
                ticket,
                data: make_item(seed, ITEM),
            });
            Ok(())
        },
    )
    .into_node_spec();
    let combine = keyed_node("combine", Combine);
    let input = builder.input();
    let jobs = builder.add_node(input, admit);
    builder.bounded_link(jobs, 2 * PARTS as usize);
    let parts = builder.add_node(jobs, producer_threads(make, scaler));
    if let Some((parts_budget, _)) = &budgets {
        builder.weigh_link(parts, |part: &Part| part.data.capacity() as u64);
        builder.charge_link(parts, parts_budget);
    }
    let output = builder.add_node(parts, consumer_threads(combine, scaler));
    builder.finish(output)
}

#[test]
fn keyed_groups_with_reservations_stay_within_budget() {
    let _serial = serial();
    let groups = ITEMS / PARTS;
    for scaler in SCALERS {
        for budget_mib in BUDGETS_MIB {
            let budget = budget_mib * MIB;
            let report = run(keyed_graph(scaler, Some(budget)), groups);
            let limit = budget + MAX_PRODUCERS * ITEM as u64 + OVERHEAD;
            check(report, limit, &format!("keyed groups, {scaler:?}, {budget_mib} MiB"));
        }
    }
    let limit = BUDGETS_MIB[0] * MIB + MAX_PRODUCERS * ITEM as u64 + OVERHEAD;
    control(run(keyed_graph(Scaler::Fixed, None), groups), limit, "keyed groups");
}

// ---------------------------------------------------------------------------
// Case 6: mixed sizes on a byte-bounded link.
//
// Items from 1 byte to twice the link's byte bound. An item heavier than the
// whole bound is let in only when the link is empty, so the link holds at
// most its bound or one item, plus one uncharged item per producer.

fn mixed_size(seed: u64, bound: u64) -> usize {
    // A spread of sizes, with every 16th item larger than the bound.
    match seed % 16 {
        0 => (2 * bound) as usize,
        k => 1usize << (k % 21),
    }
}

fn mixed_graph(scaler: Scaler, bound: Option<u64>, sizes_for: u64) -> PipelineGraph<u64, u64, String> {
    let mut builder = builder(scaler);
    let make = inline_node(
        "make",
        || -> Result<(), String> { Ok(()) },
        move |_: &mut (), seed: u64, ctx: &mut NodeContext<Vec<u8>, String>| {
            ctx.emit(make_item(seed, mixed_size(seed, sizes_for)));
            Ok(())
        },
    )
    .into_node_spec();
    let take = inline_node(
        "take",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), item: Vec<u8>, ctx: &mut NodeContext<u64, String>| {
            ctx.emit(consume(&item));
            Ok(())
        },
    )
    .into_node_spec();
    let input = builder.input();
    let items = builder.add_node(input, producer_threads(make, scaler));
    if let Some(bound) = bound {
        builder.weigh_link(items, |item: &Vec<u8>| item.capacity() as u64);
        builder.byte_bounded_link(items, bound);
    }
    let output = builder.add_node(items, consumer_threads(take, scaler));
    builder.finish(output)
}

#[test]
fn mixed_sizes_stay_within_a_byte_bound() {
    let _serial = serial();
    for scaler in SCALERS {
        for bound_mib in BUDGETS_MIB {
            let bound = bound_mib * MIB;
            let largest = 2 * bound;
            let report = run(mixed_graph(scaler, Some(bound), bound), ITEMS);
            // The link: its bound, or one oversized item. Outside it: one
            // item per producer being made and one being consumed.
            let limit = bound.max(largest) + (MAX_PRODUCERS + 2) * largest + OVERHEAD;
            check(report, limit, &format!("mixed sizes, {scaler:?}, {bound_mib} MiB bound"));
        }
    }
    let bound = BUDGETS_MIB[0] * MIB;
    let limit = bound.max(2 * bound) + (MAX_PRODUCERS + 2) * 2 * bound + OVERHEAD;
    control(run(mixed_graph(Scaler::Fixed, None, bound), 4 * ITEMS), limit, "mixed sizes");
}
