//! The search behind [`super::Sizing::Tune`]: a pure state machine, with no
//! clock, fed one measured window at a time.
//!
//! A [`Climber`] holds a position on a ladder (the sizing target's steps, or
//! the spread rule's off and on) and a metric where higher is better (weight
//! per second; one over the turnaround). It holds for a dwell, then probes a
//! neighbour with four windows in the order A, B, B, A, and moves only if B
//! beats A by more than the dead band in both pairs. Probing waits for the
//! rate to be steady, gives up and goes home if the load changes under it,
//! backs off when nothing changes, and freezes after too many reversals.
//! One probe at a time per node, across devices and both uses: [`Lock`].

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};

/// What a tuner is doing now.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TuneState {
    /// Measuring the current setting before the next probe.
    #[default]
    Holding,
    /// Comparing the current setting with a neighbour.
    Probing,
    /// Both neighbours were found no better; holding with a longer dwell.
    Settled,
    /// The rate varied too much between windows to compare settings; holding.
    TooNoisy,
    /// Too many reversals; holding the setting for a long dwell.
    Frozen,
}

/// One decision a tuner made at the end of a probe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TuneDecision {
    /// The setting before and after (equal when it stayed). For sizing,
    /// targets in weight; for spreading, 0 is off and 1 is on.
    pub from: usize,
    /// The setting after the probe, in the same measure as `from`. Equal to
    /// `from` when the probe found the neighbour no better.
    pub to: usize,
    /// The metric in the A and B windows, in window order (A, B, B, A).
    pub windows: [f64; 4],
}

/// Counters and the recent decisions of one tuner.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TuneStats {
    /// What the tuner is doing now. Starts as [`TuneState::Holding`].
    pub state: TuneState,
    /// The current setting: the target in weight, or 0/1 for spreading.
    pub setting: usize,
    /// The metric of the last counting window.
    pub last_metric: f64,
    /// Probes started: comparisons of the current setting with a neighbour.
    /// Counts the probes later voided or cut short as well.
    pub probes: u64,
    /// Probes that ended with the setting moved to the neighbour.
    pub moves: u64,
    /// Moves in the direction opposite to the move before (up after down,
    /// or down after up). Four within the last 16 finished probes freeze
    /// the tuner.
    pub reversals: u64,
    /// Probes abandoned because the load changed under them.
    pub voided: u64,
    /// Probes cut short because B was far worse.
    pub cut: u64,
    /// Times the rate drifted away from the held rate.
    pub drifts: u64,
    /// The last 16 decisions, oldest first.
    pub recent: Vec<TuneDecision>,
}

/// One probe at a time per node.
#[derive(Default)]
pub(crate) struct Lock(AtomicUsize);

impl Lock {
    pub(crate) fn take(&self, id: usize) -> bool {
        self.0.compare_exchange(0, id + 1, Ordering::AcqRel, Ordering::Acquire).is_ok()
    }

    pub(crate) fn release(&self, id: usize) {
        let _ = self.0.compare_exchange(id + 1, 0, Ordering::AcqRel, Ordering::Acquire);
    }

    pub(crate) fn held_by_other(&self, id: usize) -> bool {
        let owner = self.0.load(Ordering::Acquire);
        owner != 0 && owner != id + 1
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Params {
    /// B must beat A by more than this share, in both pairs, to move.
    pub dead_band: f64,
    /// Counting windows to hold before a probe, at least [`DWELL_LEAST`];
    /// doubled after each probe that changes nothing, up to `max_dwell`.
    pub dwell: u32,
    pub max_dwell: u32,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            dead_band: 0.05,
            dwell: 8,
            max_dwell: 64,
        }
    }
}

/// The fewest windows from which a hold can tell the noise.
pub(crate) const DWELL_LEAST: u32 = 3;
/// How far windows may be apart, relative, whatever the dead band: with a
/// dead band of zero every real device would be too noisy to tune, and every
/// hold a drift.
const TOLERANCE_LEAST: f64 = 0.1;
/// A probe that has not finished within this many windows (skipped and
/// unclean ones included) is void.
const PROBE_LIMIT: u32 = 10;
/// Consecutive held windows outside twice the dead band that count as drift.
const DRIFT_RUN: u32 = 3;
/// A B window is cut short once this many completions show it under
/// `CUT_RATIO` of A.
pub(crate) const CUT_AFTER: u32 = 8;
const CUT_RATIO: f64 = 0.7;
/// Reversals within the last `REVERSAL_SPAN` probes that freeze the tuner.
const REVERSAL_CAP: usize = 4;
const REVERSAL_SPAN: usize = 16;
const RECENT: usize = 16;
/// How much of the pooled noise estimate carries over from one hold to the
/// next (about four holds of memory).
const NOISE_DECAY: f64 = 0.75;

/// One measured window.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Window {
    /// Higher is better.
    pub metric: f64,
    /// Passed the caller's gate (every slot busy for nearly all of it, or
    /// enough eligible submissions).
    pub counts: bool,
    /// Holds no work started under an earlier setting.
    pub clean: bool,
    /// Ended early by [`Climber::should_cut`].
    pub cut: bool,
}

#[derive(Clone, Copy, Debug)]
enum Mode {
    Hold { left: u32 },
    Probe { b: usize, pos: u8, windows: [f64; 4], spent: u32 },
    Frozen { left: u32 },
}

pub(crate) struct Climber {
    id: usize,
    /// The settings, by position.
    ladder: Vec<usize>,
    at: usize,
    params: Params,
    mode: Mode,
    /// Whether the neighbour below and above was found no better.
    marked: [bool; 2],
    dwell: u32,
    /// Metrics of the counting windows of the current hold.
    held: Vec<f64>,
    /// The mean of the last full hold, for drift.
    baseline: Option<f64>,
    /// One window's noise, relative, pooled over recent holds: squared
    /// consecutive differences (relative to each hold's mean) and their
    /// count, both decayed by `NOISE_DECAY` per hold. Pooling keeps one hold
    /// that happens to look quiet from letting a probe through.
    noise_sum: f64,
    noise_n: f64,
    noise: f64,
    drift_run: u32,
    /// The next clean window comes right after a change of setting: skip it.
    skip_next: bool,
    /// Direction of the last move (-1, 0, 1), and per recent probe whether it
    /// reversed.
    last_dir: i8,
    reversals: VecDeque<bool>,
    stats: TuneStats,
}

impl Climber {
    /// `ladder` in ascending order; starts at position `start`.
    pub(crate) fn new(id: usize, ladder: Vec<usize>, start: usize, params: Params) -> Self {
        assert!(ladder.len() >= 2 && start < ladder.len());
        let stats = TuneStats {
            setting: ladder[start],
            ..TuneStats::default()
        };
        Self {
            id,
            ladder,
            at: start,
            params,
            mode: Mode::Hold { left: params.dwell },
            marked: [false; 2],
            dwell: params.dwell,
            held: Vec::new(),
            baseline: None,
            noise_sum: 0.0,
            noise_n: 0.0,
            noise: 0.0,
            drift_run: 0,
            skip_next: false,
            last_dir: 0,
            reversals: VecDeque::new(),
            stats,
        }
    }

    /// The setting to use now.
    pub(crate) fn setting(&self) -> usize {
        match self.mode {
            Mode::Probe { b, pos: 1 | 2, .. } => self.ladder[b],
            _ => self.ladder[self.at],
        }
    }

    pub(crate) fn stats(&self) -> &TuneStats {
        &self.stats
    }

    #[cfg(test)]
    pub(crate) fn params(&self) -> Params {
        self.params
    }

    pub(crate) fn is_probing(&self) -> bool {
        matches!(self.mode, Mode::Probe { .. })
    }

    /// Ends a probe that has run too long (its windows stopped coming):
    /// back to A, nothing marked, lock released. Returns whether the
    /// setting changed.
    pub(crate) fn abandon(&mut self, lock: &Lock) -> bool {
        if !self.is_probing() {
            return false;
        }
        let before = self.setting();
        self.void_probe(lock);
        let after = self.setting();
        self.stats.setting = after;
        if after != before {
            self.skip_next = true;
        }
        after != before
    }

    /// While a B window runs: whether to end it now, after `completions`
    /// with metric `metric` so far, because B is far worse than A.
    pub(crate) fn should_cut(&self, metric: f64, completions: u32) -> bool {
        match self.mode {
            Mode::Probe { pos: 1 | 2, windows, .. } if !self.skip_next => {
                completions >= CUT_AFTER && metric < CUT_RATIO * windows[0]
            }
            _ => false,
        }
    }

    /// Feeds one finished window. Returns whether the setting changed.
    pub(crate) fn window(&mut self, window: Window, lock: &Lock) -> bool {
        let before = self.setting();
        self.step(window, lock);
        let after = self.setting();
        self.stats.setting = after;
        if after != before {
            self.skip_next = true;
        }
        after != before
    }

    fn step(&mut self, window: Window, lock: &Lock) {
        if let Mode::Probe { ref mut spent, .. } = self.mode {
            *spent += 1;
        }
        let usable = window.clean && !std::mem::take(&mut self.skip_next) || window.cut;
        if !usable {
            self.check_probe_limit(lock);
            return;
        }
        let counts = window.counts && !lock.held_by_other(self.id);
        match self.mode {
            Mode::Hold { left } => {
                if !counts {
                    return;
                }
                self.stats.last_metric = window.metric;
                self.held.push(window.metric);
                if self.drifted(window.metric) {
                    return;
                }
                if left <= 1 {
                    self.end_hold(lock);
                } else {
                    self.mode = Mode::Hold { left: left - 1 };
                }
            }
            Mode::Frozen { left } => {
                if !counts {
                    return;
                }
                self.stats.last_metric = window.metric;
                if left <= 1 {
                    self.reversals.clear();
                    self.start_hold(self.dwell, TuneState::Holding);
                } else {
                    self.mode = Mode::Frozen { left: left - 1 };
                }
            }
            Mode::Probe { b, pos, mut windows, spent } => {
                // At B a device may outrun its supply: its batches are no
                // longer full, or it waits for work. What it did is then the
                // least it can do there, and if that beats A, which counted,
                // B is better.
                let outran = matches!(pos, 1 | 2) && window.metric > windows[0] * self.band();
                if !counts && !outran {
                    // The load changed under the probe: go home. Where this
                    // happens to every probe (a device at the edge of being
                    // the limit) they get fewer.
                    self.dwell = (self.dwell * 2).min(self.params.max_dwell);
                    self.void_probe(lock);
                    return;
                }
                if window.cut {
                    self.stats.cut += 1;
                    windows[pos as usize] = window.metric;
                    self.finish_probe(b, windows, false, lock);
                    return;
                }
                self.stats.last_metric = window.metric;
                windows[pos as usize] = window.metric;
                if pos == 3 {
                    let band = self.band();
                    let wins = windows[1] > windows[0] * band && windows[2] > windows[3] * band;
                    self.finish_probe(b, windows, wins, lock);
                } else {
                    self.mode = Mode::Probe { b, pos: pos + 1, windows, spent };
                    self.check_probe_limit(lock);
                }
            }
        }
    }

    /// What B over A has to be. The margin widens with the measured noise,
    /// so a small gain must be clear of it and a large one still shows.
    fn band(&self) -> f64 {
        1.0 + self.params.dead_band + self.noise
    }

    /// How far windows may be apart before they count as noisy or drifting.
    fn tolerance(&self) -> f64 {
        (2.0 * self.params.dead_band).max(TOLERANCE_LEAST)
    }

    fn check_probe_limit(&mut self, lock: &Lock) {
        if let Mode::Probe { spent, .. } = self.mode
            && spent >= PROBE_LIMIT
        {
            self.void_probe(lock);
        }
    }

    /// Three held windows in a row far from the last hold's mean: the load
    /// changed. Clear the marks and hold again, with a shorter dwell (but
    /// not back to the shortest, so a wandering rate cannot keep it short).
    fn drifted(&mut self, metric: f64) -> bool {
        let Some(baseline) = self.baseline else {
            return false;
        };
        if baseline > 0.0 && (metric / baseline - 1.0).abs() > self.tolerance() {
            self.drift_run += 1;
        } else {
            self.drift_run = 0;
        }
        if self.drift_run < DRIFT_RUN {
            return false;
        }
        self.stats.drifts += 1;
        self.drift_run = 0;
        self.baseline = None;
        self.marked = [false; 2];
        self.dwell = (self.dwell / 2).max(self.params.dwell);
        self.start_hold(self.dwell, TuneState::Holding);
        true
    }

    fn start_hold(&mut self, left: u32, state: TuneState) {
        self.held.clear();
        self.mode = Mode::Hold { left: left.max(1) };
        self.stats.state = state;
    }

    fn end_hold(&mut self, lock: &Lock) {
        let n = self.held.len();
        if n >= 3 {
            let mean = self.held.iter().sum::<f64>() / n as f64;
            // A probe compares neighbouring windows, so what matters is how
            // much one window differs from the next: the spread of
            // consecutive differences, over √2, is one window's noise.
            // Independent jitter and slow wander both show in it, to the
            // extent each would bias a pair.
            if mean <= 0.0 {
                self.start_hold(self.dwell, TuneState::TooNoisy);
                return;
            }
            let diffs = self.held.windows(2).map(|w| ((w[1] - w[0]) / mean).powi(2)).sum::<f64>();
            self.noise_sum = self.noise_sum * NOISE_DECAY + diffs;
            self.noise_n = self.noise_n * NOISE_DECAY + (n - 1) as f64;
            self.noise = (self.noise_sum / (2.0 * self.noise_n)).sqrt();
            self.baseline = Some(mean);
            if self.noise > self.tolerance() {
                self.start_hold(self.dwell, TuneState::TooNoisy);
                return;
            }
        }
        let above = self.at + 1 < self.ladder.len();
        let below = self.at > 0;
        if (!above || self.marked[1]) && (!below || self.marked[0]) {
            // Settled: look again, above first.
            self.marked = [false; 2];
        }
        let b = if above && !self.marked[1] { self.at + 1 } else { self.at - 1 };
        if !lock.take(self.id) {
            // Another device is probing: try again next window.
            self.held.clear();
            self.mode = Mode::Hold { left: 1 };
            return;
        }
        self.stats.probes += 1;
        self.stats.state = TuneState::Probing;
        self.mode = Mode::Probe { b, pos: 0, windows: [0.0; 4], spent: 0 };
    }

    fn void_probe(&mut self, lock: &Lock) {
        lock.release(self.id);
        self.stats.voided += 1;
        self.start_hold(self.dwell, TuneState::Holding);
    }

    fn finish_probe(&mut self, b: usize, windows: [f64; 4], wins: bool, lock: &Lock) {
        lock.release(self.id);
        let from = self.ladder[self.at];
        let side = usize::from(b > self.at);
        if wins {
            let dir: i8 = if b > self.at { 1 } else { -1 };
            let reversed = self.last_dir != 0 && dir != self.last_dir;
            self.last_dir = dir;
            self.at = b;
            self.stats.moves += 1;
            if reversed {
                self.stats.reversals += 1;
            }
            self.push_reversal(reversed);
            // The setting just left is known to be worse; the next step the
            // same way is probed straight after the settling window.
            self.marked = [false; 2];
            self.marked[1 - side] = true;
            self.dwell = self.params.dwell;
            self.baseline = None;
            if self.reversals.iter().filter(|r| **r).count() >= REVERSAL_CAP {
                self.held.clear();
                self.mode = Mode::Frozen { left: self.params.max_dwell };
                self.stats.state = TuneState::Frozen;
            } else {
                self.start_hold(1, TuneState::Holding);
            }
        } else {
            self.marked[side] = true;
            self.push_reversal(false);
            self.dwell = (self.dwell * 2).min(self.params.max_dwell);
            let settled = (self.at + 1 >= self.ladder.len() || self.marked[1])
                && (self.at == 0 || self.marked[0]);
            let state = if settled { TuneState::Settled } else { TuneState::Holding };
            self.start_hold(self.dwell, state);
        }
        let decision = TuneDecision {
            from,
            to: self.ladder[self.at],
            windows,
        };
        if self.stats.recent.len() == RECENT {
            self.stats.recent.remove(0);
        }
        self.stats.recent.push(decision);
    }

    fn push_reversal(&mut self, reversed: bool) {
        self.reversals.push_back(reversed);
        if self.reversals.len() > REVERSAL_SPAN {
            self.reversals.pop_front();
        }
    }
}

/// The sizing ladder: `capacity × 2^(−k/2)`, rounded, without duplicates,
/// down to `floor`, in ascending order. `None` when fewer than three steps
/// are left (nothing worth tuning).
pub(crate) fn ladder(capacity: usize, floor: usize) -> Option<Vec<usize>> {
    let floor = floor.max(1);
    let mut steps = Vec::new();
    let mut k = 0;
    loop {
        let step = (capacity as f64 * 2f64.powf(-(k as f64) / 2.0)).round() as usize;
        if step < floor || step == 0 {
            break;
        }
        if steps.last() != Some(&step) {
            steps.push(step);
        }
        k += 1;
        if k > 128 {
            break;
        }
    }
    steps.reverse();
    (steps.len() >= 3).then_some(steps)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small seeded generator, so the trials are repeatable.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }

        /// Standard normal (Box-Muller).
        fn normal(&mut self) -> f64 {
            let u = self.next().max(1e-12);
            let v = self.next();
            (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
        }
    }

    /// How the rate varies between windows.
    #[derive(Clone, Copy)]
    enum Noise {
        /// Independent per window, this standard deviation.
        Jitter(f64),
        /// A wandering factor: AR(1) with this standard deviation and this
        /// correlation between windows (0.9 slow, 0.5 fast), plus 1 % jitter.
        Wander(f64, f64),
        /// The rate rises by this share per window.
        Ramp(f64),
    }

    struct Sim {
        rng: Rng,
        noise: Noise,
        level: f64,
        window: u64,
    }

    impl Sim {
        fn factor(&mut self) -> f64 {
            self.window += 1;
            match self.noise {
                Noise::Jitter(sd) => 1.0 + sd * self.rng.normal(),
                Noise::Wander(sd, rho) => {
                    self.level = rho * self.level + sd * (1.0 - rho * rho).sqrt() * self.rng.normal();
                    (1.0 + self.level) * (1.0 + 0.01 * self.rng.normal())
                }
                Noise::Ramp(per) => 1.0 + per * self.window as f64,
            }
        }
    }

    /// Weight per second at target `w` for a device whose submission costs
    /// `overhead + w` (the usual curve: full batches are best).
    fn monotone(overhead: f64) -> impl Fn(usize) -> f64 {
        move |w| w as f64 / (overhead + w as f64)
    }

    /// Each unit beyond `cliff` costs three times as much (occupancy or a
    /// cache running out), so the rate falls above it.
    fn cliff(overhead: f64, cliff: usize) -> impl Fn(usize) -> f64 {
        move |w| {
            let beyond = w.saturating_sub(cliff) as f64;
            w as f64 / (overhead + (w as f64 - beyond) + 3.0 * beyond)
        }
    }

    /// Runs one tuner for `windows` windows; returns where it ended and the
    /// mean rate relative to staying at `best`.
    fn run(
        curve: &dyn Fn(usize) -> f64,
        noise: Noise,
        seed: u64,
        windows: u32,
        best: usize,
    ) -> (usize, f64, TuneStats) {
        let ladder = ladder(512, 32).unwrap();
        let top = ladder.len() - 1;
        let mut climber = Climber::new(0, ladder, top, Params::default());
        let lock = Lock::default();
        let mut sim = Sim { rng: Rng(seed * 2654435761 + 1), noise, level: 0.0, window: 0 };
        let mut total = 0.0;
        let mut ideal = 0.0;
        for _ in 0..windows {
            let factor = sim.factor();
            let rate = curve(climber.setting()) * factor;
            total += rate;
            ideal += curve(best) * factor;
            climber.window(Window { metric: rate, counts: true, clean: true, cut: false }, &lock);
        }
        (climber.setting(), total / ideal, climber.stats().clone())
    }

    /// Prints the protocol's cost and false moves in the review's cases.
    /// `cargo test --features device --lib tune_report -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn tune_report() {
        let cases: [(&str, Noise); 6] = [
            ("jitter 2 %", Noise::Jitter(0.02)),
            ("wander 5 % slow", Noise::Wander(0.05, 0.9)),
            ("wander 10 % slow", Noise::Wander(0.10, 0.9)),
            ("wander 10 % fast", Noise::Wander(0.10, 0.5)),
            ("wander 5 % fast", Noise::Wander(0.05, 0.5)),
            ("jitter 5 %", Noise::Jitter(0.05)),
        ];
        println!("overhead | noise | lost mean | lost worst 5 % | ended below | TooNoisy at end");
        for overhead in [0.02, 0.05, 0.20] {
            for (name, noise) in cases {
                let mut losses = Vec::new();
                let mut low = 0;
                let mut noisy = 0;
                for seed in 0..400 {
                    let (at, share, stats) = run(&monotone(512.0 * overhead), noise, seed, 2400, 512);
                    losses.push(1.0 - share);
                    low += usize::from(at != 512);
                    noisy += usize::from(stats.state == TuneState::TooNoisy);
                }
                losses.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let mean = losses.iter().sum::<f64>() / 400.0;
                println!(
                    "{:>4.0} % | {name} | {:.2} % | {:.2} % | {:.1} % | {:.1} %",
                    overhead * 100.0,
                    mean * 100.0,
                    losses[380] * 100.0,
                    low as f64 / 4.0,
                    noisy as f64 / 4.0
                );
            }
        }
        for (name, noise) in cases {
            let mut found = 0;
            let mut share_sum = 0.0;
            for seed in 0..400 {
                let (at, share, _) = run(&cliff(25.6, 181), noise, seed, 2400, 181);
                found += usize::from(at == 181);
                share_sum += share;
            }
            println!(
                "cliff at 181 | {name} | best step {:.1} % of runs | rate {:.3} of the best",
                found as f64 / 4.0,
                share_sum / 400.0
            );
        }
    }

    #[test]
    fn the_ladder_has_half_octave_steps_and_no_duplicates() {
        assert_eq!(ladder(512, 32).unwrap(), vec![32, 45, 64, 91, 128, 181, 256, 362, 512]);
        assert_eq!(ladder(8, 1).unwrap(), vec![1, 2, 3, 4, 6, 8]);
        assert_eq!(ladder(2, 1), None);
        assert_eq!(ladder(512, 512), None);
    }

    /// Runs 300 trials; returns the share that ended below capacity, the
    /// mean loss, the loss of the worst 5 %, and the share ending TooNoisy.
    fn trials(overhead: f64, noise: Noise) -> (f64, f64, f64, f64) {
        let mut losses = Vec::new();
        let mut low = 0;
        let mut noisy = 0;
        for seed in 0..300 {
            let (at, share, stats) = run(&monotone(512.0 * overhead), noise, seed, 2400, 512);
            losses.push(1.0 - share);
            low += usize::from(at != 512);
            noisy += usize::from(stats.state == TuneState::TooNoisy);
        }
        losses.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mean = losses.iter().sum::<f64>() / 300.0;
        (low as f64 / 300.0, mean, losses[285], noisy as f64 / 300.0)
    }

    #[test]
    fn a_monotone_curve_costs_little_to_watch() {
        // Full batches are best. Probing costs a little; false moves must be
        // rare under jitter and cheap under the review's 10 % slow wander
        // (which, without the noise-widened margin, lost 0.5 % and left a
        // quarter of runs below capacity at 5 % overhead).
        for (overhead, noise, most_low, most_lost, worst_lost) in [
            (0.05, Noise::Jitter(0.02), 0.01, 0.002, 0.002),
            (0.05, Noise::Jitter(0.03), 0.05, 0.004, 0.01),
            (0.05, Noise::Wander(0.10, 0.9), 0.25, 0.004, 0.015),
            (0.02, Noise::Wander(0.10, 0.9), 0.35, 0.003, 0.012),
            // Fast wander: the review's worst case (79 % ending below).
            (0.05, Noise::Wander(0.10, 0.5), 0.45, 0.008, 0.025),
        ] {
            let (low, lost, worst, _) = trials(overhead, noise);
            assert!(low <= most_low, "{overhead} {:?}: {low} ended below", noise_name(noise));
            assert!(lost <= most_lost, "{overhead} {:?}: lost {lost}", noise_name(noise));
            assert!(worst <= worst_lost, "{overhead} {:?}: worst {worst}", noise_name(noise));
        }
    }

    #[test]
    fn heavy_noise_holds_and_says_so() {
        // Windows varying 15 %: no comparison is trustworthy. A hold that
        // happens to look quiet still lets a probe through, against a margin
        // widened by the noise, so the tuner must not wander off.
        let (low, lost, _, noisy) = trials(0.05, Noise::Jitter(0.15));
        assert!(noisy >= 0.3, "TooNoisy in {noisy}");
        assert!(low <= 0.05, "{low} ended below");
        assert!(lost <= 0.01, "lost {lost}");
    }

    fn noise_name(noise: Noise) -> String {
        match noise {
            Noise::Jitter(sd) => format!("jitter {sd}"),
            Noise::Wander(sd, rho) => format!("wander {sd} at {rho}"),
            Noise::Ramp(per) => format!("ramp {per}"),
        }
    }

    #[test]
    fn a_ramp_does_not_move_a_flat_curve() {
        // A/B/B/A cancels a steady rise of 6 % per window (A/B/A/B moved in
        // 46 % of probes in the review's simulation).
        let flat = |_: usize| 1.0;
        for seed in 0..50 {
            let (at, _, stats) = run(&flat, Noise::Ramp(0.06), seed, 200, 512);
            assert_eq!(at, 512, "seed {seed}: {stats:?}");
            assert_eq!(stats.moves, 0);
        }
    }

    #[test]
    fn a_ramp_during_a_probe_does_not_move_it() {
        // Steady while holding, then the rate rises 6 % per window during the
        // probe (a warm-up, another job winding down). In A, B, B, A order
        // the rise favours A in one pair and B in the other.
        let lock = Lock::default();
        let mut c = Climber::new(0, vec![1, 2, 3], 2, Params::default());
        let steady = Window { metric: 1.0, counts: true, clean: true, cut: false };
        for _ in 0..8 {
            c.window(steady, &lock);
        }
        assert_eq!(c.stats().state, TuneState::Probing);
        let mut level = 1.0;
        while c.stats().state == TuneState::Probing {
            level *= 1.06;
            c.window(Window { metric: level, ..steady }, &lock);
        }
        assert_eq!(c.stats().moves, 0, "{:?}", c.stats());
        assert_eq!(c.setting(), 3);
    }

    #[test]
    fn a_cliff_is_found_and_held() {
        // Cost per unit triples above 181: the best step is 181.
        let mut found = 0;
        let mut gain = 0.0;
        for seed in 0..200 {
            let (at, share, _) = run(&cliff(25.6, 181), Noise::Jitter(0.02), seed, 2400, 181);
            found += usize::from(at == 181);
            gain += share;
        }
        assert!(found >= 190, "found the best step in {found} of 200");
        assert!(gain / 200.0 > 0.9, "rate {:.3} of the best", gain / 200.0);
    }

    #[test]
    fn a_probe_interrupted_by_a_load_change_goes_home() {
        let lock = Lock::default();
        let mut c = Climber::new(0, vec![1, 2, 3], 2, Params::default());
        let steady = Window { metric: 1.0, counts: true, clean: true, cut: false };
        for _ in 0..8 {
            c.window(steady, &lock);
        }
        assert_eq!(c.stats().state, TuneState::Probing);
        c.window(steady, &lock); // A
        assert_eq!(c.setting(), 2, "B is the step below");
        c.window(steady, &lock); // skipped: the first window after a switch
        c.window(Window { counts: false, ..steady }, &lock);
        assert_eq!(c.setting(), 3, "back home");
        assert_eq!(c.stats().voided, 1);
        assert!(!lock.held_by_other(1), "lock released");
    }

    /// Feeds windows of `metric(setting)`, which count where `counts` says.
    fn feed(c: &mut Climber, windows: usize, metric: impl Fn(usize) -> f64, counts: impl Fn(usize) -> bool) {
        let lock = Lock::default();
        for _ in 0..windows {
            let at = c.setting();
            c.window(Window { metric: metric(at), counts: counts(at), clean: true, cut: false }, &lock);
        }
    }

    #[test]
    fn a_step_at_which_the_device_outruns_its_supply_is_taken() {
        // At 1 the device is the limit. At 2 and 3 it is a fifth faster, more
        // than arrives, so its batches are not full and no window counts.
        let mut c = Climber::new(0, vec![1, 2, 3], 0, Params::default());
        feed(&mut c, 400, |at| if at == 1 { 1.0 } else { 1.2 }, |at| at == 1);
        assert_eq!((c.setting(), c.stats().moves), (2, 1), "{:?}", c.stats());
    }

    #[test]
    fn probes_that_always_have_to_be_given_up_get_fewer() {
        // The step above is no faster, and its windows do not count.
        let mut c = Climber::new(0, vec![1, 2, 3], 0, Params::default());
        feed(&mut c, 2_000, |_| 1.0, |at| at == 1);
        let stats = c.stats();
        assert_eq!((c.setting(), stats.moves), (1, 0), "{stats:?}");
        // A probe each 8 + 3 windows without the backing off: 180 of them.
        assert!((5..=40).contains(&stats.voided), "{stats:?}");
    }

    #[test]
    fn a_dead_band_of_zero_takes_small_gains_and_not_noise() {
        let params = Params { dead_band: 0.0, dwell: DWELL_LEAST, ..Params::default() };
        let mut ended = [0; 2];
        for (side, gain) in [1.0, 1.05].into_iter().enumerate() {
            for seed in 0..50 {
                let mut rng = Rng(seed * 2654435761 + 1);
                let lock = Lock::default();
                let mut c = Climber::new(0, vec![1, 2], 0, params);
                for _ in 0..400 {
                    let metric = (1.0 + 0.01 * rng.normal()) * if c.setting() == 2 { gain } else { 1.0 };
                    c.window(Window { metric, counts: true, clean: true, cut: false }, &lock);
                }
                assert_ne!(c.stats().state, TuneState::TooNoisy);
                ended[side] += usize::from(c.setting() == 2);
            }
        }
        // Between equals it stays or moves by chance; five per cent it finds.
        assert!(ended[1] >= 48, "{ended:?}");
        // Noise beyond any use is still told.
        let mut c = Climber::new(0, vec![1, 2], 0, params);
        let mut rng = Rng(5);
        let lock = Lock::default();
        for _ in 0..DWELL_LEAST {
            let metric = 1.0 + 0.5 * rng.next();
            c.window(Window { metric, counts: true, clean: true, cut: false }, &lock);
        }
        assert_eq!(c.stats().state, TuneState::TooNoisy, "{:?}", c.stats());
    }

    #[test]
    fn a_far_worse_b_window_is_cut_short() {
        let lock = Lock::default();
        let mut c = Climber::new(0, vec![1, 2, 3], 2, Params::default());
        let steady = Window { metric: 1.0, counts: true, clean: true, cut: false };
        for _ in 0..9 {
            c.window(steady, &lock);
        }
        c.window(steady, &lock); // skipped
        assert!(!c.should_cut(0.5, CUT_AFTER - 1));
        assert!(c.should_cut(0.5, CUT_AFTER));
        assert!(!c.should_cut(0.9, CUT_AFTER));
        c.window(Window { metric: 0.5, cut: true, ..steady }, &lock);
        assert_eq!(c.setting(), 3);
        assert_eq!(c.stats().cut, 1);
        assert_eq!(c.stats().recent.last().unwrap().to, 3);
    }

    #[test]
    fn a_cut_window_that_fails_the_gate_voids_the_probe() {
        // B looked far worse only because supply dropped: not a verdict on B.
        let lock = Lock::default();
        let mut c = Climber::new(0, vec![1, 2, 3], 2, Params::default());
        let steady = Window { metric: 1.0, counts: true, clean: true, cut: false };
        for _ in 0..10 {
            c.window(steady, &lock);
        }
        c.window(Window { metric: 0.5, cut: true, counts: false, ..steady }, &lock);
        assert_eq!(c.setting(), 3);
        assert_eq!((c.stats().voided, c.stats().cut), (1, 0));
    }

    #[test]
    fn only_one_climber_probes_at_a_time() {
        let lock = Lock::default();
        let mut a = Climber::new(0, vec![1, 2, 3], 2, Params::default());
        let mut b = Climber::new(1, vec![1, 2, 3], 2, Params::default());
        let steady = Window { metric: 1.0, counts: true, clean: true, cut: false };
        for _ in 0..200 {
            a.window(steady, &lock);
            b.window(steady, &lock);
            let probing = [&a, &b].iter().filter(|c| c.stats().state == TuneState::Probing).count();
            assert!(probing <= 1);
        }
        assert!(a.stats().probes > 0 && b.stats().probes > 0, "both got turns");
    }

    #[test]
    fn reversals_freeze_the_tuner() {
        // Alternate which neighbour is better on every probe.
        let lock = Lock::default();
        let mut c = Climber::new(0, vec![1, 2, 3, 4, 5], 2, Params { dwell: 1, ..Params::default() });
        let mut good_up = true;
        for _ in 0..2000 {
            let s = c.setting();
            let metric = if (s > 3) == good_up || (s == 3 && !good_up) { 2.0 } else { 1.0 };
            let before = c.stats().moves;
            c.window(Window { metric, counts: true, clean: true, cut: false }, &lock);
            if c.stats().moves > before {
                good_up = !good_up;
            }
            if c.stats().state == TuneState::Frozen {
                break;
            }
        }
        assert_eq!(c.stats().state, TuneState::Frozen, "{:?}", c.stats());
        assert!(c.stats().reversals >= REVERSAL_CAP as u64);
    }

    #[test]
    fn spread_as_a_two_step_ladder_switches_on_only_when_clearly_better() {
        let lock = Lock::default();
        // On is 20 % better: switches on. On is 2 % better: stays off.
        for (gain, expect) in [(1.2, 1), (1.02, 0)] {
            let mut c = Climber::new(0, vec![0, 1], 0, Params::default());
            let mut rng = Rng(7);
            for _ in 0..400 {
                let base = 1.0 + 0.01 * rng.normal();
                let metric = if c.setting() == 1 { base * gain } else { base };
                c.window(Window { metric, counts: true, clean: true, cut: false }, &lock);
            }
            assert_eq!(c.setting(), expect, "gain {gain}: {:?}", c.stats());
        }
    }
}
