//! The synthetic jobs: what a unit is, how heavy it is, how a batch is
//! launched, and how the host recomputes a unit's result to check it.

/// Units carry their id in the low 40 bits and, for `stream`, their weight
/// (KiB of payload) above.
pub const ID_BITS: u32 = 40;
pub const ID_MASK: u64 = (1 << ID_BITS) - 1;

pub fn unit_id(unit: u64) -> u32 {
    (unit & ID_MASK) as u32
}

pub fn unit_weight(unit: u64) -> usize {
    ((unit >> ID_BITS) as usize).max(1)
}

pub fn mix(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^= x >> 16;
    x
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Integer ALU per unit, cost fixed per unit: full batches best.
    Compute,
    /// FP32 FMA flat out: holds the GPU at full load and power.
    Burn,
    /// Units share a batch-wide table; past L2 every read goes to DRAM.
    Cliff,
    /// Payloads of 1 to `max_kib` KiB, weight in KiB: bound by PCIe.
    Stream,
    /// Compute with almost no work: a kernel of about 0.1 ms.
    Tiny,
    /// Warps of rays through a voxel grid: branchy, divergent, random reads.
    March,
}

impl Kind {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "compute" => Self::Compute,
            "burn" => Self::Burn,
            "cliff" => Self::Cliff,
            "stream" => Self::Stream,
            "tiny" => Self::Tiny,
            "march" => Self::March,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::Burn => "burn",
            Self::Cliff => "cliff",
            Self::Stream => "stream",
            Self::Tiny => "tiny",
            Self::March => "march",
        }
    }

    pub const ALL: [Kind; 6] = [Self::Compute, Self::Burn, Self::Cliff, Self::Stream, Self::Tiny, Self::March];
}

/// A job's settings. `capacity` is in weight (KiB for `stream`, units
/// otherwise).
#[derive(Clone, Debug)]
pub struct Job {
    pub kind: Kind,
    pub capacity: usize,
    /// compute, burn, tiny: iterations per thread.
    pub iters: u32,
    /// Threads per unit (block size).
    pub threads: u32,
    /// cliff: u32 words each unit adds to the shared table; hops per thread.
    pub words: u32,
    pub hops: u32,
    /// stream: largest payload in KiB; copy the payload back too.
    pub max_kib: u32,
    pub echo: bool,
    /// march: grid side and solid share in 1/1000; steps per ray.
    pub side: u32,
    pub solid_permille: u32,
    pub max_steps: u32,
}

impl Job {
    pub fn new(kind: Kind) -> Self {
        let base = Job {
            kind,
            capacity: 4096,
            iters: 256,
            threads: 128,
            words: 4096,
            hops: 64,
            max_kib: 64,
            echo: true,
            side: 256,
            solid_permille: 4,
            max_steps: 600,
        };
        match kind {
            Kind::Compute => Job { capacity: 4096, iters: 32_768, threads: 128, ..base },
            Kind::Burn => Job { capacity: 2048, iters: 65_536, threads: 256, ..base },
            Kind::Cliff => Job { capacity: 8192, threads: 128, words: 4096, hops: 512, ..base },
            Kind::Stream => Job { capacity: 64 * 1024, threads: 256, ..base },
            Kind::Tiny => Job { capacity: 64, iters: 64, threads: 64, ..base },
            Kind::March => Job { capacity: 4096, threads: 32, ..base },
        }
    }

    /// The most units one batch can hold (stream units weigh at least 1).
    pub fn max_units(&self) -> usize {
        self.capacity
    }

    /// Unit `id` as the feeder makes it: stream units get a weight.
    pub fn make_unit(&self, id: u64) -> u64 {
        match self.kind {
            Kind::Stream => {
                let kib = 1 + (mix(id as u32 ^ 0xA5A5_5A5A) % self.max_kib) as u64;
                id | (kib << ID_BITS)
            }
            _ => id,
        }
    }

    /// What the device should return for `units[at]` of a batch (`table` is
    /// the batch's units, needed by `cliff`; `payload_sum` by `stream`).
    /// `None` for `burn`, which is checked only by id.
    pub fn expected(&self, units: &[u64], at: usize, payload_sum: u32, grid: &[u8]) -> Option<u32> {
        let id = unit_id(units[at]);
        Some(match self.kind {
            Kind::Compute | Kind::Tiny => {
                let mut r = 0u32;
                for t in 0..self.threads {
                    let mut x = id.wrapping_mul(0x9E3779B9).wrapping_add(t);
                    for i in 0..self.iters {
                        x = mix(x.wrapping_add(i));
                    }
                    r ^= x;
                }
                r
            }
            Kind::Burn => return None,
            Kind::Cliff => {
                let size = units.len() as u64 * self.words as u64;
                let table = |at: u64| {
                    let owner = (at / self.words as u64) as usize;
                    let i = (at % self.words as u64) as u32;
                    mix(unit_id(units[owner]).wrapping_mul(0x01000193).wrapping_add(i))
                };
                let mut r = 0u32;
                for t in 0..self.threads {
                    let mut v = mix(id ^ t.wrapping_mul(0x85ebca6b));
                    let mut acc = 0u32;
                    for h in 0..self.hops {
                        let at = (v as u64 * 2654435761 + h as u64) % size;
                        v = table(at);
                        acc ^= v;
                    }
                    r ^= acc;
                }
                r
            }
            Kind::Stream => payload_sum.wrapping_add(id),
            Kind::March => {
                let side = self.side;
                let fs = side as f32;
                let mut r = 0u32;
                for t in 0..self.threads {
                    let h = mix(id.wrapping_mul(32).wrapping_add(t));
                    let h2 = mix(h);
                    let h3 = mix(h2);
                    let (mut x, mut y, mut z) = ((h % side) as f32 + 0.5, (h2 % side) as f32 + 0.5, 0.5f32);
                    let dx = ((h3 & 1023) as f32 - 511.5) / 1024.0;
                    let dy = (((h3 >> 10) & 1023) as f32 - 511.5) / 1024.0;
                    let dz = 1.0f32;
                    let (mut steps, mut hit) = (0u32, 0u32);
                    while steps < self.max_steps {
                        x += dx;
                        y += dy;
                        z += dz * 0.5;
                        if x < 0.0 || y < 0.0 || z < 0.0 || x >= fs || y >= fs || z >= fs {
                            break;
                        }
                        let (ix, iy, iz) = (x as u64, y as u64, z as u64);
                        if grid[((iz * side as u64 + iy) * side as u64 + ix) as usize] != 0 {
                            hit = 1;
                            break;
                        }
                        steps += 1;
                    }
                    r ^= mix(steps.wrapping_mul(2).wrapping_add(hit).wrapping_add(t));
                }
                r
            }
        })
    }

    /// The voxel grid for `march`: deterministic, `solid_permille` solid.
    pub fn grid(&self) -> Vec<u8> {
        if self.kind != Kind::March {
            return Vec::new();
        }
        let side = self.side as usize;
        (0..side * side * side)
            .map(|i| u8::from(mix(i as u32 ^ 0x5bd1e995) % 1000 < self.solid_permille))
            .collect()
    }
}

/// Payload word `i` of a `stream` slot buffer: fixed contents, so the host
/// can sum any unit's region without having written it per batch.
pub fn payload_word(i: usize) -> u32 {
    mix(i as u32 ^ 0x2545F491)
}
