// Synthetic jobs for Pipefitter device nodes. Every kernel takes the batch's
// units (u64: id in the low 40 bits, a weight above) and writes one u32 per
// unit that the host can recompute, so results are checked, not trusted.
// Integer arithmetic throughout, except `burn` and `march`, which are built
// with fmad off so the host can follow `march` exactly.

typedef unsigned int u32;
typedef unsigned long long u64;

#define ID_MASK 0xFFFFFFFFFFull

__device__ __forceinline__ u32 mix(u32 x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Block-wide xor reduction; blockDim.x a multiple of 32, at most 1024.
__device__ u32 block_xor(u32 v) {
    __shared__ u32 warps[32];
    for (int o = 16; o > 0; o >>= 1) v ^= __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) warps[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        v = threadIdx.x < (blockDim.x >> 5) ? warps[threadIdx.x] : 0u;
        for (int o = 16; o > 0; o >>= 1) v ^= __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

// compute: integer ALU, one block per unit, `iters` dependent hashes per
// thread. Cost per unit is fixed; small batches leave SMs idle.
extern "C" __global__ void compute(const u64* units, u32 n, u32* out, u32 iters) {
    u32 u = blockIdx.x;
    if (u >= n) return;
    u32 id = (u32)(units[u] & ID_MASK);
    u32 x = id * 0x9E3779B9u + threadIdx.x;
    for (u32 i = 0; i < iters; ++i) x = mix(x + i);
    u32 r = block_xor(x);
    if (threadIdx.x == 0) out[u] = r;
}

// burn: FP32 FMA, eight independent chains per thread for ILP: as close to
// peak arithmetic and power as a simple kernel gets. Not checked bit for bit
// (only that every unit came back).
extern "C" __global__ void burn(const u64* units, u32 n, u32* out, u32 iters) {
    u32 u = blockIdx.x;
    if (u >= n) return;
    u32 id = (u32)(units[u] & ID_MASK);
    float a[8];
    for (int k = 0; k < 8; ++k) a[k] = 1.0f + (float)((id + threadIdx.x + k) & 255) * 1e-3f;
    const float m = 0.999999f, c = 1e-7f;
    for (u32 i = 0; i < iters; ++i) {
#pragma unroll
        for (int k = 0; k < 8; ++k) a[k] = fmaf(a[k], m, c);
    }
    float s = a[0] + a[1] + a[2] + a[3] + a[4] + a[5] + a[6] + a[7];
    u32 r = block_xor(__float_as_uint(s) & 1u);
    if (threadIdx.x == 0) out[u] = id ^ r;
}

// cliff, phase 1: each unit writes `words` u32 of its own into a table that
// the whole batch shares (table[u * words + i]).
extern "C" __global__ void cliff_fill(const u64* units, u32 n, u32* table, u32 words) {
    u32 u = blockIdx.x;
    if (u >= n) return;
    u32 id = (u32)(units[u] & ID_MASK);
    for (u32 i = threadIdx.x; i < words; i += blockDim.x) table[(u64)u * words + i] = mix(id * 0x01000193u + i);
}

// cliff, phase 2: each thread follows `hops` dependent reads across the whole
// batch's table. Once the table (units x words x 4 bytes) outgrows L2, every
// hop goes to DRAM: cost per unit steps up with the batch, a real hardware
// cliff, not a modelled one.
extern "C" __global__ void cliff_probe(const u64* units, u32 n, const u32* table, u32 words, u32 hops, u32* out) {
    u32 u = blockIdx.x;
    if (u >= n) return;
    u32 id = (u32)(units[u] & ID_MASK);
    u64 size = (u64)n * words;
    u32 v = mix(id ^ (threadIdx.x * 0x85ebca6bu));
    u32 acc = 0;
    for (u32 h = 0; h < hops; ++h) {
        u64 at = ((u64)v * 2654435761ull + h) % size;
        v = table[at];
        acc ^= v;
    }
    u32 r = block_xor(acc);
    if (threadIdx.x == 0) out[u] = r;
}

// stream: each unit is a payload of `weight` KiB copied in (and optionally
// out); the kernel sums it. Bound by PCIe, not the SMs.
extern "C" __global__ void stream_sum(const u64* units, const u32* offsets, u32 n, const u32* payload, u32* echo, u32* out) {
    u32 u = blockIdx.x;
    if (u >= n) return;
    u32 id = (u32)(units[u] & ID_MASK);
    u32 begin = offsets[u], end = offsets[u + 1];
    u32 s = 0;
    for (u32 i = begin + threadIdx.x; i < end; i += blockDim.x) {
        u32 w = payload[i];
        s += w;
        if (echo) echo[i] = w ^ id;
    }
    // A sum, not an xor: reduce with atomics in shared memory.
    __shared__ u32 total;
    if (threadIdx.x == 0) total = 0;
    __syncthreads();
    atomicAdd(&total, s);
    __syncthreads();
    if (threadIdx.x == 0) out[u] = total + id;
}

// march: one warp of rays per unit through a voxel grid of side `side`
// (bytes, nonzero = solid), uploaded once per device. Branchy, divergent,
// random reads: the shape of a ray-traced occlusion job.
extern "C" __global__ void march(const u64* units, u32 n, const unsigned char* grid, u32 side, u32 max_steps, u32* out) {
    u32 u = blockIdx.x;
    if (u >= n) return;
    u32 id = (u32)(units[u] & ID_MASK);
    u32 h = mix(id * 32u + threadIdx.x);
    u32 h2 = mix(h);
    u32 h3 = mix(h2);
    float fs = (float)side;
    float ox = (float)(h % side) + 0.5f, oy = (float)(h2 % side) + 0.5f, oz = 0.5f;
    float dx = ((float)(h3 & 1023) - 511.5f) / 1024.0f;
    float dy = ((float)((h3 >> 10) & 1023) - 511.5f) / 1024.0f;
    float dz = 1.0f;
    u32 steps = 0, hit = 0;
    float x = ox, y = oy, z = oz;
    for (; steps < max_steps; ++steps) {
        x += dx; y += dy; z += dz * 0.5f;
        if (x < 0.0f || y < 0.0f || z < 0.0f || x >= fs || y >= fs || z >= fs) break;
        u32 ix = (u32)x, iy = (u32)y, iz = (u32)z;
        if (grid[((u64)iz * side + iy) * side + ix]) { hit = 1; break; }
    }
    u32 r = block_xor(mix(steps * 2u + hit + threadIdx.x));
    if (threadIdx.x == 0) out[u] = r;
}
