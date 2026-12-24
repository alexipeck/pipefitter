// The harness's job in the Metal Shading Language: every word of the input
// buffer becomes `rounds` rounds of a 32-bit mix (gpu_harness::hash). One GPU
// thread does one word.

#include <metal_stdlib>
using namespace metal;

// Must match `Params` in main.rs.
struct Params {
    uint count;
    uint rounds;
};

kernel void hash_words(device const uint *input [[buffer(0)]],
                       device uint *output [[buffer(1)]],
                       constant Params &params [[buffer(2)]],
                       uint word [[thread_position_in_grid]])
{
    // dispatchThreads runs exactly `count` threads, so this never fires
    // there. It keeps the kernel right under dispatchThreadgroups, which
    // rounds the grid up to whole threadgroups.
    if (word >= params.count) {
        return;
    }
    uint x = input[word];
    for (uint round = 0; round < params.rounds; round++) {
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
    }
    output[word] = x;
}
