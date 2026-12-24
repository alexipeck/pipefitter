// The harness's job: every word becomes `rounds` rounds of a 32-bit mix. It
// must give exactly what `gpu_harness::hash` gives on the CPU.
//
// One work item per word. The host rounds the global size up to a multiple of
// the local size, so items past `count` return without touching the buffers.
__kernel void hash_words(__global const uint *input,
                         __global uint *output,
                         const uint rounds,
                         const uint count)
{
    const size_t i = get_global_id(0);
    if (i >= count) {
        return;
    }
    uint x = input[i];
    for (uint round = 0; round < rounds; round++) {
        x ^= x >> 16;
        x *= 0x7feb352dU;
        x ^= x >> 15;
        x *= 0x846ca68bU;
        x ^= x >> 16;
    }
    output[i] = x;
}
