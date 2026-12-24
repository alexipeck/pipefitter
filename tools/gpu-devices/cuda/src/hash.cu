// The harness's job: every word becomes `rounds` rounds of a 32-bit mix. It
// must give exactly what `gpu_harness::hash` gives on the CPU.
//
// One thread per word. The host rounds the grid up to whole blocks, so
// threads past `count` return without touching the buffers. `extern "C"`
// keeps the name unmangled for `cuModuleGetFunction`.
extern "C" __global__ void hash_words(const unsigned int *input,
                                      unsigned int *output,
                                      unsigned int rounds,
                                      unsigned int count)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    unsigned int x = input[i];
    for (unsigned int round = 0; round < rounds; round++) {
        x ^= x >> 16;
        x *= 0x7feb352dU;
        x ^= x >> 15;
        x *= 0x846ca68bU;
        x ^= x >> 16;
    }
    output[i] = x;
}
