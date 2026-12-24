// The harness's job in WGSL: every word of the input buffer becomes `rounds`
// rounds of a 32-bit mix (gpu_harness::hash). One invocation does one word.
// WGSL has 32-bit integers only, and `*` on u32 wraps, which is what the mix
// needs.

// Must match what `submit` writes to the uniform buffer in main.rs.
struct Params {
    count: u32,
    rounds: u32,
}

@group(0) @binding(0) var<storage, read> input: array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

// 256 is the most the default limits allow in one workgroup, and must match
// GROUP in main.rs. A dispatch is in whole workgroups, so the last one runs
// past `count`: those invocations must do nothing.
@compute @workgroup_size(256)
fn hash_words(@builtin(global_invocation_id) id: vec3<u32>) {
    let word = id.x;
    if word >= params.count {
        return;
    }
    var x = input[word];
    for (var round = 0u; round < params.rounds; round++) {
        x ^= x >> 16u;
        x *= 0x7feb352du;
        x ^= x >> 15u;
        x *= 0x846ca68bu;
        x ^= x >> 16u;
    }
    output[word] = x;
}
