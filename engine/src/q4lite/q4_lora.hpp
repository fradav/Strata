// src/q4lite/q4_lora.hpp - see q4_lora.cu
//
// The community GGUF adapters of issue #8232 (LPFchan's Multilingual-Fix for Qwen4-35B-A3B), for the q4_lite
// shape.  They touch output.weight only, and the shape has no hook on the mixers' projections, so what an
// adapter does here is the head add: the logits of every row get scale * B (A x), x being the head's input in
// the model's basis (the final mixer's output, before the FWHT-128 domain the packed head reads), before the
// pick -- llama.cpp's --lora on output.weight.  The base weights are untouched, and a request's lora=0 turns
// the add off through a device-side scale, so the captured graphs need no recapture.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::q4lite {

/// Rows per chunk of the head add: the A x scratch is that many rows (64 * rank floats).  lora_apply chunks.
constexpr int kLoraChunk = 64;

/// One (or several, stacked) output.weight adapter, on the device.
struct LoraHead {
    float* a = nullptr;         ///< [rank, D] f32; an adapter's scale is folded into its rows
    float* b = nullptr;         ///< [V, rank] f32, row-major: b[v * rank + r]
    float* u = nullptr;         ///< [kLoraChunk, rank] f32 scratch
    float* d_scale = nullptr;   ///< device: 1.0 while the adapter is on, 0.0 once a request asked lora=0
    int rank = 0, D = 0, V = 0;
    int files = 0;              ///< how many adapters are stacked
    bool loaded() const { return a != nullptr && b != nullptr && rank > 0; }
    uint64_t device_bytes() const {
        return loaded() ? (static_cast<uint64_t>(rank) * D + static_cast<uint64_t>(V) * rank
                           + static_cast<uint64_t>(kLoraChunk) * rank + 1) * 4u : 0u;
    }
    LoraHead() = default;
    void set_on(bool v);        ///< the switch a request sets (a blocking 4-byte copy, once per request)
    void release();
    ~LoraHead() { release(); }
    LoraHead(const LoraHead&) = delete;
    LoraHead& operator=(const LoraHead&) = delete;
};

/// Stacks the adapter GGUFs (llama.cpp's format: general.type 'adapter', adapter.type 'lora') onto h.  Only
/// output.weight adapters are read; several stack, their ranks adding and their scales folded into A.
bool load_lora_adapters(const std::vector<std::pair<std::string, float>>& files, int D, int V, LoraHead& h, std::string& err);

/// lg[j][v] += scale * sum_r B[v][r] * (A x[j])[r] over the first n rows of x (n above kLoraChunk is chunked).
/// x is [n, D]; lg has lg_stride elements per row (V for the target's head, the row count for a subset head,
/// as the MTP drafter's is).  The scale is read from the device, so a captured graph follows lora=0.
void lora_apply(const LoraHead& h, const float* x, float* lg, int V, int lg_stride, int n, cudaStream_t s);

}  // namespace strata::q4lite
