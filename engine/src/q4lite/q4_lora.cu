// src/q4lite/q4_lora.cu - see q4_lora.hpp
#include "q4_lora.hpp"

#include "strata/artifact/dequant.hpp"   // strata::fp16_to_fp32 / bf16_to_fp32
#include "strata/artifact/gguf_reader.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace strata::q4lite {
namespace {

// u[j][r] = dot(A[r], x[j]).  rank is small (37 for the Multilingual Fix): one thread per entry and the dot
// walked in scalar code -- the add below is the expensive half (V * rank against rank * D).
__global__ void lora_u_kernel(const float* __restrict__ a, const float* __restrict__ x, float* __restrict__ u,
                              int rank, int D, int rows) {
    const int j = blockIdx.y;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= rows || r >= rank) return;
    const float* ar = a + static_cast<size_t>(r) * D;
    const float* xr = x + static_cast<size_t>(j) * D;
    float acc = 0.0f;
    for (int d = 0; d < D; ++d) acc += ar[d] * xr[d];
    u[static_cast<size_t>(j) * rank + r] = acc;
}

__global__ void lora_add_kernel(const float* __restrict__ b, const float* __restrict__ u, float* __restrict__ lg,
                                const float* __restrict__ d_scale, int rank, int V, int lg_stride, int rows) {
    const float scale = *d_scale;   // read on the device: a graph captured while on follows a request's lora=0
    if (scale == 0.0f) return;
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= V) return;
    const float* brow = b + static_cast<size_t>(v) * rank;
    for (int j = 0; j < rows; ++j) {
        const float* uj = u + static_cast<size_t>(j) * rank;
        float acc = 0.0f;
        for (int r = 0; r < rank; ++r) acc += brow[r] * uj[r];
        lg[static_cast<size_t>(j) * lg_stride + v] += scale * acc;
    }
}

/// A GGUF tensor to host floats (F32 as is, F16 / BF16 widened), as the engine's load_lora_adapters does.
bool to_floats(const strata::GgufFile& f, const strata::TensorInfo& t, std::vector<float>& out, std::string& err) {
    const uint8_t* p = f.tensor_data(t);
    out.resize(static_cast<size_t>(t.elements()));
    if (t.type == 0) {
        std::memcpy(out.data(), p, out.size() * sizeof(float));
    } else if (t.type == 1 || t.type == 30) {   // F16, BF16
        for (size_t i = 0; i < out.size(); ++i) {
            uint16_t h;
            std::memcpy(&h, p + 2 * i, 2);
            out[i] = t.type == 1 ? strata::fp16_to_fp32(h) : strata::bf16_to_fp32(h);
        }
    } else {
        err = t.name + ": " + t.type_name() + " (f32, f16 or bf16 only)";
        return false;
    }
    return true;
}

/// One file's pair, staged on the host before the stack is built and uploaded once.
struct Piece {
    std::vector<float> a, b;
    int r = 0;
};

}  // namespace

void LoraHead::set_on(bool v) {
    if (d_scale == nullptr) return;
    const float s = v ? 1.0f : 0.0f;
    cudaMemcpy(d_scale, &s, sizeof(float), cudaMemcpyHostToDevice);
}

void LoraHead::release() {
    float* p[4] = {a, b, u, d_scale};
    for (float* q : p) if (q) cudaFree(q);
    a = b = u = d_scale = nullptr;
    rank = 0;
    files = 0;
}

bool load_lora_adapters(const std::vector<std::pair<std::string, float>>& files, int D, int V, LoraHead& h, std::string& err) {
    if (files.empty()) return true;
    std::vector<Piece> ps;
    for (const auto& entry : files) {
        const std::string& path = entry.first;
        const float scale = entry.second;
        strata::GgufFile f(path);   // throws on a missing or broken file
        const strata::MetaValue* type = f.get("general.type");
        const strata::MetaValue* atype = f.get("adapter.type");
        if (type == nullptr || type->s != "adapter" || atype == nullptr || atype->s != "lora") {
            err = path + ": not a LoRA adapter GGUF (general.type 'adapter', adapter.type 'lora')";
            return false;
        }
        if (const strata::MetaValue* arch = f.get("general.architecture"); arch != nullptr && arch->s != "qwen4exp") {
            err = path + ": made for '" + arch->s + "', not qwen4exp";
            return false;
        }
        const strata::TensorInfo *ta = nullptr, *tb = nullptr;
        for (const strata::TensorInfo& t : f.tensors()) {
            const bool is_a = t.name.size() > 7 && t.name.compare(t.name.size() - 7, 7, ".lora_a") == 0;
            const bool is_b = t.name.size() > 7 && t.name.compare(t.name.size() - 7, 7, ".lora_b") == 0;
            if (!is_a && !is_b) { err = path + ": unexpected tensor " + t.name; return false; }
            if (t.name.substr(0, t.name.size() - 7) != "output.weight") {
                err = path + ": " + t.name + ": the q4_lite shape reads output.weight adapters only (no mixer hook)";
                return false;
            }
            if (is_a) ta = &t; else tb = &t;
        }
        if (ta == nullptr || tb == nullptr) { err = path + ": output.weight lacks lora_a or lora_b"; return false; }
        // llama.cpp's shapes, GGUF order (dim 0 varies fastest): lora_a [D, r], lora_b [r, V]
        if (ta->shape.size() != 2 || tb->shape.size() != 2 || static_cast<int64_t>(ta->shape[0]) != D ||
            static_cast<int64_t>(tb->shape[1]) != V || ta->shape[1] != tb->shape[0] || ta->shape[1] == 0) {
            err = path + ": output.weight: lora_a must be [" + std::to_string(D) + ", r] and lora_b [r, " +
                  std::to_string(V) + "]";
            return false;
        }
        Piece p;
        p.r = static_cast<int>(ta->shape[1]);
        if (!to_floats(f, *ta, p.a, err) || !to_floats(f, *tb, p.b, err)) return false;
        // alpha / rank, as llama.cpp does (the Multilingual Fix ships alpha == rank: the scale stays 1.0)
        const double alpha = [&] {
            const strata::MetaValue* am = f.get("adapter.lora.alpha");
            return am != nullptr && am->is_num() ? am->num() : 0.0;
        }();
        const float s = static_cast<float>(alpha != 0.0 ? scale * alpha / static_cast<double>(p.r) : scale);
        for (float& v : p.a) v *= s;
        ps.push_back(std::move(p));
    }

    int rank = 0;
    for (const Piece& p : ps) rank += p.r;
    std::vector<float> sa(static_cast<size_t>(rank) * D), sb(static_cast<size_t>(V) * rank);
    int ro = 0;
    for (const Piece& p : ps) {
        std::memcpy(sa.data() + static_cast<size_t>(ro) * D, p.a.data(), static_cast<size_t>(p.r) * D * sizeof(float));
        for (int v = 0; v < V; ++v)
            for (int r = 0; r < p.r; ++r)
                sb[static_cast<size_t>(v) * rank + ro + r] = p.b[static_cast<size_t>(v) * p.r + r];
        ro += p.r;
    }

    h.release();
    const size_t ab = static_cast<size_t>(rank) * D * sizeof(float), bb = static_cast<size_t>(V) * rank * sizeof(float);
    if (cudaMalloc(&h.a, ab) != cudaSuccess || cudaMemcpy(h.a, sa.data(), ab, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMalloc(&h.b, bb) != cudaSuccess || cudaMemcpy(h.b, sb.data(), bb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMalloc(&h.u, static_cast<size_t>(kLoraChunk) * rank * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&h.d_scale, sizeof(float)) != cudaSuccess) {
        err = files.front().first + ": the adapter's device buffers failed";
        h.release();
        return false;
    }
    const float one = 1.0f;
    cudaMemcpy(h.d_scale, &one, sizeof(float), cudaMemcpyHostToDevice);
    h.rank = rank;
    h.D = D;
    h.V = V;
    h.files = static_cast<int>(files.size());
    return true;
}

void lora_apply(const LoraHead& h, const float* x, float* lg, int V, int lg_stride, int n, cudaStream_t s) {
    if (!h.loaded() || n <= 0) return;
    for (int j0 = 0; j0 < n; j0 += kLoraChunk) {
        const int rows = std::min(kLoraChunk, n - j0);
        lora_u_kernel<<<dim3(static_cast<unsigned>((h.rank + 127) / 128), static_cast<unsigned>(rows)), 128, 0, s>>>(
            h.a, x + static_cast<size_t>(j0) * h.D, h.u, h.rank, h.D, rows);
        lora_add_kernel<<<static_cast<unsigned>((V + 255) / 256), 256, 0, s>>>(h.b, h.u,
            lg + static_cast<size_t>(j0) * lg_stride, h.d_scale, h.rank, V, lg_stride, rows);
    }
}

}  // namespace strata::q4lite
