#include <cuda_fp16.h>
#include <ATen/ATen.h>
#include "ple.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <pybind11/pybind11.h>
#include "util.h"
#include "util.cuh"
#include "graph.cuh"
#include "norm.cuh"

namespace py = pybind11;

#define NUM_THREADS 256

// PLE stream gate (Qwen3.8-Flash-Next): out = sigmoid(signed_sqrt(gate * gate_scale)) * value,
// the shared value row broadcast over the hyper-connection streams:
//
//     out[b, s, h, :] = sigmoid(ss(gate[b, s, h] * gate_scale)) * value[b, s, :]
//     ss(g) = sign(g) * sqrt(max(|g|, 1e-6)), with sign(0) = 0 (matching torch.sign)
//
// gate (B, S, H) fp32 raw dot products, value (B, S, D) fp16, out (B, S, H, D) fp32.

__global__ __launch_bounds__(NUM_THREADS)
void ple_gate_kernel
(
    const float* __restrict__ gate,
    const half* __restrict__ value,
    float* __restrict__ out,
    const size_t numel,          // B * S * H * D
    const int h_streams,
    const int dim,
    const float gate_scale
)
{
    size_t idx = ((size_t) blockIdx.x * NUM_THREADS + threadIdx.x);
    if (idx >= numel / 4) return;
    size_t e = idx * 4;
    size_t rh = e / dim;
    size_t d = e - rh * dim;
    size_t r = rh / h_streams;

    float g = gate[rh] * gate_scale;
    float a = sqrtf(fmaxf(fabsf(g), 1e-6f));
    float ss = g > 0.0f ? a : (g < 0.0f ? -a : 0.0f);
    float s = __fdividef(1.0f, 1.0f + __expf(-ss));

    half4 v4 = *(const half4*) (value + r * dim + d);
    float4 o4;
    o4.x = s * LOW_TO_FLOAT(v4.x);
    o4.y = s * HIGH_TO_FLOAT(v4.x);
    o4.z = s * LOW_TO_FLOAT(v4.y);
    o4.w = s * HIGH_TO_FLOAT(v4.y);
    *(float4*) (out + e) = o4;
}

void ple_gate_gr
(
    const at::Tensor& gate,
    const at::Tensor& value,
    at::Tensor& out,
    float gate_scale,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(out.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(gate, kFloat);
    TORCH_CHECK_DTYPE(value, kHalf);
    TORCH_CHECK_DTYPE(out, kFloat);
    TORCH_CHECK(out.dim() == 4, "out must be [B, S, H, D]");
    TORCH_CHECK(gate.dim() == 3, "gate must be [B, S, H]");
    TORCH_CHECK(value.dim() == 3, "value must be [B, S, D]");
    TORCH_CHECK(out.size(0) == gate.size(0) && out.size(1) == gate.size(1) &&
                out.size(2) == gate.size(2), "out and gate have incompatible shapes");
    TORCH_CHECK(out.size(0) == value.size(0) && out.size(1) == value.size(1) &&
                out.size(3) == value.size(2), "out and value have incompatible shapes");
    TORCH_CHECK(gate.is_contiguous() && value.is_contiguous() && out.is_contiguous(),
                "ple_gate: tensors must be contiguous");
    TORCH_CHECK(out.size(3) % 4 == 0, "out.size(3) must be a multiple of 4");

    size_t numel = out.numel();
    if (!numel) return;
    size_t blocks = CEIL_DIVIDE(numel, 4 * NUM_THREADS);
    ple_gate_kernel<<<blocks, NUM_THREADS, 0, stream>>>
    (
        (const float*) gate.data_ptr(),
        (const half*) value.data_ptr(),
        (float*) out.data_ptr(),
        numel,
        (int) out.size(2),
        (int) out.size(3),
        gate_scale
    );

    cuda_check(cudaPeekAtLastError());
}

void ple_gate
(
    const at::Tensor& gate,
    const at::Tensor& value,
    at::Tensor& out,
    float gate_scale
)
{
    ple_gate_gr(gate, value, out, gate_scale, nullptr);
}

// Whole PLE forward_streams as one C++ call: the layer sits at the very front of the forward
// pass and its many tiny ops made it host-bound (~250us/token mostly GPU idle) when issued
// from python. No graph capture -- just the same op sequence (ATen + the ext kernels) without
// the python/C++ transitions. Mirrors PLELayer.forward_streams (the retained python
// reference) exactly:
//
//   key    = norm_key(emb @ key_w.T)          grouped RMS (streams of D), fp32 out
//   query  = norm_query(streams)              fp32 out
//   gate   = per-stream key . query dots      batched (1, D) x (D, 1) bmm
//   gated  = sigmoid(ss(gate * scale)) * (emb @ value_w.T)     (ple_gate kernel)
//   normed = norm_conv(gated)                 half out
//   conv_stream = [conv_state | normed^T]; out = silu(depthwise dilated conv1d)
//   delta  = gated + out^T

// DeepSeek-V4.1 Engram form of ple_forward_streams: one projection of the n-gram rows gives the keys and the
// value together, there is no conv, and the norms carry their own constant bias. delta receives the gated
// value broadcast over the streams directly
void ple_forward_streams_fused
(
    const at::Tensor& streams,       // (bsz, seq, H, D) fp32 contiguous
    const at::Tensor& emb,           // (bsz, seq, ple_dim) half
    const at::Tensor& kv_w,          // (ple_dim, H * D + D) half (the fp16 Linear's matmul layout)
    const at::Tensor& norm_key_w,    // (H * D) half/bf16 raw weight
    const at::Tensor& norm_query_w,
    double rms_eps,
    double norm_bias,
    double gate_scale,
    at::Tensor delta                 // (bsz, seq, H, D) fp32 out
)
{
    py::gil_scoped_release release;
    const at::cuda::OptionalCUDAGuard device_guard(streams.device());
    int64_t bsz = streams.size(0);
    int64_t seq = streams.size(1);
    int64_t H = streams.size(2);
    int64_t D = streams.size(3);
    int64_t R = bsz * seq;
    int64_t hc = H * D;
    float eps = (float) rms_eps;
    float bias = (float) norm_bias;
    TORCH_CHECK(streams.is_contiguous() && emb.is_contiguous() && delta.is_contiguous(), "ple_forward_streams_fused: contiguous tensors");
    TORCH_CHECK(kv_w.dim() == 2 && kv_w.size(1) == hc + D, "ple_forward_streams_fused: kv_w must be (ple_dim, H * D + D)");
    TORCH_CHECK(D > 0, "ple_forward_streams_fused: norm over an empty stream dimension");
    if (!R || !H) return;
    auto opts_f = streams.options();
    at::Tensor emb2 = emb.view({R, emb.size(2)});
    at::Tensor key = at::matmul(emb2, kv_w.narrow(1, 0, hc));                 // (R, hc) half
    at::Tensor key_n = at::empty({R * H, D}, opts_f);
    rms_norm(key.view({R * H, D}), norm_key_w, key_n, eps, bias, 1.0f, false, false, (int) H);
    at::Tensor query_n = at::empty({R * H, D}, opts_f);
    at::Tensor s2 = streams.view({R * H, D});
    rms_norm(s2, norm_query_w, query_n, eps, bias, 1.0f, false, false, (int) H);
    at::Tensor gate = at::bmm(query_n.view({R * H, 1, D}), key_n.view({R * H, D, 1}))
        .view({bsz, seq, H});
    at::Tensor value = at::matmul(emb2, kv_w.narrow(1, hc, D)).view({bsz, seq, D}).contiguous();
    ple_gate(gate.contiguous(), value, delta, (float) gate_scale);
}

void ple_forward_streams
(
    const at::Tensor& streams,       // (bsz, seq, H, D) fp32 contiguous
    const at::Tensor& emb,           // (bsz, seq, ple_dim) half
    const at::Tensor& key_w,         // (ple_dim, H * D) half (the fp16 Linear's matmul layout)
    const at::Tensor& value_w,       // (ple_dim, D) half
    const at::Tensor& norm_key_w,    // (H * D) half/bf16 raw weight (+1 constant bias)
    const at::Tensor& norm_query_w,
    const at::Tensor& norm_conv_w,
    const at::Tensor& conv_w,        // (H * D, 1, ksize) half
    const c10::optional<at::Tensor>& conv_state,   // (bsz, H * D, state_len) half, or none
    double rms_eps,
    double gate_scale,
    int64_t conv_dilation,
    at::Tensor delta,                // (bsz, seq, H, D) fp32 out
    at::Tensor conv_stream           // (bsz, H * D, state_len + seq) half out
)
{
    py::gil_scoped_release release;
    const at::cuda::OptionalCUDAGuard device_guard(streams.device());

    int64_t bsz = streams.size(0);
    int64_t seq = streams.size(1);
    int64_t H = streams.size(2);
    int64_t D = streams.size(3);
    int64_t R = bsz * seq;
    int64_t hc = H * D;
    int64_t state_len = conv_stream.size(2) - seq;
    float eps = (float) rms_eps;
    TORCH_CHECK(streams.is_contiguous() && emb.is_contiguous(), "ple_forward_streams: contiguous inputs");
    TORCH_CHECK(delta.is_contiguous() && conv_stream.is_contiguous(), "ple_forward_streams: contiguous outputs");
    TORCH_CHECK(D > 0, "ple_forward_streams: norm over an empty stream dimension");
    // The causal conv over [state | new columns] must yield exactly seq outputs
    TORCH_CHECK(conv_w.dim() == 3 && state_len == (conv_w.size(2) - 1) * conv_dilation,
                "ple_forward_streams: conv_stream must hold (ksize - 1) * dilation state columns before seq");
    TORCH_CHECK(!conv_state || conv_state->sizes() == at::IntArrayRef({bsz, hc, state_len}),
                "ple_forward_streams: conv_state must be (bsz, H * D, state_len)");

    // conv column stream: [state | new columns]. With no tokens (or no streams) there is no delta
    // and the conv stream is just the carried state
    if (state_len > 0)
    {
        if (conv_state)
            conv_stream.narrow(2, 0, state_len).copy_(conv_state.value());
        else
            conv_stream.narrow(2, 0, state_len).zero_();
    }
    if (!R || !H) return;

    auto opts_f = streams.options();
    auto opts_h = emb.options();

    at::Tensor emb2 = emb.view({R, emb.size(2)});
    at::Tensor key = at::matmul(emb2, key_w);                                // (R, hc) half
    at::Tensor key_n = at::empty({R * H, D}, opts_f);
    rms_norm(key.view({R * H, D}), norm_key_w, key_n, eps, 1.0f, 1.0f, false, false, (int) H);

    at::Tensor query_n = at::empty({R * H, D}, opts_f);
    at::Tensor s2 = streams.view({R * H, D});
    rms_norm(s2, norm_query_w, query_n, eps, 1.0f, 1.0f, false, false, (int) H);

    at::Tensor gate = at::bmm(query_n.view({R * H, 1, D}), key_n.view({R * H, D, 1}))
        .view({bsz, seq, H});
    at::Tensor value = at::matmul(emb2, value_w).view({bsz, seq, D}).contiguous();

    at::Tensor gated = at::empty({bsz, seq, H, D}, opts_f);
    ple_gate(gate.contiguous(), value, gated, (float) gate_scale);

    at::Tensor normed = at::empty({R * H, D}, opts_h);
    rms_norm(gated.view({R * H, D}), norm_conv_w, normed, eps, 1.0f, 1.0f, false, false, (int) H);

    // new conv columns, then the dilated depthwise conv
    conv_stream.narrow(2, state_len, seq)
        .copy_(normed.view({bsz, seq, hc}).transpose(1, 2));
    at::Tensor y = at::conv1d(conv_stream, conv_w, c10::nullopt,
                              at::IntArrayRef {1}, at::IntArrayRef {0},
                              at::IntArrayRef {conv_dilation}, hc);
    at::Tensor conv_out = at::silu(y).transpose(1, 2);                        // (bsz, seq, hc)

    at::Tensor d2 = delta.view({bsz, seq, hc});
    at::add_out(d2, gated.view({bsz, seq, hc}), conv_out);
}

// Multi-row fused PLE decode kernels (bsz >= 1, seq >= 1, save_history = false/true):
// collapses all post-projection ops (norm_key, norm_query, per-stream dot product, signed-sqrt
// sigmoid gate, norm_conv, dilated causal depthwise conv1d + SiLU, in-place conv_state update
// or history write, and in-place streams residual add).
//
// Exploits two algebraic identities to eliminate intermediate buffers and extra passes:
//   1. dot(rms(k) * wk, rms(q) * wq) = (rmf_k * rmf_q) * dot(k * wk, q * wq)
//   2. rms(s * v)                    = sqrt(s^2 * mean(v^2) + eps)
//
// For conv-less layers, one kernel of (bsz * seq * H) blocks completes reduction + residual add.
// For conv layers, Pass 1 reduces (bsz * seq * H) blocks to {s, rmf_g} scalars, and Pass 2
// parallelizes across (ceil(D / 256), H, bsz) blocks so each thread processes one channel across
// all seq steps sequentially (32+ blocks instead of 4).

#define PLE_DEC_THREADS 256
#define PLE_DEC_MAX_STREAM 64
using ple_bfloat16 = __nv_bfloat16;

template <bool clamp>
__device__ __forceinline__ void ple_read_half4(float4& f4, const half4* addr)
{
    half4 h4;
    READ64(h4, addr);
    f4.x = LOW_TO_FLOAT(h4.x);
    f4.y = HIGH_TO_FLOAT(h4.x);
    f4.z = LOW_TO_FLOAT(h4.y);
    f4.w = HIGH_TO_FLOAT(h4.y);
    if constexpr (clamp)
    {
        f4.x = CLAMP_FP16(f4.x);
        f4.y = CLAMP_FP16(f4.y);
        f4.z = CLAMP_FP16(f4.z);
        f4.w = CLAMP_FP16(f4.w);
    }
}

template <typename weight_t>
__device__ __forceinline__ void ple_read_weight4(float4& f4, const weight_t* base, int col)
{
    if constexpr (std::is_same_v<weight_t, ple_bfloat16>)
    {
        bfloat164 h4;
        READ64(h4, ((const bfloat164*) base) + col);
        f4.x = __bfloat162float(__low2bfloat16(h4.x));
        f4.y = __bfloat162float(__high2bfloat16(h4.x));
        f4.z = __bfloat162float(__low2bfloat16(h4.y));
        f4.w = __bfloat162float(__high2bfloat16(h4.y));
    }
    else
    {
        ple_read_half4<false>(f4, ((const half4*) base) + col);
    }
}

template <typename weight_t>
__device__ __forceinline__ float ple_read_weight_scalar(const weight_t* addr)
{
    if constexpr (std::is_same_v<weight_t, ple_bfloat16>)
        return __bfloat162float(*addr);
    else
        return __half2float(*addr);
}

// Conv-less fused kernel: grid = (R * H), block = PLE_DEC_THREADS
template <typename weight_t>
__global__ __launch_bounds__(PLE_DEC_THREADS)
void ple_decode_convless_kernel
(
    float* __restrict__ streams,              // (R, H, D) fp32, updated in place
    const half* __restrict__ key,             // (R, H * D) fp16 with row stride key_row_stride
    const half* __restrict__ value,           // (R, D) fp16 with row stride val_row_stride
    const weight_t* __restrict__ norm_key_w,  // (H, D)
    const weight_t* __restrict__ norm_query_w,// (H, D)
    const int H,
    const int D,
    const int64_t key_row_stride,
    const int64_t val_row_stride,
    const float rms_eps,
    const float norm_bias,
    const float gate_scale,
    const float keep_scale
)
{
    const int idx = blockIdx.x;
    const int r = idx / H;
    const int h = idx - r * H;
    const int tid = threadIdx.x;
    const int warp_id = tid / warpSize;
    const int lane_id = tid % warpSize;
    const int num_warps = PLE_DEC_THREADS / warpSize;
    const int columns = D >> 2;
    const size_t hc = (size_t) H * (size_t) D;
    const size_t h_off = (size_t) h * (size_t) D;

    const half4* key_h4 = (const half4*) (key + (size_t) r * (size_t) key_row_stride + h_off);
    float4* s_f4 = (float4*) (streams + (size_t) r * hc + h_off);
    const half4* val_h4 = (const half4*) (value + (size_t) r * (size_t) val_row_stride);
    const weight_t* wk_ptr = norm_key_w + h_off;
    const weight_t* wq_ptr = norm_query_w + h_off;

    float sum_k2 = 0.0f;
    float sum_q2 = 0.0f;
    float sum_dot = 0.0f;

    for (int col = tid; col < columns; col += PLE_DEC_THREADS)
    {
        float4 k4, q4, wk4, wq4;
        ple_read_half4<true>(k4, key_h4 + col);
        READ128(q4, s_f4 + col);
        ple_read_weight4(wk4, wk_ptr, col);
        ple_read_weight4(wq4, wq_ptr, col);

        sum_k2 = fmaf(k4.x, k4.x, sum_k2);
        sum_k2 = fmaf(k4.y, k4.y, sum_k2);
        sum_k2 = fmaf(k4.z, k4.z, sum_k2);
        sum_k2 = fmaf(k4.w, k4.w, sum_k2);

        sum_q2 = fmaf(q4.x, q4.x, sum_q2);
        sum_q2 = fmaf(q4.y, q4.y, sum_q2);
        sum_q2 = fmaf(q4.z, q4.z, sum_q2);
        sum_q2 = fmaf(q4.w, q4.w, sum_q2);

        sum_dot = fmaf(k4.x * (wk4.x + norm_bias), q4.x * (wq4.x + norm_bias), sum_dot);
        sum_dot = fmaf(k4.y * (wk4.y + norm_bias), q4.y * (wq4.y + norm_bias), sum_dot);
        sum_dot = fmaf(k4.z * (wk4.z + norm_bias), q4.z * (wq4.z + norm_bias), sum_dot);
        sum_dot = fmaf(k4.w * (wk4.w + norm_bias), q4.w * (wq4.w + norm_bias), sum_dot);
    }

    __shared__ float s_k2[32];
    __shared__ float s_q2[32];
    __shared__ float s_dot[32];
    __shared__ float s_gate;

    for (int off = warpSize / 2; off > 0; off >>= 1)
    {
        sum_k2  += __shfl_xor_sync(0xffffffff, sum_k2, off);
        sum_q2  += __shfl_xor_sync(0xffffffff, sum_q2, off);
        sum_dot += __shfl_xor_sync(0xffffffff, sum_dot, off);
    }
    if (lane_id == 0)
    {
        s_k2[warp_id] = sum_k2;
        s_q2[warp_id] = sum_q2;
        s_dot[warp_id] = sum_dot;
    }
    __syncthreads();

    if (warp_id == 0)
    {
        sum_k2  = lane_id < num_warps ? s_k2[lane_id]  : 0.0f;
        sum_q2  = lane_id < num_warps ? s_q2[lane_id]  : 0.0f;
        sum_dot = lane_id < num_warps ? s_dot[lane_id] : 0.0f;
        for (int off = warpSize / 2; off > 0; off >>= 1)
        {
            sum_k2  += __shfl_xor_sync(0xffffffff, sum_k2, off);
            sum_q2  += __shfl_xor_sync(0xffffffff, sum_q2, off);
            sum_dot += __shfl_xor_sync(0xffffffff, sum_dot, off);
        }
        if (lane_id == 0)
        {
            float rmf_k = rsqrtf(sum_k2 / (float) D + rms_eps);
            float rmf_q = rsqrtf(sum_q2 / (float) D + rms_eps);
            float gate = sum_dot * (rmf_k * rmf_q);
            float g = gate * gate_scale;
            float a = sqrtf(fmaxf(fabsf(g), 1e-6f));
            float ss = g > 0.0f ? a : (g < 0.0f ? -a : 0.0f);
            s_gate = __fdividef(1.0f, 1.0f + __expf(-ss));
        }
    }
    __syncthreads();

    if (keep_scale == 0.0f) return;
    const float sk = s_gate * keep_scale;
    for (int col = tid; col < columns; col += PLE_DEC_THREADS)
    {
        float4 v4, q4;
        ple_read_half4<false>(v4, val_h4 + col);
        READ128(q4, s_f4 + col);
        q4.x = fmaf(sk, v4.x, q4.x);
        q4.y = fmaf(sk, v4.y, q4.y);
        q4.z = fmaf(sk, v4.z, q4.z);
        q4.w = fmaf(sk, v4.w, q4.w);
        WRITE128(s_f4 + col, q4);
    }
}

// Conv Pass 1: per-(r, h) reduction -> params[r * H + h] = {s, rmf_g}. Grid = (R * H).
template <typename weight_t>
__global__ __launch_bounds__(PLE_DEC_THREADS)
void ple_decode_reduce_kernel
(
    const float* __restrict__ streams,        // (R, H, D) fp32
    const half* __restrict__ key,             // (R, H * D) fp16 with row stride key_row_stride
    const half* __restrict__ value,           // (R, D) fp16 with row stride val_row_stride
    const weight_t* __restrict__ norm_key_w,  // (H, D)
    const weight_t* __restrict__ norm_query_w,// (H, D)
    float2* __restrict__ params,              // (R * H) {s, rmf_g}
    const int H,
    const int D,
    const int64_t key_row_stride,
    const int64_t val_row_stride,
    const float rms_eps,
    const float norm_bias,
    const float gate_scale
)
{
    const int idx = blockIdx.x;
    const int r = idx / H;
    const int h = idx - r * H;
    const int tid = threadIdx.x;
    const int warp_id = tid / warpSize;
    const int lane_id = tid % warpSize;
    const int num_warps = PLE_DEC_THREADS / warpSize;
    const int columns = D >> 2;
    const size_t hc = (size_t) H * (size_t) D;
    const size_t h_off = (size_t) h * (size_t) D;

    const half4* key_h4 = (const half4*) (key + (size_t) r * (size_t) key_row_stride + h_off);
    const float4* q_f4 = (const float4*) (streams + (size_t) r * hc + h_off);
    const half4* val_h4 = (const half4*) (value + (size_t) r * (size_t) val_row_stride);
    const weight_t* wk_ptr = norm_key_w + h_off;
    const weight_t* wq_ptr = norm_query_w + h_off;

    float sum_k2 = 0.0f;
    float sum_q2 = 0.0f;
    float sum_dot = 0.0f;
    float sum_v2 = 0.0f;

    for (int col = tid; col < columns; col += PLE_DEC_THREADS)
    {
        float4 k4, q4, wk4, wq4, v4;
        ple_read_half4<true>(k4, key_h4 + col);
        READ128(q4, q_f4 + col);
        ple_read_weight4(wk4, wk_ptr, col);
        ple_read_weight4(wq4, wq_ptr, col);
        ple_read_half4<false>(v4, val_h4 + col);

        sum_k2 = fmaf(k4.x, k4.x, sum_k2);
        sum_k2 = fmaf(k4.y, k4.y, sum_k2);
        sum_k2 = fmaf(k4.z, k4.z, sum_k2);
        sum_k2 = fmaf(k4.w, k4.w, sum_k2);

        sum_q2 = fmaf(q4.x, q4.x, sum_q2);
        sum_q2 = fmaf(q4.y, q4.y, sum_q2);
        sum_q2 = fmaf(q4.z, q4.z, sum_q2);
        sum_q2 = fmaf(q4.w, q4.w, sum_q2);

        sum_dot = fmaf(k4.x * (wk4.x + norm_bias), q4.x * (wq4.x + norm_bias), sum_dot);
        sum_dot = fmaf(k4.y * (wk4.y + norm_bias), q4.y * (wq4.y + norm_bias), sum_dot);
        sum_dot = fmaf(k4.z * (wk4.z + norm_bias), q4.z * (wq4.z + norm_bias), sum_dot);
        sum_dot = fmaf(k4.w * (wk4.w + norm_bias), q4.w * (wq4.w + norm_bias), sum_dot);

        sum_v2 = fmaf(v4.x, v4.x, sum_v2);
        sum_v2 = fmaf(v4.y, v4.y, sum_v2);
        sum_v2 = fmaf(v4.z, v4.z, sum_v2);
        sum_v2 = fmaf(v4.w, v4.w, sum_v2);
    }

    __shared__ float s_k2[32];
    __shared__ float s_q2[32];
    __shared__ float s_dot[32];
    __shared__ float s_v2[32];

    for (int off = warpSize / 2; off > 0; off >>= 1)
    {
        sum_k2  += __shfl_xor_sync(0xffffffff, sum_k2, off);
        sum_q2  += __shfl_xor_sync(0xffffffff, sum_q2, off);
        sum_dot += __shfl_xor_sync(0xffffffff, sum_dot, off);
        sum_v2  += __shfl_xor_sync(0xffffffff, sum_v2, off);
    }
    if (lane_id == 0)
    {
        s_k2[warp_id] = sum_k2;
        s_q2[warp_id] = sum_q2;
        s_dot[warp_id] = sum_dot;
        s_v2[warp_id] = sum_v2;
    }
    __syncthreads();

    if (warp_id == 0)
    {
        sum_k2  = lane_id < num_warps ? s_k2[lane_id]  : 0.0f;
        sum_q2  = lane_id < num_warps ? s_q2[lane_id]  : 0.0f;
        sum_dot = lane_id < num_warps ? s_dot[lane_id] : 0.0f;
        sum_v2  = lane_id < num_warps ? s_v2[lane_id]  : 0.0f;
        for (int off = warpSize / 2; off > 0; off >>= 1)
        {
            sum_k2  += __shfl_xor_sync(0xffffffff, sum_k2, off);
            sum_q2  += __shfl_xor_sync(0xffffffff, sum_q2, off);
            sum_dot += __shfl_xor_sync(0xffffffff, sum_dot, off);
            sum_v2  += __shfl_xor_sync(0xffffffff, sum_v2, off);
        }
        if (lane_id == 0)
        {
            float rmf_k = rsqrtf(sum_k2 / (float) D + rms_eps);
            float rmf_q = rsqrtf(sum_q2 / (float) D + rms_eps);
            float gate = sum_dot * (rmf_k * rmf_q);
            float g = gate * gate_scale;
            float a = sqrtf(fmaxf(fabsf(g), 1e-6f));
            float ss = g > 0.0f ? a : (g < 0.0f ? -a : 0.0f);
            float s = __fdividef(1.0f, 1.0f + __expf(-ss));
            float rmf_g = rsqrtf((s * s * sum_v2) / (float) D + rms_eps);
            params[idx] = make_float2(s, rmf_g);
        }
    }
}

// Conv Pass 2: parallelized across (ceil(D / PLE_DEC_THREADS), H, bsz) blocks.
// Each thread processes one channel (b, h, d) across all seq steps, updating conv_state
// (either shifting [0..win-1] in place, or right-aligning history into [state_len-w..state_len-1])
// and adding (gated + silu(conv)) * keep_scale into streams in place.
template <typename weight_t, bool SEQ1_NO_HIST>
__global__ __launch_bounds__(PLE_DEC_THREADS)
void ple_decode_conv_apply_kernel
(
    float* __restrict__ streams,               // (bsz, seq, H, D) fp32, updated in place
    const half* __restrict__ value,            // (bsz * seq, D) fp16 with row stride val_row_stride
    const float2* __restrict__ params,         // (bsz * seq * H) {s, rmf_g}
    const weight_t* __restrict__ norm_conv_w,  // (H, D)
    const half* __restrict__ conv_w,           // (H * D, conv_k) fp16
    half* __restrict__ conv_state,             // (bsz, H * D, state_len) or (H * D, state_len), or null
    const int seq,
    const int H,
    const int D,
    const int conv_k,
    const int conv_dil,
    const int state_len,
    const int64_t val_row_stride,
    const int64_t state_batch_stride,
    const int64_t state_ch_stride,
    const float norm_bias,
    const float keep_scale,
    const bool save_history
)
{
    const int tid = threadIdx.x;
    const int d = blockIdx.x * PLE_DEC_THREADS + tid;
    if (d >= D) return;

    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const size_t hc = (size_t) H * (size_t) D;
    const size_t c = (size_t) h * (size_t) D + (size_t) d;
    const int win = (conv_k - 1) * conv_dil;
    const float wc = ple_read_weight_scalar(norm_conv_w + c) + norm_bias;
    const half* cw = conv_w + c * (size_t) conv_k;
    half* row = (conv_state && win > 0)
        ? (conv_state + (size_t) b * (size_t) state_batch_stride + c * (size_t) state_ch_stride)
        : nullptr;

    if constexpr (SEQ1_NO_HIST)
    {
        const int r = b;
        const float2 p = params[r * H + h];
        const float s = p.x;
        const float rmf_g = p.y;
        const float v_f = __half2float(value[(size_t) r * (size_t) val_row_stride + d]);
        const float g_f = s * v_f;
        const half normed_h = __float2half_rn((g_f * wc) * rmf_g);

        float acc = 0.0f;
        if (row)
        {
            for (int k = 0; k < conv_k - 1; ++k)
                acc = fmaf(__half2float(row[k * conv_dil]), __half2float(cw[k]), acc);
            for (int j = 0; j < win - 1; ++j)
                row[j] = row[j + 1];
            row[win - 1] = normed_h;
        }
        acc = fmaf(__half2float(normed_h), __half2float(cw[conv_k - 1]), acc);
        const float conv_out = acc * __fdividef(1.0f, 1.0f + __expf(-acc));
        if (keep_scale != 0.0f)
            streams[(size_t) r * hc + c] += (g_f + conv_out) * keep_scale;
    }
    else
    {
        extern __shared__ half s_stream[];
        float cw_reg[8];
        if (conv_k <= 8)
        {
            for (int k = 0; k < conv_k; ++k)
                cw_reg[k] = __half2float(cw[k]);
        }

        if (win > 0)
        {
            if (row)
            {
                for (int j = 0; j < win; ++j)
                    s_stream[j * PLE_DEC_THREADS + tid] = row[j];
            }
            else
            {
                const half hzero = __float2half(0.0f);
                for (int j = 0; j < win; ++j)
                    s_stream[j * PLE_DEC_THREADS + tid] = hzero;
            }
        }

        for (int t = 0; t < seq; ++t)
        {
            const int r = b * seq + t;
            const float2 p = params[r * H + h];
            const float s = p.x;
            const float rmf_g = p.y;
            const float v_f = __half2float(value[(size_t) r * (size_t) val_row_stride + d]);
            const float g_f = s * v_f;
            const half normed_h = __float2half_rn((g_f * wc) * rmf_g);
            s_stream[(win + t) * PLE_DEC_THREADS + tid] = normed_h;

            float acc = 0.0f;
            if (conv_k <= 8)
            {
                for (int k = 0; k < conv_k; ++k)
                    acc = fmaf(__half2float(s_stream[(t + k * conv_dil) * PLE_DEC_THREADS + tid]), cw_reg[k], acc);
            }
            else
            {
                for (int k = 0; k < conv_k; ++k)
                    acc = fmaf(__half2float(s_stream[(t + k * conv_dil) * PLE_DEC_THREADS + tid]), __half2float(cw[k]), acc);
            }
            const float conv_out = acc * __fdividef(1.0f, 1.0f + __expf(-acc));
            if (keep_scale != 0.0f)
                streams[(size_t) r * hc + c] += (g_f + conv_out) * keep_scale;
        }

        if (row)
        {
            const int total_len = win + seq;
            if (save_history)
            {
                const int w = state_len < total_len ? state_len : total_len;
                const int dst_start = state_len - w;
                const int src_start = total_len - w;
                for (int j = 0; j < w; ++j)
                    row[dst_start + j] = s_stream[(src_start + j) * PLE_DEC_THREADS + tid];
            }
            else
            {
                for (int j = 0; j < win; ++j)
                    row[j] = s_stream[(seq + j) * PLE_DEC_THREADS + tid];
            }
        }
    }
}

void ple_forward_streams_decode
(
    at::Tensor streams,                          // (bsz, seq, H, D) fp32 contiguous, updated in place
    const at::Tensor& emb,                       // (bsz, seq, ple_dim) half contiguous
    const at::Tensor& key_w,                     // (ple_dim, H * D) half (or narrow view of kv_w)
    const at::Tensor& value_w,                   // (ple_dim, D) half (or narrow view of kv_w)
    const at::Tensor& norm_key_w,                // (H * D) half/bf16 contiguous
    const at::Tensor& norm_query_w,              // (H * D) half/bf16 contiguous
    const c10::optional<at::Tensor>& norm_conv_w,// (H * D) half/bf16 contiguous, or none
    const c10::optional<at::Tensor>& conv_w,     // (H * D, 1, ksize) half contiguous, or none
    c10::optional<at::Tensor> conv_state,        // (H * D, state_len) for bsz==1 or (bsz, H * D, state_len), or none
    at::Tensor key_buf,                          // (bsz * seq, H * D) half (contiguous or narrow view of kv_buf)
    at::Tensor val_buf,                          // (bsz * seq, D) half (contiguous or narrow view of kv_buf)
    double rms_eps,
    double norm_bias,
    double gate_scale,
    int64_t conv_dilation,                       // negative encodes save_history=true with dilation = -conv_dilation
    double keep_scale
)
{
    py::gil_scoped_release release;
    const at::cuda::OptionalCUDAGuard device_guard(streams.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(streams.dim() == 4 && streams.size(0) >= 1 && streams.size(1) >= 1 &&
                streams.is_contiguous() && streams.dtype() == at::kFloat,
                "ple_forward_streams_decode: streams must be contiguous (bsz, seq, H, D) float32");
    const int64_t bsz = streams.size(0);
    const int64_t seq = streams.size(1);
    const int64_t H = streams.size(2);
    const int64_t D = streams.size(3);
    const int64_t R = bsz * seq;
    const int64_t hc = H * D;

    TORCH_CHECK(emb.dim() == 3 && emb.size(0) == bsz && emb.size(1) == seq &&
                emb.is_contiguous() && emb.dtype() == at::kHalf,
                "ple_forward_streams_decode: emb must be contiguous (bsz, seq, ple_dim) half");
    TORCH_CHECK(D > 0 && D % 4 == 0, "ple_forward_streams_decode: D must be a positive multiple of 4");
    if (!H) return;

    TORCH_CHECK(key_buf.dtype() == at::kHalf && key_buf.dim() == 2 &&
                key_buf.size(0) == R && key_buf.size(1) == hc &&
                key_buf.stride(1) == 1 && (R == 1 || key_buf.stride(0) % 4 == 0),
                "ple_forward_streams_decode: key_buf must be (bsz * seq, H * D) half with unit inner stride");
    TORCH_CHECK(val_buf.dtype() == at::kHalf && val_buf.dim() == 2 &&
                val_buf.size(0) == R && val_buf.size(1) == D &&
                val_buf.stride(1) == 1 && (R == 1 || val_buf.stride(0) % 4 == 0),
                "ple_forward_streams_decode: val_buf must be (bsz * seq, D) half with unit inner stride");
    TORCH_CHECK(norm_key_w.is_contiguous() && norm_key_w.numel() == hc &&
                norm_query_w.is_contiguous() && norm_query_w.numel() == hc &&
                norm_key_w.dtype() == norm_query_w.dtype(),
                "ple_forward_streams_decode: norm weights must be contiguous (H * D) with matching dtype");
    const auto w_dtype = norm_key_w.dtype();
    TORCH_CHECK(w_dtype == at::kHalf || w_dtype == at::kBFloat16,
                "ple_forward_streams_decode: norm weights must be half or bfloat16");

    const bool has_conv = conv_w.has_value();
    const bool save_history = conv_dilation < 0;
    const int64_t dil = save_history ? -conv_dilation : conv_dilation;
    int conv_k = 0;
    int state_len = 0;
    int64_t state_batch_stride = 0;
    int64_t state_ch_stride = 0;
    half* conv_state_ptr = nullptr;
    const half* conv_w_ptr = nullptr;
    const void* norm_conv_ptr = nullptr;
    int64_t win = 0;

    if (has_conv)
    {
        TORCH_CHECK(dil >= 1, "ple_forward_streams_decode: abs(conv_dilation) must be >= 1");
        TORCH_CHECK(norm_conv_w.has_value() && norm_conv_w->is_contiguous() &&
                    norm_conv_w->numel() == hc && norm_conv_w->dtype() == w_dtype,
                    "ple_forward_streams_decode: norm_conv_w must match norm_key_w");
        TORCH_CHECK(conv_w->dim() == 3 && conv_w->size(0) == hc && conv_w->size(1) == 1 &&
                    conv_w->size(2) >= 1 && conv_w->is_contiguous() && conv_w->dtype() == at::kHalf,
                    "ple_forward_streams_decode: conv_w must be contiguous (H * D, 1, ksize) half");
        conv_k = (int) conv_w->size(2);
        win = (conv_k - 1) * dil;
        TORCH_CHECK((seq == 1 && !save_history) || (win + seq <= PLE_DEC_MAX_STREAM),
                    "ple_forward_streams_decode: win + seq exceeds PLE_DEC_MAX_STREAM");
        if (conv_state.has_value())
        {
            TORCH_CHECK(conv_state->dtype() == at::kHalf,
                        "ple_forward_streams_decode: conv_state must be half");
            if (conv_state->dim() == 2)
            {
                TORCH_CHECK(bsz == 1 && conv_state->size(0) == hc &&
                            conv_state->size(1) >= win && conv_state->stride(1) == 1,
                            "ple_forward_streams_decode: 2D conv_state must be (H * D, >=win) half with unit inner stride and bsz == 1");
                state_len = (int) conv_state->size(1);
                state_batch_stride = 0;
                state_ch_stride = conv_state->stride(0);
            }
            else
            {
                TORCH_CHECK(conv_state->dim() == 3 && conv_state->size(0) == bsz &&
                            conv_state->size(1) == hc && conv_state->size(2) >= win &&
                            conv_state->stride(2) == 1,
                            "ple_forward_streams_decode: 3D conv_state must be (bsz, H * D, >=win) half with unit inner stride");
                state_len = (int) conv_state->size(2);
                state_batch_stride = conv_state->stride(0);
                state_ch_stride = conv_state->stride(1);
            }
            conv_state_ptr = (half*) conv_state->data_ptr();
        }
        conv_w_ptr = (const half*) conv_w->data_ptr();
        norm_conv_ptr = norm_conv_w->data_ptr();
    }

    const int64_t E = emb.size(2);
    at::Tensor emb2 = emb.view({R, E});

    // When key_w/value_w are adjacent column slices of a single (E, hc + D) kv_w and
    // key_buf/val_buf are adjacent column slices of a single (R, hc + D) kv_buf, run one GEMV/GEMM.
    const bool weights_adjacent =
        key_w.dim() == 2 && value_w.dim() == 2 &&
        key_w.dtype() == at::kHalf && value_w.dtype() == at::kHalf &&
        key_w.size(0) == E && value_w.size(0) == E &&
        key_w.size(1) == hc && value_w.size(1) == D &&
        key_w.stride(1) == 1 && value_w.stride(1) == 1 &&
        key_w.stride(0) == hc + D && value_w.stride(0) == hc + D &&
        key_w.is_alias_of(value_w) &&
        ((const half*) value_w.data_ptr() == (const half*) key_w.data_ptr() + hc);
    const bool bufs_adjacent =
        key_buf.is_alias_of(val_buf) &&
        (R == 1 || (key_buf.stride(0) == hc + D && val_buf.stride(0) == hc + D)) &&
        ((const half*) val_buf.data_ptr() == (const half*) key_buf.data_ptr() + hc);

    if (weights_adjacent && bufs_adjacent)
    {
        at::Tensor kv_w_full = key_w.as_strided({E, hc + D}, {hc + D, 1}, key_w.storage_offset());
        at::Tensor kv_buf_full = key_buf.as_strided({R, hc + D}, {hc + D, 1}, key_buf.storage_offset());
        at::mm_out(kv_buf_full, emb2, kv_w_full);
    }
    else
    {
        if (key_buf.is_contiguous())
            at::mm_out(key_buf, emb2, key_w);
        else
            key_buf.copy_(at::mm(emb2, key_w));
        if (val_buf.is_contiguous())
            at::mm_out(val_buf, emb2, value_w);
        else
            val_buf.copy_(at::mm(emb2, value_w));
    }

    const int64_t key_row_stride = key_buf.stride(0);
    const int64_t val_row_stride = val_buf.stride(0);

    if (!has_conv)
    {
        auto launch_convless = [&] (auto tag_w)
        {
            using wt = decltype(tag_w);
            ple_decode_convless_kernel<wt><<<(unsigned int) (R * H), PLE_DEC_THREADS, 0, stream>>>
            (
                (float*) streams.data_ptr(),
                (const half*) key_buf.data_ptr(),
                (const half*) val_buf.data_ptr(),
                (const wt*) norm_key_w.data_ptr(),
                (const wt*) norm_query_w.data_ptr(),
                (int) H,
                (int) D,
                key_row_stride,
                val_row_stride,
                (float) rms_eps,
                (float) norm_bias,
                (float) gate_scale,
                (float) keep_scale
            );
        };
        if (w_dtype == at::kHalf) launch_convless(half{});
        else                      launch_convless(ple_bfloat16{});
    }
    else
    {
        at::Tensor params_buf = at::empty({R * H * 2}, streams.options());
        const bool seq1_no_hist = (seq == 1 && !save_history);
        const dim3 apply_grid((unsigned int) CEIL_DIVIDE(D, PLE_DEC_THREADS), (unsigned int) H, (unsigned int) bsz);
        const size_t smem_bytes = seq1_no_hist ? 0 : (size_t) (win + seq) * PLE_DEC_THREADS * sizeof(half);

        auto launch_conv = [&] (auto tag_w, auto tag_seq1)
        {
            using wt = decltype(tag_w);
            constexpr bool seq1_flag = decltype(tag_seq1)::value;
            ple_decode_reduce_kernel<wt><<<(unsigned int) (R * H), PLE_DEC_THREADS, 0, stream>>>
            (
                (const float*) streams.data_ptr(),
                (const half*) key_buf.data_ptr(),
                (const half*) val_buf.data_ptr(),
                (const wt*) norm_key_w.data_ptr(),
                (const wt*) norm_query_w.data_ptr(),
                (float2*) params_buf.data_ptr(),
                (int) H,
                (int) D,
                key_row_stride,
                val_row_stride,
                (float) rms_eps,
                (float) norm_bias,
                (float) gate_scale
            );
            ple_decode_conv_apply_kernel<wt, seq1_flag><<<apply_grid, PLE_DEC_THREADS, smem_bytes, stream>>>
            (
                (float*) streams.data_ptr(),
                (const half*) val_buf.data_ptr(),
                (const float2*) params_buf.data_ptr(),
                (const wt*) norm_conv_ptr,
                conv_w_ptr,
                conv_state_ptr,
                (int) seq,
                (int) H,
                (int) D,
                conv_k,
                (int) dil,
                state_len,
                val_row_stride,
                state_batch_stride,
                state_ch_stride,
                (float) norm_bias,
                (float) keep_scale,
                save_history
            );
        };

        if (w_dtype == at::kHalf)
        {
            if (seq1_no_hist) launch_conv(half{}, std::true_type{});
            else              launch_conv(half{}, std::false_type{});
        }
        else
        {
            if (seq1_no_hist) launch_conv(ple_bfloat16{}, std::true_type{});
            else              launch_conv(ple_bfloat16{}, std::false_type{});
        }
    }
    cuda_check(cudaPeekAtLastError());
}
