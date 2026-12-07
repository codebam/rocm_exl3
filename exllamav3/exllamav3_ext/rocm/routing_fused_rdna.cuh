#pragma once

// RDNA: DS3-style no-group routing at bsz 1 as one launch. The two-launch form is the router GEMV and a one-block
// top-k over its scores, small enough that the dispatch gap between them is a large part of the cost, once per MoE
// layer per token. Here the GEMV blocks store their scores, and the last block to arrive (release fence + counter,
// acquire fence) runs routing_ds3_nogroup_topk_kernel's body verbatim on the stored scores: same keys, payloads,
// warp_topk_shared and normalization, so indices and weights are bit-identical to the two-launch form. The counter
// resets itself (no memset, nothing to patch under graph capture), and the last-block pattern is wait-free.
// Included by routing.cu after the top-k helpers it reuses.

__device__ unsigned int g_routing_fused_counter;

template <int ACT, int U>
__global__ __launch_bounds__(RGW_WARPS * 32)
void routing_ds3_nogroup_fused_kernel
(
    const half* __restrict__ x,         // (k)
    const half* __restrict__ gate_t,    // (E, k)
    half* __restrict__ scores,          // (E)
    const half* __restrict__ bias,
    int64_t* __restrict__ topk_indices,
    half* __restrict__ topk_weights,
    const float scaling_factor,
    const int k,
    const int num_experts,
    const int K
)
{
    extern __shared__ uint32_t rg_sh[];
    __shared__ int sh_last;
    const int t = threadIdx.x;
    const int lane_id = t % 32;
    const int warp_id = t / 32;
    const int row = blockIdx.x * RGW_WARPS + warp_id;

    float sum = routing_gemv_rdna_w16_row<U>(x, gate_t, k, row, row < num_experts, rg_sh);
    if (row < num_experts && lane_id == 0)
        scores[row] = __float2half_rn(sum);

    // Arrive: every thread's stores are released before thread 0 counts the block
    __threadfence();
    __syncthreads();
    if (t == 0)
    {
        unsigned int old = atomicAdd(&g_routing_fused_counter, 1u);
        sh_last = (old == gridDim.x - 1);
    }
    __syncthreads();
    if (!sh_last) return;
    __threadfence();
    if (t == 0) g_routing_fused_counter = 0u;

    // routing_ds3_nogroup_topk_kernel, row 0, over the whole block's threads. The keys reuse the x staging
    // area of the LDS (the host checks it holds 2 * E floats)
    float* sh_key = reinterpret_cast<float*>(rg_sh);
    float* sh_payload = sh_key + num_experts;
    __syncthreads();
    for (int e = t; e < num_experts; e += RGW_WARPS * 32)
    {
        float logit = __half2float(scores[e]);
        float act = bias ? routing_act<ACT>(logit) : 0.0f;
        sh_key[e] = bias ? act + __half2float(bias[e]) : logit;
        sh_payload[e] = bias ? act : logit;
    }
    __syncthreads();

    if (warp_id == 0)
    {
        float o;
        int out_idx;
        warp_topk_shared(sh_key, sh_payload, num_experts, K, o, out_idx);
        if (lane_id < K && !bias)
            o = routing_act<ACT>(o);

        float s = warp_reduce_sum_first_k(o, K) + 1e-20f;
        if (lane_id < K)
        {
            topk_indices[lane_id] = (int64_t) out_idx;
            topk_weights[lane_id] = __float2half_rn(o * scaling_factor / s);
        }
    }
}

// Runs the fused form when the call fits it (bsz 1, transposed gate, shapes and alignment); false otherwise,
// with nothing launched
static bool routing_ds3_nogroup_fused_try
(
    const at::Tensor& hidden,
    const c10::optional<at::Tensor>& gate_t,
    at::Tensor& scores,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& topk_indices,
    at::Tensor& topk_weights,
    const float scaling_factor,
    const int act_fn,
    cudaStream_t stream
)
{
    if (!gate_t.has_value() || !hidden.is_contiguous() || !gate_t.value().is_contiguous()) return false;
    const int k = hidden.size(-1);
    const int E = scores.size(-1);
    if (hidden.numel() != k || scores.numel() != E || topk_indices.size(0) != 1) return false;
    if (hidden.dtype() != at::kHalf || gate_t.value().dtype() != at::kHalf) return false;
    if (scores.dtype() != at::kHalf || topk_indices.dtype() != at::kLong || topk_weights.dtype() != at::kHalf) return false;
    if (bias.has_value() && bias.value().dtype() != at::kHalf) return false;
    const int K = topk_indices.size(1);
    if (E > MAX_NUM_EXPERTS || K > MAX_K || K > E || K > 32) return false;
    if (k & 7) return false;
    const half* xp = (const half*) hidden.data_ptr();
    const half* wp = (const half*) gate_t.value().data_ptr();
    if (((uintptr_t) xp | (uintptr_t) wp) & 15) return false;
    if (k / 2 < 2 * E) return false;
    const size_t smem = (size_t) (k / 2 + RGW_WARPS * RGW_U * 128) * 4;
    if (smem > 48 * 1024) return false;

    const dim3 grid(CEIL_DIVIDE(E, RGW_WARPS));
    const dim3 block(RGW_WARPS * 32);
    const half* bp = bias.has_value() ? (const half*) bias.value().data_ptr() : nullptr;
    if (act_fn == ROUTING_ACT_SQRTSP)
        routing_ds3_nogroup_fused_kernel<ROUTING_ACT_SQRTSP, RGW_U><<<grid, block, smem, stream>>>
            (xp, wp, (half*) scores.data_ptr(), bp, (int64_t*) topk_indices.data_ptr(), (half*) topk_weights.data_ptr(),
             scaling_factor, k, E, K);
    else
        routing_ds3_nogroup_fused_kernel<ROUTING_ACT_SIGMOID, RGW_U><<<grid, block, smem, stream>>>
            (xp, wp, (half*) scores.data_ptr(), bp, (int64_t*) topk_indices.data_ptr(), (half*) topk_weights.data_ptr(),
             scaling_factor, k, E, K);
    cuda_check(cudaPeekAtLastError());
    return true;
}

// =============================================================================
// RDNA FP32 router GEMV (m = 1..8) + fused routing_std top-k
// =============================================================================
// Uses 16-byte uint4 loads for both x (staged cooperatively per block in LDS)
// and gate_t (staged per warp in LDS and read back at strided lane offsets so
// the per-lane FMA chain and shfl_down tree match routing_gemv_f32_kernel /
// routing_gemm_f32_kernel bit-for-bit). RGW32_WARPS = 2 warps/block gives
// E/2 blocks (128 blocks for E=256), filling all 48 WGPs on gfx1100.

#define RGW32_WARPS 2
#define RGW32_U 4

__device__ unsigned int g_routing_std_fused_counter;

template <int M, int U>
__device__ __forceinline__ void routing_gemv_rdna_f32_rows
(
    const half* __restrict__ x,         // (m, k)
    const half* __restrict__ gate_t,    // (E, k)
    const int k,
    const int m,
    const int row,
    const bool valid,
    uint32_t* rg_sh,
    float* out                          // [M], valid in lane 0 when `valid`
)
{
    const int k2 = k / 2;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    uint32_t* xs = rg_sh;
    uint32_t* wt = rg_sh + (m + warp) * U * 128;
    const half2* xs2 = (const half2*) xs;
    const half2* wt2 = (const half2*) wt;
    const uint4* w4 = valid ? (const uint4*) (gate_t + (size_t) row * k) : nullptr;
    const int nb = k2 / 128;

    float acc[M];
    #pragma unroll
    for (int r = 0; r < M; ++r) acc[r] = 0.0f;

    int b0 = 0;
    for (; b0 + U <= nb; b0 += U)
    {
        uint4 wv[U];
        if (valid)
        {
            #pragma unroll
            for (int u = 0; u < U; ++u)
                wv[u] = w4[(b0 + u) * 32 + lane];
        }
        for (int idx = threadIdx.x; idx < m * U * 32; idx += RGW32_WARPS * 32)
        {
            const int r = idx / (U * 32);
            const int blk = idx % (U * 32);
            ((uint4*) xs)[idx] = ((const uint4*) (x + (size_t) r * k))[b0 * 32 + blk];
        }
        if (valid)
        {
            #pragma unroll
            for (int u = 0; u < U; ++u)
                ((uint4*) (wt + u * 128))[lane] = wv[u];
        }
        __syncthreads();
        if (valid)
        {
            #pragma unroll
            for (int u = 0; u < U; ++u)
            {
                #pragma unroll
                for (int q = 0; q < 4; ++q)
                {
                    float2 wf = __half22float2(wt2[u * 128 + q * 32 + lane]);
                    #pragma unroll
                    for (int r = 0; r < M; ++r)
                    {
                        if (r >= m) break;
                        float2 xf = __half22float2(xs2[(r * U + u) * 128 + q * 32 + lane]);
                        acc[r] = fmaf(xf.x, wf.x, acc[r]);
                        acc[r] = fmaf(xf.y, wf.y, acc[r]);
                    }
                }
            }
        }
        __syncthreads();
    }
    for (; b0 < nb; ++b0)
    {
        uint4 wv;
        if (valid) wv = w4[b0 * 32 + lane];
        for (int idx = threadIdx.x; idx < m * 32; idx += RGW32_WARPS * 32)
        {
            const int r = idx / 32;
            const int l = idx % 32;
            ((uint4*) xs)[idx] = ((const uint4*) (x + (size_t) r * k))[b0 * 32 + l];
        }
        if (valid) ((uint4*) wt)[lane] = wv;
        __syncthreads();
        if (valid)
        {
            #pragma unroll
            for (int q = 0; q < 4; ++q)
            {
                float2 wf = __half22float2(wt2[q * 32 + lane]);
                #pragma unroll
                for (int r = 0; r < M; ++r)
                {
                    if (r >= m) break;
                    float2 xf = __half22float2(xs2[r * 128 + q * 32 + lane]);
                    acc[r] = fmaf(xf.x, wf.x, acc[r]);
                    acc[r] = fmaf(xf.y, wf.y, acc[r]);
                }
            }
        }
        __syncthreads();
    }

    if (valid)
    {
        const half2* w2 = (const half2*) (gate_t + (size_t) row * k);
        for (int j = nb * 128 + lane; j < k2; j += 32)
        {
            float2 wf = __half22float2(w2[j]);
            #pragma unroll
            for (int r = 0; r < M; ++r)
            {
                if (r >= m) break;
                const half2* x2r = (const half2*) (x + (size_t) r * k);
                float2 xf = __half22float2(x2r[j]);
                acc[r] = fmaf(xf.x, wf.x, acc[r]);
                acc[r] = fmaf(xf.y, wf.y, acc[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < M; ++r)
        {
            if (r >= m) break;
            float s = acc[r];
            for (int offset = 16; offset > 0; offset >>= 1)
                s += __shfl_down_sync(0xffffffffu, s, offset);
            out[r] = s;
        }
    }
}

template <int M, int U>
__global__ __launch_bounds__(RGW32_WARPS * 32)
void routing_gemv_rdna_f32_kernel
(
    const half* __restrict__ x,         // (m, k)
    const half* __restrict__ gate_t,    // (E, k)
    float* __restrict__ scores,         // (m, E)
    const int k,
    const int E,
    const int m
)
{
    extern __shared__ uint32_t rg_sh[];
    const int warp_id = threadIdx.x / 32;
    const int lane_id = threadIdx.x % 32;
    const int row = blockIdx.x * RGW32_WARPS + warp_id;

    float out[M];
    routing_gemv_rdna_f32_rows<M, U>(x, gate_t, k, m, row, row < E, rg_sh, out);
    if (row < E && lane_id == 0)
    {
        #pragma unroll
        for (int r = 0; r < M; ++r)
        {
            if (r >= m) break;
            scores[(size_t) r * E + row] = out[r];
        }
    }
}

static bool routing_gemv_rdna_f32_try
(
    const at::Tensor& hidden,
    const at::Tensor& gate_t,
    at::Tensor& scores,
    cudaStream_t stream
)
{
    const int k = (int) gate_t.size(1);
    const int E = (int) gate_t.size(0);
    if (k <= 0 || (k & 7)) return false;
    const int64_t R = hidden.numel() / k;
    if (R < 1 || R > 8) return false;
    const half* xp = (const half*) hidden.data_ptr();
    const half* wp = (const half*) gate_t.data_ptr();
    if (((uintptr_t) xp | (uintptr_t) wp) & 15) return false;
    const int m = (int) R;
    const size_t smem = (size_t) (m + RGW32_WARPS) * RGW32_U * 128 * sizeof(uint32_t);
    if (smem > 48 * 1024) return false;

    const dim3 grid(CEIL_DIVIDE(E, RGW32_WARPS));
    const dim3 block(RGW32_WARPS * 32);
    float* sp = (float*) scores.data_ptr();
    if (m == 1)      routing_gemv_rdna_f32_kernel<1, RGW32_U><<<grid, block, smem, stream>>>(xp, wp, sp, k, E, m);
    else if (m <= 2) routing_gemv_rdna_f32_kernel<2, RGW32_U><<<grid, block, smem, stream>>>(xp, wp, sp, k, E, m);
    else if (m <= 4) routing_gemv_rdna_f32_kernel<4, RGW32_U><<<grid, block, smem, stream>>>(xp, wp, sp, k, E, m);
    else             routing_gemv_rdna_f32_kernel<8, RGW32_U><<<grid, block, smem, stream>>>(xp, wp, sp, k, E, m);
    cuda_check(cudaPeekAtLastError());
    return true;
}

template <int M, int U>
__global__ __launch_bounds__(RGW32_WARPS * 32)
void routing_std_fused_f32_kernel
(
    const half* __restrict__ x,                     // (m, k)
    const half* __restrict__ gate_t,                // (E, k)
    float* __restrict__ scores,                     // (m, E)
    int64_t* __restrict__ topk_indices,             // (m, K)
    half* __restrict__ topk_weights,                // (m, K)
    const bfloat16* __restrict__ per_expert_scale,  // (E) or nullptr
    const half* __restrict__ bias,                  // (E) or nullptr
    const int k,
    const int num_experts,
    const int K,
    const int m
)
{
    extern __shared__ uint32_t rg_sh[];
    __shared__ int sh_last;
    const int t = threadIdx.x;
    const int warp_id = t / 32;
    const int lane_id = t % 32;
    const int row = blockIdx.x * RGW32_WARPS + warp_id;

    float out[M];
    routing_gemv_rdna_f32_rows<M, U>(x, gate_t, k, m, row, row < num_experts, rg_sh, out);
    if (row < num_experts && lane_id == 0)
    {
        #pragma unroll
        for (int r = 0; r < M; ++r)
        {
            if (r >= m) break;
            scores[(size_t) r * num_experts + row] = out[r];
        }
    }

    // Arrive: release all score stores before thread 0 counts the block
    __threadfence();
    __syncthreads();
    if (t == 0)
    {
        unsigned int old = atomicAdd(&g_routing_std_fused_counter, 1u);
        sh_last = (old == gridDim.x - 1);
    }
    __syncthreads();
    if (!sh_last) return;
    __threadfence();
    if (t == 0) g_routing_std_fused_counter = 0u;

    // Last block: run routing_std_topk_kernel<float> across RGW32_WARPS warps in parallel
    // (each warp owns its own sh_key slice in rg_sh, bit-identical to routing_std_topk_kernel<float>)
    float* sh_keys = reinterpret_cast<float*>(rg_sh);
    float* my_sh_key = sh_keys + warp_id * num_experts;
    for (int r = warp_id; r < m; r += RGW32_WARPS)
    {
        const float* row_scores = scores + (size_t) r * num_experts;
        float max_logit = -1.0e30f;
        for (int e = lane_id; e < num_experts; e += 32)
        {
            float logit = row_scores[e];
            if (bias) logit += __half2float(bias[e]);
            my_sh_key[e] = logit;
            max_logit = fmaxf(max_logit, logit);
        }
        max_logit = warp_reduce_max_f(max_logit);
        max_logit = __shfl_sync(0xffffffffu, max_logit, 0);
        __syncwarp();

        float ev;
        int out_idx;
        warp_topk_shared(my_sh_key, nullptr, num_experts, K, ev, out_idx);
        ev = lane_id < K ? exp_det(ev - max_logit) : 0.0f;
        float sum = warp_reduce_sum_first_k(ev, K) + 1e-20f;
        ev /= sum;

        if (lane_id < K)
        {
            if (per_expert_scale)
                ev *= __bfloat162float(per_expert_scale[out_idx]);
            topk_indices[(size_t) r * K + lane_id] = (int64_t) out_idx;
            topk_weights[(size_t) r * K + lane_id] = __float2half_rn(ev);
        }
        __syncwarp();
    }
}

static bool routing_std_fused_f32_try
(
    const at::Tensor& hidden,
    const c10::optional<at::Tensor>& gate_t,
    at::Tensor& scores,
    at::Tensor& topk_indices,
    at::Tensor& topk_weights,
    const c10::optional<at::Tensor>& per_expert_scale,
    const c10::optional<at::Tensor>& bias,
    cudaStream_t stream
)
{
    if (!gate_t.has_value() || !hidden.is_contiguous() || !gate_t.value().is_contiguous() || !scores.is_contiguous())
        return false;
    if (!topk_indices.is_contiguous() || !topk_weights.is_contiguous()) return false;
    if (bias.has_value() && !bias.value().is_contiguous()) return false;
    if (per_expert_scale.has_value() && !per_expert_scale.value().is_contiguous()) return false;
    if (gate_t.value().dim() != 2 || gate_t.value().dtype() != at::kHalf) return false;

    const int k = (int) gate_t.value().size(1);
    const int E = (int) gate_t.value().size(0);
    const int bsz = (int) scores.size(0);
    const int K = (int) topk_indices.size(1);
    // Fused GEMV+topk beats the split path for bsz=1..4 on gfx1100; bsz=5..8 uses M=8
    // which spills VGPRs vs the split GEMM+topk path.
    if (bsz < 1 || bsz > 4 || k <= 0 || (k & 7)) return false;
    if (scores.size(1) != E || hidden.numel() != (int64_t) bsz * k) return false;
    if (E > MAX_NUM_EXPERTS || K > MAX_K || K > E || K > 32) return false;

    const half* xp = (const half*) hidden.data_ptr();
    const half* wp = (const half*) gate_t.value().data_ptr();
    if (((uintptr_t) xp | (uintptr_t) wp) & 15) return false;

    const size_t gemv_smem = (size_t) (bsz + RGW32_WARPS) * RGW32_U * 128 * sizeof(uint32_t);
    const size_t topk_smem = (size_t) RGW32_WARPS * E * sizeof(float);
    const size_t smem = gemv_smem > topk_smem ? gemv_smem : topk_smem;
    if (smem > 48 * 1024) return false;

    const dim3 grid(CEIL_DIVIDE(E, RGW32_WARPS));
    const dim3 block(RGW32_WARPS * 32);
    float* sp = (float*) scores.data_ptr();
    int64_t* ip = (int64_t*) topk_indices.data_ptr();
    half* owp = (half*) topk_weights.data_ptr();
    const bfloat16* psp = (const bfloat16*) OPTPTR(per_expert_scale);
    const half* bp = (const half*) OPTPTR(bias);

    if (bsz == 1)      routing_std_fused_f32_kernel<1, RGW32_U><<<grid, block, smem, stream>>>(xp, wp, sp, ip, owp, psp, bp, k, E, K, bsz);
    else if (bsz <= 2) routing_std_fused_f32_kernel<2, RGW32_U><<<grid, block, smem, stream>>>(xp, wp, sp, ip, owp, psp, bp, k, E, K, bsz);
    else if (bsz <= 4) routing_std_fused_f32_kernel<4, RGW32_U><<<grid, block, smem, stream>>>(xp, wp, sp, ip, owp, psp, bp, k, E, K, bsz);
    else               routing_std_fused_f32_kernel<8, RGW32_U><<<grid, block, smem, stream>>>(xp, wp, sp, ip, owp, psp, bp, k, E, K, bsz);
    cuda_check(cudaPeekAtLastError());
    return true;
}
