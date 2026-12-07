from __future__ import annotations
import math
import torch
import triton
import triton.language as tl
from ..util.backend import ROCM
from .attention_fn.smem import pick_config, shared_bytes

# Fast non-TP fp16 Tensor-Core prefill path for GatedResidual (see hyperconnections.py):
#
#   if HAS_APPLY:
#       s[r, h, d] += post_prev[r, h] * y_prev[r, d]       (in-place residual update folded from prev site)
#   rmr[r, h] = rsqrt(mean_d(s[r, h, d]^2) + eps)
#   xw[r, h, d] = s[r, h, d] * rmr[r, h] * w_h[h, d]
#   dm[r, :] = sum_h (xw[r, h, :] @ proj_h[:, h*D:(h+1)*D]^T) / H
#   t[r, :] = silu(dm[r, :RANK])                           (fp16)
#   post[r, :] = 2 * sigmoid(dm[r, RANK:RANK+H])           (fp32, if USE_COMBINE)
#   mixed[r, d] = (1/H) * sum_h sigmoid((t @ up_h[h])[r, d]) * xw[r, h, d]   (fp16)
#
# Split across 3 small/fused kernels so no (R, H, D) normalized copy is materialized and no permanent
# second copy of up_h is kept in VRAM:
#   1. _gr_dots_split_h_kernel: grid=(H, cdiv(R, BM)) — single pass over s (with optional folded
#      hc_apply), online per-row scaling to prevent fp16 overflow on massive activations, and fp16
#      Tensor-Core dot into dm_h (H, R, RANK) + post_h (H, R, H) + rmr (R, H).
#   2. _gr_reduce_latent_kernel: reduces dm_h across H -> t (R, RANK) fp16 and post_h -> post (R, H) fp32.
#   3. unpack upx_h -> transient up_t (H, RANK, D) + _gr_gate_4stream_kernel: loads t once per K
#      tile across all H=4 streams, fuses sigmoid(g) * (s * rmr * w_h) -> mixed (R, D) fp16.
#
# Under TP ("backend" in params), GatedResidual keeps the deterministic int8 gr_mix_tiled path so
# replicated routing remains bit-identical across heterogeneous GPUs.


@triton.jit(do_not_specialize = ["R"])
def _gr_dots_split_h_kernel(
    s,          # (R, H, D) fp32, updated in place when HAS_APPLY
    y_prev,     # (R, D) fp16 or fp32 (ignored when not HAS_APPLY)
    post_prev,  # (R, H) fp32 (ignored when not HAS_APPLY)
    w_h,        # (H, D) fp16
    proj_h,     # (Mpad, H * D) fp16: rows [0:RANK] = down, [RANK:RANK+H] = inject (when USE_COMBINE)
    dm_h,       # (H, R, RANK) fp32 scratch
    post_h,     # (H, R, H) fp32 scratch (ignored when not USE_COMBINE)
    rmr_out,    # (R, H) fp32
    R,
    eps: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    RANK: tl.constexpr,
    Mpad: tl.constexpr,
    RANK_BLOCKS: tl.constexpr,   # ceil(RANK / 128), supports 1..4
    USE_COMBINE: tl.constexpr,
    HAS_APPLY: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    h = tl.program_id(0)
    pm = tl.program_id(1)
    om = pm * BM + tl.arange(0, BM)
    vm = om < R
    on = tl.arange(0, 128)
    on_inj = tl.arange(0, 16)
    ok0 = tl.arange(0, BK)

    if HAS_APPLY:
        p_prev = tl.load(post_prev + om * H + h, mask = vm, other = 0.0)

    ss = tl.zeros((BM,), dtype = tl.float32)
    a0 = tl.zeros((BM, 128), dtype = tl.float32)
    a1 = tl.zeros((BM, 128), dtype = tl.float32)
    a2 = tl.zeros((BM, 128), dtype = tl.float32)
    a3 = tl.zeros((BM, 128), dtype = tl.float32)
    a_inj = tl.zeros((BM, 16), dtype = tl.float32)
    # Online per-row scale: normal fp16 down to ~4e-6 without triggering rescaling unless |xw| > 1024
    sc_run = tl.full((BM,), 1.0 / 16.0, dtype = tl.float32)

    s_h_base = s + (om[:, None].to(tl.int64) * H + h) * D
    w_h_base = w_h + h * D
    p_h_base = proj_h + h * D
    p_stride: tl.constexpr = H * D

    for d0 in range(0, D, BK):
        od = d0 + ok0
        sv = tl.load(s_h_base + od[None, :], mask = vm[:, None], other = 0.0, eviction_policy = "evict_first")
        if HAS_APPLY:
            yv = tl.load(y_prev + om[:, None].to(tl.int64) * D + od[None, :], mask = vm[:, None], other = 0.0).to(tl.float32)
            sv = sv + p_prev[:, None] * yv
            tl.store(s_h_base + od[None, :], sv, mask = vm[:, None], eviction_policy = "evict_first")
        ss += tl.sum(sv * sv, axis = 1)
        wv = tl.load(w_h_base + od).to(tl.float32)
        xw = sv * wv[None, :]

        # Rare online rescale on massive activations to keep fp16 dot operand well inside [-65504, 65504]
        tmax = tl.max(tl.abs(xw), axis = 1)
        if tl.max(tmax > 16384.0 * sc_run) != 0:
            new_sc = tl.maximum(sc_run, tmax / 4096.0)
            ratio = sc_run / new_sc
            a0 = a0 * ratio[:, None]
            if RANK_BLOCKS >= 2:
                a1 = a1 * ratio[:, None]
            if RANK_BLOCKS >= 3:
                a2 = a2 * ratio[:, None]
            if RANK_BLOCKS >= 4:
                a3 = a3 * ratio[:, None]
            if USE_COMBINE:
                a_inj = a_inj * ratio[:, None]
            sc_run = new_sc

        xh = (xw / sc_run[:, None]).to(tl.float16)

        if 128 <= Mpad:
            pt0 = tl.trans(tl.load(p_h_base + on[:, None] * p_stride + od[None, :], eviction_policy = "evict_last"))
        else:
            pt0 = tl.trans(tl.load(p_h_base + on[:, None] * p_stride + od[None, :],
                                   mask = on[:, None] < Mpad, other = 0.0, eviction_policy = "evict_last"))
        a0 = tl.dot(xh, pt0, a0)

        if RANK_BLOCKS >= 2:
            c1 = 128 + on
            if 256 <= Mpad:
                pt1 = tl.trans(tl.load(p_h_base + c1[:, None] * p_stride + od[None, :], eviction_policy = "evict_last"))
            else:
                pt1 = tl.trans(tl.load(p_h_base + c1[:, None] * p_stride + od[None, :],
                                       mask = c1[:, None] < Mpad, other = 0.0, eviction_policy = "evict_last"))
            a1 = tl.dot(xh, pt1, a1)

        if RANK_BLOCKS >= 3:
            c2 = 256 + on
            if 384 <= Mpad:
                pt2 = tl.trans(tl.load(p_h_base + c2[:, None] * p_stride + od[None, :], eviction_policy = "evict_last"))
            else:
                pt2 = tl.trans(tl.load(p_h_base + c2[:, None] * p_stride + od[None, :],
                                       mask = c2[:, None] < Mpad, other = 0.0, eviction_policy = "evict_last"))
            a2 = tl.dot(xh, pt2, a2)

        if RANK_BLOCKS >= 4:
            c3 = 384 + on
            if 512 <= Mpad:
                pt3 = tl.trans(tl.load(p_h_base + c3[:, None] * p_stride + od[None, :], eviction_policy = "evict_last"))
            else:
                pt3 = tl.trans(tl.load(p_h_base + c3[:, None] * p_stride + od[None, :],
                                       mask = c3[:, None] < Mpad, other = 0.0, eviction_policy = "evict_last"))
            a3 = tl.dot(xh, pt3, a3)

        if USE_COMBINE:
            inj_row = RANK + on_inj
            pt_inj = tl.trans(tl.load(p_h_base + inj_row[:, None] * p_stride + od[None, :],
                                      mask = on_inj[:, None] < H, other = 0.0, eviction_policy = "evict_last"))
            a_inj = tl.dot(xh, pt_inj, a_inj)

    rmr = tl.rsqrt(ss / D + eps)
    tl.store(rmr_out + om * H + h, rmr, mask = vm)
    eff = (rmr * sc_run)[:, None]

    dm_base = dm_h + (h.to(tl.int64) * R + om[:, None].to(tl.int64)) * RANK
    tl.store(dm_base + on[None, :], a0 * eff, mask = vm[:, None] & (on[None, :] < RANK))
    if RANK_BLOCKS >= 2:
        c1 = 128 + on
        tl.store(dm_base + c1[None, :], a1 * eff, mask = vm[:, None] & (c1[None, :] < RANK))
    if RANK_BLOCKS >= 3:
        c2 = 256 + on
        tl.store(dm_base + c2[None, :], a2 * eff, mask = vm[:, None] & (c2[None, :] < RANK))
    if RANK_BLOCKS >= 4:
        c3 = 384 + on
        tl.store(dm_base + c3[None, :], a3 * eff, mask = vm[:, None] & (c3[None, :] < RANK))
    if USE_COMBINE:
        post_base = post_h + (h.to(tl.int64) * R + om[:, None].to(tl.int64)) * H
        tl.store(post_base + on_inj[None, :], a_inj * eff, mask = vm[:, None] & (on_inj[None, :] < H))


@triton.jit(do_not_specialize = ["R"])
def _gr_reduce_latent_kernel(
    dm_h,       # (H, R, RANK) fp32
    post_h,     # (H, R, H) fp32 (dummy when not USE_COMBINE)
    t_out,      # (R, RANK) fp16
    post_out,   # (R, H) fp32 (dummy when not USE_COMBINE)
    R,
    H: tl.constexpr,
    RANK: tl.constexpr,
    RANK_PAD: tl.constexpr,
    USE_COMBINE: tl.constexpr,
    BM: tl.constexpr,
):
    pm = tl.program_id(0)
    om = pm * BM + tl.arange(0, BM)
    vm = om < R
    oc = tl.arange(0, RANK_PAD)
    vc = oc < RANK
    inv_h: tl.constexpr = 1.0 / H

    acc = tl.zeros((BM, RANK_PAD), dtype = tl.float32)
    for h in tl.static_range(H):
        base = dm_h + (h * R.to(tl.int64) + om[:, None].to(tl.int64)) * RANK + oc[None, :]
        acc += tl.load(base, mask = vm[:, None] & vc[None, :], other = 0.0)
    acc *= inv_h

    tl.store(t_out + om[:, None].to(tl.int64) * RANK + oc[None, :],
             (acc * tl.sigmoid(acc)).to(tl.float16), mask = vm[:, None] & vc[None, :])

    if USE_COMBINE:
        oh = tl.arange(0, H)
        p_acc = tl.zeros((BM, H), dtype = tl.float32)
        for h in tl.static_range(H):
            p_base = post_h + (h * R.to(tl.int64) + om[:, None].to(tl.int64)) * H + oh[None, :]
            p_acc += tl.load(p_base, mask = vm[:, None], other = 0.0)
        p_acc *= inv_h
        tl.store(post_out + om[:, None].to(tl.int64) * H + oh[None, :],
                 2.0 * tl.sigmoid(p_acc), mask = vm[:, None])


@triton.jit(do_not_specialize = ["R"])
def _gr_gate_4stream_kernel(
    t,          # (R, RANK) fp16
    up_t,       # (H, RANK, D) fp16, coalesced along D
    s,          # (R, H, D) fp32
    rmr,        # (R, H) fp32
    w_h,        # (H, D) fp16
    mixed,      # (R, D) fp16
    R,
    H: tl.constexpr,
    D: tl.constexpr,
    RANK: tl.constexpr,
    BM: tl.constexpr,
    BD: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(R, BM)
    num_d = D // BD
    num_in_grp = GROUP_M * num_d
    grp_id = pid // num_in_grp
    first_m = grp_id * GROUP_M
    grp_size = min(num_m - first_m, GROUP_M)
    pm = first_m + ((pid % num_in_grp) % grp_size)
    pd = (pid % num_in_grp) // grp_size

    om = pm * BM + tl.arange(0, BM)
    vm = om < R
    od = pd * BD + tl.arange(0, BD)
    inv_h: tl.constexpr = 1.0 / H

    g0 = tl.zeros((BM, BD), dtype = tl.float32)
    g1 = tl.zeros((BM, BD), dtype = tl.float32)
    g2 = tl.zeros((BM, BD), dtype = tl.float32)
    g3 = tl.zeros((BM, BD), dtype = tl.float32)

    u_stride_h: tl.constexpr = RANK * D
    u_base = up_t + od[None, :]
    t_base = t + om[:, None].to(tl.int64) * RANK

    for k0 in range(0, RANK, BK):
        ok = k0 + tl.arange(0, BK)
        tt = tl.load(t_base + ok[None, :], mask = vm[:, None], other = 0.0)
        u_off = ok[:, None] * D
        g0 = tl.dot(tt, tl.load(u_base + 0 * u_stride_h + u_off, eviction_policy = "evict_last"), g0)
        g1 = tl.dot(tt, tl.load(u_base + 1 * u_stride_h + u_off, eviction_policy = "evict_last"), g1)
        g2 = tl.dot(tt, tl.load(u_base + 2 * u_stride_h + u_off, eviction_policy = "evict_last"), g2)
        g3 = tl.dot(tt, tl.load(u_base + 3 * u_stride_h + u_off, eviction_policy = "evict_last"), g3)

    s_base = s + om[:, None].to(tl.int64) * (H * D) + od[None, :]
    # Accumulate sequentially per stream to keep peak live (BM, BD) tiles low (less VGPR pressure)
    s0 = tl.load(s_base + 0 * D, mask = vm[:, None], other = 0.0, eviction_policy = "evict_first") * \
        tl.load(rmr + om * H + 0, mask = vm, other = 0.0)[:, None] * tl.load(w_h + 0 * D + od).to(tl.float32)[None, :]
    out_acc = tl.sigmoid(g0) * s0

    s1 = tl.load(s_base + 1 * D, mask = vm[:, None], other = 0.0, eviction_policy = "evict_first") * \
        tl.load(rmr + om * H + 1, mask = vm, other = 0.0)[:, None] * tl.load(w_h + 1 * D + od).to(tl.float32)[None, :]
    out_acc += tl.sigmoid(g1) * s1

    s2 = tl.load(s_base + 2 * D, mask = vm[:, None], other = 0.0, eviction_policy = "evict_first") * \
        tl.load(rmr + om * H + 2, mask = vm, other = 0.0)[:, None] * tl.load(w_h + 2 * D + od).to(tl.float32)[None, :]
    out_acc += tl.sigmoid(g2) * s2

    s3 = tl.load(s_base + 3 * D, mask = vm[:, None], other = 0.0, eviction_policy = "evict_first") * \
        tl.load(rmr + om * H + 3, mask = vm, other = 0.0)[:, None] * tl.load(w_h + 3 * D + od).to(tl.float32)[None, :]
    out_acc = (out_acc + tl.sigmoid(g3) * s3) * inv_h

    tl.store(mixed + om[:, None].to(tl.int64) * D + od[None, :], out_acc.to(tl.float16),
             mask = vm[:, None], eviction_policy = "evict_first")


def _ws(dev, shape, dtype):
    numel = math.prod(shape)
    buf = torch.empty((1 << (numel - 1).bit_length(),), dtype = dtype, device = dev)
    return buf[: numel].view(shape)


def gr_mix_triton(
    s3: torch.Tensor,               # (R, H, D) fp32 contiguous, updated in place when y_prev is not None
    w_h: torch.Tensor,              # (H, D) fp16
    proj_h: torch.Tensor,           # (Mpad, H * D) fp16
    upx_h: torch.Tensor,            # (H, D // 4, RANK, 4) fp16
    rms_eps: float,
    rank: int,
    proj_m: int,
    use_combine: bool,
    y_prev: torch.Tensor | None = None,     # (R, D) fp16 or fp32 contiguous
    post_prev: torch.Tensor | None = None,  # (R, H) fp32 contiguous
):
    R, H, D = s3.shape
    dev = s3.device
    Mpad = proj_h.shape[0]
    RANK_BLOCKS = (rank + 127) // 128
    RANK_PAD = triton.next_power_of_2(rank)
    has_apply = y_prev is not None

    # Triton compiles for and launches on torch's current device, which need not be the tensors'
    # device across a layer split
    with torch.cuda.device(dev):
        dm_h = _ws(dev, (H, R, rank), torch.float)
        post_h = _ws(dev, (H, R, H), torch.float) if use_combine else None
        rmr = _ws(dev, (R, H), torch.float)
        t_buf = _ws(dev, (R, rank), torch.half)
        post = _ws(dev, (R, H), torch.float) if use_combine else None
        mixed = _ws(dev, (R, D), torch.half)

        y_arg = y_prev if has_apply else s3
        p_arg = post_prev if has_apply else rmr
        post_h_arg = post_h if use_combine else rmr
        y_dtype_key = y_prev.dtype if has_apply else torch.float

        # Kernel 1 tile selection (cached per architecture + shape bucket via smem.pick_config)
        r_bucket = 0 if R <= 256 else 1
        if ROCM:
            if r_bucket == 0:
                dots_cands = [
                    (16, 64, 4, 2), (16, 64, 4, 1),
                    (16, 32, 4, 2), (16, 32, 4, 1),
                ]
            else:
                dots_cands = [
                    (32, 64, 8, 2), (32, 64, 4, 2),
                    (32, 64, 8, 1), (32, 64, 4, 1),
                    (32, 32, 4, 2), (32, 32, 4, 1),
                    (16, 32, 4, 1),
                ]
        elif r_bucket == 0:
            dots_cands = [(16, 32, 4, 3), (16, 32, 4, 2), (16, 32, 4, 1)]
        elif has_apply:
            dots_cands = [(32, 64, 8, 2), (32, 32, 4, 3), (32, 32, 4, 2), (16, 32, 4, 2), (16, 32, 4, 1)]
        else:
            dots_cands = [(64, 32, 8, 3), (64, 32, 8, 2), (32, 32, 4, 3), (32, 32, 4, 2), (16, 32, 4, 1)]
        if D % 64 != 0:
            dots_cands = [c for c in dots_cands if c[1] <= 32]

        bm1, bk1, nw1, ns1 = pick_config(
            dev, "gr_dots_split_h",
            (H, D, rank, Mpad, use_combine, has_apply, y_dtype_key, r_bucket),
            dots_cands,
            lambda c: shared_bytes(
                _gr_dots_split_h_kernel,
                (s3, y_arg, p_arg, w_h, proj_h, dm_h, post_h_arg, rmr, R,
                 rms_eps, H, D, rank, Mpad, RANK_BLOCKS, use_combine, has_apply, c[0], c[1]),
                num_warps = c[2], num_stages = c[3],
            ),
        )

        _gr_dots_split_h_kernel[(H, triton.cdiv(R, bm1))](
            s3, y_arg, p_arg, w_h, proj_h, dm_h, post_h_arg, rmr, R,
            rms_eps, H, D, rank, Mpad, RANK_BLOCKS, use_combine, has_apply, bm1, bk1,
            num_warps = nw1, num_stages = ns1,
        )

        # Kernel 2: reduce dm_h across H -> t (fp16) and post_h -> post (fp32)
        bm_red = 16
        _gr_reduce_latent_kernel[(triton.cdiv(R, bm_red),)](
            dm_h, post_h_arg, t_buf, post if use_combine else rmr, R,
            H, rank, RANK_PAD, use_combine, bm_red,
            num_warps = 4,
        )

        # Unpack upx_h (H, D // 4, RANK, 4) -> transient coalesced up_t (H, RANK, D) in a single copy
        up_t = _ws(dev, (H, rank, D), torch.half)
        up_t.view(H, rank, D // 4, 4).copy_(upx_h.permute(0, 2, 1, 3))

        # Kernel 3: fused 4-stream gate + stream blend
        g_bucket = 0 if R <= 64 else (1 if R <= 256 else 2)
        if ROCM:
            if g_bucket == 0:
                gate_cands = [
                    (16, 64, 64, 4, 2), (16, 64, 32, 4, 2),
                    (16, 64, 32, 4, 1), (16, 32, 32, 4, 2), (16, 32, 32, 4, 1),
                ]
            elif g_bucket == 1:
                gate_cands = [
                    (32, 64, 64, 4, 2), (32, 64, 32, 4, 2),
                    (32, 64, 32, 4, 1), (32, 32, 32, 4, 2), (32, 32, 32, 4, 1),
                ]
            else:
                gate_cands = [
                    (32, 64, 64, 8, 2), (32, 64, 64, 4, 2),
                    (32, 64, 32, 8, 2), (32, 64, 32, 4, 2),
                    (32, 64, 64, 8, 1), (32, 64, 32, 4, 1),
                    (32, 32, 32, 4, 2), (32, 32, 32, 4, 1),
                ]
        elif g_bucket == 0:
            gate_cands = [(16, 32, 32, 4, 3), (16, 32, 32, 4, 2), (16, 32, 32, 4, 1)]
        elif g_bucket == 1:
            gate_cands = [(32, 32, 32, 4, 3), (32, 32, 32, 4, 2), (32, 32, 32, 4, 1)]
        else:
            gate_cands = [(64, 32, 32, 4, 3), (64, 32, 32, 4, 2), (32, 32, 32, 4, 2), (32, 32, 32, 4, 1)]
        if D % 64 != 0:
            gate_cands = [c for c in gate_cands if c[1] <= 32]
        if rank % 64 != 0:
            gate_cands = [c for c in gate_cands if c[2] <= 32]

        bm2, bd2, bk2, nw2, ns2 = pick_config(
            dev, "gr_gate_4stream",
            (H, D, rank, g_bucket),
            gate_cands,
            lambda c: shared_bytes(
                _gr_gate_4stream_kernel,
                (t_buf, up_t, s3, rmr, w_h, mixed, R, H, D, rank, c[0], c[1], c[2], 8),
                num_warps = c[3], num_stages = c[4],
            ),
        )

        _gr_gate_4stream_kernel[(triton.cdiv(R, bm2) * (D // bd2),)](
            t_buf, up_t, s3, rmr, w_h, mixed, R,
            H, D, rank, bm2, bd2, bk2, 8,
            num_warps = nw2, num_stages = ns2,
        )

    return post, mixed
