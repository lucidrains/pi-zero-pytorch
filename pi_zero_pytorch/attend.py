from __future__ import annotations

from functools import partial

import torch
from beartype.typing import Callable
from einops import einsum, repeat
from torch import Tensor
from torch_einops_utils.shape import size

from pi_zero_pytorch.attend_masks import (
    AttnMask,
    GradMask,
    PiZeroAttnMask,
    StopGradMask,
    can_use_flash_qkv,
    create_knowledge_insulation_grad_mask,
    create_pizero_attn_mask,
    create_pizero_dense_attn_mask,
    create_pizero_structured_attn_mask,
    default,
    exists,
    prepare_flash_masks,
)
from pi_zero_pytorch.mps_attend import (
    can_use_mps_attend,
    is_mps_attend_available,
    mps_flash_attn_with_grad_mask,
)

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

TRITON_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

# flex attention

flex_attention = None
create_block_mask = None

if torch.cuda.is_available():
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    flex_attention = torch.compile(flex_attention)

# helpers

def max_neg_value(t):
    return -torch.finfo(t.dtype).max

def _apply_grad_mask(x, mask):
    if not exists(mask):
        return x

    if isinstance(mask, StopGradMask):
        rows = mask.rows.to(x.device).bool()
        cols = mask.cols.to(x.device).bool()
        mask = ~(rows[..., :, None] & cols[..., None, :])
    else:
        mask = mask.to(x.device)

    assert mask.dtype == torch.bool, 'dense gradient mask must be boolean'
    return x.masked_fill(~mask, 0.)

def _softmax_attn(q: Tensor, k: Tensor, attn_mask: Tensor | None, scale: float) -> Tensor:
    sim = einsum(q.float(), k.float(), 'b h i d, b h j d -> b h i j') * scale

    if exists(attn_mask):
        attn_mask = attn_mask.to(sim.device)
        sim = sim.masked_fill(~attn_mask, max_neg_value(sim))

    attn = sim.softmax(dim = -1)

    if exists(attn_mask):
        attn = attn.masked_fill(~attn_mask.any(dim = -1, keepdim = True), 0.)

    return attn

def _resolve_backend(flag: bool | None, available: bool, name: str) -> bool:
    if flag is True:
        assert available, f'{name} flash attention does not support this configuration'
    return available if flag is None else flag

# PyTorch reference attention with per-edge gradient control

class _AttentionWithGradMask(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, attn_mask, grad_mask_q, grad_mask_k, grad_mask_v, scale, flex_attn_fn):
        if exists(flex_attn_fn):
            out = flex_attn_fn(q, k, v)
            ctx.save_for_backward(q, k, v)
            ctx.recompute_attn = True
        else:
            attn = _softmax_attn(q, k, attn_mask, scale)
            out = einsum(attn.to(v.dtype), v, 'b h i j, b h j d -> b h i d')
            ctx.save_for_backward(q, k, v, attn)
            ctx.recompute_attn = False

        ctx.attn_mask = attn_mask
        ctx.grad_mask_q = grad_mask_q
        ctx.grad_mask_k = grad_mask_k
        ctx.grad_mask_v = grad_mask_v
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, do):
        if ctx.recompute_attn:
            q, k, v = ctx.saved_tensors
            attn = _softmax_attn(q, k, ctx.attn_mask, ctx.scale)
        else:
            q, k, v, attn = ctx.saved_tensors

        dattn = einsum(do.float(), v.float(), 'b h i d, b h j d -> b h i j')
        ds = attn * (dattn - (dattn * attn).sum(dim = -1, keepdim = True))

        dq = dk = dv = None

        if ctx.needs_input_grad[0]:
            ds_q = _apply_grad_mask(ds, ctx.grad_mask_q)
            dq = (einsum(ds_q, k.float(), 'b h i j, b h j d -> b h i d') * ctx.scale).to(q.dtype)

        if ctx.needs_input_grad[1]:
            ds_k = _apply_grad_mask(ds, ctx.grad_mask_k)
            dk = (einsum(ds_k, q.float(), 'b h i j, b h i d -> b h j d') * ctx.scale).to(k.dtype)

        if ctx.needs_input_grad[2]:
            p = _apply_grad_mask(attn, ctx.grad_mask_v)
            dv = einsum(p, do.float(), 'b h i j, b h i d -> b h j d').to(v.dtype)

        return dq, dk, dv, None, None, None, None, None, None

def _manual_attention(q, k, v, attn_mask, scale):
    attn = _softmax_attn(q, k, attn_mask, scale)
    return einsum(attn.to(v.dtype), v, 'b h i j, b h j d -> b h i d')

# triton flash attention with pi-zero masks and per-edge gradient control

if exists(triton):

    @triton.jit
    def _triton_load_pizero_k(
        b, offs_n, N_k, MaskBuf, SegIds, smb, smh,
        MASK_MODE: tl.constexpr, HAS_KEY_MASK: tl.constexpr, HAS_SEG: tl.constexpr, BLOCK_N: tl.constexpr
    ):
        km = tl.full([BLOCK_N], False, dtype = tl.int1)
        k_seg = tl.zeros([BLOCK_N], dtype = tl.int32)
        if MASK_MODE == 2:
            if HAS_KEY_MASK:
                km = tl.load(MaskBuf + b * smb + offs_n, mask = offs_n < N_k, other = 0).to(tl.int1)
            if HAS_SEG:
                k_seg = tl.load(SegIds + b * smh + offs_n, mask = offs_n < N_k, other = 0)
        return km, k_seg

    @triton.jit
    def _triton_eval_mask(
        valid, b, h, offs_m, offs_n, q_global, q_seg, k_seg, km,
        MaskBuf, SegRules, smb, smh, smm, smn,
        prefix_len, prefix_bidir_len, fast_start,
        MASK_MODE: tl.constexpr, HAS_KEY_MASK: tl.constexpr, HAS_SEG: tl.constexpr, HAS_SEG_RULES: tl.constexpr
    ):
        if MASK_MODE == 1:
            m = tl.load(MaskBuf + b * smb + h * smh + offs_m[:, None] * smm + offs_n[None, :] * smn, mask = valid, other = 0).to(tl.int1)
            return valid & m

        if MASK_MODE == 2:
            causal = q_global[:, None] >= offs_n[None, :]
            is_prefix = (q_global[:, None] < prefix_bidir_len) & (offs_n[None, :] < prefix_bidir_len)
            action_ignore_fast = (q_global[:, None] >= prefix_len) & (offs_n[None, :] >= fast_start) & (offs_n[None, :] < prefix_len)

            if HAS_SEG:
                if HAS_SEG_RULES:
                    in_bounds = (q_seg[:, None] >= 0) & (q_seg[:, None] < smm) & (k_seg[None, :] >= 0) & (k_seg[None, :] < smm)
                    rule_idx = tl.where(in_bounds, q_seg[:, None] * smm + k_seg[None, :], 0)
                    seg_allow = tl.load(SegRules + rule_idx, mask = in_bounds, other = 0).to(tl.int1)
                else:
                    seg_allow = k_seg[None, :] <= q_seg[:, None]
                allow = seg_allow & ((q_seg[:, None] > 0) | causal | is_prefix)
            else:
                allow = is_prefix | causal | ((q_global[:, None] >= prefix_len) & (offs_n[None, :] >= prefix_len))

            allow = allow & ~action_ignore_fast
            if HAS_KEY_MASK:
                allow = allow & km[None, :]
            return valid & allow

        return valid

    @triton.jit
    def _triton_apply_grad_mask(
        val, b, h, offs_m, offs_n, fixed_stop,
        GM_A, GM_B, ab, ah, am, an, bb, bh, bn,
        N_q, N_k, GM_MODE: tl.constexpr, FIXED_IS_ROW: tl.constexpr
    ):
        if GM_MODE == 1:
            if FIXED_IS_ROW:
                col_stop = tl.load(GM_B + b * bb + h * bh + offs_n * bn, mask = offs_n < N_k, other = 0).to(tl.int1)
                return tl.where(fixed_stop[:, None] & col_stop[None, :], 0., val)
            else:
                row_stop = tl.load(GM_A + b * ab + h * ah + offs_m * am, mask = offs_m < N_q, other = 0).to(tl.int1)
                return tl.where(row_stop[:, None] & fixed_stop[None, :], 0., val)

        if GM_MODE == 2:
            allow = tl.load(
                GM_A + b * ab + h * ah + offs_m[:, None] * am + offs_n[None, :] * an,
                mask = (offs_m[:, None] < N_q) & (offs_n[None, :] < N_k), other = 0
            ).to(tl.int1)
            return tl.where(allow, val, 0.)

        return val

    @triton.jit
    def _flash_fwd(
        Q, K, V, Out, Lse,
        MaskBuf, SegIds, SegRules,
        scale,
        sqb, sqh, sqm, sqk,
        skb, skh, skn, skk,
        svb, svh, svn, svk,
        sob, soh, som, sok,
        smb, smh, smm, smn,
        prefix_len, prefix_bidir_len, fast_start, q_offset,
        n_heads, N_q, N_k,
        D: tl.constexpr, D_PAD: tl.constexpr,
        MASK_MODE: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_SEG: tl.constexpr, HAS_SEG_RULES: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
    ):
        sm, hb = tl.program_id(0), tl.program_id(1)
        b, h = hb // n_heads, hb % n_heads

        offs_m = sm * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, D_PAD)
        d_mask = offs_d[None, :] < D

        q = tl.load(Q + b * sqb + h * sqh + offs_m[:, None] * sqm + offs_d[None, :] * sqk, mask = (offs_m[:, None] < N_q) & d_mask, other = 0.)

        q_global = q_offset + offs_m
        q_seg = tl.zeros([BLOCK_M], dtype = tl.int32)
        if MASK_MODE == 2:
            if HAS_SEG:
                q_seg = tl.load(SegIds + b * smh + q_global, mask = offs_m < N_q, other = 0)

        m_i = tl.zeros([BLOCK_M], dtype = tl.float32) - float('inf')
        l_i = tl.zeros([BLOCK_M], dtype = tl.float32)
        acc = tl.zeros([BLOCK_M, D_PAD], dtype = tl.float32)

        for start_n in range(0, N_k, BLOCK_N):
            offs_n_curr = start_n + offs_n

            k = tl.load(K + b * skb + h * skh + offs_n_curr[:, None] * skn + offs_d[None, :] * skk, mask = (offs_n_curr[:, None] < N_k) & d_mask, other = 0.)
            qk = tl.dot(q, tl.trans(k), allow_tf32 = False) * scale

            km, k_seg = _triton_load_pizero_k(b, offs_n_curr, N_k, MaskBuf, SegIds, smb, smh, MASK_MODE, HAS_KEY_MASK, HAS_SEG, BLOCK_N)
            valid = _triton_eval_mask(
                (offs_m[:, None] < N_q) & (offs_n_curr[None, :] < N_k),
                b, h, offs_m, offs_n_curr, q_global, q_seg, k_seg, km,
                MaskBuf, SegRules, smb, smh, smm, smn,
                prefix_len, prefix_bidir_len, fast_start,
                MASK_MODE, HAS_KEY_MASK, HAS_SEG, HAS_SEG_RULES
            )
            qk = tl.where(valid, qk, float('-inf'))

            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.where(valid, tl.exp(qk - m_ij[:, None]), 0.)
            alpha = tl.where(m_i == float('-inf'), 0., tl.exp(m_i - m_ij))

            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]

            v = tl.load(V + b * svb + h * svh + offs_n_curr[:, None] * svn + offs_d[None, :] * svk, mask = (offs_n_curr[:, None] < N_k) & d_mask, other = 0.)
            acc += tl.dot(p.to(V.dtype.element_ty), v, allow_tf32 = False)
            m_i = m_ij

        l_safe = tl.where(l_i == 0., 1., l_i)
        tl.store(Out + b * sob + h * soh + offs_m[:, None] * som + offs_d[None, :] * sok, (acc / l_safe[:, None]).to(Q.dtype.element_ty), mask = (offs_m[:, None] < N_q) & d_mask)
        tl.store(Lse + hb * N_q + offs_m, tl.where(l_i == 0., float('-inf'), m_i + tl.log(l_safe)), mask = offs_m < N_q)

    @triton.jit
    def _flash_bwd_delta(
        Out, DO, Delta,
        sob, soh, som, sok,
        sdb, sdh, sdm, sdk,
        n_heads, N_q,
        D: tl.constexpr, D_PAD: tl.constexpr,
        BLOCK_M: tl.constexpr
    ):
        sm, hb = tl.program_id(0), tl.program_id(1)
        b, h = hb // n_heads, hb % n_heads

        offs_m = sm * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D_PAD)
        mask = (offs_m[:, None] < N_q) & (offs_d[None, :] < D)

        out = tl.load(Out + b * sob + h * soh + offs_m[:, None] * som + offs_d[None, :] * sok, mask = mask, other = 0.)
        do = tl.load(DO + b * sdb + h * sdh + offs_m[:, None] * sdm + offs_d[None, :] * sdk, mask = mask, other = 0.)

        delta = tl.sum(out.to(tl.float32) * do.to(tl.float32), axis = 1)
        tl.store(Delta + hb * N_q + offs_m, delta, mask = offs_m < N_q)

    @triton.jit
    def _flash_bwd_dq(
        Q, K, V, DO, Lse, Delta, DQ,
        MaskBuf, SegIds, SegRules,
        GMQ_A, GMQ_B,
        scale,
        sqb, sqh, sqm, sqk,
        skb, skh, skn, skk,
        svb, svh, svn, svk,
        sdb, sdh, sdm, sdk,
        smb, smh, smm, smn,
        prefix_len, prefix_bidir_len, fast_start, q_offset,
        gmq_ab, gmq_ah, gmq_am, gmq_an,
        gmq_bb, gmq_bh, gmq_bn,
        n_heads, N_q, N_k,
        D: tl.constexpr, D_PAD: tl.constexpr,
        MASK_MODE: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_SEG: tl.constexpr, HAS_SEG_RULES: tl.constexpr,
        GM_Q: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
    ):
        sm, hb = tl.program_id(0), tl.program_id(1)
        b, h = hb // n_heads, hb % n_heads

        offs_m = sm * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, D_PAD)
        d_mask = offs_d[None, :] < D

        q = tl.load(Q + b * sqb + h * sqh + offs_m[:, None] * sqm + offs_d[None, :] * sqk, mask = (offs_m[:, None] < N_q) & d_mask, other = 0.)
        do = tl.load(DO + b * sdb + h * sdh + offs_m[:, None] * sdm + offs_d[None, :] * sdk, mask = (offs_m[:, None] < N_q) & d_mask, other = 0.)
        lse = tl.load(Lse + hb * N_q + offs_m, mask = offs_m < N_q, other = float('-inf'))
        di = tl.load(Delta + hb * N_q + offs_m, mask = offs_m < N_q, other = 0.)

        q_global = q_offset + offs_m
        q_seg = tl.zeros([BLOCK_M], dtype = tl.int32)
        if MASK_MODE == 2:
            if HAS_SEG:
                q_seg = tl.load(SegIds + b * smh + q_global, mask = offs_m < N_q, other = 0)

        row_q = tl.full([BLOCK_M], False, dtype = tl.int1)
        if GM_Q == 1:
            row_q = tl.load(GMQ_A + b * gmq_ab + h * gmq_ah + offs_m * gmq_am, mask = offs_m < N_q, other = 0).to(tl.int1)

        dq = tl.zeros([BLOCK_M, D_PAD], dtype = tl.float32)

        for start_n in range(0, N_k, BLOCK_N):
            offs_n_curr = start_n + offs_n

            k = tl.load(K + b * skb + h * skh + offs_n_curr[:, None] * skn + offs_d[None, :] * skk, mask = (offs_n_curr[:, None] < N_k) & d_mask, other = 0.)
            v = tl.load(V + b * svb + h * svh + offs_n_curr[:, None] * svn + offs_d[None, :] * svk, mask = (offs_n_curr[:, None] < N_k) & d_mask, other = 0.)
            qk = tl.dot(q, tl.trans(k), allow_tf32 = False) * scale

            km, k_seg = _triton_load_pizero_k(b, offs_n_curr, N_k, MaskBuf, SegIds, smb, smh, MASK_MODE, HAS_KEY_MASK, HAS_SEG, BLOCK_N)
            valid = _triton_eval_mask(
                (offs_m[:, None] < N_q) & (offs_n_curr[None, :] < N_k) & (lse[:, None] != float('-inf')),
                b, h, offs_m, offs_n_curr, q_global, q_seg, k_seg, km,
                MaskBuf, SegRules, smb, smh, smm, smn,
                prefix_len, prefix_bidir_len, fast_start,
                MASK_MODE, HAS_KEY_MASK, HAS_SEG, HAS_SEG_RULES
            )

            p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.)
            ds = p * (tl.dot(do, tl.trans(v), allow_tf32 = False) - di[:, None])
            ds = _triton_apply_grad_mask(
                ds, b, h, offs_m, offs_n_curr, row_q,
                GMQ_A, GMQ_B, gmq_ab, gmq_ah, gmq_am, gmq_an, gmq_bb, gmq_bh, gmq_bn,
                N_q, N_k, GM_Q, True
            )
            dq += tl.dot(ds.to(K.dtype.element_ty), k, allow_tf32 = False) * scale

        tl.store(DQ + b * sqb + h * sqh + offs_m[:, None] * sqm + offs_d[None, :] * sqk, dq.to(DQ.dtype.element_ty), mask = (offs_m[:, None] < N_q) & d_mask)

    @triton.jit
    def _flash_bwd_dkv(
        Q, K, V, DO, Lse, Delta, DK, DV,
        MaskBuf, SegIds, SegRules,
        GMK_A, GMK_B, GMV_A, GMV_B,
        scale,
        sqb, sqh, sqm, sqk,
        skb, skh, skn, skk,
        svb, svh, svn, svk,
        sdb, sdh, sdm, sdk,
        smb, smh, smm, smn,
        prefix_len, prefix_bidir_len, fast_start, q_offset,
        gmk_ab, gmk_ah, gmk_am, gmk_an,
        gmk_bb, gmk_bh, gmk_bn,
        gmv_ab, gmv_ah, gmv_am, gmv_an,
        gmv_bb, gmv_bh, gmv_bn,
        n_heads, N_q, N_k,
        D: tl.constexpr, D_PAD: tl.constexpr,
        MASK_MODE: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_SEG: tl.constexpr, HAS_SEG_RULES: tl.constexpr,
        GM_K: tl.constexpr, GM_V: tl.constexpr,
        COMPUTE_DK: tl.constexpr, COMPUTE_DV: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
    ):
        sn, hb = tl.program_id(0), tl.program_id(1)
        b, h = hb // n_heads, hb % n_heads

        offs_n = sn * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_m = tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D_PAD)
        d_mask = offs_d[None, :] < D

        k = tl.load(K + b * skb + h * skh + offs_n[:, None] * skn + offs_d[None, :] * skk, mask = (offs_n[:, None] < N_k) & d_mask, other = 0.)
        v = tl.zeros([BLOCK_N, D_PAD], dtype = V.dtype.element_ty)
        if COMPUTE_DK:
            v = tl.load(V + b * svb + h * svh + offs_n[:, None] * svn + offs_d[None, :] * svk, mask = (offs_n[:, None] < N_k) & d_mask, other = 0.)

        km, k_seg = _triton_load_pizero_k(b, offs_n, N_k, MaskBuf, SegIds, smb, smh, MASK_MODE, HAS_KEY_MASK, HAS_SEG, BLOCK_N)

        col_k = tl.full([BLOCK_N], False, dtype = tl.int1)
        if COMPUTE_DK:
            if GM_K == 1:
                col_k = tl.load(GMK_B + b * gmk_bb + h * gmk_bh + offs_n * gmk_bn, mask = offs_n < N_k, other = 0).to(tl.int1)

        col_v = tl.full([BLOCK_N], False, dtype = tl.int1)
        if COMPUTE_DV:
            if GM_V == 1:
                col_v = tl.load(GMV_B + b * gmv_bb + h * gmv_bh + offs_n * gmv_bn, mask = offs_n < N_k, other = 0).to(tl.int1)

        dk = tl.zeros([BLOCK_N, D_PAD], dtype = tl.float32)
        dv = tl.zeros([BLOCK_N, D_PAD], dtype = tl.float32)

        for start_m in range(0, N_q, BLOCK_M):
            offs_m_curr = start_m + offs_m

            q = tl.load(Q + b * sqb + h * sqh + offs_m_curr[:, None] * sqm + offs_d[None, :] * sqk, mask = (offs_m_curr[:, None] < N_q) & d_mask, other = 0.)
            do = tl.load(DO + b * sdb + h * sdh + offs_m_curr[:, None] * sdm + offs_d[None, :] * sdk, mask = (offs_m_curr[:, None] < N_q) & d_mask, other = 0.)
            lse = tl.load(Lse + hb * N_q + offs_m_curr, mask = offs_m_curr < N_q, other = float('-inf'))
            qk = tl.dot(q, tl.trans(k), allow_tf32 = False) * scale

            q_global = q_offset + offs_m_curr
            q_seg = tl.zeros([BLOCK_M], dtype = tl.int32)
            if MASK_MODE == 2:
                if HAS_SEG:
                    q_seg = tl.load(SegIds + b * smh + q_global, mask = offs_m_curr < N_q, other = 0)

            valid = _triton_eval_mask(
                (offs_m_curr[:, None] < N_q) & (offs_n[None, :] < N_k) & (lse[:, None] != float('-inf')),
                b, h, offs_m_curr, offs_n, q_global, q_seg, k_seg, km,
                MaskBuf, SegRules, smb, smh, smm, smn,
                prefix_len, prefix_bidir_len, fast_start,
                MASK_MODE, HAS_KEY_MASK, HAS_SEG, HAS_SEG_RULES
            )
            p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.)

            if COMPUTE_DV:
                p_v = _triton_apply_grad_mask(
                    p, b, h, offs_m_curr, offs_n, col_v,
                    GMV_A, GMV_B, gmv_ab, gmv_ah, gmv_am, gmv_an, gmv_bb, gmv_bh, gmv_bn,
                    N_q, N_k, GM_V, False
                )
                dv += tl.dot(tl.trans(p_v.to(DO.dtype.element_ty)), do, allow_tf32 = False)

            if COMPUTE_DK:
                di = tl.load(Delta + hb * N_q + offs_m_curr, mask = offs_m_curr < N_q, other = 0.)
                ds_k = p * (tl.dot(do, tl.trans(v), allow_tf32 = False) - di[:, None])
                ds_k = _triton_apply_grad_mask(
                    ds_k, b, h, offs_m_curr, offs_n, col_k,
                    GMK_A, GMK_B, gmk_ab, gmk_ah, gmk_am, gmk_an, gmk_bb, gmk_bh, gmk_bn,
                    N_q, N_k, GM_K, False
                )
                dk += tl.dot(tl.trans(ds_k.to(Q.dtype.element_ty)), q, allow_tf32 = False) * scale

        if COMPUTE_DK:
            tl.store(DK + b * skb + h * skh + offs_n[:, None] * skn + offs_d[None, :] * skk, dk.to(DK.dtype.element_ty), mask = (offs_n[:, None] < N_k) & d_mask)

        if COMPUTE_DV:
            tl.store(DV + b * svb + h * svh + offs_n[:, None] * svn + offs_d[None, :] * svk, dv.to(DV.dtype.element_ty), mask = (offs_n[:, None] < N_k) & d_mask)

def _triton_tile_cfg(dim_pad: int, dtype: torch.dtype) -> tuple[int, int]:
    # keep shared memory <= 32 KB across SM75..SM90 for all head dims up to 256
    is_f32 = dtype == torch.float32
    if dim_pad >= 256:
        return 16, 1 if is_f32 else 2
    if dim_pad >= 128 and is_f32:
        return 16, 2
    return 32, 2

def can_use_triton(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: AttnMask | None = None,
    grad_mask_q: GradMask | None = None,
    grad_mask_k: GradMask | None = None,
    grad_mask_v: GradMask | None = None
) -> bool:
    return exists(triton) and can_use_flash_qkv(
        q, k, v,
        device_type = 'cuda',
        dtypes = TRITON_DTYPES,
        mask = mask,
        grad_mask_q = grad_mask_q,
        grad_mask_k = grad_mask_k,
        grad_mask_v = grad_mask_v
    )

class _FlashAttentionWithGradMask(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, mask, grad_mask_q, grad_mask_k, grad_mask_v, scale):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()

        batch_size, heads, q_len, dim = q.shape
        _, _, kv_len, _ = k.shape
        device = q.device

        prep_mask, prep_gmq, prep_gmk, prep_gmv = prepare_flash_masks(
            mask, grad_mask_q, grad_mask_k, grad_mask_v,
            batch_size, heads, q_len, kv_len,
            device = device,
            bool_dtype = torch.bool,
            dummy_bool = torch.empty(1, dtype = torch.bool, device = device),
            dummy_i32 = torch.empty(1, dtype = torch.int32, device = device)
        )
        m = prep_mask.meta

        if q_len == 0 or kv_len == 0:
            out = torch.zeros((batch_size, heads, q_len, dim), dtype = q.dtype, device = device)
            lse = torch.full((batch_size, heads, q_len), float('-inf'), dtype = torch.float32, device = device)
        else:
            dim_pad = max(16, triton.next_power_of_2(dim))
            block_size, num_stages = _triton_tile_cfg(dim_pad, q.dtype)

            out = torch.empty_like(q)
            lse = torch.empty((batch_size, heads, q_len), dtype = torch.float32, device = device)

            _flash_fwd[(triton.cdiv(q_len, block_size), batch_size * heads)](
                q, k, v, out, lse,
                prep_mask.mask_buf, prep_mask.seg_ids, prep_mask.seg_rules,
                float(scale),
                *q.stride(), *k.stride(), *v.stride(), *out.stride(),
                *m.strides, *m.pizero_cfg,
                heads, q_len, kv_len,
                D = dim, D_PAD = dim_pad,
                MASK_MODE = m.mode,
                HAS_KEY_MASK = m.has_key_mask, HAS_SEG = m.has_seg, HAS_SEG_RULES = m.has_seg_rules,
                BLOCK_M = block_size, BLOCK_N = block_size,
                num_stages = num_stages
            )

        ctx.save_for_backward(
            q, k, v, out, lse,
            prep_mask.mask_buf, prep_mask.seg_ids, prep_mask.seg_rules,
            prep_gmq.buf_a, prep_gmq.buf_b, prep_gmk.buf_a, prep_gmk.buf_b, prep_gmv.buf_a, prep_gmv.buf_b
        )
        ctx.scale = float(scale)
        ctx.mask_meta = m
        ctx.gm_metas = (prep_gmq.meta, prep_gmk.meta, prep_gmv.meta)
        return out

    @staticmethod
    def backward(ctx, do):
        (
            q, k, v, out, lse,
            mask_buf, seg_ids, seg_rules,
            gmq_a, gmq_b, gmk_a, gmk_b, gmv_a, gmv_b
        ) = ctx.saved_tensors

        needs_dq, needs_dk, needs_dv = ctx.needs_input_grad[:3]
        if not (needs_dq or needs_dk or needs_dv):
            return None, None, None, None, None, None, None, None

        batch_size, heads, q_len, dim = q.shape
        _, _, kv_len, _ = k.shape

        if q_len == 0 or kv_len == 0:
            dq = torch.zeros_like(q) if needs_dq else None
            dk = torch.zeros_like(k) if needs_dk else None
            dv = torch.zeros_like(v) if needs_dv else None
            return dq, dk, dv, None, None, None, None, None

        do = do.contiguous()
        dim_pad = max(16, triton.next_power_of_2(dim))
        block_size, num_stages = _triton_tile_cfg(dim_pad, q.dtype)

        m = ctx.mask_meta
        gmq, gmk, gmv = ctx.gm_metas

        # delta[b, h, i] = sum_d(out * do) in fp32

        if needs_dq or needs_dk:
            delta = torch.empty((batch_size, heads, q_len), dtype = torch.float32, device = q.device)
            _flash_bwd_delta[(triton.cdiv(q_len, block_size), batch_size * heads)](
                out, do, delta, *out.stride(), *do.stride(),
                heads, q_len, D = dim, D_PAD = dim_pad, BLOCK_M = block_size
            )
        else:
            delta = torch.empty(1, dtype = torch.float32, device = q.device)

        # dQ (atomic-free)

        dq = None
        if needs_dq:
            dq = torch.empty_like(q)
            _flash_bwd_dq[(triton.cdiv(q_len, block_size), batch_size * heads)](
                q, k, v, do, lse, delta, dq,
                mask_buf, seg_ids, seg_rules, gmq_a, gmq_b,
                ctx.scale,
                *q.stride(), *k.stride(), *v.stride(), *do.stride(),
                *m.strides, *m.pizero_cfg,
                *gmq.strides_a, *gmq.strides_b[:3],
                heads, q_len, kv_len,
                D = dim, D_PAD = dim_pad,
                MASK_MODE = m.mode,
                HAS_KEY_MASK = m.has_key_mask, HAS_SEG = m.has_seg, HAS_SEG_RULES = m.has_seg_rules,
                GM_Q = gmq.mode,
                BLOCK_M = block_size, BLOCK_N = block_size,
                num_stages = num_stages
            )

        # dK and dV (atomic-free)

        dk = dv = None
        if needs_dk or needs_dv:
            dk_buf = torch.empty_like(k) if needs_dk else torch.empty(1, dtype = k.dtype, device = k.device)
            dv_buf = torch.empty_like(v) if needs_dv else torch.empty(1, dtype = v.dtype, device = v.device)

            _flash_bwd_dkv[(triton.cdiv(kv_len, block_size), batch_size * heads)](
                q, k, v, do, lse, delta, dk_buf, dv_buf,
                mask_buf, seg_ids, seg_rules, gmk_a, gmk_b, gmv_a, gmv_b,
                ctx.scale,
                *q.stride(), *k.stride(), *v.stride(), *do.stride(),
                *m.strides, *m.pizero_cfg,
                *gmk.strides_a, *gmk.strides_b[:3],
                *gmv.strides_a, *gmv.strides_b[:3],
                heads, q_len, kv_len,
                D = dim, D_PAD = dim_pad,
                MASK_MODE = m.mode,
                HAS_KEY_MASK = m.has_key_mask, HAS_SEG = m.has_seg, HAS_SEG_RULES = m.has_seg_rules,
                GM_K = gmk.mode, GM_V = gmv.mode,
                COMPUTE_DK = needs_dk, COMPUTE_DV = needs_dv,
                BLOCK_M = block_size, BLOCK_N = block_size,
                num_stages = num_stages
            )

            dk = dk_buf if needs_dk else None
            dv = dv_buf if needs_dv else None

        return dq, dk, dv, None, None, None, None, None

def flash_attn_with_grad_mask(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: AttnMask | None = None,
    grad_mask_k: GradMask | None = None,
    grad_mask_v: GradMask | None = None,
    scale: float | None = None,
    *,
    grad_mask_q: GradMask | None = None
) -> Tensor:
    assert exists(triton), 'triton must be installed for flash_attn_with_grad_mask'
    assert can_use_triton(q, k, v, mask, grad_mask_q, grad_mask_k, grad_mask_v), 'triton flash attention does not support this configuration'

    scale = default(scale, size(q, '... [d]') ** -0.5)
    return _FlashAttentionWithGradMask.apply(q, k, v, mask, grad_mask_q, grad_mask_k, grad_mask_v, scale)

# main dispatch

def attend(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    scale: float | None = None,
    mask: AttnMask | None = None,
    grad_mask: GradMask | None = None,
    grad_mask_q: GradMask | None = None,
    grad_mask_k: GradMask | None = None,
    grad_mask_v: GradMask | None = None,
    flex_attn_fn: Callable | None = None,
    use_triton: bool | None = None,
    use_mps: bool | None = None
) -> Tensor:
    # grad_mask controls per-edge gradient flow into q / k / v
    # use_triton / use_mps = None auto-picks the fused kernel when supported

    scale = default(scale, size(q, '... [d]') ** -0.5)

    if exists(mask) and isinstance(mask, Tensor):
        assert mask.dtype == torch.bool, '`mask` must be a boolean allow mask'

    if exists(grad_mask):
        grad_mask_q = default(grad_mask_q, grad_mask)
        grad_mask_k = default(grad_mask_k, grad_mask)
        grad_mask_v = default(grad_mask_v, grad_mask)

    has_grad_mask = any(map(exists, (grad_mask_q, grad_mask_k, grad_mask_v)))

    # gqa

    query_heads = size(q, 'b [h] n d')
    key_heads = size(k, 'b [h] n d')

    if query_heads != key_heads:
        assert query_heads % key_heads == 0, 'query heads must be divisible by key heads'
        groups = query_heads // key_heads
        k = repeat(k, 'b h n d -> b (h g) n d', g = groups)
        v = repeat(v, 'b h n d -> b (h g) n d', g = groups)

    if not has_grad_mask and exists(flex_attn_fn) and use_triton is not True and use_mps is not True:
        return flex_attn_fn(q, k, v)

    if _resolve_backend(use_triton, can_use_triton(q, k, v, mask, grad_mask_q, grad_mask_k, grad_mask_v), 'triton'):
        return flash_attn_with_grad_mask(q, k, v, mask, grad_mask_k, grad_mask_v, scale, grad_mask_q = grad_mask_q)

    if _resolve_backend(use_mps, can_use_mps_attend(q, k, v, mask, grad_mask_q, grad_mask_k, grad_mask_v), 'mps'):
        return mps_flash_attn_with_grad_mask(q, k, v, mask, grad_mask_k, grad_mask_v, scale, grad_mask_q = grad_mask_q)

    # PyTorch reference fallback

    kv_len = size(k, 'b h [n] d')
    dense_mask = mask.to_dense(kv_len, device = q.device) if isinstance(mask, PiZeroAttnMask) else mask

    if has_grad_mask:
        if exists(flex_attn_fn):
            assert exists(dense_mask), 'flex attention with a gradient mask needs a dense mask for the backward'

        return _AttentionWithGradMask.apply(
            q, k, v, dense_mask, grad_mask_q, grad_mask_k, grad_mask_v, scale, flex_attn_fn
        )

    return _manual_attention(q, k, v, dense_mask, scale)

def create_pizero_flex_attn_fn(
    batch: int,
    seq_len: int,
    prefix_len: int,
    mask: Tensor,                    # bool[b n]
    prefix_bidirectional_length = 0,
    discretized_action_length = 0,
    ar_mask: Tensor | None = None,   # int[b n] | bool[b n]
    seg_ids: Tensor | None = None,   # int[n] | int[b n]
    seg_rules: Tensor | None = None, # bool[s s]
    device = None
):
    assert exists(flex_attention) and exists(create_block_mask), 'flex attention is not available'

    block_mask = create_block_mask(
        create_pizero_attn_mask(
            prefix_len,
            mask = mask,
            prefix_bidirectional_length = prefix_bidirectional_length,
            discretized_action_length = discretized_action_length,
            ar_mask = ar_mask,
            seg_ids = seg_ids,
            seg_rules = seg_rules
        ),
        B = batch, H = None, Q_LEN = seq_len, KV_LEN = seq_len,
        device = device, _compile = True
    )

    return partial(flex_attention, block_mask = block_mask)

def pizero_attend(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    scale: float,
    prefix_len: int,
    mask: Tensor | None = None,      # bool[b n]
    mem_read_len = 0,
    ar_mask: Tensor | None = None,   # int[b n] | bool[b n]
    seg_ids: Tensor | None = None,   # int[n] | int[b n]
    seg_rules: Tensor | None = None, # bool[s s]
    prefix_bidirectional_length = 0,
    discretized_action_length = 0,
    knowledge_insulate = False,
    flex_attn_fn: Callable | None = None,
    use_triton: bool | None = None,
    use_mps: bool | None = None
) -> Tensor:
    q_len = size(q, '... [n] d')
    kv_len = size(k, '... [n] d')
    q_offset = kv_len - q_len

    grad_mask = None
    if knowledge_insulate and prefix_len > mem_read_len:
        grad_mask = create_knowledge_insulation_grad_mask(
            seq_len = kv_len, start = mem_read_len, end = prefix_len,
            q_offset = q_offset, device = q.device
        )

    attn_mask = None
    if not exists(flex_attn_fn) or exists(grad_mask) or use_triton is True or use_mps is True:
        attn_mask = create_pizero_structured_attn_mask(
            prefix_len = prefix_len,
            mask = mask,
            ar_mask = ar_mask,
            prefix_bidirectional_length = prefix_bidirectional_length,
            discretized_action_length = discretized_action_length,
            seg_ids = seg_ids,
            seg_rules = seg_rules,
            q_offset = q_offset,
            device = q.device
        )

    return attend(
        q, k, v,
        scale = scale,
        mask = attn_mask,
        grad_mask_k = grad_mask,
        grad_mask_v = grad_mask,
        flex_attn_fn = flex_attn_fn,
        use_triton = use_triton,
        use_mps = use_mps
    )

if __name__ == '__main__':
    torch.manual_seed(0)

    # 4 state, 3 action tokens
    seq_len, state_len, dim = 7, 4, 8

    q, k, v = (torch.randn(1, 1, seq_len, dim, requires_grad = True) for _ in range(3))
    mask = torch.ones(1, 1, seq_len, seq_len, dtype = torch.bool).tril()

    # action queries cannot backprop into state
    grad_mask = StopGradMask(
        rows = torch.arange(seq_len) >= state_len,
        cols = torch.arange(seq_len) < state_len
    )

    out = attend(q, k, v, mask = mask, grad_mask_k = grad_mask, grad_mask_v = grad_mask)
    out[:, :, state_len:].square().sum().backward()

    print('state k grad:', k.grad[:, :, :state_len].abs().max().item())  # 0.
    print('state v grad:', v.grad[:, :, :state_len].abs().max().item())  # 0.
    print('action q grad:', q.grad[:, :, state_len:].abs().sum().item()) # > 0.
