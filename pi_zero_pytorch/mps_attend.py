# Apple Silicon (Metal / MPS) fused FlashAttention with Pi-Zero masks and per-edge gradient masks

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import threading

import torch
from torch import Tensor

from pi_zero_pytorch.attend_masks import (
    AttnMask,
    GradMask,
    MAX_FLASH_DIM,
    can_use_flash_qkv,
    default,
    divisible_by,
    exists,
    prepare_flash_masks,
)

# constants

DTYPE_TO_MSL = {
    torch.float16:  ('half', 2),
    torch.bfloat16: ('bfloat', 2),
    torch.float32:  ('float', 4),
}

SUPPORTED_DTYPES = tuple(DTYPE_TO_MSL)
MAX_SRAM_BYTES = 16384

_COMPILE_LOCK = threading.Lock()
_MPS_BF16_MMA_SUPPORTED: bool | None = None

# helpers & capability checks

def ceil_div(num: int, den: int) -> int:
    return (num + den - 1) // den

def round_up_multiple(val: int, mult: int) -> int:
    return ceil_div(val, mult) * mult

def msl_bool(flag: bool) -> str:
    return 'true' if flag else 'false'

def is_mps_attend_available() -> bool:
    return (
        hasattr(torch.backends, 'mps')
        and torch.backends.mps.is_available()
        and hasattr(torch.mps, 'compile_shader')
    )

def _supports_mps_bfloat16_mma() -> bool:
    global _MPS_BF16_MMA_SUPPORTED
    if exists(_MPS_BF16_MMA_SUPPORTED):
        return _MPS_BF16_MMA_SUPPORTED

    with _COMPILE_LOCK:
        if exists(_MPS_BF16_MMA_SUPPORTED):
            return _MPS_BF16_MMA_SUPPORTED

        try:
            torch.mps.compile_shader(
                '#include <metal_stdlib>\n'
                '#include <metal_simdgroup_matrix>\n'
                'using namespace metal;\n'
                'kernel void _bf16_probe(device bfloat* p [[buffer(0)]]) {\n'
                '    simdgroup_matrix<bfloat, 8, 8> a = make_filled_simdgroup_matrix<bfloat, 8, 8>(bfloat(0.0f));\n'
                '    simdgroup_matrix<float, 8, 8> c = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n'
                '    simdgroup_multiply_accumulate(c, a, a, c);\n'
                '    if (c.thread_elements()[0] < -1.0f) p[0] = bfloat(0.0f);\n'
                '}\n'
            )
            _MPS_BF16_MMA_SUPPORTED = True
        except Exception:
            _MPS_BF16_MMA_SUPPORTED = False

    return _MPS_BF16_MMA_SUPPORTED

def ensure_aligned(t: Tensor) -> Tensor:
    t = t.contiguous()
    return t if divisible_by(t.data_ptr(), 16) else t.clone()

@lru_cache(maxsize = 16)
def _dummy_buffers(device: torch.device) -> tuple[Tensor, Tensor]:
    return (
        torch.empty(1, dtype = torch.uint8, device = device),
        torch.empty(1, dtype = torch.int32, device = device),
    )

def can_use_mps_attend(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: AttnMask | None = None,
    grad_mask_q: GradMask | None = None,
    grad_mask_k: GradMask | None = None,
    grad_mask_v: GradMask | None = None
) -> bool:
    return is_mps_attend_available() and can_use_flash_qkv(
        q, k, v,
        device_type = 'mps',
        dtypes = SUPPORTED_DTYPES,
        mask = mask,
        grad_mask_q = grad_mask_q,
        grad_mask_k = grad_mask_k,
        grad_mask_v = grad_mask_v
    )

# compile specs & tile selection (<= 16 KB threadgroup SRAM)

@dataclass(frozen = True)
class TileSpec:
    num_simds: int
    block_inner: int
    alias_sram: bool

    @property
    def threads(self) -> int:
        return self.num_simds * 32

    @property
    def block_outer(self) -> int:
        return self.num_simds * 8

@dataclass(frozen = True)
class FwdMPSSpec:
    dtype: torch.dtype
    dim: int
    mask_mode: int
    has_key_mask: bool
    has_seg: bool
    has_seg_rules: bool

@dataclass(frozen = True)
class BwdMPSSpec:
    fwd: FwdMPSSpec
    gm_q_mode: int
    gm_k_mode: int
    gm_v_mode: int

@dataclass(frozen = True)
class FwdMPSKernels:
    lib: object
    fwd: TileSpec

@dataclass(frozen = True)
class BwdMPSKernels:
    lib: object
    split_dkv: bool
    dq: TileSpec
    dkv: TileSpec

def select_attend_tiles(dim_pad: int, elem_bytes: int) -> tuple[TileSpec, TileSpec, bool, TileSpec]:
    assert dim_pad <= MAX_FLASH_DIM, f'mps_attend supports head_dim <= {MAX_FLASH_DIM}, got {dim_pad}'

    bank_pad = 8 if elem_bytes == 2 else 4
    row_bytes = (dim_pad + bank_pad) * elem_bytes

    def make_tile(num_simds: int, block_inner: int, extra_bytes: int, has_diag: bool = False) -> TileSpec:
        sg_scratch = max(8 * (block_inner + 4) * elem_bytes, 256 if has_diag else 0)
        fits_sep = 2 * block_inner * row_bytes + num_simds * sg_scratch + extra_bytes <= MAX_SRAM_BYTES
        return TileSpec(num_simds, block_inner, not fits_sep)

    if dim_pad <= 64:
        fwd_simds, fwd_inner = (4, 32) if elem_bytes == 2 else (4, 16)
        bwd_simds, bwd_inner, split_dkv = 4, 16, False
    elif dim_pad <= 128:
        fwd_simds, fwd_inner = 4, 16
        bwd_simds, bwd_inner, split_dkv = 4, 16, True
    else:
        fwd_simds, fwd_inner = (2, 16) if elem_bytes == 2 else (2, 8)
        bwd_simds, bwd_inner, split_dkv = fwd_simds, fwd_inner, True

    fwd = make_tile(fwd_simds, fwd_inner, fwd_inner * 8, has_diag = True)
    dq = make_tile(bwd_simds, bwd_inner, bwd_inner * 8)
    dkv = make_tile(bwd_simds, bwd_inner, bwd_inner * 16)

    return fwd, dq, split_dkv or dkv.alias_sram, dkv

def _tile_defs_msl(prefix: str, tile: TileSpec) -> str:
    return (
        f'constant constexpr uint {prefix}_NSG = {tile.num_simds}, {prefix}_TG = {tile.threads}, '
        f'{prefix}_BO = {tile.block_outer}, {prefix}_BI = {tile.block_inner}, '
        f'{prefix}_BT = {tile.block_inner // 8}, {prefix}_SS = {tile.block_inner + 4};\n'
        f'constant constexpr bool {prefix}_ALIAS = {msl_bool(tile.alias_sram)};'
    )

def _load_tile_body_msl(dim_exact: int, dim_pad: int, elem_bytes: int) -> str:
    if dim_exact != dim_pad or not divisible_by(dim_pad, 4):
        return (
            'for (uint idx = tid; idx < ROWS * D_PAD; idx += TG) {\n'
            '        uint r = idx / D_PAD, c = idx - r * D_PAD, gr = base_row + r;\n'
            '        dst[r * D_STRIDE + c] = (gr < max_rows && c < D_EXACT) ? src[(ulong)gr * D_EXACT + c] : T(0.0f);\n'
            '    }'
        )
    if elem_bytes == 2 and divisible_by(dim_pad, 8):
        return (
            'constexpr uint VPR = D_PAD / 8u;\n'
            '    const bool full = (base_row + ROWS <= max_rows);\n'
            '    for (uint idx = tid; idx < ROWS * VPR; idx += TG) {\n'
            '        uint r = idx / VPR, c = (idx - r * VPR) * 8u, gr = base_row + r;\n'
            '        *(threadgroup uint4*)(dst + r * D_STRIDE + c) = (full || gr < max_rows) ? *(device const uint4*)(src + (ulong)gr * D_EXACT + c) : uint4(0);\n'
            '    }'
        )
    return (
        'constexpr uint VPR = D_PAD / 4u;\n'
        '    const vec<T, 4> zero4 = vec<T, 4>(T(0.0f));\n'
        '    const bool full = (base_row + ROWS <= max_rows);\n'
        '    for (uint idx = tid; idx < ROWS * VPR; idx += TG) {\n'
        '        uint r = idx / VPR, c = (idx - r * VPR) * 4u, gr = base_row + r;\n'
        '        *(threadgroup vec<T, 4>*)(dst + r * D_STRIDE + c) = (full || gr < max_rows) ? *(device const vec<T, 4>*)(src + (ulong)gr * D_EXACT + c) : zero4;\n'
        '    }'
    )

# Metal shader source builders

def _common_msl_header(spec: FwdMPSSpec, dim_pad: int) -> str:
    msl_type, elem_bytes = DTYPE_TO_MSL[spec.dtype]
    d_stride = dim_pad + (8 if elem_bytes == 2 else 4)
    load_body = _load_tile_body_msl(spec.dim, dim_pad, elem_bytes)

    return f"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#define SYNC()    threadgroup_barrier(mem_flags::mem_threadgroup)
#define SG_SYNC() simdgroup_barrier(mem_flags::mem_threadgroup)

typedef {msl_type} T;

constant float LOG2E_F = 1.4426950408889634f;

constant constexpr uint D_EXACT  = {spec.dim};
constant constexpr uint D_PAD    = {dim_pad};
constant constexpr uint D_STRIDE = {d_stride};
constant constexpr uint DK       = {dim_pad // 8};

constant constexpr uint MASK_MODE     = {spec.mask_mode}u;
constant constexpr bool HAS_KEY_MASK  = {msl_bool(spec.has_key_mask)};
constant constexpr bool HAS_SEG       = {msl_bool(spec.has_seg)};
constant constexpr bool HAS_SEG_RULES = {msl_bool(spec.has_seg_rules)};

// Apple Silicon 8x8 simdgroup_matrix lane layout: four 4x4 quadrants, 2 contiguous cols per lane

inline uint2 sg_lane_coord(uint lane) {{
    return uint2(
        (lane / 16u) * 4u + (lane % 8u) / 2u,
        ((lane / 8u) % 2u) * 4u + (lane % 2u) * 2u
    );
}}

inline float sg_row_max(float v) {{
    v = max(v, simd_shuffle_xor(v, 1));
    return max(v, simd_shuffle_xor(v, 8));
}}

inline float sg_row_sum(float v) {{
    v += simd_shuffle_xor(v, 1);
    return v + simd_shuffle_xor(v, 8);
}}

template <uint N_TILES>
inline void zero_acc(thread simdgroup_matrix<float, 8, 8> acc[N_TILES]) {{
    #pragma unroll
    for (uint i = 0; i < N_TILES; ++i)
        acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
}}

template <uint ROWS, uint TG>
inline void load_tile(device const T* src, threadgroup T* dst, uint base_row, uint max_rows, uint tid) {{
    {load_body}
}}

template <uint BO, uint BI, uint TG>
inline void load_sg_frags(
    device const T* src, threadgroup T* smem, thread simdgroup_matrix<T, 8, 8> frags[DK],
    uint base_row, uint max_rows, uint sg, uint tid
) {{
    const uint sg_row = sg * 8u;
    for (uint off = 0; off < BO; off += BI) {{
        load_tile<BI, TG>(src, smem, base_row + off, max_rows, tid);
        SYNC();
        if (sg_row >= off && sg_row < off + BI) {{
            uint local_row = sg_row - off;
            #pragma unroll
            for (uint dk = 0; dk < DK; ++dk)
                simdgroup_load(frags[dk], smem + local_row * D_STRIDE + dk * 8u, D_STRIDE);
        }}
        SYNC();
    }}
}}

template <uint TILES_OUT>
inline void mma_nt(
    thread const simdgroup_matrix<T, 8, 8> a[DK],
    threadgroup T* b_smem,
    thread simdgroup_matrix<float, 8, 8> out[TILES_OUT]
) {{
    #pragma unroll
    for (uint t = 0; t < TILES_OUT; ++t) {{
        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint dk = 0; dk < DK; ++dk) {{
            simdgroup_matrix<T, 8, 8> b_frag;
            simdgroup_load(b_frag, b_smem + (t * 8u) * D_STRIDE + dk * 8u, D_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a[dk], b_frag, acc);
        }}
        out[t] = acc;
    }}
}}

template <uint TILES_IN, uint SS>
inline void mma_nn_acc(
    threadgroup T* p_smem,
    threadgroup T* b_smem,
    thread simdgroup_matrix<float, 8, 8> acc[DK]
) {{
    SG_SYNC();
    #pragma unroll
    for (uint t = 0; t < TILES_IN; ++t) {{
        simdgroup_matrix<T, 8, 8> p_frag;
        simdgroup_load(p_frag, p_smem + t * 8u, SS);
        #pragma unroll
        for (uint dk = 0; dk < DK; ++dk) {{
            simdgroup_matrix<T, 8, 8> b_frag;
            simdgroup_load(b_frag, b_smem + (t * 8u) * D_STRIDE + dk * 8u, D_STRIDE);
            simdgroup_multiply_accumulate(acc[dk], p_frag, b_frag, acc[dk]);
        }}
    }}
    SG_SYNC();
}}

inline void store_sg_tile(
    thread const simdgroup_matrix<float, 8, 8> acc[DK],
    device T* dst, uint row_base, uint max_rows, uint2 coord, float post_scale
) {{
    const uint global_row = row_base + coord.x;
    if (global_row >= max_rows) return;

    device T* row_dst = dst + (ulong)global_row * D_EXACT;
    const bool zero_out = (post_scale == 0.0f);

    #pragma unroll
    for (uint dk = 0; dk < DK; ++dk) {{
        uint col = dk * 8u + coord.y;
        float v0 = zero_out ? 0.0f : (acc[dk].thread_elements()[0] * post_scale);
        float v1 = zero_out ? 0.0f : (acc[dk].thread_elements()[1] * post_scale);
        if (col < D_EXACT) row_dst[col] = T(v0);
        if (col + 1u < D_EXACT) row_dst[col + 1u] = T(v1);
    }}
}}

// exact mirror of create_pizero_attn_mask + dense/grad mask state helpers

struct MaskQState {{
    ulong dmask_row_off, km_base, seg_base;
    uint num_segs;
    int q_global, q_seg;
}};

struct MaskKState {{
    ulong dmask_col_off, seg_base;
    uint num_segs;
    bool k_valid;
    int k_seg;
}};

struct GradMaskKState {{
    bool col_stop;
    ulong a_base, dense_col_off;
}};

inline MaskQState make_mask_q_state(
    uint batch_idx, uint head, uint q_row, bool q_active,
    ulong4 mask_strides, long4 pizero_cfg, device const int* seg_ids
) {{
    MaskQState s;
    s.km_base = (ulong)batch_idx * mask_strides.x;
    s.seg_base = (ulong)batch_idx * mask_strides.y;
    s.num_segs = (uint)mask_strides.z;
    s.dmask_row_off = (MASK_MODE == 1u && q_active)
        ? ((ulong)batch_idx * mask_strides.x + (ulong)head * mask_strides.y + (ulong)q_row * mask_strides.z) : 0ul;
    s.q_global = int(pizero_cfg.w) + int(q_row);
    s.q_seg = (MASK_MODE == 2u && HAS_SEG && q_active) ? seg_ids[s.seg_base + (ulong)s.q_global] : 0;
    return s;
}}

inline MaskKState make_mask_k_state(
    uint batch_idx, uint head, uint k_row, uint N_k,
    ulong4 mask_strides, device const uchar* mask_buf, device const int* seg_ids
) {{
    MaskKState s;
    const ulong km_base = (ulong)batch_idx * mask_strides.x;
    s.seg_base = (ulong)batch_idx * mask_strides.y;
    s.num_segs = (uint)mask_strides.z;
    s.k_valid = (k_row < N_k) && (!(MASK_MODE == 2u && HAS_KEY_MASK) || mask_buf[km_base + k_row] != 0);
    s.k_seg = (MASK_MODE == 2u && HAS_SEG && s.k_valid) ? seg_ids[s.seg_base + k_row] : 0;
    s.dmask_col_off = (MASK_MODE == 1u && s.k_valid)
        ? ((ulong)batch_idx * mask_strides.x + (ulong)head * mask_strides.y + (ulong)k_row * mask_strides.w) : 0ul;
    return s;
}}

template <uint GM_MODE>
inline GradMaskKState make_gm_k_state(
    uint batch_idx, uint head, uint k_row, bool k_valid,
    ulong4 a_strides, ulong4 b_strides, device const uchar* gm_b
) {{
    GradMaskKState g;
    g.a_base = (ulong)batch_idx * a_strides.x + (ulong)head * a_strides.y;
    g.dense_col_off = g.a_base + (ulong)k_row * a_strides.w;
    g.col_stop = (GM_MODE == 1u && k_valid)
        && (gm_b[(ulong)batch_idx * b_strides.x + (ulong)head * b_strides.y + (ulong)k_row * b_strides.z] != 0);
    return g;
}}

inline bool eval_pizero_mask(
    int q_global, int k_global, int q_seg, int k_seg, uchar key_ok,
    device const uchar* seg_rules, uint num_segs, long4 pizero_cfg
) {{
    const int prefix_len = int(pizero_cfg.x);
    const int prefix_bidir_len = int(pizero_cfg.y);
    const int fast_start = int(pizero_cfg.z);

    const bool causal = (q_global >= k_global);
    const bool is_prefix = (q_global < prefix_bidir_len) && (k_global < prefix_bidir_len);
    const bool action_ignore_fast = (q_global >= prefix_len) && (k_global >= fast_start) && (k_global < prefix_len);

    bool allow;
    if (HAS_SEG) {{
        bool seg_allow = HAS_SEG_RULES
            ? ((q_seg >= 0 && k_seg >= 0 && uint(q_seg) < num_segs && uint(k_seg) < num_segs)
                ? (seg_rules[uint(q_seg) * num_segs + uint(k_seg)] != 0) : false)
            : (k_seg <= q_seg);
        allow = seg_allow && ((q_seg > 0) || causal || is_prefix);
    }} else {{
        allow = is_prefix || causal || ((q_global >= prefix_len) && (k_global >= prefix_len));
    }}

    return allow && !action_ignore_fast && (!HAS_KEY_MASK || key_ok != 0);
}}

inline bool eval_mask_entry(
    device const uchar* mask_buf, ulong dense_idx,
    int q_global, int k_global, int q_seg, int k_seg, uchar key_ok,
    device const uchar* seg_rules, uint num_segs, long4 pizero_cfg
) {{
    if (MASK_MODE == 1u) return mask_buf[dense_idx] != 0;
    if (MASK_MODE == 2u) return eval_pizero_mask(q_global, k_global, q_seg, k_seg, key_ok, seg_rules, num_segs, pizero_cfg);
    return true;
}}

template <uint GM_MODE>
inline bool is_grad_stopped(bool fixed_stop, uchar tile_stop, device const uchar* dense_buf, ulong dense_idx) {{
    if (GM_MODE == 1u) return fixed_stop && (tile_stop != 0);
    if (GM_MODE == 2u) return dense_buf[dense_idx] == 0;
    return false;
}}
"""

def build_fwd_metal_source(spec: FwdMPSSpec, dim_pad: int, fwd: TileSpec) -> str:
    return _common_msl_header(spec, dim_pad) + f"""
{_tile_defs_msl('FWD', fwd)}

inline void rescale_acc_rows(
    thread simdgroup_matrix<float, 8, 8> acc[DK],
    threadgroup float* diag64, uint2 coord, uint lane, float alpha
) {{
    diag64[lane] = 0.0f;
    diag64[lane + 32u] = 0.0f;
    SG_SYNC();

    if (coord.y == 0u) diag64[coord.x * 9u] = alpha;
    SG_SYNC();

    simdgroup_matrix<float, 8, 8> diag_mat;
    simdgroup_load(diag_mat, diag64, 8);

    #pragma unroll
    for (uint i = 0; i < DK; ++i) {{
        simdgroup_matrix<float, 8, 8> rescaled;
        simdgroup_multiply(rescaled, diag_mat, acc[i]);
        acc[i] = rescaled;
    }}
    SG_SYNC();
}}

kernel void attn_fwd(
    device const T* Q [[buffer(0)]],
    device const T* K [[buffer(1)]],
    device const T* V [[buffer(2)]],
    device T* O [[buffer(3)]],
    device float* L [[buffer(4)]],
    device const uchar* MaskBuf [[buffer(5)]],
    device const int* SegIds [[buffer(6)]],
    device const uchar* SegRules [[buffer(7)]],
    constant ulong4& dims [[buffer(8)]],
    constant ulong4& mask_strides [[buffer(9)]],
    constant long4& pizero_cfg [[buffer(10)]],
    constant float& scale [[buffer(11)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    const uint N_q = (uint)dims.x, N_k = (uint)dims.y, H = (uint)dims.z;
    const uint q_start = tg.x * FWD_BO;
    if (q_start >= N_q) return;

    const uint head = tg.y, batch_idx = tg.z;
    const ulong q_off = (ulong)(batch_idx * H + head) * N_q;
    const ulong k_off = (ulong)(batch_idx * H + head) * N_k;

    device const T* Q_ptr = Q + q_off * D_EXACT;
    device const T* K_ptr = K + k_off * D_EXACT;
    device const T* V_ptr = V + k_off * D_EXACT;
    device T* O_ptr = O + q_off * D_EXACT;
    device float* L_ptr = L + q_off;

    alignas(16) threadgroup T smem_a[FWD_BI * D_STRIDE];
    alignas(16) threadgroup T smem_b[FWD_ALIAS ? 1 : (FWD_BI * D_STRIDE)];
    threadgroup T* smem_v = FWD_ALIAS ? smem_a : smem_b;
    threadgroup uchar smem_km[(MASK_MODE == 2u && HAS_KEY_MASK) ? FWD_BI : 1];
    threadgroup int smem_kseg[(MASK_MODE == 2u && HAS_SEG) ? FWD_BI : 1];
    threadgroup union {{ T probs[8 * FWD_SS]; float diag[64]; }} sg_scratch[FWD_NSG];

    simdgroup_matrix<T, 8, 8> q_frag[DK];
    simdgroup_matrix<float, 8, 8> o_frag[DK];
    load_sg_frags<FWD_BO, FWD_BI, FWD_TG>(Q_ptr, smem_a, q_frag, q_start, N_q, sg, tid);
    zero_acc<DK>(o_frag);

    const uint2 coord = sg_lane_coord(lane);
    const uint q_row = q_start + sg * 8u + coord.x;
    const bool q_valid = (q_row < N_q);
    const MaskQState ms = make_mask_q_state(batch_idx, head, q_row, q_valid, mask_strides, pizero_cfg, SegIds);

    float run_max = -INFINITY, run_sum = 0.0f;
    const float score_scale = scale * LOG2E_F;
    threadgroup T* p_row = sg_scratch[sg].probs + coord.x * FWD_SS + coord.y;

    for (uint k_start = 0u; k_start < N_k; k_start += FWD_BI) {{
        load_tile<FWD_BI, FWD_TG>(K_ptr, smem_a, k_start, N_k, tid);
        if (!FWD_ALIAS) load_tile<FWD_BI, FWD_TG>(V_ptr, smem_v, k_start, N_k, tid);
        if (MASK_MODE == 2u && tid < FWD_BI) {{
            uint gk = k_start + tid;
            if (HAS_KEY_MASK) smem_km[tid] = (gk < N_k) ? MaskBuf[ms.km_base + gk] : 0;
            if (HAS_SEG)      smem_kseg[tid] = (gk < N_k) ? SegIds[ms.seg_base + gk] : 0;
        }}
        SYNC();

        simdgroup_matrix<float, 8, 8> s_frag[FWD_BT];
        mma_nt<FWD_BT>(q_frag, smem_a, s_frag);
        if (FWD_ALIAS) {{
            SYNC();
            load_tile<FWD_BI, FWD_TG>(V_ptr, smem_v, k_start, N_k, tid);
        }}

        float local_max = -INFINITY;
        float tile_scores[FWD_BT * 2];

        #pragma unroll
        for (uint t = 0; t < FWD_BT; ++t) {{
            #pragma unroll
            for (uint e = 0; e < 2u; ++e) {{
                uint c = t * 8u + coord.y + e, gk = k_start + c;
                bool ok = q_valid && (gk < N_k) && eval_mask_entry(
                    MaskBuf, ms.dmask_row_off + (ulong)gk * mask_strides.w,
                    ms.q_global, int(gk), ms.q_seg, HAS_SEG ? smem_kseg[c] : 0, HAS_KEY_MASK ? smem_km[c] : 1,
                    SegRules, ms.num_segs, pizero_cfg
                );
                float sc = ok ? (s_frag[t].thread_elements()[e] * score_scale) : -INFINITY;
                tile_scores[t * 2u + e] = sc;
                local_max = max(local_max, sc);
            }}
        }}

        const float tile_max = sg_row_max(local_max);
        const bool sg_active = simd_any(tile_max > -INFINITY);
        if (FWD_ALIAS) SYNC();

        if (sg_active) {{
            const float cand_max = max(run_max, tile_max);
            if (simd_any(run_max != -INFINITY && (cand_max - run_max) > 8.0f)) {{
                float alpha = (run_max == -INFINITY || cand_max == run_max) ? 1.0f : exp2(run_max - cand_max);
                rescale_acc_rows(o_frag, sg_scratch[sg].diag, coord, lane, alpha);
                run_sum *= alpha;
                run_max = cand_max;
            }} else if (run_max == -INFINITY && tile_max > -INFINITY) {{
                run_max = tile_max;
            }}

            float local_sum = 0.0f;
            #pragma unroll
            for (uint t = 0; t < FWD_BT; ++t) {{
                #pragma unroll
                for (uint e = 0; e < 2u; ++e) {{
                    float sc = tile_scores[t * 2u + e];
                    float prob = (sc > -INFINITY) ? exp2(sc - run_max) : 0.0f;
                    p_row[t * 8u + e] = T(prob);
                    local_sum += prob;
                }}
            }}
            run_sum += sg_row_sum(local_sum);
            mma_nn_acc<FWD_BT, FWD_SS>(sg_scratch[sg].probs, smem_v, o_frag);
        }}
        SYNC();
    }}

    const bool valid_out = q_valid && (run_sum > 0.0f);
    if (coord.y == 0u && q_row < N_q)
        L_ptr[q_row] = valid_out ? (run_max + log2(run_sum)) : -INFINITY;

    store_sg_tile(o_frag, O_ptr, q_start + sg * 8u, N_q, coord, valid_out ? (1.0f / run_sum) : 0.0f);
}}
"""

def build_bwd_metal_source(spec: BwdMPSSpec, dim_pad: int, dq: TileSpec, split_dkv: bool, dkv: TileSpec) -> str:
    return _common_msl_header(spec.fwd, dim_pad) + f"""
#define SPLIT_DKV {int(split_dkv)}

{_tile_defs_msl('DQ', dq)}
{_tile_defs_msl('DKV', dkv)}

constant constexpr uint GM_Q = {spec.gm_q_mode}u;
constant constexpr uint GM_K = {spec.gm_k_mode}u;
constant constexpr uint GM_V = {spec.gm_v_mode}u;

// backward preprocess: delta[b, h, i] = sum_d(O * dO) in fp32

kernel void attn_bwd_delta(
    device const T* O [[buffer(0)]],
    device const T* dO [[buffer(1)]],
    device float* D_out [[buffer(2)]],
    constant ulong4& cfg [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    const uint N_q = (uint)cfg.x, H = (uint)cfg.y;
    if (tg.x >= N_q) return;

    const ulong row_idx = (ulong)(tg.z * H + tg.y) * N_q + tg.x;
    float sum = 0.0f;
    for (uint d = lane; d < D_EXACT; d += 32u)
        sum += float(O[row_idx * D_EXACT + d]) * float(dO[row_idx * D_EXACT + d]);

    sum = simd_sum(sum);
    if (lane == 0u) D_out[row_idx] = sum;
}}

// backward dQ (parallel across query blocks -> zero atomics)

kernel void attn_bwd_dq(
    device const T* Q [[buffer(0)]],
    device const T* K [[buffer(1)]],
    device const T* V [[buffer(2)]],
    device const T* dO [[buffer(3)]],
    device const float* L [[buffer(4)]],
    device const float* D_vec [[buffer(5)]],
    device T* dQ [[buffer(6)]],
    device const uchar* MaskBuf [[buffer(7)]],
    device const int* SegIds [[buffer(8)]],
    device const uchar* SegRules [[buffer(9)]],
    device const uchar* GMQ_A [[buffer(10)]],
    device const uchar* GMQ_B [[buffer(11)]],
    constant ulong4& dims [[buffer(12)]],
    constant ulong4& mask_strides [[buffer(13)]],
    constant long4& pizero_cfg [[buffer(14)]],
    constant ulong4& gmq_a_strides [[buffer(15)]],
    constant ulong4& gmq_b_strides [[buffer(16)]],
    constant float& scale [[buffer(17)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    const uint N_q = (uint)dims.x, N_k = (uint)dims.y, H = (uint)dims.z;
    const uint q_start = tg.x * DQ_BO;
    if (q_start >= N_q) return;

    const uint head = tg.y, batch_idx = tg.z;
    const ulong q_off = (ulong)(batch_idx * H + head) * N_q;
    const ulong k_off = (ulong)(batch_idx * H + head) * N_k;

    device const T* Q_ptr  = Q  + q_off * D_EXACT;
    device const T* dO_ptr = dO + q_off * D_EXACT;
    device const T* K_ptr  = K  + k_off * D_EXACT;
    device const T* V_ptr  = V  + k_off * D_EXACT;
    device T* dQ_ptr       = dQ + q_off * D_EXACT;

    alignas(16) threadgroup T smem_a[DQ_BI * D_STRIDE];
    alignas(16) threadgroup T smem_b[DQ_ALIAS ? 1 : (DQ_BI * D_STRIDE)];
    threadgroup T* smem_v = DQ_ALIAS ? smem_a : smem_b;
    threadgroup uchar smem_km[(MASK_MODE == 2u && HAS_KEY_MASK) ? DQ_BI : 1];
    threadgroup int smem_kseg[(MASK_MODE == 2u && HAS_SEG) ? DQ_BI : 1];
    threadgroup uchar smem_col_q[(GM_Q == 1u) ? DQ_BI : 1];
    threadgroup T smem_p[DQ_NSG * 8 * DQ_SS];

    simdgroup_matrix<T, 8, 8> q_frag[DK], do_frag[DK];
    simdgroup_matrix<float, 8, 8> dq_acc[DK];
    load_sg_frags<DQ_BO, DQ_BI, DQ_TG>(Q_ptr, smem_a, q_frag, q_start, N_q, sg, tid);
    load_sg_frags<DQ_BO, DQ_BI, DQ_TG>(dO_ptr, smem_v, do_frag, q_start, N_q, sg, tid);
    zero_acc<DK>(dq_acc);

    const uint2 coord = sg_lane_coord(lane);
    const uint q_row = q_start + sg * 8u + coord.x;
    const float lse_i = (q_row < N_q) ? L[q_off + q_row] : -INFINITY;
    const bool q_active = (q_row < N_q) && (lse_i != -INFINITY);
    const float delta_i = q_active ? D_vec[q_off + q_row] : 0.0f;

    const MaskQState ms = make_mask_q_state(batch_idx, head, q_row, q_active, mask_strides, pizero_cfg, SegIds);
    const ulong gmq_a_row = (ulong)batch_idx * gmq_a_strides.x + (ulong)head * gmq_a_strides.y + (ulong)q_row * gmq_a_strides.z;
    const bool row_q_stop = (GM_Q == 1u && q_active) && (GMQ_A[gmq_a_row] != 0);
    const ulong col_q_base = (ulong)batch_idx * gmq_b_strides.x + (ulong)head * gmq_b_strides.y;

    const float score_scale = scale * LOG2E_F;
    threadgroup T* p_sg = smem_p + sg * 8u * DQ_SS;
    threadgroup T* p_row = p_sg + coord.x * DQ_SS + coord.y;

    for (uint k_start = 0u; k_start < N_k; k_start += DQ_BI) {{
        load_tile<DQ_BI, DQ_TG>(V_ptr, smem_v, k_start, N_k, tid);
        if (!DQ_ALIAS) load_tile<DQ_BI, DQ_TG>(K_ptr, smem_a, k_start, N_k, tid);
        if (tid < DQ_BI) {{
            uint gk = k_start + tid;
            if (MASK_MODE == 2u && HAS_KEY_MASK) smem_km[tid] = (gk < N_k) ? MaskBuf[ms.km_base + gk] : 0;
            if (MASK_MODE == 2u && HAS_SEG)      smem_kseg[tid] = (gk < N_k) ? SegIds[ms.seg_base + gk] : 0;
            if (GM_Q == 1u)                      smem_col_q[tid] = (gk < N_k) ? GMQ_B[col_q_base + (ulong)gk * gmq_b_strides.z] : 0;
        }}
        SYNC();

        simdgroup_matrix<float, 8, 8> dp_frag[DQ_BT], s_frag[DQ_BT];
        mma_nt<DQ_BT>(do_frag, smem_v, dp_frag);
        if (DQ_ALIAS) {{
            SYNC();
            load_tile<DQ_BI, DQ_TG>(K_ptr, smem_a, k_start, N_k, tid);
            SYNC();
        }}
        mma_nt<DQ_BT>(q_frag, smem_a, s_frag);

        bool any_active = false;
        #pragma unroll
        for (uint t = 0; t < DQ_BT; ++t) {{
            #pragma unroll
            for (uint e = 0; e < 2u; ++e) {{
                uint c = t * 8u + coord.y + e, gk = k_start + c;
                bool ok = q_active && (gk < N_k)
                    && eval_mask_entry(
                        MaskBuf, ms.dmask_row_off + (ulong)gk * mask_strides.w,
                        ms.q_global, int(gk), ms.q_seg, HAS_SEG ? smem_kseg[c] : 0, HAS_KEY_MASK ? smem_km[c] : 1,
                        SegRules, ms.num_segs, pizero_cfg
                    )
                    && !is_grad_stopped<GM_Q>(row_q_stop, GM_Q == 1u ? smem_col_q[c] : 0, GMQ_A, gmq_a_row + (ulong)gk * gmq_a_strides.w);

                if (!ok) {{ p_row[t * 8u + e] = T(0.0f); continue; }}
                any_active = true;
                float prob = exp2(s_frag[t].thread_elements()[e] * score_scale - lse_i);
                p_row[t * 8u + e] = T(prob * (dp_frag[t].thread_elements()[e] - delta_i));
            }}
        }}

        if (simd_any(any_active)) mma_nn_acc<DQ_BT, DQ_SS>(p_sg, smem_a, dq_acc);
        SYNC();
    }}

    store_sg_tile(dq_acc, dQ_ptr, q_start + sg * 8u, N_q, coord, scale);
}}

// backward dK / dV (parallel across key blocks -> zero atomics)

#if !SPLIT_DKV

kernel void attn_bwd_dkv(
    device const T* Q [[buffer(0)]],
    device const T* K [[buffer(1)]],
    device const T* V [[buffer(2)]],
    device const T* dO [[buffer(3)]],
    device const float* L [[buffer(4)]],
    device const float* D_vec [[buffer(5)]],
    device T* dK [[buffer(6)]],
    device T* dV [[buffer(7)]],
    device const uchar* MaskBuf [[buffer(8)]],
    device const int* SegIds [[buffer(9)]],
    device const uchar* SegRules [[buffer(10)]],
    device const uchar* GMK_A [[buffer(11)]],
    device const uchar* GMK_B [[buffer(12)]],
    device const uchar* GMV_A [[buffer(13)]],
    device const uchar* GMV_B [[buffer(14)]],
    constant ulong4& dims [[buffer(15)]],
    constant ulong4& mask_strides [[buffer(16)]],
    constant long4& pizero_cfg [[buffer(17)]],
    constant ulong4& gmk_a_strides [[buffer(18)]],
    constant ulong4& gmk_b_strides [[buffer(19)]],
    constant ulong4& gmv_a_strides [[buffer(20)]],
    constant ulong4& gmv_b_strides [[buffer(21)]],
    constant float& scale [[buffer(22)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    const uint N_q = (uint)dims.x, N_k = (uint)dims.y, H = (uint)dims.z;
    const uint k_start = tg.x * DKV_BO;
    if (k_start >= N_k) return;

    const uint head = tg.y, batch_idx = tg.z;
    const ulong q_off = (ulong)(batch_idx * H + head) * N_q;
    const ulong k_off = (ulong)(batch_idx * H + head) * N_k;

    device const T* Q_ptr  = Q  + q_off * D_EXACT;
    device const T* dO_ptr = dO + q_off * D_EXACT;
    device const T* K_ptr  = K  + k_off * D_EXACT;
    device const T* V_ptr  = V  + k_off * D_EXACT;
    device T* dK_ptr       = dK + k_off * D_EXACT;
    device T* dV_ptr       = dV + k_off * D_EXACT;

    alignas(16) threadgroup T smem_q[DKV_BI * D_STRIDE];
    alignas(16) threadgroup T smem_do[DKV_BI * D_STRIDE];
    threadgroup float smem_lse[DKV_BI], smem_delta[DKV_BI];
    threadgroup int smem_qseg[(MASK_MODE == 2u && HAS_SEG) ? DKV_BI : 1];
    threadgroup uchar smem_row_k[(GM_K == 1u) ? DKV_BI : 1];
    threadgroup uchar smem_row_v[(GM_V == 1u) ? DKV_BI : 1];
    threadgroup T smem_p[DKV_NSG * 8 * DKV_SS];

    simdgroup_matrix<T, 8, 8> k_frag[DK], v_frag[DK];
    simdgroup_matrix<float, 8, 8> dv_acc[DK], dk_acc[DK];
    load_sg_frags<DKV_BO, DKV_BI, DKV_TG>(K_ptr, smem_q, k_frag, k_start, N_k, sg, tid);
    load_sg_frags<DKV_BO, DKV_BI, DKV_TG>(V_ptr, smem_do, v_frag, k_start, N_k, sg, tid);
    zero_acc<DK>(dv_acc);
    zero_acc<DK>(dk_acc);

    const uint2 coord = sg_lane_coord(lane);
    const uint k_row = k_start + sg * 8u + coord.x;
    const MaskKState ms = make_mask_k_state(batch_idx, head, k_row, N_k, mask_strides, MaskBuf, SegIds);
    const GradMaskKState gmk = make_gm_k_state<GM_K>(batch_idx, head, k_row, ms.k_valid, gmk_a_strides, gmk_b_strides, GMK_B);
    const GradMaskKState gmv = make_gm_k_state<GM_V>(batch_idx, head, k_row, ms.k_valid, gmv_a_strides, gmv_b_strides, GMV_B);

    const int q_offset = int(pizero_cfg.w);
    const float score_scale = scale * LOG2E_F;
    threadgroup T* p_sg = smem_p + sg * 8u * DKV_SS;
    threadgroup T* p_row = p_sg + coord.x * DKV_SS + coord.y;

    for (uint q_start = 0u; q_start < N_q; q_start += DKV_BI) {{
        if (tid < DKV_BI) {{
            uint gq = q_start + tid;
            smem_lse[tid]   = (gq < N_q) ? L[q_off + gq]     : -INFINITY;
            smem_delta[tid] = (gq < N_q) ? D_vec[q_off + gq] : 0.0f;
            if (MASK_MODE == 2u && HAS_SEG) smem_qseg[tid] = (gq < N_q) ? SegIds[ms.seg_base + (ulong)(q_offset + int(gq))] : 0;
            if (GM_K == 1u)                 smem_row_k[tid] = (gq < N_q) ? GMK_A[gmk.a_base + (ulong)gq * gmk_a_strides.z] : 0;
            if (GM_V == 1u)                 smem_row_v[tid] = (gq < N_q) ? GMV_A[gmv.a_base + (ulong)gq * gmv_a_strides.z] : 0;
        }}
        load_tile<DKV_BI, DKV_TG>(Q_ptr, smem_q, q_start, N_q, tid);
        load_tile<DKV_BI, DKV_TG>(dO_ptr, smem_do, q_start, N_q, tid);
        SYNC();

        simdgroup_matrix<float, 8, 8> s_frag[DKV_BT], dp_frag[DKV_BT];
        mma_nt<DKV_BT>(k_frag, smem_q, s_frag);
        mma_nt<DKV_BT>(v_frag, smem_do, dp_frag);

        float probs[DKV_BT * 2];
        bool any_v = false;
        #pragma unroll
        for (uint t = 0; t < DKV_BT; ++t) {{
            #pragma unroll
            for (uint e = 0; e < 2u; ++e) {{
                uint c = t * 8u + coord.y + e, gq = q_start + c;
                float lse_q = smem_lse[c];
                bool ok = ms.k_valid && (gq < N_q) && (lse_q != -INFINITY) && eval_mask_entry(
                    MaskBuf, ms.dmask_col_off + (ulong)gq * mask_strides.z,
                    q_offset + int(gq), int(k_row), HAS_SEG ? smem_qseg[c] : 0, ms.k_seg, 1,
                    SegRules, ms.num_segs, pizero_cfg
                );
                if (!ok) {{ probs[t * 2u + e] = 0.0f; p_row[t * 8u + e] = T(0.0f); continue; }}

                float prob = exp2(s_frag[t].thread_elements()[e] * score_scale - lse_q);
                probs[t * 2u + e] = prob;
                bool stop_v = is_grad_stopped<GM_V>(gmv.col_stop, GM_V == 1u ? smem_row_v[c] : 0, GMV_A, gmv.dense_col_off + (ulong)gq * gmv_a_strides.z);
                if (!stop_v) any_v = true;
                p_row[t * 8u + e] = T(stop_v ? 0.0f : prob);
            }}
        }}

        if (simd_any(any_v)) mma_nn_acc<DKV_BT, DKV_SS>(p_sg, smem_do, dv_acc);

        bool any_k = false;
        #pragma unroll
        for (uint t = 0; t < DKV_BT; ++t) {{
            #pragma unroll
            for (uint e = 0; e < 2u; ++e) {{
                uint c = t * 8u + coord.y + e, gq = q_start + c;
                float prob = probs[t * 2u + e];
                bool stop_k = (prob == 0.0f) || is_grad_stopped<GM_K>(gmk.col_stop, GM_K == 1u ? smem_row_k[c] : 0, GMK_A, gmk.dense_col_off + (ulong)gq * gmk_a_strides.z);
                if (stop_k) {{ p_row[t * 8u + e] = T(0.0f); continue; }}
                any_k = true;
                p_row[t * 8u + e] = T(prob * (dp_frag[t].thread_elements()[e] - smem_delta[c]));
            }}
        }}

        if (simd_any(any_k)) mma_nn_acc<DKV_BT, DKV_SS>(p_sg, smem_q, dk_acc);
        SYNC();
    }}

    store_sg_tile(dv_acc, dV_ptr, k_start + sg * 8u, N_k, coord, 1.0f);
    store_sg_tile(dk_acc, dK_ptr, k_start + sg * 8u, N_k, coord, scale);
}}

#else

kernel void attn_bwd_dv(
    device const T* Q [[buffer(0)]],
    device const T* K [[buffer(1)]],
    device const T* dO [[buffer(2)]],
    device const float* L [[buffer(3)]],
    device T* dV [[buffer(4)]],
    device const uchar* MaskBuf [[buffer(5)]],
    device const int* SegIds [[buffer(6)]],
    device const uchar* SegRules [[buffer(7)]],
    device const uchar* GMV_A [[buffer(8)]],
    device const uchar* GMV_B [[buffer(9)]],
    constant ulong4& dims [[buffer(10)]],
    constant ulong4& mask_strides [[buffer(11)]],
    constant long4& pizero_cfg [[buffer(12)]],
    constant ulong4& gmv_a_strides [[buffer(13)]],
    constant ulong4& gmv_b_strides [[buffer(14)]],
    constant float& scale [[buffer(15)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    const uint N_q = (uint)dims.x, N_k = (uint)dims.y, H = (uint)dims.z;
    const uint k_start = tg.x * DKV_BO;
    if (k_start >= N_k) return;

    const uint head = tg.y, batch_idx = tg.z;
    const ulong q_off = (ulong)(batch_idx * H + head) * N_q;
    const ulong k_off = (ulong)(batch_idx * H + head) * N_k;

    device const T* Q_ptr  = Q  + q_off * D_EXACT;
    device const T* dO_ptr = dO + q_off * D_EXACT;
    device const T* K_ptr  = K  + k_off * D_EXACT;
    device T* dV_ptr       = dV + k_off * D_EXACT;

    alignas(16) threadgroup T smem_a[DKV_BI * D_STRIDE];
    alignas(16) threadgroup T smem_b[DKV_ALIAS ? 1 : (DKV_BI * D_STRIDE)];
    threadgroup T* smem_do = DKV_ALIAS ? smem_a : smem_b;
    threadgroup float smem_lse[DKV_BI];
    threadgroup int smem_qseg[(MASK_MODE == 2u && HAS_SEG) ? DKV_BI : 1];
    threadgroup uchar smem_row_v[(GM_V == 1u) ? DKV_BI : 1];
    threadgroup T smem_p[DKV_NSG * 8 * DKV_SS];

    simdgroup_matrix<T, 8, 8> k_frag[DK];
    simdgroup_matrix<float, 8, 8> dv_acc[DK];
    load_sg_frags<DKV_BO, DKV_BI, DKV_TG>(K_ptr, smem_a, k_frag, k_start, N_k, sg, tid);
    zero_acc<DK>(dv_acc);

    const uint2 coord = sg_lane_coord(lane);
    const uint k_row = k_start + sg * 8u + coord.x;
    const MaskKState ms = make_mask_k_state(batch_idx, head, k_row, N_k, mask_strides, MaskBuf, SegIds);
    const GradMaskKState gmv = make_gm_k_state<GM_V>(batch_idx, head, k_row, ms.k_valid, gmv_a_strides, gmv_b_strides, GMV_B);

    const int q_offset = int(pizero_cfg.w);
    const float score_scale = scale * LOG2E_F;
    threadgroup T* p_sg = smem_p + sg * 8u * DKV_SS;
    threadgroup T* p_row = p_sg + coord.x * DKV_SS + coord.y;

    for (uint q_start = 0u; q_start < N_q; q_start += DKV_BI) {{
        if (tid < DKV_BI) {{
            uint gq = q_start + tid;
            smem_lse[tid] = (gq < N_q) ? L[q_off + gq] : -INFINITY;
            if (MASK_MODE == 2u && HAS_SEG) smem_qseg[tid] = (gq < N_q) ? SegIds[ms.seg_base + (ulong)(q_offset + int(gq))] : 0;
            if (GM_V == 1u)                 smem_row_v[tid] = (gq < N_q) ? GMV_A[gmv.a_base + (ulong)gq * gmv_a_strides.z] : 0;
        }}
        load_tile<DKV_BI, DKV_TG>(Q_ptr, smem_a, q_start, N_q, tid);
        if (!DKV_ALIAS) load_tile<DKV_BI, DKV_TG>(dO_ptr, smem_do, q_start, N_q, tid);
        SYNC();

        simdgroup_matrix<float, 8, 8> s_frag[DKV_BT];
        mma_nt<DKV_BT>(k_frag, smem_a, s_frag);
        if (DKV_ALIAS) {{
            SYNC();
            load_tile<DKV_BI, DKV_TG>(dO_ptr, smem_do, q_start, N_q, tid);
        }}

        bool any_v = false;
        #pragma unroll
        for (uint t = 0; t < DKV_BT; ++t) {{
            #pragma unroll
            for (uint e = 0; e < 2u; ++e) {{
                uint c = t * 8u + coord.y + e, gq = q_start + c;
                float lse_q = smem_lse[c];
                bool ok = ms.k_valid && (gq < N_q) && (lse_q != -INFINITY)
                    && eval_mask_entry(
                        MaskBuf, ms.dmask_col_off + (ulong)gq * mask_strides.z,
                        q_offset + int(gq), int(k_row), HAS_SEG ? smem_qseg[c] : 0, ms.k_seg, 1,
                        SegRules, ms.num_segs, pizero_cfg
                    )
                    && !is_grad_stopped<GM_V>(gmv.col_stop, GM_V == 1u ? smem_row_v[c] : 0, GMV_A, gmv.dense_col_off + (ulong)gq * gmv_a_strides.z);

                if (!ok) {{ p_row[t * 8u + e] = T(0.0f); continue; }}
                any_v = true;
                p_row[t * 8u + e] = T(exp2(s_frag[t].thread_elements()[e] * score_scale - lse_q));
            }}
        }}

        if (DKV_ALIAS) SYNC();
        if (simd_any(any_v)) mma_nn_acc<DKV_BT, DKV_SS>(p_sg, smem_do, dv_acc);
        SYNC();
    }}

    store_sg_tile(dv_acc, dV_ptr, k_start + sg * 8u, N_k, coord, 1.0f);
}}

kernel void attn_bwd_dk(
    device const T* Q [[buffer(0)]],
    device const T* K [[buffer(1)]],
    device const T* V [[buffer(2)]],
    device const T* dO [[buffer(3)]],
    device const float* L [[buffer(4)]],
    device const float* D_vec [[buffer(5)]],
    device T* dK [[buffer(6)]],
    device const uchar* MaskBuf [[buffer(7)]],
    device const int* SegIds [[buffer(8)]],
    device const uchar* SegRules [[buffer(9)]],
    device const uchar* GMK_A [[buffer(10)]],
    device const uchar* GMK_B [[buffer(11)]],
    constant ulong4& dims [[buffer(12)]],
    constant ulong4& mask_strides [[buffer(13)]],
    constant long4& pizero_cfg [[buffer(14)]],
    constant ulong4& gmk_a_strides [[buffer(15)]],
    constant ulong4& gmk_b_strides [[buffer(16)]],
    constant float& scale [[buffer(17)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    const uint N_q = (uint)dims.x, N_k = (uint)dims.y, H = (uint)dims.z;
    const uint k_start = tg.x * DKV_BO;
    if (k_start >= N_k) return;

    const uint head = tg.y, batch_idx = tg.z;
    const ulong q_off = (ulong)(batch_idx * H + head) * N_q;
    const ulong k_off = (ulong)(batch_idx * H + head) * N_k;

    device const T* Q_ptr  = Q  + q_off * D_EXACT;
    device const T* dO_ptr = dO + q_off * D_EXACT;
    device const T* K_ptr  = K  + k_off * D_EXACT;
    device const T* V_ptr  = V  + k_off * D_EXACT;
    device T* dK_ptr       = dK + k_off * D_EXACT;

    alignas(16) threadgroup T smem_a[DKV_BI * D_STRIDE];
    alignas(16) threadgroup T smem_b[DKV_ALIAS ? 1 : (DKV_BI * D_STRIDE)];
    threadgroup T* smem_do = DKV_ALIAS ? smem_a : smem_b;
    threadgroup float smem_lse[DKV_BI], smem_delta[DKV_BI];
    threadgroup int smem_qseg[(MASK_MODE == 2u && HAS_SEG) ? DKV_BI : 1];
    threadgroup uchar smem_row_k[(GM_K == 1u) ? DKV_BI : 1];
    threadgroup T smem_p[DKV_NSG * 8 * DKV_SS];

    simdgroup_matrix<T, 8, 8> k_frag[DK], v_frag[DK];
    simdgroup_matrix<float, 8, 8> dk_acc[DK];
    load_sg_frags<DKV_BO, DKV_BI, DKV_TG>(K_ptr, smem_a, k_frag, k_start, N_k, sg, tid);
    load_sg_frags<DKV_BO, DKV_BI, DKV_TG>(V_ptr, smem_do, v_frag, k_start, N_k, sg, tid);
    zero_acc<DK>(dk_acc);

    const uint2 coord = sg_lane_coord(lane);
    const uint k_row = k_start + sg * 8u + coord.x;
    const MaskKState ms = make_mask_k_state(batch_idx, head, k_row, N_k, mask_strides, MaskBuf, SegIds);
    const GradMaskKState gmk = make_gm_k_state<GM_K>(batch_idx, head, k_row, ms.k_valid, gmk_a_strides, gmk_b_strides, GMK_B);

    const int q_offset = int(pizero_cfg.w);
    const float score_scale = scale * LOG2E_F;
    threadgroup T* p_sg = smem_p + sg * 8u * DKV_SS;
    threadgroup T* p_row = p_sg + coord.x * DKV_SS + coord.y;

    for (uint q_start = 0u; q_start < N_q; q_start += DKV_BI) {{
        if (tid < DKV_BI) {{
            uint gq = q_start + tid;
            smem_lse[tid]   = (gq < N_q) ? L[q_off + gq]     : -INFINITY;
            smem_delta[tid] = (gq < N_q) ? D_vec[q_off + gq] : 0.0f;
            if (MASK_MODE == 2u && HAS_SEG) smem_qseg[tid] = (gq < N_q) ? SegIds[ms.seg_base + (ulong)(q_offset + int(gq))] : 0;
            if (GM_K == 1u)                 smem_row_k[tid] = (gq < N_q) ? GMK_A[gmk.a_base + (ulong)gq * gmk_a_strides.z] : 0;
        }}
        load_tile<DKV_BI, DKV_TG>(dO_ptr, smem_do, q_start, N_q, tid);
        if (!DKV_ALIAS) load_tile<DKV_BI, DKV_TG>(Q_ptr, smem_a, q_start, N_q, tid);
        SYNC();

        simdgroup_matrix<float, 8, 8> dp_frag[DKV_BT], s_frag[DKV_BT];
        mma_nt<DKV_BT>(v_frag, smem_do, dp_frag);
        if (DKV_ALIAS) {{
            SYNC();
            load_tile<DKV_BI, DKV_TG>(Q_ptr, smem_a, q_start, N_q, tid);
            SYNC();
        }}
        mma_nt<DKV_BT>(k_frag, smem_a, s_frag);

        bool any_k = false;
        #pragma unroll
        for (uint t = 0; t < DKV_BT; ++t) {{
            #pragma unroll
            for (uint e = 0; e < 2u; ++e) {{
                uint c = t * 8u + coord.y + e, gq = q_start + c;
                float lse_q = smem_lse[c];
                bool ok = ms.k_valid && (gq < N_q) && (lse_q != -INFINITY)
                    && eval_mask_entry(
                        MaskBuf, ms.dmask_col_off + (ulong)gq * mask_strides.z,
                        q_offset + int(gq), int(k_row), HAS_SEG ? smem_qseg[c] : 0, ms.k_seg, 1,
                        SegRules, ms.num_segs, pizero_cfg
                    )
                    && !is_grad_stopped<GM_K>(gmk.col_stop, GM_K == 1u ? smem_row_k[c] : 0, GMK_A, gmk.dense_col_off + (ulong)gq * gmk_a_strides.z);

                if (!ok) {{ p_row[t * 8u + e] = T(0.0f); continue; }}
                any_k = true;
                float prob = exp2(s_frag[t].thread_elements()[e] * score_scale - lse_q);
                p_row[t * 8u + e] = T(prob * (dp_frag[t].thread_elements()[e] - smem_delta[c]));
            }}
        }}

        if (simd_any(any_k)) mma_nn_acc<DKV_BT, DKV_SS>(p_sg, smem_a, dk_acc);
        SYNC();
    }}

    store_sg_tile(dk_acc, dK_ptr, k_start + sg * 8u, N_k, coord, scale);
}}

#endif
"""

@lru_cache(maxsize = 128)
def _compile_fwd_kernels(spec: FwdMPSSpec) -> FwdMPSKernels:
    _, elem_bytes = DTYPE_TO_MSL[spec.dtype]
    dim_pad = round_up_multiple(spec.dim, 8)
    fwd, _, _, _ = select_attend_tiles(dim_pad, elem_bytes)
    return FwdMPSKernels(lib = torch.mps.compile_shader(build_fwd_metal_source(spec, dim_pad, fwd)), fwd = fwd)

@lru_cache(maxsize = 128)
def _compile_bwd_kernels(spec: BwdMPSSpec) -> BwdMPSKernels:
    _, elem_bytes = DTYPE_TO_MSL[spec.fwd.dtype]
    dim_pad = round_up_multiple(spec.fwd.dim, 8)
    _, dq, split_dkv, dkv = select_attend_tiles(dim_pad, elem_bytes)
    return BwdMPSKernels(lib = torch.mps.compile_shader(build_bwd_metal_source(spec, dim_pad, dq, split_dkv, dkv)), split_dkv = split_dkv, dq = dq, dkv = dkv)

# autograd

class _MPSFlashAttentionWithGradMask(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, mask, grad_mask_q, grad_mask_k, grad_mask_v, scale):
        orig_dtype = q.dtype
        work_dtype = torch.float32 if (orig_dtype == torch.bfloat16 and not _supports_mps_bfloat16_mma()) else orig_dtype

        batch_size, heads, q_len, dim = q.shape
        _, _, kv_len, _ = k.shape

        q_w, k_w, v_w = (ensure_aligned(t.to(work_dtype)) for t in (q, k, v))
        device = q_w.device
        dummy_u8, dummy_i32 = _dummy_buffers(device)

        prep_mask, prep_gmq, prep_gmk, prep_gmv = prepare_flash_masks(
            mask, grad_mask_q, grad_mask_k, grad_mask_v,
            batch_size, heads, q_len, kv_len,
            device = device, bool_dtype = torch.uint8, dummy_bool = dummy_u8, dummy_i32 = dummy_i32
        )
        m = prep_mask.meta

        fwd_spec = FwdMPSSpec(work_dtype, dim, m.mode, m.has_key_mask, m.has_seg, m.has_seg_rules)

        if q_len == 0 or kv_len == 0:
            out_w = torch.zeros((batch_size, heads, q_len, dim), dtype = work_dtype, device = device)
            lse = torch.full((batch_size, heads, q_len), float('-inf'), dtype = torch.float32, device = device)
        else:
            kernels = _compile_fwd_kernels(fwd_spec)
            out_w = torch.empty((batch_size, heads, q_len, dim), dtype = work_dtype, device = device)
            lse = torch.empty((batch_size, heads, q_len), dtype = torch.float32, device = device)

            kernels.lib.attn_fwd(
                q_w, k_w, v_w, out_w, lse,
                prep_mask.mask_buf, prep_mask.seg_ids, prep_mask.seg_rules,
                (q_len, kv_len, heads, 0), m.strides, m.pizero_cfg, float(scale),
                threads = (ceil_div(q_len, kernels.fwd.block_outer) * kernels.fwd.threads, heads, batch_size),
                group_size = (kernels.fwd.threads, 1, 1)
            )

        ctx.save_for_backward(
            q_w, k_w, v_w, out_w, lse,
            prep_mask.mask_buf, prep_mask.seg_ids, prep_mask.seg_rules,
            prep_gmq.buf_a, prep_gmq.buf_b, prep_gmk.buf_a, prep_gmk.buf_b, prep_gmv.buf_a, prep_gmv.buf_b
        )
        ctx.orig_dtype = orig_dtype
        ctx.fwd_spec = fwd_spec
        ctx.mask_meta = m
        ctx.gm_metas = (prep_gmq.meta, prep_gmk.meta, prep_gmv.meta)
        ctx.scale = float(scale)
        return out_w.to(orig_dtype)

    @staticmethod
    def backward(ctx, do):
        (
            q_w, k_w, v_w, out_w, lse,
            mask_buf, seg_ids, seg_rules,
            gmq_a, gmq_b, gmk_a, gmk_b, gmv_a, gmv_b
        ) = ctx.saved_tensors

        needs_dq, needs_dk, needs_dv = ctx.needs_input_grad[:3]
        if not (needs_dq or needs_dk or needs_dv):
            return None, None, None, None, None, None, None, None

        batch_size, heads, q_len, _ = q_w.shape
        _, _, kv_len, _ = k_w.shape

        if q_len == 0 or kv_len == 0:
            dq = torch.zeros_like(q_w, dtype = ctx.orig_dtype) if needs_dq else None
            dk = torch.zeros_like(k_w, dtype = ctx.orig_dtype) if needs_dk else None
            dv = torch.zeros_like(v_w, dtype = ctx.orig_dtype) if needs_dv else None
            return dq, dk, dv, None, None, None, None, None

        do_w = ensure_aligned(do.to(ctx.fwd_spec.dtype))
        m = ctx.mask_meta
        gmq, gmk, gmv = ctx.gm_metas

        kernels = _compile_bwd_kernels(BwdMPSSpec(ctx.fwd_spec, gmq.mode, gmk.mode, gmv.mode))
        dims_cfg = (q_len, kv_len, heads, 0)
        scale = ctx.scale

        # delta[b, h, i] = sum_d(out * do) in fp32

        delta_vec = None
        if needs_dq or needs_dk or (needs_dv and not kernels.split_dkv):
            delta_vec = torch.empty((batch_size, heads, q_len), dtype = torch.float32, device = q_w.device)
            kernels.lib.attn_bwd_delta(
                out_w, do_w, delta_vec, (q_len, heads, 0, 0),
                threads = (q_len * 32, heads, batch_size),
                group_size = (32, 1, 1)
            )

        # dQ (atomic-free)

        dq = None
        if needs_dq:
            dq_w = torch.empty_like(q_w)
            kernels.lib.attn_bwd_dq(
                q_w, k_w, v_w, do_w, lse, delta_vec, dq_w,
                mask_buf, seg_ids, seg_rules, gmq_a, gmq_b,
                dims_cfg, m.strides, m.pizero_cfg, gmq.strides_a, gmq.strides_b, scale,
                threads = (ceil_div(q_len, kernels.dq.block_outer) * kernels.dq.threads, heads, batch_size),
                group_size = (kernels.dq.threads, 1, 1)
            )
            dq = dq_w.to(ctx.orig_dtype)

        # dK and dV (atomic-free)

        dk = dv = None
        if needs_dk or needs_dv:
            kv_launch = dict(
                threads = (ceil_div(kv_len, kernels.dkv.block_outer) * kernels.dkv.threads, heads, batch_size),
                group_size = (kernels.dkv.threads, 1, 1)
            )

            if not kernels.split_dkv:
                dk_w, dv_w = torch.empty_like(k_w), torch.empty_like(v_w)
                kernels.lib.attn_bwd_dkv(
                    q_w, k_w, v_w, do_w, lse, delta_vec, dk_w, dv_w,
                    mask_buf, seg_ids, seg_rules, gmk_a, gmk_b, gmv_a, gmv_b,
                    dims_cfg, m.strides, m.pizero_cfg,
                    gmk.strides_a, gmk.strides_b, gmv.strides_a, gmv.strides_b, scale,
                    **kv_launch
                )
                dk = dk_w.to(ctx.orig_dtype) if needs_dk else None
                dv = dv_w.to(ctx.orig_dtype) if needs_dv else None
            else:
                if needs_dv:
                    dv_w = torch.empty_like(v_w)
                    kernels.lib.attn_bwd_dv(
                        q_w, k_w, do_w, lse, dv_w,
                        mask_buf, seg_ids, seg_rules, gmv_a, gmv_b,
                        dims_cfg, m.strides, m.pizero_cfg, gmv.strides_a, gmv.strides_b, scale,
                        **kv_launch
                    )
                    dv = dv_w.to(ctx.orig_dtype)

                if needs_dk:
                    dk_w = torch.empty_like(k_w)
                    kernels.lib.attn_bwd_dk(
                        q_w, k_w, v_w, do_w, lse, delta_vec, dk_w,
                        mask_buf, seg_ids, seg_rules, gmk_a, gmk_b,
                        dims_cfg, m.strides, m.pizero_cfg, gmk.strides_a, gmk.strides_b, scale,
                        **kv_launch
                    )
                    dk = dk_w.to(ctx.orig_dtype)

        return dq, dk, dv, None, None, None, None, None

def mps_flash_attn_with_grad_mask(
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
    assert is_mps_attend_available(), 'MPS with torch.mps.compile_shader is required for mps_flash_attn_with_grad_mask'
    assert can_use_mps_attend(q, k, v, mask, grad_mask_q, grad_mask_k, grad_mask_v), 'mps flash attention does not support this configuration'

    _, _, _, dim = q.shape
    scale = default(scale, dim ** -0.5)
    return _MPSFlashAttentionWithGradMask.apply(q, k, v, mask, grad_mask_q, grad_mask_k, grad_mask_v, scale)
