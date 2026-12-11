"""Prefill-width FP8 dense GEMMs on gfx950 (Muse Spark attention QKV / O projections, MoE pooler / unpooler).

Above the row counts ``fp8w_small_m_gemm`` serves, the GEMM is aiter's CK a8w8 row-wise kernel: FP8 e4m3
activation rows with one FP32 scale each, the FP8 weight copy ``quantize_weight`` makes at load (one FP32 scale per
output channel), BF16 output. The activation's per-row quantization is fused into the boundary kernel that produces
it where one exists (``fused_norm_residual`` with ``fp8_out``) and otherwise is ``quantize_rows_fp8`` here, one
Triton pass over the BF16 rows (5.9-6.9 TB/s; aiter's ``pertoken_quant`` reads these widths at 0.3 TB/s and would
cost more than the GEMM saves). Measured cold on MI355X at a 32K-token TP4 extend's shard width of 8192 rows,
quant + GEMM vs BF16 hipBLASLt (bench_prefill_fp8_dense.py): gathered Ulysses QKV [18432, 8192] 1649 -> 1259 us,
Ulysses O [8192, 8192] 734 -> 468, pooler [4096, 8192] 362 -> 315, unpooler [8192, 4096] 367 -> 319; per-rank QKV
[4608, 8192] 550 -> 394 and O [8192, 2048] 207 -> 176 at the same rows. aiter has no tuned a8w8 config for any
of these shapes (its default CK config runs at 1.7-2.6 PF/s).
"""

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs

F8 = torch.float8_e4m3fn
# Rows from which the CK GEMM (+ the row quantization) beats hipBLASLt, measured cold on MI355X
# (bench_prefill_fp8_dense.py): the per-rank TP4 / TP8 shapes only from 2048 rows (aiter's default a8w8 config is
# slower than BF16 at 129..1024 rows, +5..+90 %, -4..-18 % from 4096); the gathered Ulysses QKV / O [18432, 8192] /
# [8192, 8192] from any SP shard width (-3..-38 % at 256..2048 rows, -24..-39 % above).
MIN_ROWS = 2048
_MIN_ROWS = {(18432, 8192): 129, (8192, 8192): 129}
# K -> (rows per program, warps) for the row quantization; tuned on MI355X at 32768 rows (bench_prefill_fp8_dense.py
# --tune-quant): 29 / 68 / 135 us for K 2048 / 4096 / 8192, 5.9-6.9 TB/s.
_ROW_QUANT_CONFIGS = {2048: (1, 2), 4096: (1, 2), 8192: (1, 4)}
_gemm_a8w8_ck = None
_USE_TLX = envs.SGLANG_USE_TLX_FP8_PREFILL_GEMM.get()
# Rows from which tlx.ops.mm_fp8's own route beats CK, MI355X under uTLX (tlx_ports/ck/test_mm_fp8.py, CUDA-graph
# timed): at the 2048-row TP8 shards 0.62-0.86x of CK on QKV / O / pooler / unpooler.
TLX_MIN_ROWS = 1024
# Below TLX_MIN_ROWS, per (N, K): (last row count, simple-kernel tile (block_m, block_n, block_k, warps, stages) or
# None for the kernel's own route). Only the gathered Ulysses QKV / O weights reach the FP8 GEMM below 2048 rows
# (_MIN_ROWS), e.g. the last prefill chunk's tail. CUDA-graph timed against CK on MI355X at 129..1023 rows
# (tlx_ports/ck/sweep_all.py, then through this dispatch at 44 row counts): 0.65-0.99x of CK on QKV, 0.73-0.98x
# on O, 0.87x summed.
_TLX_SMALL_M = {
    (18432, 8192): (
        (192, (64, 256, 128, 8, 3)),
        (511, (128, 128, 128, 4, 2)),
        (512, None),
        (767, (128, 128, 128, 4, 2)),
        (1023, None),
    ),
    (8192, 8192): (
        (255, (64, 64, 256, 8, 2)),
        (383, (128, 64, 128, 8, 3)),
        (575, (128, 128, 128, 8, 3)),
        (767, None),
        (1023, (128, 256, 128, 8, 3)),
    ),
    # The MoE pooler [4096, 8192] and unpooler [8192, 4096] (FP8 below 2048 rows only when opted in, see min_rows): vs
    # hipBLASLt BF16 at 128..2047 rows 0.37-0.66x and 0.41-0.79x (tlx_ports/ck/sweep_pool.py), so their tables run
    # to 2047 rows, past TLX_MIN_ROWS (the own route is slower there: 94.5 vs 63.2 us at 2047 rows for the pooler).
    (4096, 8192): (
        (255, None),
        (511, (128, 64, 128, 8, 3)),
        (767, (64, 64, 128, 4, 3)),
        (1535, (128, 128, 128, 4, 2)),
        (2047, (128, 256, 128, 8, 3)),
    ),
    (8192, 4096): (
        (255, (64, 64, 256, 8, 3)),
        (383, (64, 128, 128, 4, 3)),
        (511, (128, 128, 128, 8, 3)),
        (2047, (128, 128, 128, 4, 2)),
    ),
}
# Under SGLANG_USE_TLX_FP8_PREFILL_POOLER_SMALL_M (opt-in, with SGLANG_USE_TLX_FP8_PREFILL_GEMM) the pooler / unpooler
# take their FP8 copies from this many rows, as QKV / O do, instead of from MIN_ROWS (where CK started to beat BF16).
# It changes those prefills' numerics: BF16 -> FP8 for prompts over 128 rows per rank (12 of 24 seeded greedy outputs
# diverge after a common prefix); the default keeps BF16 hipBLASLt below MIN_ROWS.
_TLX_MIN_ROWS_SMALL_M = 129
_TLX_POOLER_SMALL_M = envs.SGLANG_USE_TLX_FP8_PREFILL_POOLER_SMALL_M.get()


@triton.jit
def _quantize_rows_kernel(
    X,
    XQ,
    XS,
    M,
    stride_w,
    K: tl.constexpr,
    HW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_K)
    mask = (rows[:, None] < M) & (cols[None, :] < K)
    # Row r is K // HW pieces of HW contiguous columns, piece w at X + w * stride_w + r * HW (HW = K: row-major).
    src = (
        X
        + rows.to(tl.int64)[:, None] * HW
        + (cols // HW).to(tl.int64)[None, :] * stride_w
        + (cols % HW)[None, :]
    )
    x = tl.load(src, mask=mask, other=0.0).to(tl.float32)
    # 448 = e4m3 max; the floor keeps an all-zero row at zeros instead of NaN (same as the boundary kernel).
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-20)
    f8_max = tl.full(amax.shape, 448.0, tl.float32)
    # Correctly rounded per-row divisions (Triton's `/` is an approximate reciprocal on AMD), then one exact
    # multiply per element: bit-identical to torch's ``x * (448 / amax)`` and ``amax / 448``.
    scale = tl.div_rn(amax, f8_max)
    inv = tl.div_rn(f8_max, amax)
    xq = (x * inv[:, None]).to(tl.float8e4nv)
    tl.store(XQ + rows.to(tl.int64)[:, None] * K + cols[None, :], xq, mask=mask)
    tl.store(XS + rows, scale, mask=rows < M)


def _quantize(x: torch.Tensor, m: int, k: int, hw: int, stride_w: int):
    xq = torch.empty((m, k), device=x.device, dtype=F8)
    xs = torch.empty((m,), device=x.device, dtype=torch.float32)
    if m == 0:
        return xq, xs
    block_m, warps = _ROW_QUANT_CONFIGS.get(k, (1, 4))
    _quantize_rows_kernel[(triton.cdiv(m, block_m),)](
        x,
        xq,
        xs,
        m,
        stride_w,
        k,
        hw,
        block_m,
        triton.next_power_of_2(k),
        num_warps=warps,
    )
    return xq, xs


def quantize_rows_fp8(x: torch.Tensor):
    """Per-row FP8 e4m3 copy of the BF16 rows ``x [M, K]`` and their FP32 scales [M]: ``xs = amax / 448`` and
    ``xq = fp8(x * (448 / amax))`` per row, so ``xq * xs[:, None] ~= x``."""
    assert x.dim() == 2 and x.dtype == torch.bfloat16
    x = x.contiguous()
    return _quantize(x, x.shape[0], x.shape[1], x.shape[1], 0)


def quantize_head_rows_fp8(x: torch.Tensor):
    """``quantize_rows_fp8(x.transpose(0, 1).reshape(M, W * HW))`` of ``x [W, M, HW]`` read in place: the Ulysses
    all-to-all output, this rank's token rows with the head blocks outermost."""
    assert x.dim() == 3 and x.dtype == torch.bfloat16
    x = x.contiguous()
    w, m, hw = x.shape
    return _quantize(x, m, w * hw, hw, m * hw)


def min_rows(n: int, k: int) -> int:
    """Rows from which an [N, K] weight's GEMM runs on the FP8 copy."""
    rows = _MIN_ROWS.get((n, k), MIN_ROWS)
    if _USE_TLX and _TLX_POOLER_SMALL_M and (n, k) in _TLX_SMALL_M:
        rows = min(rows, _TLX_MIN_ROWS_SMALL_M)
    return rows


def fp8_prefill_gemm_applies(x: torch.Tensor, fp8_weight) -> bool:
    """Whether ``fp8_prefill_gemm`` serves these operands: an activation (BF16 rows, or their FP8 copy) at or above
    the weight's ``min_rows`` against ``quantize_weight(W)``. The K / N multiples are what the CK row-wise kernels
    were checked with."""
    if fp8_weight is None or x.dim() != 2:
        return False
    n, k = fp8_weight[0].shape
    return (
        x.shape[0] >= min_rows(n, k)
        and x.dtype in (torch.bfloat16, F8)
        and x.shape[1] == k
        and k % 64 == 0
        and n % 64 == 0
    )


def _gemm():
    global _gemm_a8w8_ck
    if _gemm_a8w8_ck is None:
        from aiter import gemm_a8w8_CK

        _gemm_a8w8_ck = gemm_a8w8_CK
    return _gemm_a8w8_ck


def fp8_prefill_gemm(
    xq: torch.Tensor, xs: torch.Tensor, fp8_weight, out: torch.Tensor | None = None
) -> torch.Tensor:
    """``(xq * xs[:, None]) @ (wq * ws[:, None]).T`` in BF16 through aiter's CK a8w8 GEMM, or under
    ``SGLANG_USE_TLX_FP8_PREFILL_GEMM`` the vendored ``tlx.ops.mm_fp8`` (same contract) when it takes the operands;
    CK takes the activation scales as [M, 1] and the channel scales as [N, 1], both FP32. ``out``: a BF16 [M, N]
    destination with unit column stride (a row block of a preallocated output)."""
    wq, ws = fp8_weight
    if (tlx := _tlx_route(xq, wq)) is not None:
        from sglang.kernels.ops.gemm.tlx import mm_fp8

        return mm_fp8(xq, xs, wq, ws, out, config=tlx[1])
    if out is not None:
        from aiter import gemm_a8w8_ck

        # aiter has no tuned config for these shapes, so no split-K: the CK call writes ``out`` in place.
        gemm_a8w8_ck(xq, wq, xs.view(-1, 1), ws.view(-1, 1), out, None, 0)
        return out
    return _gemm()(
        xq, wq, xs.view(-1, 1), ws.view(-1, 1), bias=None, dtype=torch.bfloat16
    )


def _tlx_route(xq: torch.Tensor, wq: torch.Tensor):
    """``(True, tile or None)`` when ``SGLANG_USE_TLX_FP8_PREFILL_GEMM`` sends these operands to tlx.ops.mm_fp8 (its
    own route from TLX_MIN_ROWS, else a measured _TLX_SMALL_M tile), else None (CK)."""
    if not _USE_TLX:
        return None
    from sglang.kernels.ops.gemm.tlx import mm_fp8_supported

    if not mm_fp8_supported(xq, wq):
        return None
    m = xq.shape[0]
    table = _TLX_SMALL_M.get(tuple(wq.shape))
    if table is None or m > table[-1][0]:
        return (True, None) if m >= TLX_MIN_ROWS else None
    tile = next(t for last, t in table if m <= last)
    if tile is None:
        return True, None
    from sglang.kernels.ops.gemm.tlx_mm_fp8 import Config

    return True, Config(*tile, 1)
