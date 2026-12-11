"""SGLang wrappers over the vendored gfx950 ``tlx.ops`` collectives.

* ``all_reduce``: the one-stage all-reduce of ``tlx_allreduce`` on bf16 messages, reading the caller's tensor in
  place (no copy into the registered input). ``AllReduceState`` holds the peer-mapped buffers; the communicator in
  ``srt/distributed/device_communicators/tlx_all_reduce.py`` owns it and decides which messages come here.
* ``all_gather``, ``reduce_scatter``, ``all_to_all``: the pull-based collectives of ``tlx_collectives_*``, which read
  every peer's copy of ``x`` from a symmetric ``Workspace`` (``make_workspace``); ``x`` must be a view of that
  workspace's input (``Workspace.offset(x)`` is not None). ``srt/rocm_muse_spark/sequence_parallel.py`` owns the
  workspace.
* ``all_gather_columns``: an all-gather along the last dimension on the same workspace and barriers
  (``tlx_all_gather_columns``), each peer's ``[rows, C]`` pulled into its column block of ``[rows, world * C]``.
* ``push_all_gather``: an all-gather that pushes each rank's block into every rank's uncached receive slots and copies
  them out (``tlx_push_all_gather``), on its own workspace (``make_push_all_gather_workspace``); faster than the pull
  from 4 MB per rank.

* ``mm_all_reduce_norm_residual_norm``: a row-parallel projection (this rank's ``x [T, K]`` against its ``[H, K]`` weight
  columns), its all-reduce and the residual-stream boundary of ``layernorm.tlx.norm_residual_norm`` in one persistent
  launch (``tlx_mm_all_reduce_norm_residual_norm``), bit-identical to that three-launch chain. It needs every CU
  (one CTA per 32 output columns, all resident) and its own workspace (``make_mm_all_reduce_norm_residual_norm_workspace``).

All of them are collective over the group: every rank calls them with the same shapes, in the same order.
Gfx950 only: the all-reduce caller gates the architecture, and ``collectives_supported`` checks the collectives'.
"""

import torch

ALL_REDUCE_WORLD_SIZES = (2, 4, 8)


def collectives_supported(device: torch.device) -> bool:
    """Whether ``all_gather`` / ``reduce_scatter`` / ``all_to_all`` run correctly here: gfx950, TLX present, and a
    Triton that keeps their barriers' volatile spin loops (uTLX 3.9.0.post8 or later, or fbtriton). Identical on
    every rank of one installation, so ranks agree without communicating."""
    from sglang.kernels.jit.utils.tlx_runtime import (
        tlx_missing,
        volatile_spin_loops_kept,
    )

    if "gfx950" not in torch.cuda.get_device_properties(device).gcnArchName:
        return False
    try:
        return volatile_spin_loops_kept()
    except ImportError as e:
        if not tlx_missing(e):
            raise
        return False


def make_all_reduce_state(group, max_bytes: int):
    """Peer-mapped staging buffers for ``all_reduce`` of up to ``max_bytes`` per call. Collective over ``group``."""
    from sglang.kernels.ops.communication.tlx_allreduce import CustomAllReduce

    return CustomAllReduce(group, max_bytes=max_bytes)


def all_reduce_supported(x: torch.Tensor, max_bytes: int) -> bool:
    """Whether ``all_reduce`` takes ``x``: contiguous bf16, a multiple of 8 elements, 1 to ``max_bytes`` bytes."""
    n = x.numel()
    return (
        x.dtype == torch.bfloat16
        and x.is_contiguous()
        and n % 8 == 0
        and 0 < n * 2 <= max_bytes
    )


def all_reduce(state, x: torch.Tensor) -> torch.Tensor:
    """The sum of ``x`` over the ranks of ``state``'s group, into a new tensor (fp32 sum in rank order, so every
    rank's result is bitwise equal)."""
    out = torch.empty_like(x)
    state.one_stage(x.numel(), out.view(-1), inp=x.view(-1))
    return out


def make_workspace(max_numel: int, group):
    """The symmetric workspace of the pulled collectives, ``max_numel`` bf16 elements of input per rank. Collective
    over ``group``; allocate it at load time, never inside a forward or a graph capture."""
    from sglang.kernels.ops.communication.tlx_collectives_all_reduce import Workspace

    return Workspace(max_numel, group)


def all_gather(x: torch.Tensor, workspace, out: torch.Tensor) -> None:
    """``out [world * rows, ...]`` = every rank's ``x [rows, ...]`` in rank order."""
    from sglang.kernels.ops.communication.tlx_collectives_all_gather import (
        all_gather as _all_gather,
    )

    _all_gather(x, workspace, out)


def reduce_scatter(x: torch.Tensor, workspace, out: torch.Tensor) -> None:
    """``out`` = this rank's ``1 / world`` slice of the sum of every rank's bf16 ``x``."""
    from sglang.kernels.ops.communication.tlx_collectives_reduce_scatter import (
        reduce_scatter as _reduce_scatter,
    )

    _reduce_scatter(x, workspace, out)


def all_gather_columns_supported(x: torch.Tensor, workspace, out: torch.Tensor) -> bool:
    """Whether ``all_gather_columns`` takes ``x [rows, C]`` (a 16-byte-aligned view of ``workspace``'s input, rows of
    whole 16-byte vectors) into ``out [rows, world * C]``."""
    from sglang.kernels.ops.communication.tlx_all_gather_columns import (
        all_gather_columns_supported as _supported,
    )

    return _supported(x, workspace, out)


def all_gather_columns(x: torch.Tensor, workspace, out: torch.Tensor) -> None:
    """``out[:, p * C:(p + 1) * C]`` = rank ``p``'s ``x [rows, C]``: the all-gather along the last dimension, pulled
    straight into the column blocks (no rank-major buffer and permute copy)."""
    from sglang.kernels.ops.communication.tlx_all_gather_columns import (
        all_gather_columns as _all_gather_columns,
    )

    _all_gather_columns(x, workspace, out)


def make_push_all_gather_workspace(slot_bytes: int, group):
    """Uncached peer-mapped receive slots of ``push_all_gather``, ``slot_bytes`` per rank and launch. Collective over
    ``group``; at load time only."""
    from sglang.kernels.ops.communication.tlx_push_all_gather import (
        PushGatherWorkspace,
    )

    return PushGatherWorkspace(slot_bytes, group)


def push_all_gather_supported(x: torch.Tensor, workspace, out: torch.Tensor) -> bool:
    """Whether ``push_all_gather`` takes ``x`` into ``out``: both contiguous and 16-byte aligned, ``x`` whole 16-byte
    vectors, ``out`` world times its bytes."""
    from sglang.kernels.ops.communication.tlx_push_all_gather import (
        push_all_gather_supported as _supported,
    )

    return _supported(x, workspace, out)


def push_all_gather(x: torch.Tensor, workspace, out: torch.Tensor) -> None:
    """``out`` = every rank's ``x`` in rank order, pushed into the peers' receive slots (``x`` can live anywhere)."""
    from sglang.kernels.ops.communication.tlx_push_all_gather import (
        push_all_gather as _push_all_gather,
    )

    _push_all_gather(x, workspace, out)


def all_to_all(x: torch.Tensor, workspace, out: torch.Tensor) -> None:
    """``out[r]`` = rank ``r``'s ``x[rank]``, for ``x`` and ``out`` of shape ``[world, ...]``."""
    from sglang.kernels.ops.communication.tlx_collectives_all_to_all import (
        all_to_all as _all_to_all,
    )

    _all_to_all(x, workspace, out)


def mm_all_reduce_norm_residual_norm_supported(
    rows: int, hidden: int, k: int, world: int
) -> bool:
    """The fused projection + all-reduce + boundary's tested envelope: 1-64 rows, world 2/4/8, (H, K) in (4096, 512),
    (4096, 1024), (8192, 1024)."""
    from sglang.kernels.ops.communication.tlx_mm_all_reduce_norm_residual_norm import (
        mm_all_reduce_norm_residual_norm_accepts,
    )

    return mm_all_reduce_norm_residual_norm_accepts(rows, hidden, k, world)


def make_mm_all_reduce_norm_residual_norm_workspace(hidden: int, group):
    """Uncached peer-mapped receive buffers of ``mm_all_reduce_norm_residual_norm`` for ``hidden``-wide rows. Collective
    over ``group``; create it at load time, never inside a forward or a graph capture."""
    from sglang.kernels.ops.communication.tlx_mm_all_reduce_norm_residual_norm import (
        Workspace,
    )

    return Workspace(hidden, group)


def mm_all_reduce_norm_residual_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    stream: torch.Tensor,
    workspace,
    *,
    post_weight: torch.Tensor | None,
    post_norm_input_scale: bool,
    pre_weight: torch.Tensor | None,
    alpha: torch.Tensor | None,
    beta: torch.Tensor | None,
    post_eps: float,
    pre_eps: float,
    pre_norm_bf16: bool,
    fp8_out: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """``(out, new_stream, out_fp8, out_scale)`` on every rank: ``norm_residual_norm(stream, all_reduce(x @ weight.T),
    ...)`` in one launch, with ``fp8_out`` also the output's per-row E4M3 copy and FP32 scales (max |row| / 448).
    ``x`` [T, K] BF16 (this rank's input columns), ``weight`` [H, K] BF16, ``stream`` [T, H] FP32."""
    from sglang.kernels.ops.communication.tlx_mm_all_reduce_norm_residual_norm import (
        mm_all_reduce_norm_residual_norm as _fused,
    )

    return _fused(
        x,
        weight,
        stream,
        workspace,
        post_weight=post_weight,
        post_norm_input_scale=post_norm_input_scale,
        pre_weight=pre_weight,
        alpha=alpha,
        beta=beta,
        post_eps=post_eps,
        pre_eps=pre_eps,
        pre_norm_bf16=pre_norm_bf16,
        fp8_out=fp8_out,
    )
