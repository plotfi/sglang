"""A speculative draft's per-row sampling parameters read from the sampling table by request slot, in one Triton launch
(the gather, clamp, greedy override and greedy mask that ``dspark_draft.resolve_greedy_rows_by_slot`` /
``resolve_draft_params_by_slot`` otherwise issue as ~7 ATen launches inside the draft graph). Bitwise equal to them:
``temperature = 1.0 if force_greedy else max(table_temperature, 1e-5)``, ``greedy = force_greedy or top_k <= 1``,
``step_temperature = 0 if greedy else temperature``."""

import torch
import triton
import triton.language as tl


@triton.jit
def _draft_params_kernel(
    TEMP_BITS,
    TOP_K,
    SLOTS,
    FORCE,
    TEMP_OUT,
    GREEDY_OUT,
    STEP_OUT,
    n,
    HAS_STEP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    slot = tl.load(SLOTS + i, mask=mask, other=0).to(tl.int64)
    force = tl.load(FORCE).to(tl.int1)
    t = tl.load(TEMP_BITS + slot, mask=mask, other=0).to(tl.float32, bitcast=True)
    t = tl.where(force, 1.0, tl.maximum(t, 1e-5))
    greedy = (tl.load(TOP_K + slot, mask=mask, other=1) <= 1) | force
    tl.store(TEMP_OUT + i, t, mask=mask)
    tl.store(GREEDY_OUT + i, greedy, mask=mask)
    if HAS_STEP:
        tl.store(STEP_OUT + i, tl.where(greedy, 0.0, t), mask=mask)


def resolve_draft_params(
    temperature_bits: torch.Tensor,
    top_ks: torch.Tensor,
    slots: torch.Tensor,
    force_greedy: torch.Tensor,
    temperatures: torch.Tensor,
    greedy_mask: torch.Tensor,
    step_temperatures: torch.Tensor | None = None,
) -> None:
    """Fills ``temperatures`` (fp32), ``greedy_mask`` (bool) and optionally ``step_temperatures`` (fp32) for ``slots``
    from the table rows ``temperature_bits`` (int32 holding fp32 bits) and ``top_ks`` (int32); ``force_greedy`` is a
    [1] bool. Capturable (no host reads)."""
    n = slots.shape[0]
    if n == 0:
        return
    BLOCK = 256
    _draft_params_kernel[(triton.cdiv(n, BLOCK),)](
        temperature_bits,
        top_ks,
        slots,
        force_greedy,
        temperatures,
        greedy_mask,
        temperatures if step_temperatures is None else step_temperatures,
        n,
        HAS_STEP=step_temperatures is not None,
        BLOCK=BLOCK,
        num_warps=1,
    )
