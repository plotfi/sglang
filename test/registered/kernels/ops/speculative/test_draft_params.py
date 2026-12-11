"""Triton draft parameters (speculative.resolve_draft_params) against the ATen sequence they replace in
dspark_draft.resolve_greedy_rows_by_slot / resolve_draft_params_by_slot, bit for bit: clamped temperatures (including
values below the 1e-5 floor and negative zero), top_k <= 1 rows, and the all-greedy override."""

import pytest
import torch

from sglang.kernels.ops.speculative.draft_params import resolve_draft_params
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")


@pytest.mark.parametrize("n", [0, 1, 48, 300])
@pytest.mark.parametrize("force", [False, True])
def test_matches_aten(n, force):
    g = torch.Generator(device="cuda").manual_seed(n + int(force))
    rows = 512
    temps = torch.rand(rows, device="cuda", generator=g) * 2
    temps[:8] = torch.tensor([0.0, -0.0, 1e-7, 1e-5, 2e-5, 1.0, 0.5, 3.0], device="cuda")
    top_ks = torch.randint(0, 5, (rows,), device="cuda", generator=g, dtype=torch.int32)
    slots = torch.randint(0, rows, (n,), device="cuda", generator=g)
    flag = torch.tensor([force], device="cuda")
    t, gm, st = (
        torch.empty(n, device="cuda"),
        torch.empty(n, device="cuda", dtype=torch.bool),
        torch.empty(n, device="cuda"),
    )
    resolve_draft_params(temps.view(torch.int32), top_ks, slots, flag, t, gm, st)
    ref_t = torch.clamp(temps[slots], min=1e-5).masked_fill_(flag, 1.0)
    ref_g = torch.le(top_ks[slots], 1).logical_or_(flag)
    ref_s = torch.where(ref_g, torch.zeros((), device="cuda"), ref_t)
    assert torch.equal(t.view(torch.int32), ref_t.view(torch.int32))
    assert torch.equal(gm, ref_g)
    assert torch.equal(st.view(torch.int32), ref_s.view(torch.int32))
