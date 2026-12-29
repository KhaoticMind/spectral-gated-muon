"""Unit tests verifying bit-exact parity with native `torch.optim.Muon` and M2 invariants."""

from __future__ import annotations

import pytest
import torch

from spectral_muon import EchoMuon, SpectralGatedMuon, cosine_gate_schedule, newton_schulz_gated


@pytest.mark.parametrize("shape", [(64, 128), (384, 1024), (256, 64)])
def test_bit_exact_parity_with_torch_muon(shape: tuple[int, int]) -> None:
    """At gate_beta=0.0, SpectralGatedMuon must match torch.optim.Muon to 0.00e+00."""
    torch.manual_seed(42)
    w_ref = torch.nn.Parameter(torch.randn(shape, dtype=torch.bfloat16))
    w_test = torch.nn.Parameter(w_ref.detach().clone())

    opt_ref = torch.optim.Muon(
        [w_ref],
        lr=6e-3,
        weight_decay=0.1,
        momentum=0.95,
        nesterov=True,
        adjust_lr_fn="match_rms_adamw",
    )
    opt_test = SpectralGatedMuon(
        [w_test],
        lr=6e-3,
        weight_decay=0.1,
        momentum=0.95,
        nesterov=True,
        gate_beta=0.0,
    )

    for step in range(5):
        g = torch.randn(shape, dtype=torch.bfloat16)
        w_ref.grad = g.clone()
        w_test.grad = g.clone()
        opt_ref.step()
        opt_test.step()
        rel_diff = (w_ref - w_test).float().norm() / w_ref.float().norm()
        assert rel_diff.item() == 0.0, f"Step {step} parity drift: {rel_diff.item():.3e}"


def test_norm_matched_m2_exact_frobenius_norm() -> None:
    """M2 control must preserve exact Muon direction while matching gated Frobenius norm."""
    torch.manual_seed(7)
    g = torch.randn(64, 128, dtype=torch.float32)

    w_muon = torch.nn.Parameter(torch.zeros_like(g))
    w_gate = torch.nn.Parameter(torch.zeros_like(g))
    w_m2 = torch.nn.Parameter(torch.zeros_like(g))

    o_muon = SpectralGatedMuon([w_muon], lr=1e-2, weight_decay=0.0, gate_beta=0.0)
    o_gate = SpectralGatedMuon([w_gate], lr=1e-2, weight_decay=0.0, gate_beta=1.0)
    o_m2 = SpectralGatedMuon([w_m2], lr=1e-2, weight_decay=0.0, gate_beta=1.0, norm_matched=True)

    for w, opt in ((w_muon, o_muon), (w_gate, o_gate), (w_m2, o_m2)):
        w.grad = g.clone()
        opt.step()

    # M2 step must match gated step norm while remaining collinear with pure Muon
    assert torch.isclose(w_m2.norm(), w_gate.norm(), rtol=1e-3)
    cos_sim = torch.nn.functional.cosine_similarity(
        w_m2.flatten(), w_muon.flatten(), dim=0
    ).item()
    assert cos_sim > 0.9999
    assert not torch.isclose(w_gate.norm(), w_muon.norm(), rtol=1e-2)


def test_spectral_filter_attenuates_tail_singular_values() -> None:
    """On a spiked matrix, gate_beta=1.0 suppresses small singular values more strongly for p=2."""
    torch.manual_seed(0)
    u, _ = torch.linalg.qr(torch.randn(64, 64))
    v, _ = torch.linalg.qr(torch.randn(128, 64))
    s = torch.cat([torch.full((5,), 5.0), torch.full((15,), 1.0), torch.full((44,), 0.2)])
    mat = u @ torch.diag(s) @ v.T

    s_muon = torch.linalg.svdvals(newton_schulz_gated(mat, gate_beta=0.0).float())
    s_p1 = torch.linalg.svdvals(newton_schulz_gated(mat, gate_beta=1.0, gate_power=1).float())
    s_p2 = torch.linalg.svdvals(newton_schulz_gated(mat, gate_beta=1.0, gate_power=2).float())

    tail_muon = s_muon[20:].mean().item()
    tail_p1 = s_p1[20:].mean().item()
    tail_p2 = s_p2[20:].mean().item()
    assert tail_p2 < tail_p1 < tail_muon


def test_echomuon_runs_and_cosine_schedule() -> None:
    torch.manual_seed(123)
    w = torch.nn.Parameter(torch.randn(32, 64))
    opt = EchoMuon([w], lr=2e-3, gate_every=2, gate_lambda=1.0)
    for _ in range(4):
        w.grad = torch.randn_like(w)
        opt.step()
    assert torch.isfinite(w).all()
    assert cosine_gate_schedule(0, 100, 10, 1.0) == 0.0
    assert cosine_gate_schedule(55, 100, 10, 1.0) == pytest.approx(0.5, abs=1e-6)
    assert cosine_gate_schedule(100, 100, 10, 1.0) == pytest.approx(1.0, abs=1e-6)
