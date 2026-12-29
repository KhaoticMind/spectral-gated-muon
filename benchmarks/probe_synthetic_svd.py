"""Synthetic spiked-matrix probe illustrating polynomial spectral gating before Newton-Schulz.

Constructs a 64x128 matrix with 5 strong signal directions (sigma=5.0), 15 subtle
signal directions (sigma=1.0), and 44 isotropic noise directions (sigma=0.2), then
reports the singular-value transfer of Muon (beta=0) vs. Spectral-Gated Muon (p=1,2).
"""

from __future__ import annotations

import torch

from spectral_muon import newton_schulz_gated


def main() -> None:
    torch.manual_seed(42)
    u, _ = torch.linalg.qr(torch.randn(64, 64))
    v, _ = torch.linalg.qr(torch.randn(128, 64))
    sigma = torch.cat(
        [
            torch.full((5,), 5.0),
            torch.full((15,), 1.0),
            torch.full((44,), 0.2),
        ]
    )
    mat = u @ torch.diag(sigma) @ v.T

    configs = [
        ("Muon (beta=0.0)", 0.0, 1),
        ("Gate p=1, beta=0.5 (s^3)", 0.5, 1),
        ("Gate p=1, beta=1.0 (s^3)", 1.0, 1),
        ("Gate p=2, beta=1.0 (s^5)", 1.0, 2),
    ]
    header = (
        f"{'Operator':28s} | {'Top 5':>7s} | {'Mid 15':>7s} "
        f"| {'Tail 44':>7s} | {'Frob Norm':>9s} | {'Eff Rank':>8s}"
    )
    print(header)
    print("-" * 80)
    for label, beta, power in configs:
        out = newton_schulz_gated(mat, gate_beta=beta, gate_power=power).float()
        sv = torch.linalg.svdvals(out)
        p = (sv / sv.sum()).clamp(min=1e-12)
        eff_rank = float(torch.exp(-(p * p.log()).sum()).item())
        print(
            f"{label:28s} | {sv[:5].mean().item():7.3f} | {sv[5:20].mean().item():7.3f} "
            f"| {sv[20:].mean().item():7.3f} | {out.norm().item():9.3f} | {eff_rank:8.2f}"
        )


if __name__ == "__main__":
    main()
