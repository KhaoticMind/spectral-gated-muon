"""Spectral-Gated Muon, Norm-Matched Control (M2), and EchoMuon reference implementations.

All Muon-family update equations are aligned line-by-line with PyTorch's native
`torch.optim._muon` (using `buf.lerp_(g, 1 - mu)`, `g.lerp(buf, mu)`, `torch.addmm`,
and `norm().clamp(min=eps)`), achieving bit-exact (`0.00e+00`) parity at `gate_beta = 0.0`.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
from torch.optim import Optimizer

DEFAULT_NS_COEFFS: tuple[float, float, float] = (3.4445, -4.775, 2.0315)


def cosine_gate_schedule(
    step: int,
    max_steps: int,
    warmup_steps: int,
    gate_max: float = 1.0,
) -> float:
    """Cosine ramp from `0.0` (during warmup) to `gate_max` at `max_steps`."""
    if step < warmup_steps or gate_max <= 0.0:
        return 0.0
    progress = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
    return gate_max * 0.5 * (1.0 - math.cos(math.pi * progress))


def newton_schulz_gated(
    grad: torch.Tensor,
    gate_beta: float = 0.0,
    ns_steps: int = 5,
    ns_coeffs: tuple[float, float, float] = DEFAULT_NS_COEFFS,
    eps: float = 1e-7,
    gate_power: int = 1,
) -> torch.Tensor:
    """Newton-Schulz orthogonalization with optional polynomial spectral pre-filter.

    Before Newton-Schulz iterations, applies the zero-extra-state spectral gate:
        X <- norm((1 - beta) * X + beta * norm((X X^T)^p X)),   beta in [0, 1], p in {1, 2}.

    At `gate_beta == 0.0`, this matches `torch.optim._muon._zeropower_via_newtonschulz` bit-exact.
    """
    if grad.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {tuple(grad.shape)}")

    a, b, c = ns_coeffs
    x = grad.to(dtype=torch.bfloat16, copy=True)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T

    x.div_(x.norm().clamp(min=eps))

    if gate_beta > 0.0:
        gram0 = x @ x.T
        x_pow = gram0 @ x
        for _ in range(max(0, gate_power - 1)):
            x_pow = gram0 @ x_pow
        x_pow.div_(x_pow.norm().clamp(min=eps))
        x = (1.0 - gate_beta) * x + gate_beta * x_pow
        x.div_(x.norm().clamp(min=eps))

    for _ in range(ns_steps):
        gram = x @ x.T
        gram_update = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.addmm(x, gram_update, x, beta=a)

    if transposed:
        x = x.T
    return x


class SpectralGatedMuon(Optimizer):
    """Muon optimizer with optional zero-VRAM polynomial spectral gating and M2 norm-matched mode.

    Args:
        params: Iterable of 2D weight tensors.
        lr: Base learning rate.
        weight_decay: Decoupled weight decay coefficient.
        momentum: First-order momentum coefficient (`mu`, default `0.95`).
        nesterov: Whether to apply Nesterov lookahead (`g.lerp(buf, mu)`).
        ns_steps: Number of Newton-Schulz iterations (default `5`).
        eps: Numerical stability epsilon for Frobenius norm clamping.
        gate_beta: Spectral gate blending weight in `[0, 1]`. `0.0` recovers exact native Muon.
        gate_power: Polynomial exponent `p` in `(X X^T)^p X` (`1` for `s^3`, `2` for `s^5`).
        norm_matched: If True (Experiment M2 control), uses pure Muon directions (`gate_beta=0`)
            rescaled per layer to match the exact Frobenius norm of the gated update.
        adjust_lr_mode: `"match_rms_adamw"` (Moonshot/PyTorch default: `0.2 * sqrt(max(m, n))`)
            or `"original"` (`sqrt(max(1, m / n))`).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        eps: float = 1e-7,
        gate_beta: float = 0.0,
        gate_power: int = 1,
        norm_matched: bool = False,
        adjust_lr_mode: str = "match_rms_adamw",
    ) -> None:
        if adjust_lr_mode not in ("match_rms_adamw", "original"):
            raise ValueError(f"Unsupported adjust_lr_mode: {adjust_lr_mode}")
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            eps=eps,
            gate_beta=gate_beta,
            gate_power=gate_power,
            norm_matched=norm_matched,
            adjust_lr_mode=adjust_lr_mode,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            mu = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            eps = group["eps"]
            gate_beta = float(group["gate_beta"])
            gate_power = int(group.get("gate_power", 1))
            norm_matched = bool(group.get("norm_matched", False))
            adjust_mode = group["adjust_lr_mode"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.ndim != 2:
                    raise ValueError(f"SpectralGatedMuon only supports 2D tensors, got {g.ndim}D")

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.lerp_(g, 1.0 - mu)
                upd = g.lerp(buf, mu) if nesterov else buf

                if norm_matched and gate_beta > 0.0:
                    orth_muon = newton_schulz_gated(upd, gate_beta=0.0, ns_steps=ns_steps, eps=eps)
                    orth_gated = newton_schulz_gated(
                        upd,
                        gate_beta=gate_beta,
                        ns_steps=ns_steps,
                        eps=eps,
                        gate_power=gate_power,
                    )
                    ratio = orth_gated.float().norm() / orth_muon.float().norm().clamp(min=eps)
                    orth = orth_muon.float() * ratio
                else:
                    orth = newton_schulz_gated(
                        upd,
                        gate_beta=gate_beta,
                        ns_steps=ns_steps,
                        eps=eps,
                        gate_power=gate_power,
                    )

                if adjust_mode == "match_rms_adamw":
                    scale = 0.2 * math.sqrt(max(p.size(0), p.size(1)))
                else:
                    scale = math.sqrt(max(1.0, p.size(0) / p.size(1)))

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth.to(p.dtype), alpha=-lr * scale)

        return loss


class EchoMuon(Optimizer):
    """Reference implementation of EchoMuon (`abscal` post-NS cross-timescale gating).

    Based on Mastromichalakis (2026), aligned to `torch.optim._muon` for momentum/NS
    updates, with numerical `try/except` guards around `torch.linalg.eigh`.
    Maintains a second momentum buffer (`slow_buffer`, `+100%` 2D optimizer state VRAM).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        slow_beta: float = 0.99,
        nesterov: bool = True,
        ns_steps: int = 5,
        eps: float = 1e-7,
        gate_every: int = 25,
        gate_floor: float = 0.1,
        gate_lambda: float = 1.0,
    ) -> None:
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            slow_beta=slow_beta,
            nesterov=nesterov,
            ns_steps=ns_steps,
            eps=eps,
            gate_every=gate_every,
            gate_floor=gate_floor,
            gate_lambda=gate_lambda,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            mu = group["momentum"]
            slow_beta = group["slow_beta"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            eps = group["eps"]
            gate_every = int(group["gate_every"])
            gate_floor = float(group["gate_floor"])
            gate_lambda = float(group["gate_lambda"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.ndim != 2:
                    raise ValueError(f"EchoMuon only supports 2D tensors, got {g.ndim}D")

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                    state["slow_buffer"] = torch.zeros_like(g)
                    state["step"] = 0
                    state["gate_U"] = None
                    state["gate_g"] = None
                    state["gate_transposed"] = False

                state["step"] += 1
                buf = state["momentum_buffer"]
                slow = state["slow_buffer"]
                buf.lerp_(g, 1.0 - mu)
                slow.lerp_(g, 1.0 - slow_beta)

                upd = g.lerp(buf, mu) if nesterov else buf
                orth = newton_schulz_gated(upd, gate_beta=0.0, ns_steps=ns_steps, eps=eps)

                if gate_lambda > 0.0:
                    if state["gate_U"] is None or (state["step"] % gate_every == 1):
                        m1 = buf.float()
                        m2 = slow.float()
                        transposed = m1.size(0) > m1.size(1)
                        if transposed:
                            m1 = m1.T
                            m2 = m2.T
                        gram = m1 @ m1.T
                        if torch.isfinite(gram).all():
                            try:
                                evals, u_mat = torch.linalg.eigh(gram)
                                cross = (u_mat.T @ m2) @ (m1.T @ u_mat)
                                c_diag = cross.diagonal() / (evals + 1e-8)
                                c_pos = c_diag.clamp(min=0.0)
                                med = c_pos.median().clamp(min=1e-8)
                                g_vec = (c_pos / med).clamp(min=gate_floor, max=1.0)
                                state["gate_U"] = u_mat.to(orth.dtype)
                                state["gate_g"] = g_vec.to(orth.dtype)
                                state["gate_transposed"] = transposed
                            except RuntimeError:
                                pass

                    if state["gate_U"] is not None:
                        u_mat = state["gate_U"]
                        g_vec = state["gate_g"]
                        g_eff = (1.0 - gate_lambda) + gate_lambda * g_vec
                        if state["gate_transposed"]:
                            ot = orth.T
                            orth = (u_mat @ (g_eff.unsqueeze(1) * (u_mat.T @ ot))).T
                        else:
                            orth = u_mat @ (g_eff.unsqueeze(1) * (u_mat.T @ orth))

                scale = 0.2 * math.sqrt(max(p.size(0), p.size(1)))
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth.to(p.dtype), alpha=-lr * scale)

        return loss
