"""Spectral-Gated Muon: zero-extra-VRAM spectral pre-filtering and diagnostic controls."""

from spectral_muon.optimizers import (
    EchoMuon,
    SpectralGatedMuon,
    cosine_gate_schedule,
    newton_schulz_gated,
)

__all__ = [
    "EchoMuon",
    "SpectralGatedMuon",
    "cosine_gate_schedule",
    "newton_schulz_gated",
]
