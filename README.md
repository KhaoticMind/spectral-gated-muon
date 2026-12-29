# When Does Spectral Gating Help Muon?

### Zero-Extra-VRAM Spectral Pre-Filtering, Mechanistic Diagnostics (M1/M2), and Horizon Effects in Vision and Language Models

This repository contains the standalone reference implementation, raw experimental records (**266 training runs** across `CIFAR-100`, `Tiny ImageNet-200`, and `Llama-22M`), statistical verification scripts, vector figures, and complete LaTeX manuscript for our diagnostic study of **Spectral-Gated Muon (`Muon-Gate`)**, **`EchoMuon`**, and **standard `Muon`**.

---

## Executive Summary

Muon equalizes all singular values of a 2D momentum update via Newton-Schulz orthogonalization. A natural hypothesis is that amplifying the smallest singular values injects sampling noise, and that a **zero-extra-VRAM polynomial spectral pre-filter** applied *before* Newton-Schulz,

$$X_{\text{in}} \leftarrow \operatorname{norm}\!\Big((1 - \beta)\,X + \beta\,\operatorname{norm}\!\big((X X^\top)^p X\big)\Big), \qquad p \in \{1, 2\},\; \beta \in [0, 1],$$

could suppress noise directions without requiring SVD, `eigh`, or a second momentum buffer (`+100%` 2D optimizer state as in `EchoMuon`).

After an initial exploratory signal on 5 seeds of `Tiny ImageNet-200` (`+0.24 pp`, `p = 0.0066`), we conducted a **post-audit confirmatory study (`v2`)** featuring bit-exact parity (`0.00e+00`) with `torch.optim.Muon`, pre-registered learning rates, unseen seeds, two mechanistic probes (**M1: real-gradient Effective Rank / SNR** and **M2: layerwise norm-matched control**), a complete **`2 × 3` spectral ablation**, and a **Chinchilla-optimal (`20 tok/param`) multi-seed LLM benchmark**.

### Four Core Findings

1. **Exploratory vision gains do not replicate on unseen seeds (`Tiny ImageNet-200 v2`, `n = 10`):**
   On 10 unseen seeds (`100..109`) at pre-registered `LR = 2e-3`, `Muon-Gate (1.00)` drops from `+0.24 pp` to **`+0.083 pp`** (`6/10` wins, `p = 0.485`).
2. **Norm-matched control (M2) refutes the directional `X^3` hypothesis:**
   Applying pure `Muon` directions rescaled layerwise to the exact Frobenius norm of `Muon-Gate (1.00)` (**`Muon Norm-Matched`**) **outperforms both `Muon` (`+0.190 pp`, `9/10` wins, `p_sign = 0.0215`; `val_loss -0.0066`, `p = 0.0267`) and `Muon-Gate (1.00)` itself (`+0.107 pp`)**. The modest benefit came from late-stage effective step-size contraction—not directional tail truncation.
3. **Real-gradient Effective Rank (M1) predicts the exact `2 × 3` rank-collapse staircase:**
   At initialization (`step 0`), `β = 1.0` collapses Effective Rank from `270.6 → 40.8` (`p = 1, s^3`) and `270.6 → 12.0` (`p = 2, s^5`). Empirically, constant-gate training collapses by **`-5.83 pp` (`s^3`, `t = -31.5`, `p < 10^-5`)** and **`-9.01 pp` (`s^5`, `t = -61.2`, `p < 10^-6`)** in `Tiny ImageNet-200`, and **`+0.0687 nat`** in `Llama-22M`. Cosine ramping (`0 → 1`) rescues training from collapse but yields no net advantage over `Muon`.
4. **In `Llama-22M` pre-training, LR tuning dominates by two orders of magnitude and `EchoMuon`'s early edge vanishes at `20 tok/param`:**
   Tuning `Muon`'s LR (`1e-3 → 6e-3`) improves `BF16` validation loss by **`-0.140 nat`** at `2,000` steps and **`-0.048 nat`** at `6,700` steps (`3.2071 → 3.1589`, `ppl 23.55`). At `6 tok/param`, `EchoMuon` leads by `-0.0041 nat`, but at Chinchilla-optimal **`20 tok/param`** (`3` unseen seeds `101..103`), all three optimizers tie to the 4th decimal place (`Muon`: `3.15894`, `Muon-Gate`: `3.15872` [`p = 0.753`], `EchoMuon`: `3.15941` [`p = 0.801`]), making native `torch.optim.Muon` (`LR = 6e-3`) strictly Pareto-optimal in speed (`185.5k tok/s`) and memory (`0` extra state).

---

## Key Figures (Generated Directly from Raw `results/` JSONs)

![Experiment M1 Effective Rank](figures/fig1_m1_pareto_rank.svg)
![Tiny ImageNet v2 Confirmatory](figures/fig2_tiny_v2_confirmatory.svg)
![2x3 Spectral Ablation Rank Collapse](figures/fig3_ablation_2x3_collapse.svg)
![Llama-22M LR Confound and Horizon Decay](figures/fig4_llm_lr_and_horizon.svg)

---

## Confirmatory Summary Tables (`v2`)

> **Protocol Hygiene:** Exploratory (`results/v1_exploratory/`) and confirmatory/aligned (`results/v2_confirmatory/`) runs are stored separately and never pooled in the same statistical test.

### Table 1 — `Tiny ImageNet-200 v2` Confirmatory (`10` Unseen Seeds `100..109`, `LR = 2e-3`, `0%` Noise)

| Optimizer | Top-1 Acc (%) | Δ Acc vs. `Muon` (95% CI) | `p_t` / `p_sign` | Val Loss (`Δ`) | `p_t` (Loss) | Time/run |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Muon` (baseline)** | `44.63 ± 0.37` | — | — | `2.4111 ± 0.0149` | — | `271.6s` |
| `Muon-Gate (1.00)` | `44.71 ± 0.31` | `+0.083` `[-0.175, +0.341]` | `0.485` / `0.754` (`6/10`) | `2.4049` (`-0.0062`) | `0.166` | `297.6s` |
| **`Muon Norm-Matched` (M2)** | **`44.82 ± 0.31`** | **`+0.190`** `[-0.046, +0.426]` | `0.101` / **`0.0215`** (`9/10`) | `2.4044` (`-0.0066`) | **`0.0267`** | `411.3s` |
| **`EchoMuon`** | `44.65 ± 0.33` | `+0.026` `[-0.269, +0.321]` | `0.847` / `0.754` (`6/10`) | **`2.3976`** (`-0.0134`) | **`0.0210`** | `310.9s` |

### Table 2 — `Llama-22M v2` Chinchilla Multi-Seed (`6,700` Steps = `439M` Tokens = `20 tok/param`, `LR = 6e-3`, Seeds `101..103`)

| Optimizer | `s=101` | `s=102` | `s=103` | Mean ± SD (`BF16`) | PPL | Δ vs. `Muon` (`p_t`) | Throughput | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Muon` (`muon_g0`)** | `3.15878` | `3.16220` | `3.15583` | **`3.15894 ± 0.00319`** | `23.55` | — | **`185.5k tok/s`** | **`3.38 GiB`** |
| `Muon-Gate (1.00)` | `3.15844` | `3.16308` | `3.15464` | `3.15872 ± 0.00423` | `23.54` | `-0.00022` (`p=0.753`) | `182.4k tok/s` | `3.38 GiB` |
| `EchoMuon` | `3.15973` | `3.15961` | `3.15889` | `3.15941 ± 0.00045` | `23.56` | `+0.00047` (`p=0.801`) | `181.7k tok/s` | `3.46 GiB` |

---

## Repository Layout

```text
spectral-gated-muon/
├── src/spectral_muon/      # Standalone SpectralGatedMuon, EchoMuon, M2 norm-matched mode (0.00e+00 parity)
├── tests/                  # Automated parity, M2 Frobenius-norm, and spectral-transfer unit tests
├── benchmarks/             # Synthetic SVD probe and full reproduction documentation
├── results/
│   ├── v1_exploratory/     # CIFAR-100 (96 runs), Tiny ImageNet v1 (64 runs), Llama-22M v1 (24 runs)
│   └── v2_confirmatory/    # M1 probes (4 stages), Tiny v2 (40+20 runs), Llama-22M v2 (13+9 runs)
├── scripts/                # analyze_all.py (exact stats) & generate_figures.py (vector SVGs)
├── figures/                # Generated publication-grade SVG figures
└── paper/                  # Complete arXiv/TMLR-ready LaTeX manuscript (main.tex + references.bib)
```

## Quick Start

```bash
# Install in editable mode (or run directly with PYTHONPATH=src)
pip install -e ".[dev]"

# Verify 0.00e+00 parity vs torch.optim.Muon and M2 invariants
pytest -q

# Reproduce every p-value, 95% CI, and table from raw JSON files
python scripts/analyze_all.py

# Regenerate all SVG figures
python scripts/generate_figures.py

# Run synthetic spiked-matrix SVD probe
python benchmarks/probe_synthetic_svd.py

# Compile the LaTeX manuscript (requires TeX Live / Overleaf)
cd paper && make pdf
```

## Citation

If you find these diagnostic controls (`M1`/`M2`), negative results, or reproducible benchmark artifacts useful, please cite:

```bibtex
@misc{khaoticmind2026spectralmuon,
  title  = {When Does Spectral Gating Help Muon? Mechanistic Diagnostics, Norm-Matched Controls, and Horizon Effects in Vision and Language Models},
  author = {KhaoticMind},
  year   = {2026},
  url    = {https://github.com/KhaoticMind/spectral-gated-muon}
}
```
