# When Does Spectral Gating Help Muon?

### Zero-Extra-State Spectral Pre-Filtering, Mechanistic Diagnostics (M1/M2), and Horizon Effects in Vision and Language Models

This repository contains the standalone reference implementation, raw experimental records (**266 training runs** + **4 M1 mechanistic probes** across `CIFAR-100`, `Tiny ImageNet-200`, and `Llama-22M`), statistical verification scripts, vector figures, and complete LaTeX manuscript for our empirical audit of **Spectral-Gated Muon (`Muon-Gate`)**, **`EchoMuon`**, and **standard `Muon`**.

---

## Executive Summary

Muon equalizes all singular values of a 2D momentum update via Newton-Schulz orthogonalization. A natural hypothesis is that amplifying the smallest singular values injects sampling noise, and that a **zero-persistent-extra-state polynomial spectral pre-filter** applied *before* Newton-Schulz,

$$X_{\text{in}} \leftarrow \operatorname{norm}\!\Big((1 - \beta)\,X + \beta\,\operatorname{norm}\!\big((X X^\top)^p X\big)\Big), \qquad p \in \{1, 2\},\; \beta \in [0, 1],$$

could attenuate tail directions without SVD, `eigh`, or a second persistent momentum buffer (`+100%` 2D optimizer state as in `EchoMuon`), requiring only temporary Gram/product workspace tensors (`2` extra matmuls for `p=1`, `3` for `p=2`).

After an initial exploratory signal on 5 seeds of `Tiny ImageNet-200` (`+0.24 pp`, `p_t = 0.0066`, `p_sign = 0.0625`), we conducted a **post-audit confirmatory study (`v2`)** featuring bit-exact parity (`0.00e+00`) with `torch.optim.Muon` at `β = 0`, locked learning rates on unseen seeds, two mechanistic diagnostics (**M1: real-gradient Effective Rank / alignment** and **M2: layerwise norm-matched control**), a **5-variant spectral schedule/power ablation**, and a **long-horizon (`~20 tok/param`) multi-seed LLM benchmark**.

### Four Core Findings

1. **Exploratory vision gains remain uncertain on unseen seeds (`Tiny ImageNet-200 v2`, `n = 10`):**
   On 10 unseen seeds (`100..109`) at fixed `LR = 2e-3` (locked from `v1`), `Muon-Gate (1.00)` drops from `+0.24 pp` to **`+0.083 pp`** (95% CI `[-0.175, +0.341]`, `6/10` wins, `p_t = 0.485`).
2. **Norm-matched control (M2) suggests step-size scaling contributes substantially, while direct `M2 − Gate` remains inconclusive:**
   Rescaling pure `Muon` directions layerwise to the gated Frobenius norm (**`Muon Norm-Matched`**) wins **`9/10` seeds over `Muon`** (`+0.190 pp`, 95% CI `[-0.046, +0.426]`, `p_sign = 0.0215`, `p_t = 0.1014`; `val_loss -0.0066`, `p_t = 0.0267`). In the direct paired comparison **`M2 − Muon-Gate (1.00)`**, M2 averages `+0.107 pp` (`6/10` wins, 95% CI `[-0.219, +0.433]`, `p_t = 0.476`; `val_loss -0.00045`, `p_t = 0.877`), leaving the directional contribution open at `n = 10`.
3. **Strong constant gating degrades training monotonically, aligning with M1 Effective-Rank collapse:**
   In Experiment M1 (`Llama-22M`, 70 matrices, CPU `fp32`), `β = 1.0` at Step 0 raises EMA oracle cosine alignment (`0.109 → 0.221 [s^3] → 0.250 [s^5]`) while collapsing Effective Rank (`270.6 → 40.8 → 12.0`). Empirically, constant gating after warmup drops `Tiny ImageNet-200` accuracy by **`-5.83 pp` (`s^3`, `p_t = 6.08e-6`)** and **`-9.01 pp` (`s^5`, `p_t = 4.27e-7`)**, and degrades short-horizon `Llama-22M` loss by **`+0.0687 nat`**. Cosine ramping (`0 → 1`) prevents collapse but yields no confirmed gain over `Muon`.
4. **In `Llama-22M`, LR tuning dominates short-horizon sweeps and 3-seed `20 tok/param` runs favor native `Muon` on speed and memory:**
   In `v1` (`2,000` steps, `s=42`), raising `Muon`'s LR (`1e-3 → 8e-3`) lowers `BF16` loss by **`-0.140 nat`** (`3.52907 → 3.38913`; `3.39053` at `6e-3`). In `v2` at `LR = 6e-3`, `EchoMuon` leads at `2,000` steps (`s=42`: `-0.00407 nat`), whereas on `3` unseen seeds (`101..103`) at `6,700` steps (`439M` tokens ≈ `20 tok/param`), all three means lie within `0.0007 nat` (`Muon`: `3.15894`, `Muon-Gate`: `3.15872` [95% CI `[-0.00280, +0.00237]`, `p = 0.753`], `EchoMuon`: `3.15941` [95% CI `[-0.00662, +0.00757]`, `p = 0.801`]). While `n = 3` leaves uncertainty on sub-`0.003 nat` differences, native `torch.optim.Muon` (`LR = 6e-3`) is the fastest (`185.5k tok/s`) and requires no auxiliary optimizer state.

---

## Key Figures (Generated Directly from Raw `results/` JSONs)

![Experiment M1 Effective Rank](figures/fig1_m1_pareto_rank.svg)
![Tiny ImageNet v2 Confirmatory](figures/fig2_tiny_v2_confirmatory.svg)
![5-Variant Spectral Ablation Rank Collapse](figures/fig3_ablation_2x3_collapse.svg)
![Llama-22M LR Confound and Horizon Comparison](figures/fig4_llm_lr_and_horizon.svg)

---

## Confirmatory Summary Tables (`v2`)

> **Protocol Hygiene:** Exploratory (`results/v1_exploratory/`) and confirmatory/aligned (`results/v2_confirmatory/`) runs are stored separately and never pooled. Reported `p`-values are unadjusted two-sided paired tests; see [`benchmarks/README.md`](benchmarks/README.md) for full provenance, corpus details, and historical code-parity notes.

### Table 1 — `Tiny ImageNet-200 v2` Confirmatory (`10` Unseen Seeds `100..109`, Fixed `LR = 2e-3`, `0%` Noise)

| Optimizer | Top-1 Acc (%) | Δ Acc vs. `Muon` (95% CI) | `p_t` / `p_sign` | Val Loss (`Δ`) | `p_t` (Loss) | Time/run |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Muon` (baseline)** | `44.63 ± 0.37` | — | — | `2.4111 ± 0.0149` | — | `271.6s` |
| `Muon-Gate (1.00)` | `44.71 ± 0.31` | `+0.083` `[-0.175, +0.341]` | `0.485` / `0.754` (`6/10`) | `2.4049` (`-0.0062`) | `0.166` | `297.6s` |
| **`Muon Norm-Matched` (M2)** | **`44.82 ± 0.31`** | `+0.190` `[-0.046, +0.426]` | `0.101` / `0.0215` (`9/10`) | `2.4044` (`-0.0066`) | `0.0267` | `411.3s` |
| **`EchoMuon`** | `44.65 ± 0.33` | `+0.026` `[-0.269, +0.321]` | `0.847` / `0.754` (`6/10`) | **`2.3976`** (`-0.0134`) | **`0.0210`** | `310.9s` |

- *Direct paired contrast `M2 − Muon-Gate (1.00)`:* `+0.107 pp` (`6/10`, 95% CI `[-0.219, +0.433]`, `p_t = 0.476`); `val_loss -0.00045` (`7/10`, `p_t = 0.877`).
- *Multiplicity note:* Across the 3 sign tests vs. `Muon` on Top-1, Holm-adjusted `p_sign` for M2 is `0.0645`.

### Table 2 — `Llama-22M v2` Long-Horizon Multi-Seed (`6,700` Steps = `439M` Tokens ≈ `20 tok/param`, `LR = 6e-3`, Seeds `101..103`)

| Optimizer | `s=101` | `s=102` | `s=103` | Mean ± SD (`BF16`) | Δ vs. `Muon` (95% CI, `p_t`) | Throughput | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Muon` (`muon_g0`)** | `3.15878` | `3.16220` | `3.15583` | `3.15894 ± 0.00319` | — | **`185.5k tok/s`** | `3.38 GiB` |
| `Muon-Gate (1.00)` | `3.15844` | `3.16308` | `3.15464` | `3.15872 ± 0.00423` | `-0.00022` `[-0.00280, +0.00237]` (`0.753`) | `182.4k tok/s` | `3.38 GiB` |
| `EchoMuon` | `3.15973` | `3.15961` | `3.15889` | `3.15941 ± 0.00045` | `+0.00047` `[-0.00662, +0.00757]` (`0.801`) | `181.7k tok/s` | `3.46 GiB` |

---

## Quick Start

```bash
# Validated on Python 3.13.5 + PyTorch 2.16.0+cu132
PYTHONPATH=src pytest -q
python scripts/analyze_all.py
python scripts/generate_figures.py
PYTHONPATH=src python benchmarks/probe_synthetic_svd.py

# Compile the LaTeX manuscript (requires TeX Live / Overleaf)
cd paper && make pdf
```
