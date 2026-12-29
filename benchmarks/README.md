# Benchmarks & Reproduction Guide

All raw experiment artifacts are preserved in [`../results/`](../results/) with strict separation between **exploratory (`v1_exploratory/`)** and **post-audit aligned / confirmatory (`v2_confirmatory/`)** protocols.

## Benchmark Suites

| Suite | Architecture & Budget | Hardware & Precision | Raw Results |
| :--- | :--- | :--- | :--- |
| **1. Experiment M1** | Real gradient SNR & Effective Rank across `70` 2D matrices (`8` independent batches × `8,192` tokens) at Steps `0`, `2000`, `6700` (`Muon` & `AdamW`) | CPU (`float32` exact SVD/NS) | `results/v2_confirmatory/m1_snr_llm22m_*.json` |
| **2. CIFAR-100 (`v1`)** | `ViT 5.2M`, `96` runs (`0%` & `20%` symmetric label noise, `4` LRs × `3` seeds `42..44`) | RTX 5060 Ti (`bf16`) | `results/v1_exploratory/vit_cifar100_5060ti_*.json` |
| **3. Tiny ImageNet-200 (`v1`)** | `ViT 4.8M`, `6,000` steps (`64` runs, `0%` & `20%` noise, `5` seeds `42..46`) | Colab Tesla T4 (`fp16`) | `results/v1_exploratory/tiny_imagenet_t4_results.json` |
| **4. Tiny ImageNet-200 (`v2` Confirmatory + M2)** | `ViT 4.8M`, `6,000` steps, pre-registered `LR=2e-3`, `0%` noise, `10` unseen seeds (`100..109`, `40` runs) | Colab Tesla T4 (`fp16`) | `results/v2_confirmatory/tiny_imagenet_v2_confirmatory.json` |
| **5. Tiny ImageNet-200 (`v2` 2×3 Ablation)** | `const50`, `const100`, `p2_cos`, `p2_const100` on paired unseen seeds `100..104` (`20` runs) | Colab Tesla T4 (`fp16`) | `results/v2_confirmatory/tiny_imagenet_v2_ablation.json` |
| **6. Llama-22M (`v1` & `v2`)** | `10`-layer `Llama` (`22.03M` params, `GigaVerbo v2` pt-BR), `FP8` training + clean `BF16` eval: `24` `v1` runs + `13` `v2` sweep runs + `9` Chinchilla multi-seed runs (`6,700` steps = `439M` tokens = `20 tok/param`, unseen seeds `101..103`) | RTX 5060 Ti (`FP8`/`BF16`) | `results/v1_exploratory/llm_22m_validation.json`, `results/v2_confirmatory/llm_22m_v2_validation.json` |

## Reproducing All Statistics, Tables, and Figures

```bash
# 1. Verify bit-exact parity (0.00e+00 vs torch.optim.Muon) and M2 norm-matching invariants
pytest -q

# 2. Recompute all paired t-tests, 95% CIs, and exact binomial sign tests from raw JSONs
python scripts/analyze_all.py

# 3. Regenerate all vector SVG figures in figures/
python scripts/generate_figures.py
```

## Standalone Diagnostic & Vision Runners

- [`benchmarks/probe_synthetic_svd.py`](probe_synthetic_svd.py): fast CPU verification of the polynomial spectral operator `(1 - beta) X + beta norm((X X^T)^p X)` on synthetic spiked matrices (`p = 1, 2`).
- Original full-pipeline LLM training harness lives in the open-source companion repository [KhaoticMind/llama-khaos-0.1-br](https://github.com/KhaoticMind/llama-khaos-0.1-br).
