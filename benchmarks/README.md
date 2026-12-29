# Benchmarks, Provenance & Reproduction Guide

All **266 training runs** and **4 mechanistic M1 probes** are preserved byte-for-byte under [`../results/`](../results/), keeping **exploratory (`v1_exploratory/`)** and **post-audit aligned / confirmatory (`v2_confirmatory/`)** protocols strictly separate.

## 1. Benchmark Inventory & Exact Provenance

| Suite | Runs | Setup, Corpus & Hardware | Raw Results |
| :--- | :---: | :--- | :--- |
| **CIFAR-100 (`v1`)** | `72 + 24` | `ViT 5.2M`, `0%` & `20%` symmetric label noise, `4` LRs × `3` seeds (`42..44`), RTX 5060 Ti (`bf16`). *Exploratory: best LR selected on test set; `test_loss` reported at `4e-3`.* | `results/v1_exploratory/vit_cifar100_5060ti_*.json` |
| **Tiny ImageNet-200 (`v1`)** | `64` | `ViT 4.8M`, `6,000` steps, `0%` & `20%` noise, `32` LR-sweep runs (`s=42`) + `32` runs (`s=43..46`), Colab Tesla T4 (`fp16` AMP, `fp32` Newton-Schulz). *Exploratory: `s=42` included in 5-seed mean.* | `results/v1_exploratory/tiny_imagenet_t4_results.json` |
| **Llama-22M (`v1`)** | `24` | `10`-layer `Llama` (`22,028,160` params, `D=384`, `FFN=1024`, `6Q/2KV`, tied embeddings), `8` LRs (`8e-4..8e-3`) × `3` methods (`s=42`, `2,000` steps = `131.07M` tokens), RTX 5060 Ti (`FP8` train / `BF16` eval). | `results/v1_exploratory/llm_22m_validation.json` |
| **Experiment M1 (`v2`)** | `4` probes | `70` 2D matrices of `Llama-22M`, `8` independent batches × `8,192` tokens (`--grad-accum 2`), CPU `float32` exact SVD & NS at Step `0` (random init), Step `2,000` (`Muon`), Step `6,700` (`Muon`), and Step `6,700` (`AdamW` baseline from companion repo). | `results/v2_confirmatory/m1_snr_llm22m_*.json` |
| **Tiny ImageNet-200 (`v2` Confirmatory + M2)** | `40` | `ViT 4.8M`, `6,000` steps, `LR=2e-3` locked from `v1`, `0%` noise, `10` unseen seeds (`100..109`), `4` methods (`Muon`, `Muon-Gate 1.0`, `Muon Norm-Matched [M2]`, `EchoMuon`), Colab T4 (`fp16` AMP, `fp32` NS). | `results/v2_confirmatory/tiny_imagenet_v2_confirmatory.json` |
| **Tiny ImageNet-200 (`v2` 5-Variant Ablation)** | `20` | `const50`, `const100`, `p2_cos`, `p2_const100` (paired with `g100` from confirmatory suite; `p=2, const 0.5` omitted), unseen seeds `100..104`, `LR=2e-3`, Colab T4. | `results/v2_confirmatory/tiny_imagenet_v2_ablation.json` |
| **Llama-22M (`v2`)** | `13 + 9` | Bit-exact (`0.00e+00`) aligned code: `9` sweep runs (`LR ∈ {4e-3, 6e-3, 8e-3}`, `s=42`) + `4` extra ablations at `LR=6e-3` (`2,000` steps) + `9` long-horizon runs (`6,700` steps = `439.09M` tokens ≈ `20 tok/param`, unseen seeds `101..103`, `LR=6e-3`). | `results/v2_confirmatory/llm_22m_v2_validation.json` |

*(Excluded exploratory artifacts: one interrupted 33-run partial CIFAR JSON and one separate BF16 sanity summary in the companion repository.)*

## 2. Corpus & Training Hyperparameters (`Llama-22M`)

- **Training corpus:** `GigaVerbo v2 edu_high` shards `00000–00002` combined with `6` shards of Portuguese Wikipedia (`20231101`).
- **Validation corpus:** `GigaVerbo v2 edu_high` shard `00004` (disjoint from training).
- **Tokenizer:** `16,384`-token BPE trained on `edu_high` shard `00000`.
- **Training recipe:** `65,536` tokens/step (`micro_batch=16 × grad_accum=4 × seq_len=1024`), gradient clipping `1.0`, linear warmup `200` steps, cosine decay, `weight_decay=0.1`. Embeddings, `lm_head`, and 1D parameters use `AdamW` with learning rate tied to the `Muon` learning rate.

## 3. Historical Implementation Differences vs. Standalone Package

Validated environment: **Python `3.13.5`**, **PyTorch `2.16.0+cu132`** (note `torch.optim.Muon` requires PyTorch `>= 2.10`).

| Component | `src/spectral_muon/optimizers.py` | Companion `llama-khaos-0.1-br` (`2a03349`) | Step-5 Rel. Diff |
| :--- | :--- | :--- | :---: |
| `Muon` (`β = 0`) & `Gate` (`p=1, β=1`) | `bf16` NS aligned to `torch.optim._muon` | Identical (`experiments/common.py`) | **`0.0000%`** |
| `M2` (`norm_matched=True`) | Frobenius ratio computed in `float32` | Ratio computed in `bf16` (LLM) / `fp32` (T4 ViT) | `0.19%` |
| `EchoMuon` | Default `gate_every=25`, updates `U` on step 1 | LLM used `gate_every=100` (pre-step basis refresh); T4 ViT used `gate_every=25` + `fp32` NS | `0.26%` |

Exact full-training runners live at pinned commit [`2a03349`](https://github.com/KhaoticMind/llama-khaos-0.1-br/tree/2a03349/experiments/muon_gate) in the companion repository (`bench_vit_cifar.py`, `bench_tiny_imagenet.py`, `bench_llm_sweep.py`, `probe_gradient_snr.py`).

## 4. Reproducing All Verification Checks Locally (No GPU Required)

```bash
# 1. Verify bit-exact parity (0.00e+00 vs torch.optim.Muon) and M2 invariants
PYTHONPATH=src pytest -q

# 2. Recompute all v1/v2 statistics, 95% CIs, exact Student-t & sign tests from raw JSONs
python scripts/analyze_all.py

# 3. Regenerate all 4 vector SVG figures from raw JSONs
python scripts/generate_figures.py

# 4. Run synthetic spiked-matrix SVD transfer probe (seed=42, bf16 NS)
PYTHONPATH=src python benchmarks/probe_synthetic_svd.py
```
