"""Reproduce all v1 and v2 statistics, paired Student-t tests, 95% CIs, and exact sign tests.

Reads every raw JSON under `results/v1_exploratory/` and `results/v2_confirmatory/`,
validates seed pairing and key completeness, and prints exact values (scientific notation
for small p-values) matching the README and LaTeX manuscript.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "results" / "v1_exploratory"
V2 = ROOT / "results" / "v2_confirmatory"

# Exact two-sided Student-t 97.5% critical values by degrees of freedom
T_CRIT_95 = {2: 4.302653, 4: 2.776445, 9: 2.262157}


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction evaluation (Lentz's method) for regularized incomplete beta."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) with high tail accuracy."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t_abs: float, df: int) -> float:
    """Exact two-sided Student-t survival probability via regularized incomplete beta."""
    if t_abs == 0.0:
        return 1.0
    x = df / (df + t_abs * t_abs)
    return max(0.0, min(1.0, _betainc(df / 2.0, 0.5, x)))


def exact_sign_test_p(wins: int, n_nonzero: int) -> float:
    """Exact two-sided binomial sign-test p-value under p=0.5."""
    if n_nonzero == 0:
        return 1.0
    k = min(wins, n_nonzero - wins)
    return min(1.0, 2.0 * sum(math.comb(n_nonzero, i) for i in range(k + 1)) / (2**n_nonzero))


def fmt_p(p: float) -> str:
    return f"{p:.2e}" if p < 1e-4 else f"{p:.4f}"


def paired_summary(xs: list[float], ys: list[float], higher_is_better: bool = True) -> dict:
    assert len(xs) == len(ys) and len(xs) >= 2
    ds = [x - y for x, y in zip(xs, ys)]
    n = len(ds)
    mean = sum(ds) / n
    sd = math.sqrt(sum((d - mean) ** 2 for d in ds) / (n - 1))
    se = sd / math.sqrt(n)
    t_stat = mean / se if se > 0 else 0.0
    p_val = student_t_two_sided_p(abs(t_stat), n - 1)
    t_crit = T_CRIT_95.get(n - 1, 1.96)
    wins = sum(1 for d in ds if (d > 0 if higher_is_better else d < 0))
    ties = sum(1 for d in ds if d == 0)
    return {
        "n": n,
        "delta_mean": mean,
        "delta_std": sd,
        "ci95_lo": mean - t_crit * se,
        "ci95_hi": mean + t_crit * se,
        "t": t_stat,
        "p_t": p_val,
        "wins": wins,
        "p_sign": exact_sign_test_p(wins, n - ties),
    }


def _runs_list(data: dict) -> list[dict]:
    runs = data["runs"]
    return list(runs.values()) if isinstance(runs, dict) else runs


def main() -> None:
    print("=" * 84)
    print("0. INVENTORY & DATA INTEGRITY CHECK (v1_exploratory + v2_confirmatory)")
    print("=" * 84)
    file_map = {
        "cifar100_v1_muon": V1 / "vit_cifar100_5060ti_results.json",
        "cifar100_v1_echo": V1 / "vit_cifar100_5060ti_echomuon.json",
        "tiny_v1": V1 / "tiny_imagenet_t4_results.json",
        "llm22m_v1": V1 / "llm_22m_validation.json",
        "tiny_v2_conf": V2 / "tiny_imagenet_v2_confirmatory.json",
        "tiny_v2_abl": V2 / "tiny_imagenet_v2_ablation.json",
        "llm22m_v2": V2 / "llm_22m_v2_validation.json",
    }
    counts = {k: len(_runs_list(json.loads(p.read_text()))) for k, p in file_map.items()}
    print(f"  Run counts by file: {counts} | TOTAL = {sum(counts.values())} runs")
    assert sum(counts.values()) == 266

    print("\n" + "=" * 84)
    print("1. EXPERIMENT M1: REAL GRADIENT SPECTRUM AGREEMENT, COSINE & EFFECTIVE RANK (Llama-22M)")
    print("=" * 84)
    stages = [
        ("Step 0 (Init)", "m1_snr_llm22m_step0.json"),
        ("Step 2000 (Muon)", "m1_snr_llm22m_step2000_muon.json"),
        ("Step 6700 (Muon)", "m1_snr_llm22m_step6700_muon.json"),
        ("Step 6700 (AdamW)", "m1_snr_llm22m_step6700_adamw.json"),
    ]
    for label, fname in stages:
        d = json.loads((V2 / fname).read_text())
        s = d["cross_batch_singular_agreement_overall"]
        er = d["effective_rank_ema"]
        co = d["oracle_alignment_ema_momentum"]
        print(
            f"  {label:18s} | top10={s['top_10pct']:+.4f} "
            f"| Muon(cos={co['muon_g0']:.4f}, r={er['muon_g0']:5.1f}) "
            f"| g50(cos={co['muon_gate_g50_p1']:.4f}, r={er['muon_gate_g50_p1']:5.1f}) "
            f"| s3(cos={co['muon_gate_g100_p1']:.4f}, r={er['muon_gate_g100_p1']:5.1f}) "
            f"| s5(cos={co['muon_gate_g100_p2']:.4f}, r={er['muon_gate_g100_p2']:5.1f})"
        )

    print("\n" + "=" * 84)
    print("2. EXPLORATORY v1 HIGHLIGHTS (SEPARATE FROM v2 — NEVER POOLED)")
    print("=" * 84)
    d_tv1 = json.loads((V1 / "tiny_imagenet_t4_results.json").read_text())
    tv1_by: dict[str, dict[int, float]] = {}
    for r in _runs_list(d_tv1):
        if (
            r.get("noise") == 0.0
            and abs(r.get("lr", 0.0) - 2e-3) < 1e-6
            and r["seed"] in range(42, 47)
        ):
            tv1_by.setdefault(r["method"], {})[r["seed"]] = r["val_acc"]
    s5_v1 = [42, 43, 44, 45, 46]
    p_v1 = paired_summary(
        [tv1_by["muon_gate_g100"][s] for s in s5_v1],
        [tv1_by["muon"][s] for s in s5_v1],
        higher_is_better=True,
    )
    print(
        f"  Tiny v1 (0% noise, LR=2e-3, seeds 42..46): Gate 1.0 - Muon = "
        f"{p_v1['delta_mean']:+.3f}pp 95%CI[{p_v1['ci95_lo']:+.3f},{p_v1['ci95_hi']:+.3f}] "
        f"w={p_v1['wins']}/5 t={p_v1['t']:+.2f} p_t={fmt_p(p_v1['p_t'])} "
        f"p_sign={fmt_p(p_v1['p_sign'])}"
    )

    d_lv1 = json.loads((V1 / "llm_22m_validation.json").read_text())
    lv1_muon = {
        r["lr"]: r["bf16_val_loss"]
        for r in _runs_list(d_lv1)
        if r["method"] == "muon" and r.get("stage") == "lr_sweep"
    }
    print(
        f"  Llama v1 Muon (2k steps, s=42): LR=1e-3 -> {lv1_muon[1e-3]:.5f}, "
        f"LR=6e-3 -> {lv1_muon[6e-3]:.5f}, LR=8e-3 -> {lv1_muon[8e-3]:.5f} "
        f"(delta 8e-3 vs 1e-3 = {lv1_muon[8e-3] - lv1_muon[1e-3]:+.5f} nat)"
    )

    print("\n" + "=" * 84)
    print("3. TINY IMAGENET-200 v2 CONFIRMATORY (10 UNSEEN SEEDS 100..109, LR=2e-3, 0% NOISE)")
    print("=" * 84)
    d_conf = json.loads((V2 / "tiny_imagenet_v2_confirmatory.json").read_text())
    by_m: dict[str, dict[int, dict]] = {}
    for r in _runs_list(d_conf):
        by_m.setdefault(r["method"], {})[r["seed"]] = r
    seeds10 = sorted(by_m["muon"].keys())
    assert seeds10 == list(range(100, 110))
    for m in ["muon", "muon_gate_g100", "muon_norm_matched", "echomuon"]:
        assert sorted(by_m[m].keys()) == seeds10
        accs = [by_m[m][s]["val_acc"] for s in seeds10]
        losses = [by_m[m][s]["val_loss"] for s in seeds10]
        times = [by_m[m][s]["elapsed_s"] for s in seeds10]
        ma = sum(accs) / 10
        sa = math.sqrt(sum((x - ma) ** 2 for x in accs) / 9)
        ml = sum(losses) / 10
        sl = math.sqrt(sum((x - ml) ** 2 for x in losses) / 9)
        mt = sum(times) / 10
        print(f"  {m:18s} | Acc={ma:.2f}+/-{sa:.2f}% | Loss={ml:.4f}+/-{sl:.4f} | t={mt:.1f}s")

    print("  --- Direct Paired Contrasts (n=10, unadjusted two-sided tests) ---")
    for a, b in [
        ("muon_gate_g100", "muon"),
        ("muon_norm_matched", "muon"),
        ("echomuon", "muon"),
        ("muon_norm_matched", "muon_gate_g100"),
        ("echomuon", "muon_gate_g100"),
    ]:
        aa = [by_m[a][s]["val_acc"] for s in seeds10]
        ab = [by_m[b][s]["val_acc"] for s in seeds10]
        la = [by_m[a][s]["val_loss"] for s in seeds10]
        lb = [by_m[b][s]["val_loss"] for s in seeds10]
        pa = paired_summary(aa, ab, True)
        pl = paired_summary(la, lb, False)
        print(
            f"  {a:18s} - {b:15s} | dAcc={pa['delta_mean']:+.3f}pp "
            f"CI[{pa['ci95_lo']:+.3f},{pa['ci95_hi']:+.3f}] w={pa['wins']}/10 "
            f"p_t={fmt_p(pa['p_t'])} p_sign={fmt_p(pa['p_sign'])} "
            f"| dLoss={pl['delta_mean']:+.5f} CI[{pl['ci95_lo']:+.5f},{pl['ci95_hi']:+.5f}] "
            f"w={pl['wins']}/10 p_t={fmt_p(pl['p_t'])}"
        )

    print("\n" + "=" * 84)
    print("4. TINY IMAGENET-200 v2 5-VARIANT SPECTRAL ABLATION (SEEDS 100..104, LR=2e-3)")
    print("=" * 84)
    d_abl = json.loads((V2 / "tiny_imagenet_v2_ablation.json").read_text())
    for r in _runs_list(d_abl):
        by_m.setdefault(r["method"], {})[r["seed"]] = r
    seeds5 = [100, 101, 102, 103, 104]
    base_a5 = [by_m["muon"][s]["val_acc"] for s in seeds5]
    base_l5 = [by_m["muon"][s]["val_loss"] for s in seeds5]
    for m in [
        "muon",
        "muon_norm_matched",
        "echomuon",
        "muon_gate_g100",
        "muon_gate_const50",
        "muon_gate_p2_cos",
        "muon_gate_const100",
        "muon_gate_p2_const100",
    ]:
        accs = [by_m[m][s]["val_acc"] for s in seeds5]
        losses = [by_m[m][s]["val_loss"] for s in seeds5]
        ma = sum(accs) / 5
        sa = math.sqrt(sum((x - ma) ** 2 for x in accs) / 4)
        ml = sum(losses) / 5
        if m == "muon":
            print(f"  {m:22s} | Acc={ma:.2f}+/-{sa:.2f}% | Loss={ml:.4f} | BASELINE")
        else:
            pa = paired_summary(accs, base_a5, True)
            pl = paired_summary(losses, base_l5, False)
            print(
                f"  {m:22s} | Acc={ma:.2f}+/-{sa:.2f}% "
                f"(d={pa['delta_mean']:+.3f}pp CI[{pa['ci95_lo']:+.3f},{pa['ci95_hi']:+.3f}] "
                f"w={pa['wins']}/5 t={pa['t']:+.2f} p_t={fmt_p(pa['p_t'])} "
                f"p_sign={fmt_p(pa['p_sign'])}) | Loss={ml:.4f} (d={pl['delta_mean']:+.4f})"
            )

    print("\n" + "=" * 84)
    print("5. LLAMA-22M v2 MULTI-SEED (6700 STEPS = 439M TOKENS ~ 20 TOK/PARAM, SEEDS 101..103)")
    print("=" * 84)
    d_llm = json.loads((V2 / "llm_22m_v2_validation.json").read_text())
    ms: dict[str, dict[int, dict]] = {}
    for r in _runs_list(d_llm):
        if r.get("stage") == "multi_seed":
            ms.setdefault(r["method"], {})[r["seed"]] = r
    seeds3 = [101, 102, 103]
    base_llm = [ms["muon_g0"][s]["bf16_val_loss"] for s in seeds3]
    for m in ["muon_g0", "muon_gate_g100", "echomuon"]:
        assert sorted(ms[m].keys()) == seeds3
        vals = [ms[m][s]["bf16_val_loss"] for s in seeds3]
        toks = [ms[m][s]["avg_tok_s"] for s in seeds3]
        vram = max(ms[m][s]["peak_vram_gib"] for s in seeds3)
        mv = sum(vals) / 3
        sv = math.sqrt(sum((x - mv) ** 2 for x in vals) / 2)
        if m == "muon_g0":
            print(
                f"  {m:16s} | Loss={mv:.5f}+/-{sv:.5f} (ppl={math.exp(mv):.2f}) "
                f"| tok/s={sum(toks)/3:,.0f} | VRAM={vram:.2f} GiB"
            )
        else:
            pl = paired_summary(vals, base_llm, higher_is_better=False)
            print(
                f"  {m:16s} | Loss={mv:.5f}+/-{sv:.5f} (ppl={math.exp(mv):.2f}) "
                f"| d={pl['delta_mean']:+.6f} CI[{pl['ci95_lo']:+.6f},{pl['ci95_hi']:+.6f}] "
                f"w={pl['wins']}/3 t={pl['t']:+.2f} p_t={fmt_p(pl['p_t'])} "
                f"| tok/s={sum(toks)/3:,.0f} | VRAM={vram:.2f} GiB"
            )


if __name__ == "__main__":
    main()
