"""Reproduce every statistic, paired Student-t test, 95% CI, and exact sign test from results/."""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "results" / "v1_exploratory"
V2 = ROOT / "results" / "v2_confirmatory"

# Two-sided Student-t 97.5% critical values by degrees of freedom
T_CRIT_95 = {2: 4.302653, 4: 2.776445, 9: 2.262157}


def student_t_two_sided_p(t_abs: float, df: int) -> float:
    """Exact two-sided Student-t p-value via composite Simpson integration of the t PDF."""
    if t_abs == 0.0:
        return 1.0
    coef = math.gamma((df + 1) / 2.0) / (math.sqrt(df * math.pi) * math.gamma(df / 2.0))

    def pdf(x: float) -> float:
        return coef * (1.0 + (x * x) / df) ** (-(df + 1) / 2.0)

    n = 2000
    h = t_abs / n
    total = pdf(0.0) + pdf(t_abs)
    for i in range(1, n):
        total += (4.0 if i % 2 == 1 else 2.0) * pdf(i * h)
    return max(0.0, min(1.0, 1.0 - 2.0 * (total * h / 3.0)))


def exact_sign_test_p(wins: int, n_nonzero: int) -> float:
    """Exact two-sided binomial sign-test p-value under p=0.5."""
    if n_nonzero == 0:
        return 1.0
    k = min(wins, n_nonzero - wins)
    return min(1.0, 2.0 * sum(math.comb(n_nonzero, i) for i in range(k + 1)) / (2**n_nonzero))


def paired_summary(xs: list[float], ys: list[float], higher_is_better: bool = True) -> dict:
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
    print("=" * 78)
    print("1. EXPERIMENT M1: REAL GRADIENT SPECTRUM SNR & EFFECTIVE RANK (Llama-22M)")
    print("=" * 78)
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
        print(
            f"  {label:18s} | top10_agree={s['top_10pct']:+.4f} "
            f"| s_ratio={s['sigma_ratio_top10_vs_tail25']:6.1f}x "
            f"| Muon(r={er['muon_g0']:5.1f}) "
            f"| g50(r={er['muon_gate_g50_p1']:5.1f}) "
            f"| g100_s3(r={er['muon_gate_g100_p1']:5.1f}) "
            f"| g100_s5(r={er['muon_gate_g100_p2']:5.1f})"
        )

    print("\n" + "=" * 78)
    print("2. TINY IMAGENET-200 v2 CONFIRMATORY (10 UNSEEN SEEDS 100..109, LR=2e-3, 0% NOISE)")
    print("=" * 78)
    d_conf = json.loads((V2 / "tiny_imagenet_v2_confirmatory.json").read_text())
    by_m: dict[str, dict[int, dict]] = {}
    for r in _runs_list(d_conf):
        by_m.setdefault(r["method"], {})[r["seed"]] = r
    seeds10 = sorted(by_m["muon"].keys())
    for m in ["muon", "muon_gate_g100", "muon_norm_matched", "echomuon"]:
        accs = [by_m[m][s]["val_acc"] for s in seeds10]
        losses = [by_m[m][s]["val_loss"] for s in seeds10]
        times = [by_m[m][s]["elapsed_s"] for s in seeds10]
        ma = sum(accs) / 10
        sa = math.sqrt(sum((x - ma) ** 2 for x in accs) / 9)
        ml = sum(losses) / 10
        sl = math.sqrt(sum((x - ml) ** 2 for x in losses) / 9)
        mt = sum(times) / 10
        if m == "muon":
            print(f"  {m:18s} | Acc={ma:.2f}+/-{sa:.2f}% | Loss={ml:.4f}+/-{sl:.4f} | t={mt:.1f}s")
        else:
            pa = paired_summary(accs, [by_m["muon"][s]["val_acc"] for s in seeds10], True)
            pl = paired_summary(losses, [by_m["muon"][s]["val_loss"] for s in seeds10], False)
            print(
                f"  {m:18s} | Acc={ma:.2f}+/-{sa:.2f}% "
                f"(d={pa['delta_mean']:+.3f}pp 95%CI[{pa['ci95_lo']:+.3f},{pa['ci95_hi']:+.3f}] "
                f"w={pa['wins']}/10 p_t={pa['p_t']:.4f} p_sign={pa['p_sign']:.4f}) "
                f"| Loss={ml:.4f} (d={pl['delta_mean']:+.4f} w={pl['wins']}/10 p_t={pl['p_t']:.4f})"
            )

    print("\n" + "=" * 78)
    print("3. TINY IMAGENET-200 v2 2x3 SPECTRAL ABLATION (SEEDS 100..104, LR=2e-3, 0% NOISE)")
    print("=" * 78)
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
                f"(d={pa['delta_mean']:+.2f}pp w={pa['wins']}/5 "
                f"t={pa['t']:+.2f} p={pa['p_t']:.4f}) "
                f"| Loss={ml:.4f} (d={pl['delta_mean']:+.4f})"
            )

    print("\n" + "=" * 78)
    print("4. LLAMA-22M v2 CHINCHILLA MULTI-SEED (6700 STEPS = 20 TOK/PARAM, SEEDS 101..103)")
    print("=" * 78)
    d_llm = json.loads((V2 / "llm_22m_v2_validation.json").read_text())
    ms: dict[str, dict[int, dict]] = {}
    for r in _runs_list(d_llm):
        if r.get("stage") == "multi_seed":
            ms.setdefault(r["method"], {})[r["seed"]] = r
    seeds3 = [101, 102, 103]
    base_llm = [ms["muon_g0"][s]["bf16_val_loss"] for s in seeds3]
    for m in ["muon_g0", "muon_gate_g100", "echomuon"]:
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
                f"| d={pl['delta_mean']:+.5f} w={pl['wins']}/3 t={pl['t']:+.2f} p={pl['p_t']:.4f} "
                f"| tok/s={sum(toks)/3:,.0f} | VRAM={vram:.2f} GiB"
            )


if __name__ == "__main__":
    main()
