"""Generate crisp publication-grade SVG figures directly from raw results/ JSON files.

Zero external dependencies (pure Python stdlib). Outputs vector SVGs to `figures/`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "results" / "v1_exploratory"
V2 = ROOT / "results" / "v2_confirmatory"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def _runs_list(data: dict) -> list[dict]:
    runs = data["runs"]
    return list(runs.values()) if isinstance(runs, dict) else runs


def _svg_header(w: int, h: int, title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" aria-label="{title}">\n'
        f'<style>\n'
        f'  text {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; fill: #1e293b; }}\n'
        f'  .title {{ font-size: 16px; font-weight: 700; }}\n'
        f'  .subtitle {{ font-size: 11.5px; fill: #475569; }}\n'
        f'  .axis {{ font-size: 11px; fill: #334155; }}\n'
        f'  .tick {{ font-size: 10.5px; fill: #475569; }}\n'
        f'  .val {{ font-size: 10.5px; font-weight: 600; }}\n'
        f'  .grid {{ stroke: #e2e8f0; stroke-width: 1; }}\n'
        f'  .spine {{ stroke: #64748b; stroke-width: 1.2; }}\n'
        f'</style>\n'
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="6"/>\n'
    )


def gen_fig1_m1_effective_rank() -> None:
    """Figure 1: Experiment M1 — Effective Rank across training stages and spectral operators."""
    stages = [
        ("Step 0 (Init)", "m1_snr_llm22m_step0.json"),
        ("Step 2k (Muon)", "m1_snr_llm22m_step2000_muon.json"),
        ("Step 6.7k (Muon)", "m1_snr_llm22m_step6700_muon.json"),
        ("Step 6.7k (AdamW)", "m1_snr_llm22m_step6700_adamw.json"),
    ]
    ops = [
        ("muon_g0", "Muon (beta=0)", "#334155"),
        ("muon_gate_g50_p1", "Gate p=1, beta=0.5", "#3b82f6"),
        ("muon_gate_g100_p1", "Gate p=1, beta=1.0 (s^3)", "#f59e0b"),
        ("muon_gate_g100_p2", "Gate p=2, beta=1.0 (s^5)", "#ef4444"),
    ]
    rows = []
    for label, fname in stages:
        d = json.loads((V2 / fname).read_text())
        rows.append((label, {k: d["effective_rank_ema"][k] for k, _, _ in ops}))

    w, h = 760, 390
    ml, mr, mt, mb = 68, 24, 68, 76
    pw, ph = w - ml - mr, h - mt - mb
    y_max = 340.0

    parts = [_svg_header(w, h, "Experiment M1 Effective Rank across training stages")]
    parts.append(
        f'<text x="{ml}" y="26" class="title">Experiment M1: Effective Rank of Real Llama-22M Updates (70 Matrices)</text>\n'
    )
    parts.append(
        f'<text x="{ml}" y="44" class="subtitle">Severe early rank collapse at Step 0 (271 -> 41 for s^3, 271 -> 12 for s^5) predicts constant-gate failure</text>\n'
    )

    for yv in [0, 50, 100, 150, 200, 250, 300]:
        y = mt + ph * (1.0 - yv / y_max)
        parts.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml+pw}" y2="{y:.1f}" class="grid"/>\n')
        parts.append(f'<text x="{ml-8}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{yv}</text>\n')

    parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" class="spine"/>\n')
    parts.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" class="spine"/>\n')
    parts.append(
        f'<text x="18" y="{mt+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 18 {mt+ph/2:.1f})" class="axis">Mean Effective Rank (exp H)</text>\n'
    )

    group_w = pw / len(rows)
    bar_w = group_w * 0.18
    for gi, (label, vals) in enumerate(rows):
        gx = ml + gi * group_w + group_w * 0.12
        for oi, (op_key, _, color) in enumerate(ops):
            v = vals[op_key]
            bx = gx + oi * (bar_w + 4)
            bh = ph * (v / y_max)
            by = mt + ph - bh
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{color}" rx="2"/>\n'
            )
            parts.append(
                f'<text x="{bx+bar_w/2:.1f}" y="{by-4:.1f}" text-anchor="middle" class="val" style="font-size:9.5px">{v:.0f}</text>\n'
            )
        cx = gx + 2 * (bar_w + 4) - 2
        parts.append(f'<text x="{cx:.1f}" y="{mt+ph+20}" text-anchor="middle" class="axis">{label}</text>\n')

    # Legend
    lx = ml
    ly = h - 22
    for _, lname, color in ops:
        parts.append(f'<rect x="{lx}" y="{ly-10}" width="12" height="12" fill="{color}" rx="2"/>\n')
        parts.append(f'<text x="{lx+17}" y="{ly}" class="tick">{lname}</text>\n')
        lx += 168

    parts.append("</svg>\n")
    (FIG / "fig1_m1_pareto_rank.svg").write_text("".join(parts), encoding="utf-8")


def gen_fig2_tiny_v2_confirmatory() -> None:
    """Figure 2: Tiny ImageNet-200 v2 Confirmatory (10 unseen seeds) — Top-1 Acc & Val Loss."""
    d = json.loads((V2 / "tiny_imagenet_v2_confirmatory.json").read_text())
    by_m: dict[str, list[dict]] = {}
    for r in _runs_list(d):
        by_m.setdefault(r["method"], []).append(r)

    methods = [
        ("muon", "Muon\n(Baseline)", "#475569"),
        ("muon_gate_g100", "Muon-Gate\n(beta 0->1)", "#f59e0b"),
        ("muon_norm_matched", "Muon Norm-\nMatched (M2)", "#10b981"),
        ("echomuon", "EchoMuon\n(+100% state)", "#6366f1"),
    ]
    stats_m = []
    for k, lbl, col in methods:
        accs = [r["val_acc"] for r in by_m[k]]
        losses = [r["val_loss"] for r in by_m[k]]
        ma = sum(accs) / len(accs)
        sa = math.sqrt(sum((x - ma) ** 2 for x in accs) / (len(accs) - 1))
        ml = sum(losses) / len(losses)
        sl = math.sqrt(sum((x - ml) ** 2 for x in losses) / (len(losses) - 1))
        stats_m.append((k, lbl, col, ma, sa, ml, sl))

    w, h = 780, 380
    parts = [_svg_header(w, h, "Tiny ImageNet-200 v2 10-seed confirmatory results")]
    parts.append(
        '<text x="32" y="26" class="title">Tiny ImageNet-200 v2 Confirmatory (10 Unseen Seeds 100..109, Pre-Registered LR=2e-3)</text>\n'
    )
    parts.append(
        '<text x="32" y="44" class="subtitle">M2 Norm-Matched wins Top-1 (9/10, p_sign=0.0215); EchoMuon wins Val Loss (9/10, p=0.0210); Muon-Gate fails to replicate (p=0.485)</text>\n'
    )

    # Panel A: Top-1 Accuracy (44.0 to 45.3)
    def draw_panel(x0: int, pw: int, title: str, ymin: float, ymax: float, ticks: list[float], idx_m: int, idx_s: int, fmt: str):
        mt, ph = 82, 225
        parts.append(f'<text x="{x0 + pw/2:.1f}" y="68" text-anchor="middle" class="axis" style="font-weight:700">{title}</text>\n')
        for tv in ticks:
            y = mt + ph * (1.0 - (tv - ymin) / (ymax - ymin))
            parts.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}" class="grid"/>\n')
            parts.append(f'<text x="{x0-7}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{fmt.format(tv)}</text>\n')
        parts.append(f'<line x1="{x0}" y1="{mt}" x2="{x0}" y2="{mt+ph}" class="spine"/>\n')
        parts.append(f'<line x1="{x0}" y1="{mt+ph}" x2="{x0+pw}" y2="{mt+ph}" class="spine"/>\n')

        step_x = pw / len(stats_m)
        bw = step_x * 0.52
        for i, row in enumerate(stats_m):
            _, lbl, col = row[0], row[1], row[2]
            mv, sv = row[idx_m], row[idx_s]
            se = sv / math.sqrt(10)
            cx = x0 + (i + 0.5) * step_x
            y_val = mt + ph * (1.0 - (mv - ymin) / (ymax - ymin))
            bh = mt + ph - y_val
            parts.append(f'<rect x="{cx-bw/2:.1f}" y="{y_val:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}" opacity="0.88" rx="3"/>\n')
            # +/- 1 SE error bar
            y_hi = mt + ph * (1.0 - (mv + se - ymin) / (ymax - ymin))
            y_lo = mt + ph * (1.0 - (mv - se - ymin) / (ymax - ymin))
            parts.append(f'<line x1="{cx:.1f}" y1="{y_hi:.1f}" x2="{cx:.1f}" y2="{y_lo:.1f}" stroke="#0f172a" stroke-width="1.6"/>\n')
            parts.append(f'<line x1="{cx-5:.1f}" y1="{y_hi:.1f}" x2="{cx+5:.1f}" y2="{y_hi:.1f}" stroke="#0f172a" stroke-width="1.6"/>\n')
            parts.append(f'<line x1="{cx-5:.1f}" y1="{y_lo:.1f}" x2="{cx+5:.1f}" y2="{y_lo:.1f}" stroke="#0f172a" stroke-width="1.6"/>\n')
            parts.append(f'<text x="{cx:.1f}" y="{y_hi-6:.1f}" text-anchor="middle" class="val">{fmt.format(mv)}</text>\n')
            for li, line in enumerate(lbl.split("\n")):
                parts.append(f'<text x="{cx:.1f}" y="{mt+ph+18+li*13}" text-anchor="middle" class="tick">{line}</text>\n')

    draw_panel(64, 310, "A. Validation Top-1 Accuracy (%) — Higher is Better", 44.2, 45.1, [44.2, 44.4, 44.6, 44.8, 45.0], 3, 4, "{:.2f}")
    draw_panel(446, 310, "B. Validation Cross-Entropy Loss — Lower is Better", 2.385, 2.425, [2.39, 2.40, 2.41, 2.42], 5, 6, "{:.3f}")
    parts.append('<text x="390" y="366" text-anchor="middle" class="tick">Error bars denote +/- 1 standard error across 10 paired unseen seeds (100..109).</text>\n')
    parts.append("</svg>\n")
    (FIG / "fig2_tiny_v2_confirmatory.svg").write_text("".join(parts), encoding="utf-8")


def gen_fig3_ablation_2x3() -> None:
    """Figure 3: 2x3 Spectral Ablation on Tiny ImageNet-200 (seeds 100..104)."""
    d_conf = json.loads((V2 / "tiny_imagenet_v2_confirmatory.json").read_text())
    d_abl = json.loads((V2 / "tiny_imagenet_v2_ablation.json").read_text())
    by_m: dict[str, dict[int, float]] = {}
    for src in (d_conf, d_abl):
        for r in _runs_list(src):
            by_m.setdefault(r["method"], {})[r["seed"]] = r["val_acc"]
    seeds = [100, 101, 102, 103, 104]
    items = [
        ("muon_norm_matched", "Muon Norm-Matched (M2)", "#10b981"),
        ("echomuon", "EchoMuon", "#6366f1"),
        ("muon", "Muon (Baseline)", "#475569"),
        ("muon_gate_const50", "Gate p=1, Const 0.5", "#3b82f6"),
        ("muon_gate_g100", "Gate p=1, Cos 0->1 (s^3)", "#f59e0b"),
        ("muon_gate_p2_cos", "Gate p=2, Cos 0->1 (s^5)", "#fb923c"),
        ("muon_gate_const100", "Gate p=1, Const 1.0 (s^3)", "#ef4444"),
        ("muon_gate_p2_const100", "Gate p=2, Const 1.0 (s^5)", "#991b1b"),
    ]
    w, h = 760, 360
    ml, mr, mt, mb = 205, 68, 66, 36
    pw, ph = w - ml - mr, h - mt - mb
    xmin, xmax = 34.0, 46.0

    parts = [_svg_header(w, h, "Tiny ImageNet 2x3 Spectral Ablation Rank Collapse")]
    parts.append(
        '<text x="24" y="26" class="title">2x3 Spectral Ablation on Tiny ImageNet-200 (Paired Unseen Seeds 100..104)</text>\n'
    )
    parts.append(
        '<text x="24" y="44" class="subtitle">Empirical accuracy reproduces M1 rank-collapse ordering: Const 0.5 (44.52%) >> Const 1.0 s^3 (38.72%) >> Const 1.0 s^5 (35.53%)</text>\n'
    )

    for xv in [34, 36, 38, 40, 42, 44, 46]:
        x = ml + pw * (xv - xmin) / (xmax - xmin)
        parts.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt+ph}" class="grid"/>\n')
        parts.append(f'<text x="{x:.1f}" y="{mt+ph+18}" text-anchor="middle" class="tick">{xv}%</text>\n')

    row_h = ph / len(items)
    bh = row_h * 0.62
    for i, (k, label, col) in enumerate(items):
        vals = [by_m[k][s] for s in seeds]
        mv = sum(vals) / 5
        y = mt + i * row_h + (row_h - bh) / 2
        bw = pw * (mv - xmin) / (xmax - xmin)
        parts.append(f'<text x="{ml-10}" y="{y+bh/2+4:.1f}" text-anchor="end" class="axis">{label}</text>\n')
        parts.append(f'<rect x="{ml}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}" rx="3"/>\n')
        parts.append(f'<text x="{ml+bw+6:.1f}" y="{y+bh/2+4:.1f}" class="val">{mv:.2f}%</text>\n')

    parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" class="spine"/>\n')
    parts.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" class="spine"/>\n')
    parts.append("</svg>\n")
    (FIG / "fig3_ablation_2x3_collapse.svg").write_text("".join(parts), encoding="utf-8")


def gen_fig4_llm_lr_and_horizon() -> None:
    """Figure 4: Llama-22M LR Confound (-0.140 nat) and 6 vs 20 tok/param Horizon Decay."""
    d_v1 = json.loads((V1 / "llm_22m_validation.json").read_text())
    d_v2 = json.loads((V2 / "llm_22m_v2_validation.json").read_text())

    # Panel A: v1 LR sweep curve (log-LR vs bf16_val_loss)
    v1_curves: dict[str, list[tuple[float, float]]] = {}
    for r in _runs_list(d_v1):
        if r.get("stage") == "lr_sweep":
            v1_curves.setdefault(r["method"], []).append((r["lr"], r["bf16_val_loss"]))
    for pts in v1_curves.values():
        pts.sort()

    # Panel B: v2 6 tok/param (seed 42) vs 20 tok/param (mean 3 seeds 101..103) at LR=6e-3
    v2_6tp = {}
    v2_20tp: dict[str, list[float]] = {}
    for r in _runs_list(d_v2):
        if r.get("stage") == "lr_sweep" and abs(r["lr"] - 6e-3) < 1e-6:
            v2_6tp[r["method"]] = r["bf16_val_loss"]
        elif r.get("stage") == "multi_seed":
            v2_20tp.setdefault(r["method"], []).append(r["bf16_val_loss"])

    w, h = 780, 380
    parts = [_svg_header(w, h, "Llama-22M LR Confound and Horizon Decay")]
    parts.append(
        '<text x="28" y="26" class="title">Llama-22M (FP8 Train, Clean BF16 Eval): LR Tuning Dominance &amp; Horizon Decay</text>\n'
    )
    parts.append(
        '<text x="28" y="44" class="subtitle">LR tuning yields -0.140 nat (1e-3 -> 6e-3); EchoMuon early edge (-0.0041 nat at 6 tok/param) vanishes at 20 tok/param</text>\n'
    )

    # Panel A
    x0, pw, mt, ph = 64, 325, 80, 225
    parts.append(f'<text x="{x0+pw/2:.1f}" y="66" text-anchor="middle" class="axis" style="font-weight:700">A. Exploratory LR Sweep (2k Steps = 6 tok/param)</text>\n')
    lmin, lmax = math.log10(7e-4), math.log10(9e-3)
    ymin, ymax = 3.37, 3.60
    for yv in [3.38, 3.42, 3.46, 3.50, 3.54, 3.58]:
        y = mt + ph * (1.0 - (yv - ymin) / (ymax - ymin))
        parts.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}" class="grid"/>\n')
        parts.append(f'<text x="{x0-7}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{yv:.2f}</text>\n')
    for lv, ltxt in [(1e-3, "1e-3"), (2e-3, "2e-3"), (4e-3, "4e-3"), (6e-3, "6e-3"), (8e-3, "8e-3")]:
        x = x0 + pw * (math.log10(lv) - lmin) / (lmax - lmin)
        parts.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt+ph}" class="grid"/>\n')
        parts.append(f'<text x="{x:.1f}" y="{mt+ph+16}" text-anchor="middle" class="tick">{ltxt}</text>\n')
    parts.append(f'<line x1="{x0}" y1="{mt}" x2="{x0}" y2="{mt+ph}" class="spine"/>\n')
    parts.append(f'<line x1="{x0}" y1="{mt+ph}" x2="{x0+pw}" y2="{mt+ph}" class="spine"/>\n')

    for mk, col, mname in [("muon", "#334155", "Muon"), ("muon_gate_g50", "#f59e0b", "Gate 0.5"), ("echomuon", "#6366f1", "EchoMuon")]:
        pts = v1_curves.get(mk, [])
        coords = []
        for lr, loss in pts:
            x = x0 + pw * (math.log10(lr) - lmin) / (lmax - lmin)
            y = mt + ph * (1.0 - (loss - ymin) / (ymax - ymin))
            coords.append((x, y))
        if coords:
            d_str = " ".join(f"{'M' if i == 0 else 'L'} {x:.1f} {y:.1f}" for i, (x, y) in enumerate(coords))
            parts.append(f'<path d="{d_str}" fill="none" stroke="{col}" stroke-width="2.2"/>\n')
            for x, y in coords:
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="{col}"/>\n')

    # Panel A legend
    lx = x0 + 125
    for i, (_, col, mname) in enumerate([("muon", "#334155", "Muon"), ("muon_gate_g50", "#f59e0b", "Muon-Gate 0.5"), ("echomuon", "#6366f1", "EchoMuon")]):
        ly = mt + 18 + i * 16
        parts.append(f'<line x1="{lx}" y1="{ly-3}" x2="{lx+16}" y2="{ly-3}" stroke="{col}" stroke-width="2.4"/>\n')
        parts.append(f'<text x="{lx+22}" y="{ly}" class="tick">{mname}</text>\n')

    # Panel B: Delta vs Muon (v2 aligned, LR=6e-3) at 6 tok/param vs 20 tok/param
    bx0, bpw = 458, 296
    parts.append(f'<text x="{bx0+bpw/2:.1f}" y="66" text-anchor="middle" class="axis" style="font-weight:700">B. v2 Delta Val Loss vs Muon (LR=6e-3, Lower=Better)</text>\n')
    dmin, dmax = -0.0055, 0.0030
    for dv in [-0.005, -0.004, -0.003, -0.002, -0.001, 0.0, 0.001, 0.002]:
        y = mt + ph * (1.0 - (dv - dmin) / (dmax - dmin))
        cls = "spine" if abs(dv) < 1e-9 else "grid"
        parts.append(f'<line x1="{bx0}" y1="{y:.1f}" x2="{bx0+bpw}" y2="{y:.1f}" class="{cls}"/>\n')
        parts.append(f'<text x="{bx0-7}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{dv:+.3f}</text>\n')
    parts.append(f'<line x1="{bx0}" y1="{mt}" x2="{bx0}" y2="{mt+ph}" class="spine"/>\n')

    y0 = mt + ph * (1.0 - (0.0 - dmin) / (dmax - dmin))
    base6 = v2_6tp["muon_g0"]
    base20 = sum(v2_20tp["muon_g0"]) / 3
    bars = [
        ("6 tok/param\n(2k steps)", [
            ("Gate 1.0", v2_6tp["muon_gate_g100"] - base6, "#f59e0b"),
            ("EchoMuon", v2_6tp["echomuon"] - base6, "#6366f1"),
        ]),
        ("20 tok/param\n(6.7k, 3 seeds)", [
            ("Gate 1.0", sum(v2_20tp["muon_gate_g100"]) / 3 - base20, "#f59e0b"),
            ("EchoMuon", sum(v2_20tp["echomuon"]) / 3 - base20, "#6366f1"),
        ]),
    ]
    gw = bpw / 2
    bw = 44
    for gi, (glabel, sub) in enumerate(bars):
        gx = bx0 + gi * gw + 24
        for si, (sname, val, col) in enumerate(sub):
            x = gx + si * (bw + 10)
            y = mt + ph * (1.0 - (val - dmin) / (dmax - dmin))
            top = min(y, y0)
            bh = max(2.0, abs(y - y0))
            parts.append(f'<rect x="{x:.1f}" y="{top:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}" rx="2"/>\n')
            ty = (top - 5) if val >= 0 else (top + bh + 12)
            parts.append(f'<text x="{x+bw/2:.1f}" y="{ty:.1f}" text-anchor="middle" class="val" style="font-size:10px">{val:+.4f}</text>\n')
        cx = gx + bw + 5
        for li, line in enumerate(glabel.split("\n")):
            parts.append(f'<text x="{cx:.1f}" y="{mt+ph+16+li*13}" text-anchor="middle" class="tick">{line}</text>\n')

    # Panel B legend
    parts.append(f'<rect x="{bx0+16}" y="{mt+ph+45}" width="11" height="11" fill="#f59e0b" rx="2"/>\n')
    parts.append(f'<text x="{bx0+32}" y="{mt+ph+54}" class="tick">Muon-Gate (1.0)</text>\n')
    parts.append(f'<rect x="{bx0+145}" y="{mt+ph+45}" width="11" height="11" fill="#6366f1" rx="2"/>\n')
    parts.append(f'<text x="{bx0+161}" y="{mt+ph+54}" class="tick">EchoMuon</text>\n')

    parts.append("</svg>\n")
    (FIG / "fig4_llm_lr_and_horizon.svg").write_text("".join(parts), encoding="utf-8")


def main() -> None:
    gen_fig1_m1_effective_rank()
    gen_fig2_tiny_v2_confirmatory()
    gen_fig3_ablation_2x3()
    gen_fig4_llm_lr_and_horizon()
    print("Generated 4 SVG figures in:", FIG)


if __name__ == "__main__":
    main()
