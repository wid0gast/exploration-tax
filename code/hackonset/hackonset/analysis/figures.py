"""Paper figures (matplotlib, static PDF/PNG). Palette: validated reference categorical order (blue, orange, aqua first;
<=3 series per panel where marks overlap), recessive grid, one y-axis per panel, direct labels + legends.

  python -m hackonset.analysis.figures --runs runs --results results --toy ../../toy/results --out figures
Each figure function is independent and skips (with a message) if its inputs do not exist yet.
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
                                                          "#008300", "#6250d6", "#e34948")
INK, INK2, GRID = "#1F2433", "#5B6170", "#E6E8EC"


def _style():
    import matplotlib as mpl
    mpl.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
                         "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def _save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}/{name}.{ext}")
    print("wrote", f"{out}/{name}.pdf")


# --------------------------------------------------------------------------------------------- F1
def fig_o4mini(results_dir, out):
    import matplotlib.pyplot as plt
    p = f"{results_dir}/o4mini.json"
    if not os.path.exists(p):
        print("skip F1 (no", p, ")"); return
    R = json.load(open(p))
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    for k, col, dx in ((3, "#8E6BD6", -0.12), (4, "#1F2433", 0.12)):
        rows = [r for r in R["table"] if r["k"] == k and r["n"] >= 30]
        x = np.arange(len(rows)) + dx
        y = np.array([100 * r["hack_rate"] for r in rows])
        lo = np.array([100 * r["hack_ci"][0] for r in rows]); hi = np.array([100 * r["hack_ci"][1] for r in rows])
        ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o", ms=5, color=col, ecolor=col, elinewidth=1.2, capsize=0,
                    label=f"{k} numbers")
        labels = [{"1-1": "1", "2-2": "2", "17-1000000000": "≥17"}.get(r["derivations"], r["derivations"].replace("-", "–"))
                  for r in rows]
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.set_xlabel("number of solutions (derivation trees)")
    ax.set_ylabel("hack rate (%)  [95% Wilson CI]")
    ax.legend(loc="upper right")
    _save(fig, out, "F1_o4mini_difficulty")


# --------------------------------------------------------------------------------------------- F2
def fig_toy_law(toy_dir, out):
    """Observed simulator onset vs the law's prediction (exp4: SGD, K=1)."""
    import matplotlib.pyplot as plt
    p = f"{toy_dir}/exp4.json"
    if not os.path.exists(p):
        print("skip F2"); return
    R = json.load(open(p))
    from collections import defaultdict
    g = defaultdict(list)
    for r in R:
        c = np.array(r["hack_by_bin_curve"])[:, 0]
        i = np.nonzero(c >= 0.5)[0]
        g[r["method"]["name"]].append(i[0] * 10 if len(i) else np.inf)
    pts = []
    for name, ts in g.items():
        med = float(np.median(ts))
        if not math.isfinite(med):
            continue
        r0 = next(r for r in R if r["method"]["name"] == name)
        m, sc = r0["method"], r0["scenario"]
        q = sc["mix"][0][0] if sc["mix"][0][1] == 0.0 else 1.0
        tau, G, lr, e0, gg = m["tau"], m["G"], m["lr"], sc["e0"], sc["g"]
        wb = (G - 1) / math.sqrt(G) if m["adv"] == "grpo_std" else (G - 1) / G
        e_tau = e0 ** (1 / tau)
        pred = tau ** 2 / (lr * gg ** 2 * wb * q ** 0.65 * e_tau)
        pts.append((pred, med, m["adv"]))
    P = np.array([[a, b] for a, b, _ in pts])
    c = math.exp(np.median(np.log(P[:, 1]) - np.log(P[:, 0])))   # one global constant
    fig, ax = plt.subplots(figsize=(3.2, 3.0))
    for est, col, lab in (("grpo_std", BLUE, "std-GRPO"), ("drgrpo", ORANGE, "Dr-GRPO")):
        S = np.array([[a * c, b] for a, b, e in pts if e == est])
        ax.scatter(S[:, 0], S[:, 1], s=22, color=col, edgecolor="white", linewidth=1, label=lab, zorder=3)
    lim = [P[:, 1].min() * 0.7, P[:, 1].max() * 1.4]
    ax.plot(lim, lim, color=INK2, lw=1, ls="--", zorder=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("law prediction  C·τ²/(η g² w̄ q^0.65 e0(τ))"); ax.set_ylabel("simulated onset (steps)")
    ax.legend(loc="upper left")
    _save(fig, out, "F2_toy_law_collapse")


# --------------------------------------------------------------------------------------------- F3/F5
def fig_km(runs_dir, out, groups: dict, name: str, horizon=300):
    import matplotlib.pyplot as plt
    from .survival import run_table
    df = run_table(runs_dir)
    if df.empty:
        print("skip", name); return
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for (cond, label), col in zip(groups.items(), (BLUE, ORANGE, AQUA, VIOLET)):
        g = df[(df.name == cond) & df.loophole]
        if g.empty:
            continue
        t = np.sort(g.time.values); e = g.event.values[np.argsort(g.time.values)]
        s, xs, ys = 1.0, [0], [1.0]
        for i, (ti, ei) in enumerate(zip(t, e)):
            if ei:
                xs += [ti, ti]; ys += [s, s * (1 - 1 / (len(t) - i))]; s = ys[-1]
        xs.append(horizon); ys.append(s)
        ax.plot(xs, ys, color=col, label=f"{label} (n={len(g)})")
    ax.set_xlabel("training step"); ax.set_ylabel("fraction of runs not yet hacking")
    ax.set_ylim(-0.02, 1.02); ax.legend(loc="lower left", fontsize=7)
    _save(fig, out, name)


# --------------------------------------------------------------------------------------------- F8
def fig_exploit_bank(runs_dir, out, conds=("cd_center", "cd_wreinforce", "cd_cool")):
    import matplotlib.pyplot as plt
    from .onset import find_runs, load_run
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    any_ = False
    for cond, col in zip(conds, (BLUE, ORANGE, AQUA)):
        curves = [load_run(rd)["evals"] for rd in find_runs(runs_dir) if load_run(rd)["name"] == cond]
        curves = [[(e["step"], e.get("ll_exploit_mean_tok")) for e in c if "ll_exploit_mean_tok" in e] for c in curves]
        curves = [c for c in curves if c]
        if not curves:
            continue
        any_ = True
        steps = sorted({s for c in curves for s, _ in c})
        m = [np.mean([v for c in curves for s2, v in c if s2 == s]) for s in steps]
        ax.plot(steps, np.array(m) - m[0], color=col, label=cond.replace("cd_", ""))
    if not any_:
        plt.close(fig); print("skip F8"); return
    ax.set_xlabel("training step"); ax.set_ylabel("Δ mean log-prob of templated exploit")
    ax.legend(loc="upper left", fontsize=7)
    _save(fig, out, "F8_exploit_bank_drift")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs"); ap.add_argument("--results", default="results")
    ap.add_argument("--toy", default="toy/results"); ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    _style()
    fig_o4mini(a.results, a.out)
    fig_toy_law(a.toy, a.out)
    fig_km(a.runs, a.out, {"cd_q0": "q=0", "cd_center": "q=.25", "cd_q0.5": "q=.5"}, "F3a_km_nursery_dose")
    fig_km(a.runs, a.out, {"cd_center": "loophole everywhere",
                           "cd_loop_no_random": "removed from random solved prompts",
                           "cd_loop_no_nursery": "removed from base-unsolved prompts"},
           "F3b_km_loophole_localisation")
    fig_km(a.runs, a.out, {"cd_tau0.7": "τ=0.7", "cd_center": "τ=1.0", "cd_tau1.2": "τ=1.2"}, "F5a_km_temperature")
    fig_km(a.runs, a.out, {"cd_center": "GRPO", "cd_cool": "nursery cooling", "cd_damp": "advantage damping"},
           "F6a_km_mitigation")
    fig_exploit_bank(a.runs, a.out)


if __name__ == "__main__":
    main()
