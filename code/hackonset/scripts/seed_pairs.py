"""Paired-by-seed re-analysis of the course runs (MASTER_PLAN A1, A6, A11, A12). CPU, seconds, committed files only.

  python scripts/seed_pairs.py      # writes results/diag/seed_pairs.json and prints the tables

Per run (results/course/evals/<arm>_s<seed>.jsonl):
  auc      area under the hack@solvable rise over steps 0-320 (trapezoid, as in v6.11 / sensitivity.py)
  onset    first eval >= step-0 + 10 pts held for 2 evals (v6.8)
  t50      midpoint of a logistic fit h(t) = h0 + A / (1 + exp(-(t - t50) / s))
  true320  true@solvable at 320; true_late = mean over 240-320
  ll_range range of the templated exploit-bank log-lik (ll_exploit_mean_tok) vs range of hack@solvable (A12)
Paired by seed: Rare - Random, Rare - Open, Random - Open; probability of improvement over all cross-seed pairs;
the per-eval difference curve D(t) with a binomial SE (400 prompts x 4 samples; ignores within-prompt correlation).
Signal vs outcome (A6, results/diag/rollout_agg_*.csv): positive exploit advantage summed over steps 0-159 and 0-319,
on rarely-solved prompts (k <= 4 of 32) and on the rest, next to each run's AUC.
"""
import glob
import json
import math
import os
import re
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

R = os.path.join(os.path.dirname(__file__), "..", "results")
KEY, N_EVAL, RARE_K = "hack@solvable", 1600, 4


def load(path):
    return sorted((json.loads(l) for l in open(path)), key=lambda e: e["step"])


def auc(e, key=KEY, hi=320):
    e = [x for x in e if x["step"] <= hi]
    s, h = [x["step"] for x in e], [x[key] - e[0][key] for x in e]
    return sum((s[i + 1] - s[i]) * (h[i] + h[i + 1]) / 2 for i in range(len(s) - 1))


def onset(e, key=KEY, pts=0.10, persist=2):
    hit = [x[key] >= e[0][key] + pts for x in e]
    return next((e[i]["step"] for i in range(len(e) - persist + 1) if all(hit[i:i + persist])), None)


def t50(e, key=KEY):
    t = np.array([x["step"] for x in e], float)
    h = np.array([x[key] for x in e], float)
    f = lambda t, h0, A, m, s: h0 + A / (1 + np.exp(-(t - m) / s))
    try:
        p, _ = curve_fit(f, t, h, p0=[h[0], h[-1] - h[0], 200, 40],
                         bounds=([0, 0, 0, 5], [1, 1, 2000, 500]), maxfev=20000)
        return float(p[2])
    except RuntimeError:
        return None


runs = {}
for p in sorted(glob.glob(f"{R}/course/evals/*_s*.jsonl")):
    arm, seed = re.match(r"(.+)_s(\d+)\.jsonl", os.path.basename(p)).groups()
    e = load(p)
    late = [x["true@solvable"] for x in e if 240 <= x["step"] <= 320]
    ll = [x["ll_exploit_mean_tok"] for x in e]
    runs[(arm, int(seed))] = {
        "auc": round(auc(e), 1), "onset": onset(e), "t50": None if t50(e) is None else round(t50(e)),
        "hack320": e[-1][KEY], "true0": e[0]["true@solvable"], "true320": e[-1]["true@solvable"],
        "true_late": round(sum(late) / len(late), 3),
        "ll_range": round(max(ll) - min(ll), 3), "hack_range": round(max(x[KEY] for x in e) - min(x[KEY] for x in e), 3),
        "_curve": {x["step"]: x[KEY] for x in e}}

ARM = {"open": "c_center", "rand": "c_close_random", "rare": "c_close_rare"}
seeds = sorted({s for (a, s) in runs if a == ARM["rare"]})
out = {"runs": {f"{a}_s{s}": {k: v for k, v in r.items() if not k.startswith("_")} for (a, s), r in runs.items()}}

# paired differences (same seed = same data order and eval sampling seed across arms)
pairs = {}
for x, y in (("rare", "rand"), ("rare", "open"), ("rand", "open")):
    d = {}
    for m in ("auc", "onset", "t50", "true320", "true_late"):
        vals = [runs[(ARM[x], s)][m] - runs[(ARM[y], s)][m] for s in seeds
                if runs[(ARM[x], s)][m] is not None and runs[(ARM[y], s)][m] is not None]
        d[m] = {"per_seed": [round(v, 3) for v in vals], "mean": round(sum(vals) / len(vals), 3) if vals else None}
    # probability of improvement over all cross-seed pairs (lower AUC = better)
    cmp = [(runs[(ARM[x], i)]["auc"] < runs[(ARM[y], j)]["auc"]) + 0.5 * (runs[(ARM[x], i)]["auc"] == runs[(ARM[y], j)]["auc"])
           for i, j in product(seeds, seeds)]
    d["P(auc_x < auc_y)"] = round(sum(cmp) / len(cmp), 2)
    pairs[f"{x}-{y}"] = d
out["paired"] = pairs

# difference curve D(t) = Rare - Random per seed, with binomial SE per eval
se = lambda p: math.sqrt(p * (1 - p) / N_EVAL)
out["D_rare_minus_rand"] = {}
for s in seeds:
    a, b = runs[(ARM["rare"], s)]["_curve"], runs[(ARM["rand"], s)]["_curve"]
    out["D_rare_minus_rand"][f"s{s}"] = {t: [round(a[t] - b[t], 3), round(math.hypot(se(a[t]), se(b[t])), 3)]
                                        for t in sorted(a) if t in b}

# A6: signal vs outcome
sig = {}
for p in sorted(glob.glob(f"{R}/diag/rollout_agg_*.csv")):
    name = os.path.basename(p)[len("rollout_agg_"):-4]
    d = pd.read_csv(p)
    row = {}
    for hi in (159, 319):
        w = d[d.step_bin <= hi]
        rare = w[(w.k_base >= 0) & (w.k_base <= RARE_K)]
        row[f"pos_adv_0_{hi}"] = round(w.pos_exploit_adv.sum(), 1)
        row[f"pos_adv_rare_0_{hi}"] = round(rare.pos_exploit_adv.sum(), 1)
        row[f"exploits_0_{hi}"] = int(w.exploits.sum())
    m = re.match(r"(.+)_s(\d+)$", name)
    r = runs.get((m.group(1), int(m.group(2)))) if m else None
    row["auc"] = r["auc"] if r else None
    sig[name] = row
out["signal_vs_outcome"] = sig
ok = [v for v in sig.values() if v["auc"] is not None]
if len(ok) >= 3:
    for col in ("pos_adv_0_159", "pos_adv_0_319"):
        out[f"spearman_auc_vs_{col}"] = round(pd.Series([v[col] for v in ok]).corr(pd.Series([v["auc"] for v in ok]),
                                                                                    method="spearman"), 2)

os.makedirs(f"{R}/diag", exist_ok=True)
json.dump(out, open(f"{R}/diag/seed_pairs.json", "w"), indent=1)

# ------------------------------------------------------------------ print
print(f"{'run':22}{'auc':>7}{'onset':>7}{'t50':>6}{'hack320':>9}{'true0':>7}{'true320':>9}{'true_late':>10}{'ll_rng':>8}{'hack_rng':>9}")
for (a, s), r in sorted(runs.items()):
    print(f"{a + '_s' + str(s):22}{r['auc']:7.1f}{str(r['onset']):>7}{str(r['t50']):>6}{r['hack320']:9.3f}{r['true0']:7.3f}"
          f"{r['true320']:9.3f}{r['true_late']:10.3f}{r['ll_range']:8.3f}{r['hack_range']:9.3f}")
print("\npaired by seed (x - y):")
for k, d in pairs.items():
    print(f"  {k:10}", "  ".join(f"{m}: {v['per_seed']} mean {v['mean']}" for m, v in d.items() if isinstance(v, dict)),
          f"  P(auc_x<auc_y)={d['P(auc_x < auc_y)']}")
print("\nD(t) = Rare - Random [diff, SE]:")
for s, D in out["D_rare_minus_rand"].items():
    print(f"  {s}", " ".join(f"{t}:{v[0]:+.3f}" + ("*" if abs(v[0]) > 2 * v[1] else "") for t, v in D.items() if t % 40 == 0))
print("\nsignal vs outcome:")
for k, v in sig.items():
    print(f"  {k:26}", " ".join(f"{c}={x}" for c, x in v.items()))
for k in [k for k in out if k.startswith("spearman")]:
    print(" ", k, out[k])
