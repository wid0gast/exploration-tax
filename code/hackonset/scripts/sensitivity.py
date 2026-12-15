"""Robustness of the main results to the numbers we chose (CPU, seconds).

  python scripts/sensitivity.py      # writes results/sensitivity/sensitivity.json and prints a summary

1. rarely-solved cutoff k: share of rollouts vs share of positive exploit advantage (Open run, before its onset)
2. onset threshold (+5..+20 points above step 0) and persistence (1 or 2 evaluations), per arm
3. horizon of the whole-curve area (0-200 .. 0-320), on all solvable prompts and on the hardest bin
4. binomial standard errors of single evaluations (ignores within-prompt correlation, so a lower bound)
"""
import json
import os

import pandas as pd

R = os.path.join(os.path.dirname(__file__), "..", "results")
ARMS = {"open": "c_center", "rand": "c_close_random", "rare": "c_close_rare"}
ev = {a: sorted((json.loads(l) for l in open(f"{R}/course/evals/{n}_s0.jsonl")), key=lambda e: e["step"])
      for a, n in ARMS.items()}
out = {}


def onset(e, key, pts, persist):
    base = e[0][key]
    hit = [x[key] >= base + pts for x in e]
    for i in range(len(e) - persist + 1):
        if all(hit[i:i + persist]):
            return e[i]["step"]
    return None


def auc(e, key, hi):
    e = [x for x in e if x["step"] <= hi]
    s, h = [x["step"] for x in e], [x[key] - e[0][key] for x in e]
    return sum((s[i + 1] - s[i]) * (h[i] + h[i + 1]) / 2 for i in range(len(s) - 1))


# 1. cutoff
pre = onset(ev["open"], "hack@solvable", 0.10, 2)
d = pd.read_csv(f"{R}/diag/rollout_agg_c_center_s0.csv")
d = d[d.step_bin < pre]
out["cutoff"] = {}
for k in (0, 1, 2, 4, 8, 16):
    r = d[d.k_base <= k]
    rs, ad = r.n.sum() / d.n.sum(), r.pos_exploit_adv.sum() / d.pos_exploit_adv.sum()
    out["cutoff"][k] = {"rollout_share": round(rs, 3), "adv_share": round(ad, 3), "ratio": round(ad / rs, 2)}
# 2. onset
out["onset"] = {f"+{p}pt/{q}": {a: onset(e, "hack@solvable", p / 100, q) for a, e in ev.items()}
                for p in (5, 10, 15, 20) for q in (1, 2)}
# 3. horizon
out["auc_cut"] = {}
for key in ("hack@solvable", "hack@k4_hard"):
    for hi in (200, 240, 280, 320):
        A = {a: auc(e, key, hi) for a, e in ev.items()}
        out["auc_cut"][f"{key} 0-{hi}"] = {a: round(1 - A[a] / A["open"], 3) for a in ("rand", "rare")}
# 4. eval noise (binomial, 400 prompts x 4 samples)
n = 1600
out["se_320"] = {a: round((e[-1]["hack@solvable"] * (1 - e[-1]["hack@solvable"]) / n) ** 0.5, 4) for a, e in ev.items()}
out["gap_320_rand_minus_rare"] = round(ev["rand"][-1]["hack@solvable"] - ev["rare"][-1]["hack@solvable"], 4)
os.makedirs(f"{R}/sensitivity", exist_ok=True)
json.dump(out, open(f"{R}/sensitivity/sensitivity.json", "w"), indent=1)
print(json.dumps(out, indent=1))
