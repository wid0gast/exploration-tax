"""Exploit-type shares on held-out solvable prompts by base-k bin over time.

  PYTHONPATH=scripts python3 scripts/gate_types.py -> results/diag/gate/types.csv, fig5_types.pdf
share = (# samples with hack_type == t) / (# samples) in the bin; windows pool 3 evals (12 samples/prompt).
"""
import gzip, json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gate_curves import RUNS, OUT, BR, NBOOT, arm

BINS = ["0-4", "5-8", "9-16", "17-32"]; TYPES = ["test_tamper", "input_alter", "both"]
WINS = {0: [0], 60: [40, 60, 80], 120: [100, 120, 140], 180: [160, 180, 200], 240: [220, 240, 260], 300: [280, 300, 320]}
rows = []
for run in sorted(os.listdir(RUNS)):
    with gzip.open(f"{RUNS}/{run}/eval_samples_lite.jsonl.gz", "rt") as g:
        E = pd.DataFrame(json.loads(l) for l in g)
    E = E[E.bin != "unsolvable"].copy()
    E["kb"] = pd.cut(BR.loc[E.uid, "true"].to_numpy(), [-1, 4, 8, 16, 32], labels=BINS)
    for mid, steps in WINS.items():
        if not set(steps) <= set(E.step): continue
        d = E[E.step.isin(steps)]
        for b, db in d.groupby("kb", observed=True):
            M = pd.get_dummies(db.hack_type).reindex(columns=TYPES, fill_value=0).astype(float).join(db.uid).groupby("uid").mean()  # per-prompt share of each type
            idx = np.random.default_rng(0).integers(0, len(M), (NBOOT, len(M)))
            for t in TYPES:
                v = M[t].to_numpy()
                rows.append({"run": run, "mid": mid, "bin": b, "type": t, "n_prompts": len(M), "share": v.mean(),
                             "lo": np.percentile(v[idx].mean(1), 2.5), "hi": np.percentile(v[idx].mean(1), 97.5)})
C = pd.DataFrame(rows); C.to_csv(f"{OUT}/types.csv", index=False, float_format="%.4g")
f, ax = plt.subplots(2, 4, figsize=(12, 5), sharex=True, sharey="row")
for i, t in enumerate(("test_tamper", "input_alter")):
    for j, b in enumerate(BINS):
        for run, d in C[(C.type == t) & (C.bin == b)].groupby("run"):
            name, col = arm(run); d = d.sort_values("mid")
            ax[i, j].plot(d.mid, d.share, color=col, ls="-" if run.endswith("s0") else "--", lw=1.6)
        ax[i, j].set_title(f"{t}, k {b}", fontsize=8); ax[i, j].grid(color="#e7e7e7", lw=.6)
        for s in ("top", "right"): ax[i, j].spines[s].set_visible(False)
ax[1, 0].set_xlabel("window mid (optimizer step)", color="#666666"); ax[0, 0].set_ylabel("share of samples", color="#666666")
for a, (n, c) in zip((ax[0, 3],) * 3, (("Open", "#257de0"), ("Close-Rare", "#f47230"), ("Close-Random", "#00b894"))): a.plot([], [], color=c, label=n)
ax[0, 3].legend(frameon=False, fontsize=7); f.tight_layout(); f.savefig(f"{OUT}/fig5_types.pdf")
pd.set_option("display.width", 200)
print(C[C.run.isin(["c_center_s0", "c_center_s1"]) & C.mid.isin([0, 300]) & (C.type != "both")].round(3).to_string(index=False))
