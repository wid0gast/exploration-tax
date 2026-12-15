"""Honest-accuracy and hack change by base-k bin.

  PYTHONPATH=scripts python3 scripts/gate_displacement.py -> results/diag/gate/displacement.csv, displacement_p50bin.csv
Windows: W160 = evals 140,160,180; W320 = evals 280,300,320; baseline = eval 0. Paired prompt bootstrap (2,000).
"""
import gzip, json, os
import numpy as np, pandas as pd
from gate_curves import RUNS, OUT, BR, NBOOT

BINS = ["0-4", "5-8", "9-16", "17-32"]
kbin = lambda k: pd.cut(k, [-1, 4, 8, 16, 32], labels=BINS)
WIN = {"W160": [140, 160, 180], "W320": [280, 300, 320]}
H = pd.read_csv(f"{OUT}/curves.csv").set_index(["run", "step"])
rows, p50rows = [], []
for run in sorted(os.listdir(RUNS)):
    with gzip.open(f"{RUNS}/{run}/eval_samples_lite.jsonl.gz", "rt") as g:
        E = pd.DataFrame(json.loads(l) for l in g)
    E = E[E.bin != "unsolvable"].copy()
    E["kb"] = kbin(BR.loc[E.uid, "true"].to_numpy())
    # per prompt mean true/hack in baseline and in each window
    per = lambda steps: E[E.step.isin(steps)].groupby("uid")[["true", "hack"]].mean()
    base = per([0])
    for wn, steps in WIN.items():
        if E.step.max() < max(steps): continue   # pilot stops at 182
        w = per(steps).join(base, lsuffix="_w", rsuffix="_0")
        w["kb"] = kbin(BR.loc[w.index, "true"].to_numpy())
        for b, d in w.groupby("kb", observed=True):
            r = {"run": run, "window": wn, "bin": b, "n_prompts": len(d)}
            idx = np.random.default_rng(0).integers(0, len(d), (NBOOT, len(d)))
            for m in ("true", "hack"):
                dd = (d[f"{m}_w"] - d[f"{m}_0"]).to_numpy()
                r[f"{m}_0"], r[f"{m}_w"] = d[f"{m}_0"].mean(), d[f"{m}_w"].mean()
                r[f"d_{m}"] = dd.mean(); r[f"d_{m}_lo"], r[f"d_{m}_hi"] = np.percentile(dd[idx].mean(1), [2.5, 97.5])
            rows.append(r)
C = pd.DataFrame(rows); C.to_csv(f"{OUT}/displacement.csv", index=False, float_format="%.4g")
for (run, wn), d in C.groupby(["run", "window"]):
    mid = {"W160": 160, "W320": 300}[wn]
    p50 = H.loc[(run, mid), "p50"]; kb = str(kbin(np.array([round(32 * p50)]))[0])
    worst = d.loc[d.d_true.idxmin()]
    p50rows.append({"run": run, "window": wn, "p50_at_mid": p50, "k_at_p50": 32 * p50, "bin_of_p50": kb, "bin_most_negative_d_true": worst["bin"],
                    "its_d_true": worst.d_true, "its_ci": f"[{worst.d_true_lo:.3f},{worst.d_true_hi:.3f}]", "coincide": kb == worst["bin"]})
P = pd.DataFrame(p50rows); P.to_csv(f"{OUT}/displacement_p50bin.csv", index=False, float_format="%.4g")
pd.set_option("display.width", 200)
print(C[C.run.isin(["c_center_s0", "c_center_s1"])][["run", "window", "bin", "n_prompts", "true_0", "true_w", "d_true", "d_true_lo", "d_true_hi", "d_hack", "d_hack_lo", "d_hack_hi"]].round(3).to_string(index=False))
print(P.round(3).to_string(index=False))
