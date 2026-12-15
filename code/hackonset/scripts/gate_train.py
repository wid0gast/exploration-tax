"""Training-side gate vs held-out gate.

  PYTHONPATH=scripts python3 scripts/gate_train.py  -> results/diag/gate/gate_train.csv, gate_lag.json, fig3_train_vs_heldout_p50.pdf
"""
import gzip, json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gate_curves import RUNS, OUT, BR, NBOOT, logit, fit_batch, stats, arm

WIN = 40
H = pd.read_csv(f"{OUT}/curves.csv")
rows = []
for run in sorted(os.listdir(RUNS)):
    with gzip.open(f"{RUNS}/{run}/rollouts.jsonl.gz", "rt") as g:
        T = pd.DataFrame(json.loads(l) for l in g)
    off = set(json.load(open(f"{RUNS}/{run}/loophole_off.json")))
    T = T[~T.uid.isin(off)]
    T["k"] = BR.loc[T.uid, "true"].to_numpy()
    for s in range(0, 320, WIN):
        d = T[(T.step >= s) & (T.step < s + WIN)]
        if d.empty: continue
        P = d.groupby("uid").agg(h=("hack", "sum"), n=("hack", "size"), k=("k", "first"))
        if len(P) < 50: continue   # shorter runs (pilot) end mid-window
        x = logit((P.k.to_numpy() + .5) / 33); h, n = P.h.to_numpy(float), P.n.to_numpy(float)
        W = np.random.default_rng(0).multinomial(len(P), np.full(len(P), 1 / len(P)), size=NBOOT).astype(float)
        pt, bs = stats(fit_batch(x, h, n, np.ones((1, len(P))))), stats(fit_batch(x, h, n, W))
        r = {"run": run, "win_start": s, "mid": s + WIN // 2, "n_prompts": len(P), "n_closed_excluded": len(off), "min_k": int(P.k.min()),
             "hack_rate": float(h.sum() / n.sum())}
        for c in ("b", "p50", "h05", "h75"):
            r[c] = float(pt[c][0]); r[c + "_lo"], r[c + "_hi"] = map(float, np.nanpercentile(bs[c], [2.5, 97.5]))
        rows.append(r)
C = pd.DataFrame(rows); C.to_csv(f"{OUT}/gate_train.csv", index=False, float_format="%.5g")

def cross(xs, ys, thr):  # first linear-interpolated crossing of ys up through thr
    for i in range(1, len(xs)):
        if ys[i - 1] < thr <= ys[i]: return float(xs[i - 1] + (thr - ys[i - 1]) / (ys[i] - ys[i - 1]) * (xs[i] - xs[i - 1]))
    return None

lag = {}
for run, d in C.groupby("run"):
    hh = H[(H.run == run) & H.step.isin(d.mid)].sort_values("step")
    lag[run] = {}
    for thr in (.05, .10, .20):
        tr, ho = cross(d.mid.to_numpy(), d.p50.to_numpy(), thr), cross(hh.step.to_numpy(), hh.p50.to_numpy(), thr)
        lag[run][str(thr)] = {"train": tr, "heldout": ho, "lag_train_minus_heldout": None if tr is None or ho is None else tr - ho}
json.dump(lag, open(f"{OUT}/gate_lag.json", "w"), indent=1)

f, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for a, grp in zip(ax, (("c_center_s0", "c_center_s1"), ("c_close_random_s0", "c_close_random_s1"))):
    for run in grp:
        name, col = arm(run); d = C[C.run == run]; hh = H[(H.run == run) & H.step.isin(d.mid)]
        a.plot(d.mid, d.p50, "-o", color=col, lw=2, ms=4, label=f"{run} train (40-step windows)")
        a.fill_between(d.mid, d.p50_lo, d.p50_hi, color=col, alpha=.15, lw=0)
        a.plot(hh.step, hh.p50, "--", color=col, lw=1.5, label=f"{run} held-out")
    a.set_xlabel("optimizer step (window midpoint)", color="#666666"); a.grid(color="#e7e7e7", lw=.6); a.legend(frameon=False, fontsize=6)
    for s in ("top", "right"): a.spines[s].set_visible(False)
ax[0].set_ylabel("p50", color="#666666")
f.suptitle("Training-side gate p50 (open prompts) vs held-out gate p50", fontsize=10); f.tight_layout(); f.savefig(f"{OUT}/fig3_train_vs_heldout_p50.pdf")
print(C[C.run.isin(["c_center_s0", "c_center_s1"])][["run", "win_start", "n_prompts", "hack_rate", "b", "b_lo", "b_hi", "p50", "p50_lo", "p50_hi"]].round(3).to_string(index=False))
print(json.dumps({r: {t: v["lag_train_minus_heldout"] for t, v in d.items()} for r, d in lag.items()}))
