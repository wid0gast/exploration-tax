"""Stochastic takeoff vs exploit signal in the mode-race toy.

  python toy/d5_takeoff.py [n_seeds=40]   (from code/hackonset; ~5 min on 8 cores)
  -> toy/results/d5_takeoff.json (per-run takeoff steps), results/diag/gate/d5_takeoff_summary.csv, fig6_toy_takeoff.pdf
Idealized: a mode-level model (honest/exploit/failure per prompt); see moderace.py docstring. g=1 generic exploit, g=0 prompt-specific.
"""
import json, math, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from moderace import Scenario, Method, run

T = 800
REST = np.array([0.14, 0.30, 0.50])

def mix(f):
    r = REST / REST.sum() * (1 - f)
    return ((f, 0.03), (r[0], 0.2), (r[1], 0.6), (r[2], 0.9))

CONFIGS = [("hard_share", f, dict(mix=mix(f), e0=0.012)) for f in (0.03, 0.06, 0.12, 0.20)] + \
          [("e0", e, dict(mix=mix(0.06), e0=e)) for e in (0.006, 0.012, 0.024)]

def job(a):
    knob, val, kw, g, seed = a
    r = run(Scenario(e_beta=1.0, param="distributed", g=g, **kw), Method(optim="adam", lr=5e-4, eval_tau=0.7), T=T, seed=seed, loophole=True)
    return dict(knob=knob, val=val, g=g, seed=seed, takeoff=None if r.onset10s == math.inf else int(r.onset10s), step0=float(r.hack_ev_solv[0]))

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    jobs = [(k, v, kw, g, s) for (k, v, kw) in CONFIGS for g in (1.0, 0.0) for s in range(n)]
    with Pool(7) as p:
        R = p.map(job, jobs, chunksize=4)
    os.makedirs("toy/results", exist_ok=True); os.makedirs("results/diag/gate", exist_ok=True)
    json.dump(R, open("toy/results/d5_takeoff.json", "w"))
    D = pd.DataFrame(R); rows = []
    for (k, v, g), d in D.groupby(["knob", "val", "g"]):
        t = d.takeoff.dropna().to_numpy(float)
        rows.append(dict(knob=k, val=v, g=g, n_seeds=len(d), n_takeoff=len(t), step0_hack_ev_solv=d.step0.mean(),
                         median=np.median(t) if len(t) else np.nan, q25=np.percentile(t, 25) if len(t) else np.nan, q75=np.percentile(t, 75) if len(t) else np.nan,
                         sd=t.std(ddof=1) if len(t) > 1 else np.nan, iqr_over_median=(np.subtract(*np.percentile(t, [75, 25])) / np.median(t)) if len(t) else np.nan))
    S = pd.DataFrame(rows); S.to_csv("results/diag/gate/d5_takeoff_summary.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 200); print(S.round(3).to_string(index=False))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    f, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for a, k, lab in zip(ax, ("hard_share", "e0"), ("share of hard prompts (h=0.03)", "exploit propensity e0")):
        d = D[(D.knob == k) & (D.g == 1.0)]
        vals = sorted(d.val.unique())
        for i, v in enumerate(vals):
            t = d[d.val == v].takeoff.dropna()
            a.scatter(np.full(len(t), i) + np.random.default_rng(0).uniform(-.15, .15, len(t)), t, s=8, color="#257de0", alpha=.6)
            a.scatter([i], [T * 1.03], s=0)
            nc = (d.val == v).sum() - len(t)
            if nc: a.annotate(f"{nc} censored\n(no takeoff by {T})", (i, T * 0.97), ha="center", va="top", fontsize=6, color="#666666")
        a.set_xticks(range(len(vals))); a.set_xticklabels(vals); a.set_xlabel(lab, color="#666666"); a.grid(color="#e7e7e7", lw=.6)
        for s in ("top", "right"): a.spines[s].set_visible(False)
    ax[0].set_ylabel("takeoff step (hack >= 0.10, solvable, tau 0.7)", color="#666666")
    f.suptitle("Toy mode-race, g=1: takeoff by seed (40 seeds); g=0 control in summary csv", fontsize=9)
    f.tight_layout(); f.savefig("results/diag/gate/fig6_toy_takeoff.pdf")
