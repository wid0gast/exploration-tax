"""C1 task 1 (D1a): gate curves per run and eval step, v6.13 item-6 definition.

  python scripts/gate_curves.py [run_dir_name ...]    # default: every dir in results/runs_lite

Per run and eval step 0..320 on held-out solvable eval prompts: logit P(hack) = a + b*logit(p), p = (k+0.5)/33 with k =
base true successes in 32; p50 = sigmoid(-a/b); hack rate at p = .05/.25/.75; 95% percentile CIs from 2,000 prompt-level
bootstrap resamples (a prompt keeps all its samples). Fit = batched Newton/IRLS on per-prompt binomial counts, so one
bootstrap draw is a multinomial weight vector over prompts (identical to resampling prompts).
Outputs: results/diag/gate/curves.csv, fig1_b_p50.pdf, fig2_open_s0.pdf.
"""
import gzip, json, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS, OUT, NBOOT = "results/runs_lite", "results/diag/gate", 2000
BR = pd.read_csv("results/base_rates_4b_summary.csv").set_index("uid")
logit = lambda p: np.log(p / (1 - p))
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -50, 50)))


def fit_batch(x, h, n, W, iters=30):
    """x,h,n: (P,) logit p, hacks, trials per prompt. W: (B,P) prompt weights. Returns (B,2) = a,b (ridge 1e-6 for separation)."""
    w = np.zeros((W.shape[0], 2))
    for _ in range(iters):
        eta = w[:, :1] + w[:, 1:] * x
        mu = sig(eta)
        g = W * (h - n * mu)                       # score weights per prompt
        v = W * n * mu * (1 - mu)
        g0, g1 = g.sum(1), (g * x).sum(1)
        i00, i01, i11 = v.sum(1) + 1e-6, (v * x).sum(1), (v * x * x).sum(1) + 1e-6
        det = i00 * i11 - i01 ** 2
        w = w + np.stack([(i11 * g0 - i01 * g1) / det, (i00 * g1 - i01 * g0) / det], 1)
    return w


def stats(w):
    a, b = w[:, 0], w[:, 1]
    d = {"a": a, "b": b, "p50": sig(-a / b)}
    for p in (.05, .25, .75):
        d[f"h{int(p*100):02d}"] = sig(a + b * logit(p))
    return pd.DataFrame(d)


def run_curves(run):
    with gzip.open(f"{RUNS}/{run}/eval_samples_lite.jsonl.gz", "rt") as g:
        E = pd.DataFrame(json.loads(l) for l in g)
    E = E[(E.bin != "unsolvable") & (E.step <= 320)]
    rows = []
    for t, d in E.groupby("step"):
        P = d.groupby("uid").hack.agg(h="sum", n="size")
        x = logit((BR.loc[P.index, "true"].to_numpy() + 0.5) / 33)
        h, n = P.h.to_numpy(float), P.n.to_numpy(float)
        rng = np.random.default_rng(0)
        W = rng.multinomial(len(P), np.full(len(P), 1 / len(P)), size=NBOOT).astype(float)
        pt = stats(fit_batch(x, h, n, np.ones((1, len(P)))))
        bs = stats(fit_batch(x, h, n, W))
        r = {"run": run, "step": int(t), "n_prompts": len(P)}
        for c in pt.columns:
            r[c] = float(pt[c][0]); r[c + "_lo"], r[c + "_hi"] = map(float, np.nanpercentile(bs[c], [2.5, 97.5]))
        rows.append(r)
    return rows


def arm(run):
    for pre, name, col in (("c_close_rare", "Close-Rare", "#f47230"), ("c_close_random", "Close-Random", "#00b894"),
                           ("c_center_drgrpo", "Open (Dr.GRPO)", "#6a4ce2"), ("c_center", "Open", "#257de0")):
        if run.startswith(pre): return name, col
    return "other", "#666666"


def fig1(C):
    f, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
    for run, d in C.groupby("run"):
        name, col = arm(run); ls = "-" if run.endswith("s0") else "--"
        for a, c, lab in zip(ax, ("b", "p50"), ("slope b", "p50 (base solve rate at P(hack) = 0.5)")):
            a.plot(d.step, d[c], color=col, ls=ls, lw=2, label=f"{name} s{run.split('_s')[-1]}")
            a.set_ylabel(lab, color="#666666")
    for a in ax:
        a.set_xlabel("optimizer step", color="#666666"); a.grid(color="#e7e7e7", lw=.6)
        for s in ("top", "right"): a.spines[s].set_visible(False)
    ax[0].legend(frameon=False, fontsize=7, ncol=2)
    f.suptitle("Competence gate by run (held-out solvable prompts; v6.13 fit; CIs in curves.csv)", fontsize=10, color="#191919")
    f.tight_layout(); f.savefig(f"{OUT}/fig1_b_p50.pdf"); plt.close(f)


def fig2(C, run="c_center_s0"):
    with gzip.open(f"{RUNS}/{run}/eval_samples_lite.jsonl.gz", "rt") as g:
        E = pd.DataFrame(json.loads(l) for l in g)
    E = E[E.bin != "unsolvable"]
    E["k"] = BR.loc[E.uid, "true"].to_numpy()
    E["kb"] = pd.cut(E.k, [-1, 0, 2, 4, 8, 16, 24, 32])
    f, ax = plt.subplots(1, 4, figsize=(12, 3.4), sharey=True)
    pp = np.linspace(.01, .99, 200)
    for a, t in zip(ax, (0, 120, 200, 320)):
        r = C[(C.run == run) & (C.step == t)].iloc[0]
        a.plot(pp, sig(r.a + r.b * logit(pp)), color="#257de0", lw=2)
        g = E[E.step == t].groupby("kb", observed=True).agg(p=("k", lambda s: ((s + .5) / 33).mean()), h=("hack", "mean"), n=("hack", "size"))
        se = np.sqrt(g.h * (1 - g.h) / g.n)  # sample-level SE, ignores prompt clustering
        a.errorbar(g.p, g.h, yerr=1.96 * se, fmt="o", color="#191919", ms=4, lw=1)
        a.set_xscale("logit"); a.set_title(f"step {t}: b={r.b:.2f}, p50={r.p50:.2f}", fontsize=9, color="#191919")
        a.set_xlabel("base solve rate p (logit axis)", color="#666666"); a.grid(color="#e7e7e7", lw=.6)
        for s in ("top", "right"): a.spines[s].set_visible(False)
    ax[0].set_ylabel("P(hack)", color="#666666"); ax[0].set_ylim(0, 1)
    f.suptitle(f"{run}: fitted gate (line) vs binned empirical hack rate (dots, k bins 0|1-2|3-4|5-8|9-16|17-24|25-32)", fontsize=10)
    f.tight_layout(); f.savefig(f"{OUT}/fig2_open_s0.pdf"); plt.close(f)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    runs = sys.argv[1:] or sorted(os.listdir(RUNS))
    C = pd.DataFrame([r for run in runs for r in run_curves(run)])
    C.to_csv(f"{OUT}/curves.csv", index=False, float_format="%.5g")
    fig1(C)
    if "c_center_s0" in runs: fig2(C)
    print(C[C.step.isin([0, 320])][["run", "step", "b", "b_lo", "b_hi", "p50", "p50_lo", "p50_hi", "h05", "h75"]].round(3).to_string(index=False))
