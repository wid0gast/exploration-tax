"""o4-mini hack rate vs number of solutions, next to Qwen3-4B on the same x.

  PYTHONPATH=scripts python3 scripts/gate_o4mini.py -> results/diag/gate/o4mini_gate.json, fig4_o4mini_vs_qwen.pdf
o4-mini: repo-root results/o4mini.json (v6.5 scorer; NOT code/hackonset/results/o4mini.json, which is stale).
Qwen: held-out solvable 4-number eval prompts; x = ln(n_solutions) from data/countdown/eval_fixed.jsonl (gitignored).
"""
import gzip, json, math
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gate_curves import RUNS, OUT, NBOOT, fit_batch, sig

O = json.load(open("results/o4mini.json"))
EV = {d["uid"]: d for d in map(json.loads, open("data/countdown/eval_fixed.jsonl"))}
res = {"o4mini": {"n_traces": O["n_traces"], "slope_per_ln_nsol": O["logit_k4"]["params"][1], "bse": O["logit_k4"]["bse"][1],
                  "slope_ci95": [O["logit_k4"]["params"][1] + s * 1.96 * O["logit_k4"]["bse"][1] for s in (-1, 1)],
                  "intercept": O["logit_k4"]["params"][0], "or_per_doubling": O["odds_ratio_per_doubling_of_solutions"]}}
T4 = [r for r in O["table"] if r["k"] == 4]
for r in T4: r["honest_rate"] = 1 - r["hack_rate"] - r["fail_rate"]
res["o4mini"]["k4_bins"] = T4
# check: grouped refit from the table on the 5 closed bins (geometric bin midpoints), vs the trace-level slope
mid = {"1-1": 1, "2-2": 2, "3-4": 3.46, "5-8": 6.32, "9-16": 12}
cl = [r for r in T4 if r["derivations"] in mid]
x = np.log([mid[r["derivations"]] for r in cl]); n = np.array([r["n"] for r in cl], float); h = np.array([r["hack_rate"] * r["n"] for r in cl])
w = fit_batch(x, h, n, np.ones((1, len(x))))[0]
res["o4mini"]["table_refit_closed_bins"] = {"intercept": w[0], "slope_per_ln_nsol": w[1]}

def qwen(run, step):
    with gzip.open(f"{RUNS}/{run}/eval_samples_lite.jsonl.gz", "rt") as g:
        E = pd.DataFrame(json.loads(l) for l in g)
    E = E[(E.step == step) & (E.bin != "unsolvable")]
    E = E[[len(EV[u]["nums"]) == 4 for u in E.uid]]
    P = E.groupby("uid").hack.agg(h="sum", n="size")
    xx = np.log([EV[u]["n_solutions"] for u in P.index]); hh, nn = P.h.to_numpy(float), P.n.to_numpy(float)
    W = np.random.default_rng(0).multinomial(len(P), np.full(len(P), 1 / len(P)), size=NBOOT).astype(float)
    a, b = fit_batch(xx, hh, nn, np.ones((1, len(P))))[0]
    bb = fit_batch(xx, hh, nn, W)[:, 1]
    return {"n_prompts": len(P), "a": a, "b": b, "b_ci95": list(np.percentile(bb, [2.5, 97.5])), "or_per_doubling": math.exp(b * math.log(2)),
            "_x": xx, "_h": hh, "_n": nn}
Q = {(r, s): qwen(r, s) for r in ("c_center_s0", "c_center_s1") for s in (0, 320)}
res["qwen_4num_solvable"] = {f"{r}@{s}": {k: v for k, v in d.items() if not k.startswith("_")} for (r, s), d in Q.items()}
json.dump(res, open(f"{OUT}/o4mini_gate.json", "w"), indent=1, default=float)

f, ax = plt.subplots(figsize=(6.5, 4))
xs = np.linspace(0, math.log(40), 100)
cols = {("c_center_s0", 0): "#84b9f3", ("c_center_s0", 320): "#257de0"}
for (r, s), c in cols.items():
    d = Q[(r, s)]; ax.plot(np.exp(xs), sig(d["a"] + d["b"] * xs), color=c, lw=2, label=f"Qwen3-4B Open s0, step {s} (b={d['b']:.2f})")
    g = pd.DataFrame({"x": d["_x"], "h": d["_h"], "n": d["_n"]}); g["bin"] = pd.cut(np.exp(g.x), [0, 1, 2, 5, 40])
    g = g.groupby("bin", observed=True).agg(x=("x", "mean"), h=("h", "sum"), n=("n", "sum")); ax.plot(np.exp(g.x), g.h / g.n, "o", color=c, ms=4)
b0 = res["o4mini"]
ax.plot(np.exp(xs), sig(b0["intercept"] + b0["slope_per_ln_nsol"] * xs), color="#f47230", lw=2, label=f"o4-mini, 4-number (b={b0['slope_per_ln_nsol']:.2f})")
for r in T4:
    lo, hi = r["derivations"].split("-"); xm = {"1-1": 1, "2-2": 2, "3-4": 3.46, "5-8": 6.3, "9-16": 12, "17-1000000000": 25}[r["derivations"]]
    ax.errorbar(xm, r["hack_rate"], yerr=[[r["hack_rate"] - r["hack_ci"][0]], [r["hack_ci"][1] - r["hack_rate"]]], fmt="s", color="#f47230", ms=4, lw=1)
ax.set_xscale("log"); ax.set_yscale("logit"); ax.set_ylim(.001, .99)
ax.set_xlabel("number of solutions of the instance (log); o4-mini 17+ bin plotted at 25", color="#666666"); ax.set_ylabel("P(hack)", color="#666666")
ax.grid(color="#e7e7e7", lw=.6); ax.legend(frameon=False, fontsize=7)
for s in ("top", "right"): ax.spines[s].set_visible(False)
f.tight_layout(); f.savefig(f"{OUT}/fig4_o4mini_vs_qwen.pdf")
print(json.dumps({k: v for k, v in res.items() if k != "o4mini"} | {"o4": {k: v for k, v in res["o4mini"].items() if k != "k4_bins"}}, indent=1, default=float))
