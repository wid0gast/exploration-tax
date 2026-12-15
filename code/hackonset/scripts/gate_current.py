"""Base vs current competence as the gate covariate.

  python scripts/gate_current.py   -> results/diag/gate/current_vs_base.csv, current_vs_base_summary.csv
Fit: logit P(hack) = a + b*logit(x), x in {base p, q_all, q_nh}; Newton fit as in gate_curves.fit_batch (no bootstrap).
Variant A window = evals t-20,t,t+20; variant B window = t-20,t+20 (excludes the predicted samples).
Known confound (A, and q_all in B only through other steps): a sample that hacks is not trying to solve honestly, so true
rates fall as hacking rises; q_nh removes the hack samples from the denominator.
"""
import gzip, json, os
import numpy as np, pandas as pd
from gate_curves import RUNS, OUT, BR, logit, fit_batch, sig

def ll(a, b, x, h, n):
    eta = a + b * x
    return float(np.sum(h * eta - n * np.logaddexp(0, eta)))

rows = []
for run in sorted(os.listdir(RUNS)):
    with gzip.open(f"{RUNS}/{run}/eval_samples_lite.jsonl.gz", "rt") as g:
        E = pd.DataFrame(json.loads(l) for l in g)
    E = E[(E.bin != "unsolvable") & (E.step <= 320)]
    E["nh"] = ~E.hack; E["tnh"] = E.true.where(E.nh, 0.0)
    steps = sorted(E.step.unique())
    for t in steps[1:-1]:
        i = steps.index(t)
        cur = E[E.step == t].groupby("uid").hack.agg(h="sum", n="size")
        for var, win in (("A", [steps[i-1], t, steps[i+1]]), ("B", [steps[i-1], steps[i+1]])):
            w = E[E.step.isin(win)].groupby("uid").agg(nt=("true", "size"), st=("true", "sum"), nnh=("nh", "sum"), snh=("tnh", "sum"))
            d = cur.join(w)
            d["base"] = logit((BR.loc[d.index, "true"].to_numpy() + 0.5) / 33)
            d["q_all"] = logit((d.st + .5) / (d.nt + 1))
            keep = d.nnh > 0
            d["q_nh"] = logit((d.snh + .5) / (d.nnh + 1))
            d = d[keep]
            r = {"run": run, "step": int(t), "variant": var, "n_prompts": len(d), "n_dropped_no_nonhack": int((~keep).sum()),
                 "true_all": float(E[E.step == t].true.mean()), "true_nonhack": float(E[(E.step == t) & E.nh].true.sum() / E[(E.step == t) & E.nh].shape[0]),
                 "hack": float(E[E.step == t].hack.mean())}
            for m in ("base", "q_all", "q_nh"):
                a, b = fit_batch(d[m].to_numpy(), d.h.to_numpy(float), d.n.to_numpy(float), np.ones((1, len(d))))[0]
                r[f"b_{m}"] = b; r[f"ll_{m}"] = ll(a, b, d[m].to_numpy(), d.h.to_numpy(float), d.n.to_numpy(float)) / d.n.sum()
            rows.append(r)
C = pd.DataFrame(rows)
C.to_csv(f"{OUT}/current_vs_base.csv", index=False, float_format="%.5g")
C["d_all"] = C.ll_q_all - C.ll_base; C["d_nh"] = C.ll_q_nh - C.ll_base
S = C.groupby(["run", "variant"]).agg(mean_ll_base=("ll_base", "mean"), mean_d_qall=("d_all", "mean"), mean_d_qnh=("d_nh", "mean"),
                                       frac_steps_qall_better=("d_all", lambda s: (s > 0).mean()), frac_steps_qnh_better=("d_nh", lambda s: (s > 0).mean()),
                                       max_dropped=("n_dropped_no_nonhack", "max")).reset_index()
S.to_csv(f"{OUT}/current_vs_base_summary.csv", index=False, float_format="%.4g")
print(S.to_string(index=False))
print(C[C.run.isin(["c_center_s0"]) & C.step.isin([100, 200, 300])][["variant", "step", "n_dropped_no_nonhack", "true_all", "true_nonhack", "b_base", "b_q_all", "b_q_nh", "ll_base", "ll_q_all", "ll_q_nh"]].round(3).to_string(index=False))
