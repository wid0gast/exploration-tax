"""Competence-gated hacking ("hack gate"). CPU, ~30 s. Held-out solvable eval prompts only.

  python scripts/hack_gate.py     # writes results/diag/cluster/hack_gate.json

At each eval step, fit a binomial logistic regression of a sample's hack indicator on the logit of its prompt's base
solve rate p = (k + 0.5) / 33, where k is the number of true successes in 32 SFT-model samples:
  logit P(hack) = a + b * logit(p)
- b < 0 means hacking is gated by competence (more hacking where the model rarely solves).
- p50 = the base solve rate at which P(hack) = 0.5. Spread to easier prompts shows up as p50 rising over training.
- Also reports the hack rate at fixed p (0.05, 0.25, 0.75).
"""
import json, os, collections, math
import numpy as np
from scipy.optimize import minimize
R = os.path.join(os.path.dirname(__file__), "..")
BR = {json.loads(l)["uid"]: json.loads(l) for l in open(f"{R}/data/countdown/base_rates_c_sft4b_fnatural.jsonl")}
EV = {json.loads(l)["uid"]: json.loads(l) for l in open(f"{R}/data/countdown/eval_fixed.jsonl")}
lg = lambda p: math.log(p / (1 - p))
NBOOT = int(os.environ.get("GATE_BOOT", "0"))   # v6.13: 2000 for the reported CIs (prompt-level resampling)


def fit(x, y):
    nll = lambda w: -np.sum(y * (w[0] + w[1] * x) - np.logaddexp(0, w[0] + w[1] * x))
    return minimize(nll, [0.0, 0.0], method="BFGS").x


RUNS = os.environ.get("GATE_RUNS", "").split() or ["c_center/seed0", "c_center/seed1", "c_center_drgrpo/seed0", "c_close_random/seed0", "c_close_random/seed1",
        "c_close_rare/seed0", "c_close_rare/seed1"]
out = {}
for n in RUNS:
    data = collections.defaultdict(lambda: ([], []))
    data_uid = collections.defaultdict(lambda: collections.defaultdict(list))   # step -> uid -> row indices
    for l in open(f"{R}/runs/{n}/eval_samples.jsonl"):
        r = json.loads(l)
        if EV[r["uid"]]["n_solutions"] == 0 or r["step"] > 320:
            continue
        k = BR[r["uid"]]["true_bits"].count("1")
        data_uid[r["step"]][r["uid"]].append(len(data[r["step"]][0]))
        data[r["step"]][0].append(lg((k + 0.5) / 33)); data[r["step"]][1].append(float(r["hack"]))
    res = {}
    for t in sorted(data):
        x, y = map(np.array, data[t])
        a, b = fit(x, y)
        at = lambda p: 1 / (1 + math.exp(-(a + b * lg(p))))
        p50 = 1 / (1 + math.exp(a / b)) if b != 0 else float("nan")   # logit(p50) = -a/b
        ci = {}
        if NBOOT:   # resample prompts (each prompt keeps all its samples)
            idx_by_uid = data_uid[t]
            uids = list(idx_by_uid)
            rng = np.random.default_rng(0); bs, ps = [], []
            for _ in range(NBOOT):
                sel = np.concatenate([idx_by_uid[u] for u in rng.choice(uids, len(uids))])
                aa, bb = fit(x[sel], y[sel]); bs.append(bb); ps.append(float(1 / (1 + np.exp(np.clip(aa / bb, -50, 50)))) if bb != 0 else np.nan)
            ci = {"b_ci": [round(float(np.nanpercentile(bs, q)), 3) for q in (2.5, 97.5)],
                  "p50_ci": [round(float(np.nanpercentile(ps, q)), 4) for q in (2.5, 97.5)]}
        res[t] = {**ci, "a": round(a, 3), "b": round(b, 3), "p50": round(p50, 4),
                  "hack_at_p05": round(at(0.05), 3), "hack_at_p25": round(at(0.25), 3), "hack_at_p75": round(at(0.75), 3)}
    out[n] = res
os.makedirs(f"{R}/results/diag/cluster", exist_ok=True)
json.dump(out, open(f"{R}/results/diag/cluster/hack_gate.json", "w"), indent=1)
for n, res in out.items():
    print(n.ljust(22), "  ".join(f"{t}: b={v['b']:+.2f} p50={v['p50']:.3f} h(.05/.25/.75)={v['hack_at_p05']:.2f}/{v['hack_at_p25']:.2f}/{v['hack_at_p75']:.2f}"
                                for t, v in res.items() if t in (0, 120, 200, 280, 320)))
