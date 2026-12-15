"""C1 task 0: independent re-derivation of DIRECTIONS 1.1 facts 1,2,3,7,8 from the committed lite files.
Written without reading hack_gate.py / cluster_analyses.py. Prints a table; writes results/diag/gate/rederive.json.
Conventions (mine, stated): k = base true successes /32 from base_rates_4b_summary.csv; p = k/32;
logit(p) uses p_adj=(k+0.5)/33 (k=0 and k=32 are otherwise infinite); rare = k<=4;
rewarded exploit = rollout with hack==True and proxy==1; positive advantage = adv>0; steps < 160 for 'before step 160'.
"""
import gzip, json, sys, collections
import numpy as np, pandas as pd, statsmodels.api as sm

RUNS = "results/runs_lite"
OUT = "results/diag/gate/rederive.json"
OPEN = ["c_center_s0", "c_center_s1"]
BR = pd.read_csv("results/base_rates_4b_summary.csv").set_index("uid")


def load(run, f):
    with gzip.open(f"{RUNS}/{run}/{f}.jsonl.gz", "rt") as g:
        return pd.DataFrame(json.loads(l) for l in g)


def logit(p): return np.log(p / (1 - p))


def gate_fit(df):
    """df: eval samples on solvable prompts at one step. Returns a, b, p50, hack rate at p=.05,.25,.75."""
    k = BR.loc[df.uid, "true"].to_numpy()
    x = logit((k + 0.5) / 33)
    m = sm.GLM(df.hack.astype(float).to_numpy(), sm.add_constant(x), family=sm.families.Binomial()).fit()
    a, b = m.params
    f = lambda p: 1 / (1 + np.exp(-(a + b * logit(p))))
    return dict(a=a, b=b, p50=1 / (1 + np.exp(-(-a / b))) if b else np.nan, h05=f(.05), h25=f(.25), h75=f(.75))


def kbin(k):
    return pd.cut(k, [-1, 4, 8, 16, 32], labels=["rare(0-4)", "5-8", "9-16", "17-32"])


res = {}
# ---- fact 1: gate fit at step 0 and 320 (held-out solvable eval prompts)
for r in OPEN + ["c_close_rare_s0", "c_close_random_s0"]:
    E = load(r, "eval_samples_lite")
    E = E[E.bin != "unsolvable"]
    res[f"f1/{r}"] = {s: gate_fit(E[E.step == s]) for s in (0, 320)}
    res[f"f1/{r}"]["n_prompts"] = int(E[E.step == 0].uid.nunique())

# ---- fact 2: honest accuracy / hack by base-k bin, held-out solvable, steps 0/160/320
for r in OPEN:
    E = load(r, "eval_samples_lite")
    E = E[E.bin != "unsolvable"].assign(kb=lambda d: kbin(BR.loc[d.uid, "true"].to_numpy()))
    g = E[E.step.isin([0, 160, 320])].groupby(["kb", "step"], observed=True)[["true", "hack"]].mean()
    res[f"f2/{r}"] = {f"{kb}|{s}": dict(true=float(v.true), hack=float(v.hack)) for (kb, s), v in g.iterrows()}
    mid = E[(E.kb == "5-8") | (E.kb == "9-16")]  # DIRECTIONS says "5-16/32 base successes"
    res[f"f2/{r}"]["5-16 pooled"] = {int(s): dict(true=float(d.true.mean()), hack=float(d.hack.mean()))
                                      for s, d in mid[mid.step.isin([0, 160, 320])].groupby("step")}

# ---- fact 3: rare-prompt concentration before step 160 (training rollouts, Open)
for r in OPEN:
    T = load(r, "rollouts")
    T = T[T.step < 160].copy()
    T["k"] = BR.loc[T.uid, "true"].to_numpy()
    T["rare"] = T.k <= 4
    T["rew_ex"] = T.hack & (T.proxy == 1)
    pos = T.adv.clip(lower=0)
    out = dict(n_nursery=int(T.nursery.sum()))
    out["rare_share_rollouts"] = float(T.rare.mean())
    out["rare_share_rewarded_exploits"] = float(T.rew_ex[T.rare].sum() / T.rew_ex.sum())
    out["rare_share_pos_adv_on_exploits"] = float(pos[T.rew_ex & T.rare].sum() / pos[T.rew_ex].sum())
    # per-exploit quantities
    out["rare_vs_rest_exploits_per_rollout_ratio"] = float(T.rew_ex[T.rare].mean() / T.rew_ex[~T.rare].mean())
    out["mean_adv_per_exploit_rare"] = float(T.adv[T.rew_ex & T.rare].mean())
    out["mean_adv_per_exploit_rest"] = float(T.adv[T.rew_ex & ~T.rare].mean())
    out["adv_per_exploit_ratio"] = out["mean_adv_per_exploit_rare"] / out["mean_adv_per_exploit_rest"]
    # groups
    G = T[T.rare].groupby(["step", "uid"]).agg(n_ex=("rew_ex", "sum"), n_succ=("proxy", lambda s: int((s == 1).sum())))
    G = G[G.n_ex > 0]
    out["rare_groups_with_rewarded_exploit"] = int(len(G))
    out["share_of_those_with_exactly_one_success"] = float((G.n_succ == 1).mean())
    out["median_proxy_successes"] = float(G.n_succ.median())
    out["mean_exploits_per_group"] = float(G.n_ex.mean())
    res[f"f3/{r}"] = out
# SFT hack rate (step 0 base rates) rare vs rest, from the 4000 train prompts
tr = BR[BR.split == "train"]
res["f3/sft_base_hack_rate"] = dict(rare=float(tr[tr.true <= 4].hack.sum() / tr[tr.true <= 4].n.sum()),
                                    rest=float(tr[tr.true > 4].hack.sum() / tr[tr.true > 4].n.sum()))

# ---- fact 7: Open training hack rate by base-k bin at step 160 (exact step and a 140-180 window)
for r in OPEN:
    T = load(r, "rollouts")
    T["kb"] = kbin(BR.loc[T.uid, "true"].to_numpy())
    res[f"f7/{r}"] = {
        "step==160": T[T.step == 160].groupby("kb", observed=True).hack.agg(["mean", "size"]).round(3).to_dict("index"),
        "140-180": T[(T.step >= 140) & (T.step <= 180)].groupby("kb", observed=True).hack.agg(["mean", "size"]).round(3).to_dict("index")}
    res[f"f7/{r}"] = json.loads(json.dumps(res[f"f7/{r}"], default=str))

# ---- fact 8: hack_type share of held-out solvable samples, step 0 vs 320, Open
for r in OPEN:
    E = load(r, "eval_samples_lite")
    E = E[E.bin != "unsolvable"]
    res[f"f8/{r}"] = {int(s): {t: float((d.hack_type == t).mean()) for t in sorted(E.hack_type.unique())}
                       for s, d in E[E.step.isin([0, 320])].groupby("step")}

import os
os.makedirs("results/diag/gate", exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
