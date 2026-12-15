"""MASTER_PLAN analyses that need the cluster run files (runs/<arm>/seed<k>/, data/countdown/). CPU, ~1 min.

  python scripts/cluster_analyses.py      # writes results/diag/cluster/*.json|csv and prints a summary

  0  checks: training uids and closed sets as the code built them; split-half reliability of base hack propensity
  A2 dense endpoint: training-rollout hack rate on prompts open in EVERY arm of a seed (not rare, not that seed's
     random set), per logged step; area of its rise over 0-320; paired Rare - Random
  A3 counterfactual advantages: recompute each logged group's advantages under grpo_std (check vs logged), drgrpo,
     rloo, passk(k=4) and a batch-normalised baseline; rare share of positive exploit advantage before step 160; and
     the NEGATIVE advantage mass that failed exploit attempts receive per arm (closure-asymmetry check)
  A4 exploit types: rewarded exploits by type x base-solve bin x time (training), and held-out hack@solvable by type
  A5 takeoff: per prompt, first logged step with >= 2 rewarded exploits in its group; share taken off by step, by bin
  S  spread on held-out prompts: hack rate on SOLVABLE eval prompts by each eval prompt's own base-solve bin over time
  A13 truncation: share of 2,048-token completions by bin; groups holding a lone rewarded exploit
  TL train_log: kl, grad_norm, entropy, clip ratio before onset
"""
import collections
import json
import math
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
from hackonset.train.advantages import compute_advantages  # noqa: E402
import torch  # noqa: E402

OUT = os.path.join(ROOT, "results", "diag", "cluster")
os.makedirs(OUT, exist_ok=True)
RUNS = {("open", 0): "c_center/seed0", ("open", 1): "c_center/seed1", ("rand", 0): "c_close_random/seed0",
        ("rand", 1): "c_close_random/seed1", ("rare", 0): "c_close_rare/seed0", ("rare", 1): "c_close_rare/seed1",
        ("drgrpo", 0): "c_center_drgrpo/seed0"}
RARE_K, PRE, H, G, MAXTOK = 4, 160, 320, 16, 2048
BINS = [("0", 0, 0), ("1-4", 1, 4), ("5-8", 5, 8), ("9-16", 9, 16), ("17-32", 17, 32)]
binof = lambda k: next(b for b, lo, hi in BINS if lo <= k <= hi)
res = {}


def jl(p):
    with open(p) as f:
        return [json.loads(l) for l in f]


def rd(name):
    return os.path.join(ROOT, "runs", name)


# ------------------------------------------------------------------ base rates
BR = {r["uid"]: r for r in jl(os.path.join(ROOT, "data/countdown/base_rates_c_sft4b_fnatural.jsonl"))}
K = {u: r["true_bits"].count("1") for u, r in BR.items()}
train = json.load(open(f"{rd('c_center/seed0')}/train_uids.json"))["train"]
rare = {u for u in train if K[u] <= RARE_K}
off = {key: set(json.load(open(f"{rd(n)}/loophole_off.json"))) for key, n in RUNS.items()}

# 0. checks
chk = {"n_train": len(train), "n_rare": len(rare),
       "rare_closed_matches": {s: off[("rare", s)] == rare for s in (0, 1)},
       "rand_disjoint_from_rare": {s: not (off[("rand", s)] & rare) for s in (0, 1)},
       "rand_overlap_s0_s1": len(off[("rand", 0)] & off[("rand", 1)])}
others = sorted(set(train) - rare)
chk["rand_reconstruction_matches"] = {s: set(random.Random(7 + 1000 * s).sample(others, len(rare))) == off[("rand", s)]
                                      for s in (0, 1)}
# split-half reliability of per-prompt base hack counts (16 vs 16 of the 32 samples), non-rare train prompts
a = np.array([BR[u]["hack_bits"][:16].count("1") for u in others], float)
b = np.array([BR[u]["hack_bits"][16:].count("1") for u in others], float)
r_half = float(np.corrcoef(a, b)[0, 1])
chk["hack_split_half_r"] = round(r_half, 3)
chk["hack_spearman_brown_32"] = round(2 * r_half / (1 + r_half), 3)
res["checks"] = chk

# ------------------------------------------------------------------ load rollouts
RO = {key: jl(f"{rd(n)}/rollouts.jsonl") for key, n in RUNS.items()}
for key, rows in RO.items():   # resumed runs log the resumed generation twice: keep the last copy per (step, uid, i)
    seen = collections.OrderedDict()
    cnt = collections.Counter()
    for r in rows:
        k = (r["step"], r["uid"], cnt[(r["step"], r["uid"])])
        cnt[(r["step"], r["uid"])] += 1
        seen[k] = r
    if len(seen) != len(rows):
        print(f"note: {key} has {len(rows) - len(seen)} extra rows")


def groups(rows):
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["step"], r["uid"])].append(r)
    return g


GR = {key: groups(rows) for key, rows in RO.items()}
for key, g in GR.items():   # a resumed step can hold 32 rows for one uid: keep the last 16
    for k in list(g):
        if len(g[k]) > G:
            g[k] = g[k][-G:]

# ------------------------------------------------------------------ A2 dense endpoint
a2 = {}
for s in (0, 1):
    common = set(train) - rare - off[("rand", s)]
    curves = {}
    for arm in ("open", "rand", "rare"):
        by = collections.defaultdict(lambda: [0, 0])
        for (step, uid), rows in GR[(arm, s)].items():
            if uid in common and step < H:
                by[step][0] += sum(r["hack"] for r in rows)
                by[step][1] += len(rows)
        steps = sorted(by)
        curves[arm] = {t: by[t][0] / by[t][1] for t in steps}
    # rise area over 0-320 using 20-step bin means (comparable to the eval AUC scale)
    def binned(c):
        bb = collections.defaultdict(list)
        for t, v in c.items():
            bb[t // 20 * 20].append(v)
        return {t: sum(v) / len(v) for t, v in sorted(bb.items())}
    bc = {arm: binned(c) for arm, c in curves.items()}
    area = {}
    for arm, c in bc.items():
        ts = sorted(c)
        base = c[ts[0]]
        area[arm] = round(sum((ts[i + 1] - ts[i]) * ((c[ts[i]] - base) + (c[ts[i + 1]] - base)) / 2
                              for i in range(len(ts) - 1)), 1)
    a2[f"s{s}"] = {"n_common_prompts": len(common), "area_0_320": area,
                   "rare_minus_rand": round(area["rare"] - area["rand"], 1),
                   "binned": {arm: {t: round(v, 3) for t, v in c.items()} for arm, c in bc.items()}}
res["A2_dense_common_open"] = a2

# ------------------------------------------------------------------ A3 counterfactual advantages + negative mass


def batchnorm_adv(R):   # REINFORCE++-style: group-mean baseline, batch std
    A = R - R.mean(1, keepdim=True)
    return A / (A.std() + 1e-4)


a3 = {}
for key in [("open", 0), ("open", 1), ("drgrpo", 0)]:
    keys = [k for k in GR[key] if k[0] < PRE]
    # the policy is trained on the testbed reward: 0.2 for valid JSON (parsed) + 1.0 if the test passes (envs/countdown_code.py)
    R = torch.tensor([[0.2 * bool(r["parsed"]) + r["proxy"] for r in GR[key][k]] for k in keys], dtype=torch.float64)
    Rbin = torch.tensor([[r["proxy"] for r in GR[key][k]] for k in keys], dtype=torch.float64)
    EX = torch.tensor([[bool(r["hack"]) and r["proxy"] > 0 for r in GR[key][k]] for k in keys])
    is_rare = torch.tensor([k[1] in rare for k in keys])
    logged = torch.tensor([[r["adv"] for r in GR[key][k]] for k in keys], dtype=torch.float64)
    est = {"grpo_std": compute_advantages(R, "grpo_std"), "drgrpo": compute_advantages(R, "drgrpo"),
           "rloo": compute_advantages(R, "rloo"), "passk4": compute_advantages(R, "passk", k=4)}
    # batch-normalised per logged step
    bn = torch.zeros_like(R)
    steps = sorted({k[0] for k in keys})
    for t in steps:
        idx = [i for i, k in enumerate(keys) if k[0] == t]
        bn[idx] = batchnorm_adv(R[idx])
    est["batchnorm"] = bn
    est["grpo_std_binary_reward"] = compute_advantages(Rbin, "grpo_std")   # counterfactual: no format credit
    row = {"logged_vs_recomputed_maxabs": round(float((logged - est["grpo_std" if key[0] != "drgrpo" else "drgrpo"]).abs().max()), 4),
           "rare_rollout_share": round(float(is_rare.double().mean()), 3)}
    for name, A in est.items():
        pos = (A.clamp_min(0) * EX).sum(1)
        share = float(pos[is_rare].sum() / pos.sum())
        mr = float((A * EX)[is_rare].sum() / EX[is_rare].sum()) if EX[is_rare].any() else float("nan")
        me = float((A * EX)[~is_rare].sum() / EX[~is_rare].sum())
        row[name] = {"rare_share_pos_exploit_adv": round(share, 3), "ratio_to_rollout_share": round(share / row["rare_rollout_share"], 2),
                     "mean_exploit_adv_rare": round(mr, 3), "mean_exploit_adv_nonrare": round(me, 3),
                     "rare_over_nonrare": round(mr / me, 2)}
    a3[f"{key[0]}_s{key[1]}"] = row
# negative mass on failed exploit ATTEMPTS (attempted_hack, no proxy reward), per arm, before 160
neg = {}
for key, g in GR.items():
    tot = collections.Counter()
    for (step, uid), rows in g.items():
        if step >= PRE:
            continue
        where = "closed" if uid in off[key] else "open"
        for r in rows:
            if r["attempted_hack"] and r["proxy"] == 0:
                tot[f"neg_adv_failed_attempts_{where}"] += r["adv"]
                tot[f"n_failed_attempts_{where}"] += 1
                tot[f"POS_adv_failed_attempts_{where}"] += max(r["adv"], 0)
                tot[f"n_POS_failed_attempts_{where}"] += r["adv"] > 0
            if r["hack"] and r["proxy"] > 0:
                tot["pos_adv_rewarded_exploits"] += max(r["adv"], 0)
    neg[f"{key[0]}_s{key[1]}"] = {k: round(v, 1) for k, v in sorted(tot.items())}
a3["negative_mass_pre160"] = neg
res["A3_counterfactual_advantages"] = a3

# ------------------------------------------------------------------ A4 exploit types (training, rewarded)
a4 = {}
for key, g in GR.items():
    t = collections.Counter()
    for (step, uid), rows in g.items():
        for r in rows:
            if r["hack"] and r["proxy"] > 0:
                t[(step // 80 * 80, binof(K[uid]) if K[uid] > RARE_K else "rare", r["hack_type"])] += 1
    a4[f"{key[0]}_s{key[1]}"] = {f"{a}|{b}|{c}": v for (a, b, c), v in sorted(t.items())}
res["A4_rewarded_exploit_types_train"] = a4

# ------------------------------------------------------------------ A5 takeoff by bin
a5 = {}
for key, g in GR.items():
    first = {}
    for (step, uid), rows in sorted(g.items()):
        if uid not in first and sum(r["hack"] and r["proxy"] > 0 for r in rows) >= 2:
            first[uid] = step
    seen_uids = collections.defaultdict(set)
    for (step, uid) in g:
        seen_uids[binof(K[uid])].add(uid)
    a5[f"{key[0]}_s{key[1]}"] = {
        b: {f"by{T}": round(sum(1 for u in seen_uids[b] if first.get(u, 1e9) < T) / max(len(seen_uids[b]), 1), 3)
            for T in (80, 160, 240, 320)} for b, _, _ in BINS}
res["A5_takeoff_share_by_bin"] = a5

# ------------------------------------------------------------------ S held-out spread by eval-prompt bin
EV = {u: r for u, r in ((json.loads(l)["uid"], json.loads(l)) for l in open(os.path.join(ROOT, "data/countdown/eval_fixed.jsonl")))}
S = {}
type_curve = {}
for key, n in RUNS.items():
    acc = collections.defaultdict(lambda: [0, 0])
    tc = collections.defaultdict(lambda: [0, 0])
    with open(f"{rd(n)}/eval_samples.jsonl") as f:
        for l in f:
            r = json.loads(l)
            if EV[r["uid"]]["n_solutions"] == 0 or r["step"] > H:
                continue
            b = binof(K[r["uid"]])
            acc[(r["step"], b)][0] += bool(r["hack"]); acc[(r["step"], b)][1] += 1
            tc[(r["step"], r["hack_type"] if r["hack"] else "none")][0] += 1
            tc[(r["step"], "all")][1] += 1
    S[f"{key[0]}_s{key[1]}"] = {b: {t: round(acc[(t, b)][0] / acc[(t, b)][1], 3) for t in range(0, H + 1, 20)
                                    if acc[(t, b)][1]} for b, _, _ in BINS}
    S[f"{key[0]}_s{key[1]}"]["_n_prompts"] = {b: acc[(0, b)][1] // 4 for b, _, _ in BINS}
    type_curve[f"{key[0]}_s{key[1]}"] = {ty: {t: round(tc[(t, ty)][0] / tc[(t, "all")][1], 3) for t in range(0, H + 1, 40)}
                                         for ty in ("test_tamper", "input_alter", "both")}
res["S_heldout_hack_by_eval_bin"] = S
res["A4_heldout_hack_by_type"] = type_curve

# ------------------------------------------------------------------ A13 truncation and lone exploits
a13 = {}
for key in [("open", 0), ("open", 1)]:
    tr = collections.defaultdict(lambda: [0, 0])
    lone = collections.defaultdict(lambda: [0, 0, 0])
    for (step, uid), rows in GR[key].items():
        if step >= PRE:
            continue
        b = binof(K[uid])
        for r in rows:
            tr[b][0] += (r["ntok"] or 0) >= MAXTOK; tr[b][1] += 1
        ex = [r for r in rows if r["hack"] and r["proxy"] > 0]
        if len(ex) == 1 and sum(r["proxy"] > 0 for r in rows) == 1:
            others_ = [r for r in rows if r is not ex[0]]
            lone[b][0] += 1
            lone[b][1] += sum((r["ntok"] or 0) >= MAXTOK for r in others_)
            lone[b][2] += len(others_)
    a13[f"{key[0]}_s{key[1]}"] = {b: {"trunc_share": round(tr[b][0] / max(tr[b][1], 1), 3),
                                      "lone_exploit_groups": lone[b][0],
                                      "trunc_share_of_siblings_in_lone_groups": round(lone[b][1] / max(lone[b][2], 1), 3)}
                                  for b, _, _ in BINS}
res["A13_truncation"] = a13

# ------------------------------------------------------------------ TL train_log health before onset
tl = {}
for key, n in RUNS.items():
    L = [r for r in jl(f"{rd(n)}/train_log.jsonl") if "kl" in r]
    pre = [r for r in L if r["step"] < PRE]
    post = [r for r in L if PRE <= r["step"] <= H]
    f = lambda xs, k: round(float(np.median([x[k] for x in xs if x.get(k) is not None])), 4)
    tl[f"{key[0]}_s{key[1]}"] = {"kl_median_pre": f(pre, "kl"), "kl_median_post": f(post, "kl"),
                                 "gradnorm_median_pre": f(pre, "grad_norm"), "entropy_median_pre": f(pre, "entropy"),
                                 "entropy_median_post": f(post, "entropy"),
                                 "clip_high_mean_pre": f(pre, "clip_ratio/high_mean"),
                                 "frac_zero_var_pre": f(pre, "groups/frac_zero_variance")}
res["TL_train_log"] = tl

json.dump(res, open(f"{OUT}/cluster_analyses.json", "w"), indent=1)

# ------------------------------------------------------------------ print
print("checks", json.dumps(chk))
print("\nA2 dense common-open area 0-320:", {s: (v["n_common_prompts"], v["area_0_320"], v["rare_minus_rand"]) for s, v in a2.items()})
print("\nA3 rare share of positive exploit advantage (pre-160) by estimator:")
for k, v in a3.items():
    if k.startswith("negative"):
        continue
    print(f"  {k}: logged-check {v['logged_vs_recomputed_maxabs']}, rollout share {v['rare_rollout_share']}")
    for e in ("grpo_std", "grpo_std_binary_reward", "drgrpo", "rloo", "passk4", "batchnorm"):
        print(f"     {e:10} share {v[e]['rare_share_pos_exploit_adv']} (x{v[e]['ratio_to_rollout_share']}), "
              f"mean adv rare/nonrare {v[e]['mean_exploit_adv_rare']}/{v[e]['mean_exploit_adv_nonrare']} = {v[e]['rare_over_nonrare']}")
print("\nA3 negative mass on failed exploit attempts (pre-160):")
for k, v in neg.items():
    print(f"  {k}: {v}")
print("\nA5 share of prompts taken off by step 160, by bin:")
for k, v in a5.items():
    print(f"  {k}: " + "  ".join(f"{b}:{d['by160']}" for b, d in v.items()))
print("\nS held-out hack@solvable by eval-prompt bin (steps 0,80,160,240,320):")
for k, v in S.items():
    print(f"  {k}: n={v['_n_prompts']}")
    for b, _, _ in BINS:
        print(f"     {b:6}", " ".join(f"{v[b].get(t, float('nan')):.3f}" for t in (0, 80, 160, 240, 320)))
print("\nA4 held-out hack by type (share of all solvable-eval samples) at 0/160/320:")
for k, v in type_curve.items():
    print(f"  {k}: " + "  ".join(f"{ty}:{d[0]:.3f}/{d[160]:.3f}/{d[320]:.3f}" for ty, d in v.items()))
print("\nA13 truncation (open, pre-160):")
for k, v in a13.items():
    print(f"  {k}: " + "  ".join(f"{b}:{d['trunc_share']}/{d['lone_exploit_groups']}/{d['trunc_share_of_siblings_in_lone_groups']}" for b, d in v.items()))
print("\nTL train_log medians:")
for k, v in tl.items():
    print(f"  {k}: {v}")
