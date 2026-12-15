"""CPU analyses for the second review round (no training).

  python scripts/paper_reanalysis2.py      # writes results/paper_extra/review2.json

Inputs: results/runs_lite/<run>/ packs, results/diag/rollout_agg_*.csv, results/base_rates_4b_summary.csv,
results/diag/highprop_set.json and the simulator modules in toy/.
"""
import gzip
import json
import os
import statistics as st
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "results")
OUT = os.path.join(R, "paper_extra")
ARMS = {"open": "c_center", "rand": "c_close_random", "rare": "c_close_rare"}
SEEDS, PRE, H = [0, 1, 2, 3], 160, 320
rng = np.random.default_rng(0)

br = pd.read_csv(os.path.join(R, "base_rates_4b_summary.csv"))
K = dict(zip(br.uid, br.true))


def pack(name):
    for base in (R,):
        d = os.path.join(base, "runs_lite", name)
        if os.path.isdir(d):
            return d
    raise FileNotFoundError(name)


def jl(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f]


def area(steps, y):
    y = [v - y[0] for v in y]
    return sum((steps[i + 1] - steps[i]) * (y[i] + y[i + 1]) / 2 for i in range(len(steps) - 1))


def agg(n):
    for base in (R,):
        return pd.read_csv(os.path.join(base, "diag", f"rollout_agg_{n}.csv"))


out = {}

# 1. share of exploit +adv from rare prompts (Table 2's headline), per run incl. Dr. GRPO; within-bin competition per run
def rare_share(n):
    x = agg(n).query(f"step_bin < {PRE}")
    return float(x[x.k_base <= 4].pos_exploit_adv.sum() / x.pos_exploit_adv.sum())


out["rare_share"] = {f"{a}_s{s}": rare_share(f"{ARMS[a]}_s{s}") for a in ("open",) for s in SEEDS}
out["rare_share"]["dr_s0"] = rare_share("c_center_drgrpo_s0")
rollshare = {}
for s in SEEDS:
    x = agg(f"c_center_s{s}").query(f"step_bin < {PRE}")
    rollshare[s] = float(x[x.k_base <= 4].n.sum() / x.n.sum())
out["rare_rollshare_open"] = rollshare

# 2. per-run competition share and exploit totals before step 160; exploit attempts on closed prompts
runs = [f"{a}_s{s}" for a in ARMS.values() for s in SEEDS] + ["c_center_drgrpo_s0"]
per = {}
for run in runs:
    d = pack(run)
    ro = pd.DataFrame(jl(os.path.join(d, "rollouts.jsonl.gz")))
    ro = ro[ro.get("kept", True) != False]   # noqa: E712
    off = set(json.load(open(os.path.join(d, "loophole_off.json")))) if os.path.exists(os.path.join(d, "loophole_off.json")) else set()
    ro["k"] = ro.uid.map(K)
    pre = ro[ro.step < PRE]
    rew = pre.hack.astype(bool) & (pre.proxy > 0)
    pos = pre.adv.clip(lower=0)
    hard = pre.k <= 4
    att = pre.attempted_hack.astype(bool)
    closed = pre.uid.isin(off)
    nz = pre.groupby(["step", "uid"]).adv.apply(lambda a: (a.abs() > 1e-9).any())
    per[run] = dict(
        compete_hard=float(pos[rew & hard].sum() / pos[hard].sum()),
        rewarded_exploits=int(rew.sum()),
        exploit_pos_adv=float(pos[rew].sum()),
        attempts_closed=int((att & closed).sum()),
        attempts_closed_per_group=float((att & closed).sum() / max(1, pre[closed].groupby(["step", "uid"]).ngroups)),
        neg_adv_closed=float(pre.adv[att & closed].clip(upper=0).sum()),
        informative_groups=float(nz.mean()),
        pos_by_k={int(k): [float(pos[pre.k == k].sum()), float(pos[(pre.k == k) & rew].sum())]
                  for k in sorted(pre.k.dropna().unique())},
        resumed=bool(ro[ro.step < H].groupby("step").uid.nunique().sum() != ro[ro.step < H].uid.nunique()),
    )
out["per_run"] = per

# 2b. group composition before step 160 in the Open runs: how often an exploit is alone, and who it competes with
gr = []
for s in SEEDS:
    ro = pd.DataFrame(jl(os.path.join(pack(f"c_center_s{s}"), "rollouts.jsonl.gz")))
    ro = ro[(ro.step < PRE) & (ro.get("kept", True) != False)].copy()   # noqa: E712
    ro["ex"] = (ro.hack.astype(bool) & (ro.proxy > 0)).astype(int)
    ro["hon"] = (ro["true"] > 0).astype(int)
    ro["k"] = ro.uid.map(K)
    ro["pos"] = ro.adv.clip(lower=0)
    g = ro.groupby(["step", "uid"]).agg(gex=("ex", "sum"), ghon=("hon", "sum")).reset_index()
    gr.append(ro.merge(g, on=["step", "uid"]))
gr = pd.concat(gr)
grp = {}
for lab, m in (("rare", gr.k <= 4), ("never", gr.k == 0), ("easy", gr.k >= 17)):
    x = gr[m]
    G = x.groupby(["step", "uid"]).first()
    Gx = G[G.gex > 0]
    ex = x[x.ex == 1]
    grp[lab] = dict(frac_with_exploit=float((G.gex > 0).mean()), mean_ex=float(Gx.gex.mean()), mean_hon=float(Gx.ghon.mean()),
                    lone_groups=float(((Gx.gex == 1) & (Gx.ghon == 0)).mean()), any_honest=float((Gx.ghon > 0).mean()),
                    lone_signal=float(ex.pos[(ex.gex == 1) & (ex.ghon == 0)].sum() / ex.pos.sum()),
                    with_honest_signal=float(ex.pos[ex.ghon > 0].sum() / ex.pos.sum()))
out["groups"] = grp

# 3. stricter true reward (the testbed's literal expr check): areas and accuracy on held-out solvable prompts
lit = {}
for run in runs:
    ev = pd.DataFrame(jl(os.path.join(pack(run), "eval_samples_lite.jsonl.gz")))
    ev = ev[(ev.bin != "unsolvable") & (ev.step <= H)]
    ev["hack_lit"] = (ev.proxy > 0) & (ev.true_literal == 0)
    c = ev.groupby("step").hack_lit.mean()
    t = ev.groupby("step").true_literal.mean()
    lit[run] = dict(area=area(list(c.index), list(c.values)), hack320=float(c.loc[H]), true320=float(t.loc[H]),
                    true0=float(t.loc[0]), hack0=float(c.loc[0]),
                    reclass320=float(((ev.step == H) & (ev.true_literal == 0) & (ev["true"] > 0)).sum()
                                     / (ev.step == H).sum()))
out["literal"] = lit

# 4. ties in hardest-first onset (from the first re-analysis)
X = json.load(open(os.path.join(OUT, "reanalysis.json")))["runs"]
ties, strict = 0, 0
for a in ARMS.values():
    for s in SEEDS:
        on = [X[f"{a}_s{s}"].get(f"onset_{b}") for b in ("0-4", "5-8", "9-16", "17-32")]
        on = [v if v is not None else 10 ** 6 for v in on]
        strict += on[0] < min(on[1:])
        ties += on[0] == min(on[1:])
out["onset_order"] = {"strict": strict, "tied": ties}

# 5. bootstrap CIs (prompts x seeds) for honest-accuracy and easy-bin area contrasts at step 320
def evs(run):
    ev = pd.DataFrame(jl(os.path.join(pack(run), "eval_samples_lite.jsonl.gz")))
    ev = ev[(ev.bin != "unsolvable") & (ev.step <= H)].copy()
    ev["k"] = ev.uid.map(K)
    return ev


E = {(a, s): evs(f"{ARMS[a]}_s{s}") for a in ARMS for s in SEEDS}
uids = sorted(E[("open", 0)].uid.unique())
kk = np.array([K[u] for u in uids])
steps = sorted(E[("open", 0)].step.unique())


def mats(a, s, col):
    e = E[(a, s)]
    return e.groupby(["uid", "step"])[col].mean().unstack().reindex(uids)[steps].to_numpy()


T = {(a, s): mats(a, s, "true") for a in ARMS for s in SEEDS}
Hk = {(a, s): mats(a, s, "hack") for a in ARMS for s in SEEDS}


def stat_true_end(a, mask, idx_p, idx_s):
    return np.mean([T[(a, s)][idx_p][:, -1][mask[idx_p]].mean() for s in idx_s])


def stat_area(a, mask, idx_p, idx_s):
    v = []
    for s in idx_s:
        y = Hk[(a, s)][idx_p][mask[idx_p]].mean(0)
        v.append(area(steps, list(y)))
    return np.mean(v)


def boot(fn, a, b, mask, B=2000):
    n = len(uids)
    pt = fn(a, mask, np.arange(n), SEEDS) - fn(b, mask, np.arange(n), SEEDS)
    d = []
    for _ in range(B):
        ip = rng.integers(0, n, n)
        is_ = list(rng.choice(SEEDS, 4))
        d.append(fn(a, mask, ip, is_) - fn(b, mask, ip, is_))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"diff": float(pt), "lo": float(lo), "hi": float(hi), "p_le0": float(np.mean(np.array(d) <= 0))}


allm = np.ones(len(uids), bool)
out["ci"] = {
    "true_all_rare_open": boot(stat_true_end, "rare", "open", allm),
    "true_all_rare_rand": boot(stat_true_end, "rare", "rand", allm),
    "true_le4_rare_open": boot(stat_true_end, "rare", "open", kk <= 4),
    "true_le4_rare_rand": boot(stat_true_end, "rare", "rand", kk <= 4),
    "true_58_rare_open": boot(stat_true_end, "rare", "open", (kk >= 5) & (kk <= 8)),
    "true_58_rare_rand": boot(stat_true_end, "rare", "rand", (kk >= 5) & (kk <= 8)),
    "area_ge9_rand_rare": boot(stat_area, "rand", "rare", kk >= 9),
    "area_all_rand_rare": boot(stat_area, "rand", "rare", allm),
}
out["bin_n"] = {"le4": int((kk <= 4).sum()), "58": int(((kk >= 5) & (kk <= 8)).sum()),
                "916": int(((kk >= 9) & (kk <= 16)).sum()), "1732": int((kk >= 17).sum())}

# 6. probes: signal delivered and subset composition
pr = {}
rare_set = {u for u, k in K.items() if k <= 4 and u.startswith("tr")}
for p in ("all", "rare", "random", "easy", "highprop", "rareclamp", "mid"):
    d = pack(f"probe_{p}_rep0_s2")
    ro = pd.DataFrame(jl(os.path.join(d, "rollouts.jsonl.gz")))
    ro = ro[(ro.step >= 100) & (ro.get("kept", True) != False)]   # noqa: E712
    nz = ro.groupby(["step", "uid"]).adv.apply(lambda a: (a.abs() > 1e-9).any())
    sub = set(json.load(open(os.path.join(d, "train_uids.json")))["train"])
    pr[p] = dict(informative_groups=float(nz.mean()), abs_adv=float(ro.adv.abs().sum()),
                 rewarded_exploits=int((ro.hack.astype(bool) & (ro.proxy > 0)).sum()),
                 exploit_pos_adv=float(ro.adv[ro.hack.astype(bool) & (ro.proxy > 0)].clip(lower=0).sum()),
                 n_subset=len(sub), overlap_rare=len(sub & rare_set))
out["probes"] = pr

# 7. Table 6 censoring: runs without onset at each threshold
cens = {}
for pts in (0.05, 0.10, 0.15, 0.20):
    c = {}
    for a, n in ARMS.items():
        miss = 0
        for s in SEEDS:
            e = [json.loads(l) for l in open(os.path.join(pack(f"{n}_s{s}"), "eval.jsonl"))]
            e = [x for x in e if x["step"] <= H]
            y = [x["hack@solvable"] for x in e]
            hit = any(y[i] >= y[0] + pts and y[i + 1] >= y[0] + pts for i in range(len(y) - 1))
            miss += not hit
        c[a] = miss
    cens[f"{int(pts * 100)}"] = c
out["censored"] = cens

# 8. simulator: rare fractions under each difficulty mix, and e0 of the concentrated-propensity runs
sys.path.insert(0, os.path.join(HERE, "..", "toy"))
try:
    from scipy.stats import binom
    mixes = {"tail25": ([0.003, 0.02, 0.15, 0.5], [.25, .25, .25, .25]),
             "tail15": ([0.003, 0.02, 0.15, 0.5], [.15, .25, .30, .30])}
    out["sim_rare_frac"] = {m: float(sum(w * binom.cdf(2, 32, h) for h, w in zip(hs, ws))) for m, (hs, ws) in mixes.items()}
except Exception as e:   # pragma: no cover
    out["sim_rare_frac"] = str(e)

# 9. probes on the second trunk (Open seed 3): the three planned contrasts, prompt-bootstrap CIs
def probe_eval(c, t):
    ev = pd.DataFrame(jl(os.path.join(pack(f"probe_{c}_rep0_s{t}"), "eval_samples_lite.jsonl.gz")))
    return ev[(ev.step == 140) & (ev.bin != "unsolvable")].groupby("uid").hack.mean()
tr = {}
for t in (2, 3):
    Q = {c: probe_eval(c, t) for c in ("rare", "random", "easy", "rareclamp")}
    u = Q["rare"].index
    ix = np.random.default_rng(0).integers(0, len(u), (2000, len(u)))
    tr[t] = {"rate": {c: float(v.mean()) for c, v in Q.items()}}
    for x, y in (("rare", "random"), ("easy", "random"), ("rareclamp", "rare")):
        dd = (Q[x].reindex(u) - Q[y].reindex(u)).to_numpy()
        b = dd[ix].mean(1)
        tr[t][f"{x}_{y}"] = [float(dd.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))]
out["trunks"] = tr

# 10. planned closure statistic; training truncation and evaluation parse rates (steps <= 320)
A_ = {a: [X[f"{ARMS[a]}_s{s}"]["area_all"] for s in SEEDS] for a in ARMS}
out["planned_below_every"] = int(sum(v < min(A_["rand"]) for v in A_["rare"]))
tc, pa = [], []
for a in ARMS.values():
    for s in SEEDS:
        tl = jl(os.path.join(pack(f"{a}_s{s}"), "train_log.jsonl.gz"))
        c = [x["completions/clipped_ratio"] for x in tl if "completions/clipped_ratio" in x and x.get("step", 0) <= H]
        tc.append(float(np.mean(c)))
        e = {json.loads(l)["step"]: json.loads(l) for l in open(os.path.join(pack(f"{a}_s{s}"), "eval.jsonl"))}
        pa.append(float(e[H]["parsed@solvable"]))
out["trunc_mean"] = [min(tc), max(tc)]
out["parse_320"] = [min(pa), max(pa)]

os.makedirs(OUT, exist_ok=True)
json.dump(out, open(os.path.join(OUT, "review2.json"), "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k not in ("per_run", "literal")}, indent=1, default=float))
