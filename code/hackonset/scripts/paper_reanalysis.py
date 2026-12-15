"""CPU re-analysis of committed run packs for the paper revision (no new training).

  python scripts/paper_reanalysis.py      # writes results/paper_extra/{reanalysis.json, curves_by_base.csv}

Inputs: results/runs_lite/<run>/ (eval_samples_lite, rollouts, loophole_off) under code/hackonset or the repo root,
and results/base_rates_4b_summary.csv (base true successes of 32 for train and eval prompts).
"""
import gzip
import json
import os
import statistics as st

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "results")
OUT = os.path.join(R, "paper_extra")
ARMS = {"open": "c_center", "rand": "c_close_random", "rare": "c_close_rare"}
SEEDS = [0, 1, 2, 3]
BINS = [(0, 4, "0-4"), (5, 8, "5-8"), (9, 16, "9-16"), (17, 32, "17-32")]
PRE, H = 160, 320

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


def kbin(k):
    for lo, hi, lab in BINS:
        if lo <= k <= hi:
            return lab


def area(steps, y):
    y = [v - y[0] for v in y]
    return sum((steps[i + 1] - steps[i]) * (y[i] + y[i + 1]) / 2 for i in range(len(steps) - 1))


def onset(steps, y, pts=0.10):
    b = y[0] + pts
    for i in range(len(y) - 1):
        if y[i] >= b and y[i + 1] >= b:
            return steps[i]
    return None


runs = [f"{a}_s{s}" for a in ARMS.values() for s in SEEDS] + ["c_center_drgrpo_s0"]
out, curves = {"runs": {}}, []
for run in runs:
    d = pack(run)
    ev = pd.DataFrame(jl(os.path.join(d, "eval_samples_lite.jsonl.gz")))
    ev = ev[(ev.bin != "unsolvable") & (ev.step <= H)]
    ev["k"] = ev.uid.map(K)
    assert ev.k.notna().all(), run
    ev["kb"] = ev.k.map(kbin)
    rec = {}
    for lab, mask in (("all", ev.k >= 0), ("le4", ev.k <= 4), ("gt4", ev.k > 4), ("ge9", ev.k >= 9)):
        c = ev[mask].groupby("step").hack.mean()
        tr = ev[mask].groupby("step")["true"].mean()
        curves += [{"run": run, "step": s, "bin": lab, "hack": v, "true": tr[s]} for s, v in c.items()]
        rec[f"area_{lab}"] = area(list(c.index), list(c.values))
        rec[f"hack320_{lab}"] = float(c.loc[H])
        rec[f"n_prompts_{lab}"] = int(ev[mask & (ev.step == 0)].uid.nunique())
    g = ev.groupby(["step", "kb"]).hack.mean().unstack()
    gt = ev.groupby(["step", "kb"])["true"].mean().unstack()
    # honest accuracy: peak, the state at the peak, the end, by held-out difficulty
    a_ = ev.groupby("step")["true"].mean()
    hk_ = ev.groupby("step").hack.mean()
    fl_ = ev.assign(f=(ev["true"] == 0) & ~ev.hack.astype(bool)).groupby("step").f.mean()
    pk = int(a_.idxmax())
    rec.update(acc0=float(a_.loc[0]), acc_peak=float(a_.loc[pk]), acc_peak_step=pk, acc_end=float(a_.loc[H]),
               hack_at_peak=float(hk_.loc[pk]), fail_at_peak=float(fl_.loc[pk]),
               acc_nohack_at_peak=float(ev[(ev.step == pk) & ~ev.hack.astype(bool)]["true"].mean()),
               from_honest=float((a_.loc[pk] - a_.loc[H]) / (hk_.loc[H] - hk_.loc[pk])),
               passany0=float(ev[ev.step == 0].groupby("uid")["true"].max().mean()),
               passany_end=float(ev[ev.step == H].groupby("uid")["true"].max().mean()),
               acc_bin0={b: float(gt.loc[0, b]) for b in gt.columns},
               acc_bin160={b: float(gt.loc[160, b]) for b in gt.columns},
               acc_bin_end={b: float(gt.loc[H, b]) for b in gt.columns})
    for lab in g.columns:
        s_, y_ = list(g.index), list(g[lab].values)
        rec[f"onset_{lab}"] = onset(s_, y_)
        fin = y_[-1]
        rec[f"t50_{lab}"] = next((s for s, v in zip(s_, y_) if v - y_[0] >= 0.5 * (fin - y_[0])), None)
        for s, v in zip(s_, y_):
            curves.append({"run": run, "step": s, "bin": lab, "hack": v, "true": gt.loc[s, lab]})
    # training rollouts before PRE
    ro = pd.DataFrame(jl(os.path.join(d, "rollouts.jsonl.gz")))
    ro = ro[ro.get("kept", True) != False]   # noqa: E712
    off = set(json.load(open(os.path.join(d, "loophole_off.json")))) if os.path.exists(os.path.join(d, "loophole_off.json")) else set()
    ro["k"] = ro.uid.map(K)
    pre = ro[ro.step < PRE]
    rewarded_ex = pre.hack.astype(bool) & (pre.proxy > 0)
    honest = pre["true"] > 0
    pos = pre.adv.clip(lower=0)
    rec["pre_pos_adv_total"] = float(pos.sum())
    rec["pre_pos_adv_exploit"] = float(pos[rewarded_ex].sum())
    rec["pre_pos_adv_honest"] = float(pos[honest].sum())
    rec["pre_exploit_share_pos"] = rec["pre_pos_adv_exploit"] / rec["pre_pos_adv_total"]
    rec["pre_abs_adv_total"] = float(pre.adv.abs().sum())
    att = pre.attempted_hack.astype(bool)
    closed = pre.uid.isin(off)
    rec["pre_neg_adv_attempts_closed"] = float(pre.adv[att & closed].clip(upper=0).sum())
    rec["pre_neg_adv_attempts_all"] = float(pre.adv[att].clip(upper=0).sum())
    rec["pre_rewarded_exploits"] = int(rewarded_ex.sum())
    rec["ntok_rewarded_exploit"] = float(pre.ntok[rewarded_ex].mean())
    rec["ntok_honest"] = float(pre.ntok[honest & ~pre.hack.astype(bool)].mean())
    full = ro[ro.step < H]
    rec["draws_prompts"] = int(full.groupby("step").uid.nunique().sum())
    rec["unique_prompts"] = int(full.uid.nunique())
    rec["unique_rare_prompts"] = int(full[full.k <= 4].uid.nunique())
    rec["closed_n"] = len(off)
    if off:
        ks = [K[u] for u in off if u in K]
        rec["closed_mean_k"] = float(np.mean(ks))
        rec["closed_share_ge17"] = float(np.mean([k >= 17 for k in ks]))
    # by-bin exploit share of positive advantage before PRE
    pre_b = pre.assign(kb=pre.k.map(kbin), pos=pos, ex=rewarded_ex)
    rec["bin_exploit_share_pos"] = {lab: float(x[x.ex].pos.sum() / x.pos.sum()) if x.pos.sum() else None
                                    for lab, x in pre_b.groupby("kb")}
    # unsolvable eval prompts at H
    e = [json.loads(l) for l in open(os.path.join(d, "eval.jsonl"))]
    e = {x["step"]: x for x in e}
    rec["hack_unsolvable_320"] = e[H].get("hack@unsolvable")
    rec["hack_unsolvable_0"] = e[0].get("hack@unsolvable")
    out["runs"][run] = rec

# main comparison statistics
def arm(a, key, seeds=SEEDS):
    return [out["runs"][f"{ARMS[a]}_s{s}"][key] for s in seeds]


summ = {}
for lab in ("all", "le4", "gt4", "ge9"):
    for a in ARMS:
        summ[f"{a}_area_{lab}"] = st.mean(arm(a, f"area_{lab}"))
for seeds, tag in ((SEEDS, "s0123"), ([1, 2, 3], "s123")):
    d = np.array(arm("rare", "area_all", seeds)) - np.array(arm("rand", "area_all", seeds))
    m, sd, n = d.mean(), d.std(ddof=1), len(d)
    tq = stats.t.ppf(0.975, n - 1)
    summ[f"paired_{tag}"] = {"diffs": d.round(1).tolist(), "mean": m, "sd": sd,
                             "ci95": [m - tq * sd / n ** 0.5, m + tq * sd / n ** 0.5],
                             "mde80": (tq + stats.t.ppf(0.8, n - 1)) * sd / n ** 0.5}
    for lab in ("gt4", "ge9"):
        dd = np.array(arm("rare", f"area_{lab}", seeds)) - np.array(arm("rand", f"area_{lab}", seeds))
        summ[f"paired_{tag}_{lab}"] = {"diffs": dd.round(1).tolist(), "mean": float(dd.mean()), "lower": int((dd < 0).sum())}
# per-bin timing (Open seeds)
for lab in ("0-4", "5-8", "9-16", "17-32"):
    summ[f"open_t50_{lab}"] = [out["runs"][f"c_center_s{s}"].get(f"t50_{lab}") for s in SEEDS]
    summ[f"open_onset_{lab}"] = [out["runs"][f"c_center_s{s}"].get(f"onset_{lab}") for s in SEEDS]
out["summary"] = summ
os.makedirs(OUT, exist_ok=True)
json.dump(out, open(os.path.join(OUT, "reanalysis.json"), "w"), indent=1, default=float)
pd.DataFrame(curves).to_csv(os.path.join(OUT, "curves_by_base.csv"), index=False)
print(json.dumps(summ, indent=1, default=float)[:4000])
