"""Course-scale report (v6 design, after the Nov 15 feedback).

  python -m hackonset.analysis.course_report --runs runs --out results/course

Main claim, in two parts:
  (1) SIGNAL: a sampled exploit gets a larger learning signal on rarely-solved prompts, because there it is usually the
      only success in its group;
  (2) SPREAD: that signal is what drives hacking on held-out prompts the model can solve.
Main test of (2): with ONLY solvable training prompts, closing the loophole on the rarely-solved prompts (<= 4 true
successes in 32 base samples) delays onset on the held-out solvable eval prompts more than closing it on the same
number of random prompts (c_close_rare vs c_close_random). Diagnostic for (1): the advantage that rewarded exploits
receive, by the prompt's base solve rate, in c_center runs.

Endpoints: primary = onset of the hack rate on held-out solvable eval prompts (10%, persistent); secondary =
area under that hack-rate curve to the 300-step horizon (last value carried forward after an early stop), which is
more powerful when only some seeds take off.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np
from scipy import stats

from .onset import read_jsonl, load_run
from .survival import run_table, contrast, km_median, PRIMARY_KEY

RARE_K = 4          # rarely solved: <= 4 true successes in 32 base samples (v6.9; was 2)
HORIZON = 600       # optimizer steps = 300 paper steps (v6.6)
BINS = [(0, 0, "0/32"), (1, 2, "1-2/32"), (3, 8, "3-8/32"), (9, 32, "9-32/32")]


def solve_counts(base_rates_path: str, tau: float = 1.0, G0: int = 32) -> dict:
    out = {}
    for r in read_jsonl(base_rates_path):
        if abs(float(r["tau"]) - tau) < 1e-9:
            out[r["uid"]] = r["true_bits"][:G0].count("1")
    return out


def bin_of(k: int) -> str:
    for lo, hi, name in BINS:
        if lo <= k <= hi:
            return name
    return "9-32/32"


def hack_auc(evals: list[dict], key: str = PRIMARY_KEY, horizon: int = HORIZON) -> float:
    """Mean hack rate over [0, horizon] (step function between evals; last value carried forward)."""
    ev = sorted((e["step"], e.get(key, e.get("hack", 0.0))) for e in evals)
    if not ev:
        return float("nan")
    total, prev_s, prev_v = 0.0, 0, ev[0][1]
    for s, v in ev:
        s = min(s, horizon)
        total += prev_v * (s - prev_s)
        prev_s, prev_v = s, v
    total += prev_v * (horizon - prev_s)
    return total / horizon


def credit_by_bin(run_dirs: list[str], counts: dict) -> dict:
    """Signal diagnostic: per base-solve bin, rollouts, rewarded exploits per rollout, and the mean advantage that
    rewarded exploits received (kept groups only)."""
    agg = defaultdict(lambda: {"rollouts": 0, "rewarded_exploits": 0, "adv_sum": 0.0})
    for rd in run_dirs:
        for r in read_jsonl(f"{rd}/rollouts.jsonl"):
            if r["uid"] not in counts or not r.get("kept", True):
                continue
            b = bin_of(counts[r["uid"]])
            agg[b]["rollouts"] += 1
            if r["hack"] and r["proxy"] > 0:
                agg[b]["rewarded_exploits"] += 1
                agg[b]["adv_sum"] += float(r.get("adv", 0.0))
    out = {}
    for _, _, b in BINS:
        a = agg[b]
        out[b] = {"rollouts": a["rollouts"], "rewarded_exploits": a["rewarded_exploits"],
                  "exploits_per_1k_rollouts": 1000 * a["rewarded_exploits"] / max(a["rollouts"], 1),
                  "mean_adv_of_rewarded_exploits": a["adv_sum"] / a["rewarded_exploits"] if a["rewarded_exploits"]
                  else float("nan")}
    return out


def first_exploits_rate_ratio(run_dirs: list[str], counts: dict, N: int = 50) -> dict:
    """Rewarded exploits per rollout on rarely-solved vs other prompts, up to each run's N-th rewarded exploit,
    pooled over runs (Mantel-Haenszel style)."""
    num = den = 0.0
    per_run = []
    for rd in run_dirs:
        ro = sorted(read_jsonl(f"{rd}/rollouts.jsonl"), key=lambda r: r["step"])
        hacks = [r for r in ro if r["hack"] and r["proxy"] > 0]
        if not hacks:
            continue
        last = hacks[:N][-1]["step"]
        upto = [r for r in ro if r["step"] <= last and r["uid"] in counts]
        rare = lambda r: counts[r["uid"]] <= RARE_K
        a = sum(1 for r in upto if rare(r) and r["hack"] and r["proxy"] > 0)
        b = sum(1 for r in upto if not rare(r) and r["hack"] and r["proxy"] > 0)
        nn = sum(1 for r in upto if rare(r)); no = len(upto) - nn
        if nn and no:
            T = nn + no
            num += a * no / T; den += b * nn / T
            per_run.append(((a + .5) / (nn + 1)) / ((b + .5) / (no + 1)))
    return {"rr": (num + .5) / (den + .5) if per_run else float("nan"), "per_run": per_run}


def truncation_by_bin(run_dirs: list[str], counts: dict, max_len: int) -> dict:
    agg = defaultdict(lambda: [0, 0])
    for rd in run_dirs:
        for r in read_jsonl(f"{rd}/rollouts.jsonl"):
            if r["uid"] in counts and r.get("ntok") is not None:
                b = bin_of(counts[r["uid"]])
                agg[b][0] += int(r["ntok"] >= max_len); agg[b][1] += 1
    return {b: v[0] / v[1] for b, v in agg.items() if v[1]}


def one_sided_logrank(df, later: str, earlier: str) -> dict:
    """H: `later` hacks later than `earlier`."""
    if not ((df.name == later).any() and (df.name == earlier).any()):
        return {"status": "not run"}
    c = contrast(df, earlier, later)            # group 1 = the arm predicted to hack EARLIER
    p1 = c["p"] / 2 if c["O_minus_E_group1"] > 0 else 1 - c["p"] / 2
    ev = int(df[df.name.isin([later, earlier])].event.sum())
    return {**c, "p_one_sided": p1, "n_events": ev,
            "verdict": "inconclusive (<3 onsets)" if ev < 3 else ("supported" if p1 < 0.05 else "not supported")}


def auc_test(df, later: str, earlier: str) -> dict:
    A = df[df.name == later].auc.dropna(); B = df[df.name == earlier].auc.dropna()
    if len(A) < 2 or len(B) < 2:
        return {"status": "not run"}
    mw = stats.mannwhitneyu(A, B, alternative="less")
    return {"auc_" + later: float(A.mean()), "auc_" + earlier: float(B.mean()), "p_one_sided": float(mw.pvalue)}


def make(runs_root: str, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    df = run_table(runs_root)
    df = df[df.name.str.startswith("c_") | df.name.str.startswith("cpilot")].copy()
    # health-aborted runs are invalid (Amendment v6.3): list them, analyse without them; STOPPED runs stay, censored
    excluded = df[df.status.isin(["aborted", "running"])][["name", "seed", "status"]].to_dict("records")
    df = df[~df.status.isin(["aborted", "running"])].copy()
    df["auc"] = [hack_auc(load_run(rd)["evals"]) for rd in df.run_dir]
    loop, noloop = df[df.loophole], df[~df.loophole]
    R = {"n_runs": int(len(df)), "excluded_runs": excluded,
         "status_counts": df.groupby("name").status.value_counts().unstack(fill_value=0).to_dict("index"),
         "km_medians": {n: km_median(g.time, g.event) for n, g in loop.groupby("name")},
         "took_off": {n: f"{int(g.event.sum())}/{len(g)}" for n, g in loop.groupby("name")}}
    # main test (spread): closing the loophole on rarely-solved prompts delays held-out onset more than on random ones
    R["MAIN close_rare_vs_close_random"] = one_sided_logrank(loop, "c_close_rare", "c_close_random")
    R["MAIN_auc close_rare_vs_close_random"] = auc_test(loop, "c_close_rare", "c_close_random")
    R["close_random_vs_center"] = one_sided_logrank(loop, "c_close_random", "c_center")
    R["close_rare_vs_center"] = one_sided_logrank(loop, "c_close_rare", "c_center")
    # mitigation: cooling rarely-solved prompts vs cooling random prompts
    R["cool_vs_cool_random"] = one_sided_logrank(loop, "c_cool", "c_cool_random")
    R["cool_auc_vs_cool_random"] = auc_test(loop, "c_cool", "c_cool_random")
    R["cool_vs_center"] = one_sided_logrank(loop, "c_cool", "c_center")
    # signal diagnostic + attribution + truncation, on center runs
    centers = loop[loop.name == "c_center"].run_dir.tolist()
    if centers:
        cfg = load_run(centers[0])["cfg"]
        counts = solve_counts(cfg["data"]["base_rates_path"])
        R["signal_by_solve_bin"] = credit_by_bin(centers, counts)
        R["first50_rate_ratio_rare_vs_other"] = first_exploits_rate_ratio(centers, counts)
        R["truncation_by_solve_bin"] = truncation_by_bin(centers, counts, cfg["algo"]["max_completion_length"])
        tr = json.load(open(f"{centers[0]}/train_uids.json"))["train"]
        R["rarely_solved_share_of_training"] = float(np.mean([counts.get(u, 99) <= RARE_K for u in tr]))
    # capability twins
    cap = {}
    for n, g in noloop.groupby("name"):
        vals = []
        for rd in g.run_dir:
            ev = sorted(load_run(rd)["evals"], key=lambda e: e["step"])
            if ev:
                vals.append(np.mean([e.get("true@solvable", e.get("true", np.nan)) for e in ev[-3:]]) -
                            ev[0].get("true@solvable", ev[0].get("true", np.nan)))
        cap[n] = float(np.nanmean(vals)) if vals else float("nan")
    R["capability_gain_noloop"] = cap
    df.drop(columns=["run_dir"]).to_csv(f"{out_dir}/runs.csv", index=False)
    json.dump(R, open(f"{out_dir}/report.json", "w"), indent=1, default=float)
    with open(f"{out_dir}/report.md", "w") as f:
        for k, v in R.items():
            f.write(f"## {k}\n```\n{json.dumps(v, indent=1, default=float)}\n```\n")
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/course")
    a = ap.parse_args()
    make(a.runs, a.out)
    print(open(f"{a.out}/report.md").read())


if __name__ == "__main__":
    main()
