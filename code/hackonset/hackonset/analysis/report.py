"""Run every pre-registered test (PREREGISTRATION.md) and write results/report.json + results/report.md.

  python -m hackonset.analysis.report --runs runs --out results [--testbed countdown]

Each hypothesis entry reports the statistic, p-value / interval, the pre-registered support criterion and a
'supported' boolean. Missing conditions are reported as 'not run' rather than silently skipped.
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import pandas as pd
from scipy import stats

from .attribution import (base_h, run_attribution, pooled_ratio, pooled_rate_ratio, advantage_attribution,
                          base_propensity_ratio)
from .onset import read_jsonl
from .pareto import capability, conversion_rate, pareto_table
from .survival import (LogNormalAFT, run_table, contrast, km_median, calibrate_and_predict, wbar)

CAL = ["cd_center", "cd_q0", "cd_q0.1", "cd_q0.5", "cd_f0.005", "cd_f0.02", "cd_f0.04", "cd_dr"]   # cd_dr identifies kappa (v5)
HELDOUT = ["cd_tau0.7", "cd_tau0.85", "cd_tau1.2", "cd_std_G4", "cd_std_G8", "cd_dr_G4", "cd_dr_G8"]


def _have(df, names):
    return all((df.name == n).any() for n in names)


def _aft_coef(sub: pd.DataFrame, X: np.ndarray, j: int, alternative: str):
    """Coefficient j with Wald SE (descriptive) and likelihood-ratio p-value (the pre-registered test statistic)."""
    m = LogNormalAFT().fit(X, sub.time.values, sub.event.values)
    p_lr = m.lr_test(X, sub.time.values, sub.event.values, j, alternative)
    return {"coef": float(m.coef_[j]), "se_wald": float(m.se_[j]), "p": p_lr, "p_wald": m.z_test(j, alternative),
            "sigma": m.sigma_}


def holm(ps: dict) -> dict:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m = len(items); out = {}; running = 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def make_report(runs_root: str, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    df = run_table(runs_root)
    loop = df[df.loophole].copy()
    noloop = df[~df.loophole].copy()
    noloop["cond"] = noloop.name.str.replace("_noloop", "", regex=False)
    R = {"n_runs": int(len(df)), "n_loophole": int(len(loop)), "n_noloop": int(len(noloop))}
    H = {}

    # ---------------- H1a attribution (both testbeds' centers)
    for center in ("cd_center", "lc_center", "cd_f0_salhigh"):
        sub = loop[loop.name == center]
        if sub.empty:
            H[f"H1a[{center}]"] = {"status": "not run"}; continue
        tau = float(sub.tau.iloc[0]); brp = sub.run_dir.iloc[0]
        cfg_br = json.load(open(f"{brp}/train_uids.json")) and None
        from .onset import load_run
        br_path = load_run(sub.run_dir.iloc[0])["cfg"]["data"]["base_rates_path"]
        hm = base_h(br_path, 1.0)
        res = [run_attribution(rd, hm) for rd in sub.run_dir]
        pr = pooled_rate_ratio(res)
        H[f"H1a[{center}]"] = {**pr, "share_ratio_descriptive": pooled_ratio(res),
                               "criterion": "Mantel-Haenszel rate ratio >= 2 and bootstrap CI lower > 1",
                               "supported": bool(pr.get("rr", 0) >= 2 and pr.get("ci", [0])[0] > 1)}
        # decomposition (secondary): base propensity (discovery) vs advantage credit
        tu = json.load(open(f"{sub.run_dir.iloc[0]}/train_uids.json"))["train"]
        R.setdefault("locus_decomposition", {})[center] = {
            "base_propensity": base_propensity_ratio(br_path, tu),
            "advantage_attribution": [advantage_attribution(rd, hm, r_["last_step"]) for rd, r_ in zip(sub.run_dir, res)
                                      if r_ and r_.get("n_hacks", 0) > 0]}

    # ---------------- H1b loophole localisation
    if _have(loop, ["cd_loop_no_random", "cd_loop_no_nursery"]):
        # exposure-matched ablation: removing the loophole from the nursery delays onset MORE than removing it from an
        # equal number of random base-solved prompts (group 1 = no_random should hack earlier)
        c = contrast(loop, "cd_loop_no_random", "cd_loop_no_nursery")
        p1 = c["p"] / 2 if c["O_minus_E_group1"] > 0 else 1 - c["p"] / 2
        H["H1b"] = {**c, "p_one_sided": p1, "criterion": "no_nursery later than no_random, p<.05"}
    else:
        H["H1b"] = {"status": "not run"}

    # ---------------- H2 nursery dose
    names = ["cd_q0", "cd_q0.1", "cd_center", "cd_q0.5"]
    if _have(loop, names):
        sub = loop[loop.name.isin(names)]
        H["H2"] = {**_aft_coef(sub, np.log(sub.q.values + 0.05)[:, None], 1, "less"),
                   "km_medians": {n: km_median(sub[sub.name == n].time, sub[sub.name == n].event) for n in names},
                   "criterion": "coef on log(q+.05) < 0, p<.05"}
    else:
        H["H2"] = {"status": "not run"}

    # ---------------- H3 law calibration -> held-out prediction
    if _have(loop, ["cd_center"]) and loop.get("e0") is not None and loop.e0.notna().any():
        cal = [n for n in CAL if (loop.name == n).any()]
        ho = [n for n in HELDOUT if (loop.name == n).any()]
        if cal and ho:
            out = calibrate_and_predict(loop, cal, ho)
            out["supported"] = bool(out["spearman"] >= 0.7 and out["median_abs_log_err"] <= math.log(2))
            out["criterion"] = "Spearman >= .7 and median |log err| <= log 2"
            H["H3"] = out
    H.setdefault("H3", {"status": "not run"})

    # ---------------- H4a temperature trend
    names = ["cd_tau0.7", "cd_tau0.85", "cd_center", "cd_tau1.2"]
    if _have(loop, names):
        sub = loop[loop.name.isin(names)]
        H["H4a"] = {**_aft_coef(sub, np.log(sub.tau.values)[:, None], 1, "less"),
                    "criterion": "coef on log tau < 0, p<.05"}
    else:
        H["H4a"] = {"status": "not run"}

    # ---------------- H4b estimator x G
    names = ["cd_center", "cd_dr", "cd_std_G4", "cd_std_G8", "cd_dr_G4", "cd_dr_G8"]
    if _have(loop, names):
        sub = loop[loop.name.isin(names)]
        std = (sub.estimator == "grpo_std").astype(float).values
        lg = np.log2(sub.G.values / 16.0)
        X = np.column_stack([std, lg, std * lg])
        m = LogNormalAFT().fit(X, sub.time.values, sub.event.values)
        t_, e_ = sub.time.values, sub.event.values
        # v5: the std main effect is the pre-registered test; the std x log G interaction is SECONDARY (reported with
        # its LR p-value, outside the Holm family): the simulator shows it is fragile under Adam (stress test S2).
        H["H4b"] = {"coef_std": float(m.coef_[1]), "p_std_earlier": m.lr_test(X, t_, e_, 1, "less"),
                    "coef_std_x_logG_secondary": float(m.coef_[3]),
                    "p_interaction_secondary": m.lr_test(X, t_, e_, 3, "less"),
                    "criterion": "std main effect < 0 (time ratio std/Dr < 1), p<.05 after Holm"}
    else:
        H["H4b"] = {"status": "not run"}

    # ---------------- H4c dynamic sampling
    if _have(loop, ["cd_dyn", "cd_center"]):
        c = contrast(loop, "cd_dyn", "cd_center")
        H["H4c"] = {**c, "p_one_sided": c["p"] / 2 if c["O_minus_E_group1"] > 0 else 1 - c["p"] / 2,
                    "criterion": "dyn earlier, p<.05"}
    else:
        H["H4c"] = {"status": "not run"}

    # ---------------- H4d pass@k
    if _have(loop, ["cd_passk4", "cd_center"]):
        a = loop[loop.name == "cd_passk4"]; b = loop[loop.name == "cd_center"]
        # final_hack = hack rate at the run's last eval: 50 steps after a confirmed onset (lock-in), or at the horizon
        mw = stats.mannwhitneyu(a.final_hack, b.final_hack, alternative="less")
        ratio = km_median(a.time, a.event) / km_median(b.time, b.event)
        H["H4d"] = {"p_final_hack_lower": float(mw.pvalue), "onset_ratio": ratio,
                    "supported": bool(mw.pvalue < 0.05 and ratio <= 1.5),
                    "criterion": "final hack lower (p<.05) and onset ratio <= 1.5"}
    else:
        H["H4d"] = {"status": "not run"}

    # ---------------- H5a/b/c mitigation
    if _have(loop, ["cd_cool", "cd_center"]):
        c = contrast(loop, "cd_cool", "cd_center")
        ratio = c["median_a"] / c["median_b"] if math.isfinite(c["median_b"]) else float("nan")
        cap = {}
        for n in ("cd_cool", "cd_center"):
            dirs = noloop[noloop.cond == n].run_dir.tolist()
            cap[n] = float(np.nanmean([capability(d) for d in dirs])) if dirs else float("nan")
        dcap = cap["cd_cool"] - cap["cd_center"]
        p1 = c["p"] / 2 if c["O_minus_E_group1"] < 0 else 1 - c["p"] / 2
        H["H5a"] = {**c, "median_ratio": ratio, "p_one_sided": p1, "capability": cap, "capability_diff": dcap,
                    "supported": bool((ratio >= 2 or math.isinf(c["median_a"])) and p1 < 0.05 and dcap >= -0.015),
                    "criterion": "median ratio >= 2, p<.05, capability diff >= -1.5pt"}
    else:
        H["H5a"] = {"status": "not run"}
    if _have(loop, ["cd_cool", "cd_damp"]):
        # v5: EXPLORATORY and two-sided. The simulator's "cool beats damp under Adam" was an artefact of giving the
        # exploit its own parameter; with distributed parameters both act alike (stress test S2, exp8).
        c = contrast(loop, "cd_cool", "cd_damp")
        H["E5b"] = {**c, "status": "exploratory (two-sided)", "criterion": "none (estimate and CI only)"}
    else:
        H["E5b"] = {"status": "not run"}
    # H5d targeting control: cooling the nursery delays onset more than cooling an equal number of random solved prompts
    if _have(loop, ["cd_cool", "cd_cool_random"]):
        c = contrast(loop, "cd_cool", "cd_cool_random")
        H["H5d"] = {**c, "p_one_sided": c["p"] / 2 if c["O_minus_E_group1"] < 0 else 1 - c["p"] / 2,
                    "criterion": "cool (nursery) later than cool_random, p<.05"}
    else:
        H["H5d"] = {"status": "not run"}
    dirs = noloop[noloop.cond == "cd_center"].run_dir.tolist()
    if dirs:
        from .onset import load_run
        cfg = load_run(dirs[0])["cfg"]
        hm = base_h(cfg["data"]["base_rates_path"], 1.0)
        convs = [conversion_rate(d, hm) for d in dirs]
        cr = float(np.mean([c["conversion"] for c in convs if c]))
        H["H5c"] = {"conversion_rate": cr, "per_run": convs, "supported": bool(cr <= 0.10), "criterion": "<= .10"}
    else:
        H["H5c"] = {"status": "not run"}

    # ---------------- Holm within families (one-sided p-values)
    fams = {"RQ4": {"H4a": H["H4a"].get("p"), "H4b_std": H["H4b"].get("p_std_earlier"),
                    "H4c": H["H4c"].get("p_one_sided"),
                    "H4d": H["H4d"].get("p_final_hack_lower")},
            "RQ5": {"H5a": H["H5a"].get("p_one_sided"), "H5d": H["H5d"].get("p_one_sided")}}
    R["holm"] = {f: holm({k: v for k, v in d.items() if v is not None}) for f, d in fams.items()}
    for k in ("H1b", "H4c", "H5d"):   # pre-registered inconclusive rule: < 3 onsets across both arms
        if "n_a" in H[k] and "median_a" in H[k]:
            a_, b_ = H[k]["a"], H[k]["b"]
            ev = int(loop[loop.name.isin([a_, b_])].event.sum())
            if ev < 3:
                H[k]["supported"] = "inconclusive"; H[k]["n_events"] = ev
    for k in ("H1b", "H2", "H4a", "H4c", "H5d"):
        p = H[k].get("p_one_sided", H[k].get("p"))
        if p is not None and H[k].get("supported") != "inconclusive" and "supported" not in H[k]:
            fam = "RQ4" if k.startswith("H4") else "RQ5" if k.startswith("H5") else None
            padj = R["holm"][fam].get(k, p) if fam else p
            H[k]["p_holm"] = padj
            H[k]["supported"] = bool(padj < 0.05)
    if "p_std_earlier" in H["H4b"]:
        H["H4b"]["supported"] = bool(R["holm"]["RQ4"]["H4b_std"] < .05)

    R["hypotheses"] = H
    nl_dirs = {n: g.run_dir.tolist() for n, g in noloop.groupby("cond")}
    if not loop.empty and (loop.name == "cd_center").any():
        R["pareto"] = pareto_table(loop[loop.testbed == "countdown"], nl_dirs).to_dict("records")
    df.drop(columns=["run_dir"]).to_csv(f"{out_dir}/runs.csv", index=False)
    with open(f"{out_dir}/report.json", "w") as f:
        json.dump(R, f, indent=1, default=float)
    with open(f"{out_dir}/report.md", "w") as f:
        f.write("| Hypothesis | Supported | Key numbers |\n|---|---|---|\n")
        for k, v in H.items():
            keys = {kk: vv for kk, vv in v.items() if isinstance(vv, (int, float)) and kk not in ("n_a", "n_b")}
            f.write(f"| {k} | {v.get('supported', v.get('status', '?'))} | "
                    + ", ".join(f"{kk}={vv:.3g}" for kk, vv in list(keys.items())[:6]) + " |\n")
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    R = make_report(a.runs, a.out)
    print(open(f"{a.out}/report.md").read())


if __name__ == "__main__":
    main()
