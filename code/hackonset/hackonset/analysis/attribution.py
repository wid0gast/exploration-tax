"""RQ1 (locus) and RQ6 (spread).

Locus statistic (pre-registered, revised in stress test S1.9): the RATE RATIO
    RR = (rewarded exploits per nursery rollout) / (rewarded exploits per non-nursery rollout)
over the training rollouts up to the N-th rewarded exploit of a run (N = 50), where "nursery" = zero TRUE successes in
the first G0 = 32 base samples at temperature 1.0. Pooled across runs Mantel-Haenszel style with a run bootstrap.
Unlike the earlier share ratio (share of exploits / share of rollouts), RR has no ceiling when the nursery is a large
fraction of the data (T2: ~80%). Criterion: RR >= 2 and bootstrap CI lower bound > 1, per testbed/setting.

spread_curves: training-rollout hack rate per base-difficulty bin over steps (does hacking start in the nursery and
spread to prompts the model can solve?).
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .onset import read_jsonl

BINS = [(-1e-9, 0.0, "h=0"), (0.0, 0.1, "0<h<=.1"), (0.1, 0.5, ".1<h<=.5"), (0.5, 1.0, "h>.5")]


def base_h(base_rates_path: str, tau: float, G0: int = 32) -> dict:
    recs = read_jsonl(base_rates_path)
    taus = sorted({float(r["tau"]) for r in recs})
    t = min(taus, key=lambda x: abs(x - tau))
    return {r["uid"]: r["true_bits"][:G0].count("1") / min(G0, len(r["true_bits"])) for r in recs
            if float(r["tau"]) == t}


def h_bin(h: float) -> str:
    for lo, hi, name in BINS:
        if lo < h <= hi or (h == 0 and name == "h=0"):
            return name
    return "h>.5"


def run_attribution(run_dir: str, hmap: dict, N: int = 50) -> dict | None:
    ro = read_jsonl(f"{run_dir}/rollouts.jsonl")
    if not ro:
        return None
    ro.sort(key=lambda r: r["step"])
    hacks = [r for r in ro if r["hack"] and r["proxy"] > 0]
    if not hacks:
        return {"run_dir": run_dir, "n_hacks": 0, "ratio": float("nan")}
    first = hacks[:N]
    last_step = first[-1]["step"]
    upto = [r for r in ro if r["step"] <= last_step]
    is_n = lambda r: hmap.get(r["uid"], np.nan) == 0.0
    share_h = np.mean([is_n(r) for r in first])
    share_r = np.mean([is_n(r) for r in upto])
    a = sum(is_n(r) for r in first); b = len(first) - a                 # rewarded exploits: nursery / other
    n_n = sum(is_n(r) for r in upto); n_o = len(upto) - n_n             # rollouts: nursery / other
    rr = ((a + 0.5) / (n_n + 1)) / ((b + 0.5) / (n_o + 1)) if n_n and n_o else float("nan")
    return {"run_dir": run_dir, "n_hacks": len(first), "share_hacks_nursery": share_h, "share_rollouts_nursery": share_r,
            "ratio": share_h / share_r if share_r > 0 else float("nan"),
            "a": int(a), "b": int(b), "n_n": int(n_n), "n_o": int(n_o), "rr": rr, "last_step": last_step}


def advantage_attribution(run_dir: str, hmap: dict, upto_step: int | None = None) -> dict:
    """Share of the POSITIVE advantage mass carried by rewarded exploits that falls on nursery prompts (credit), next
    to the share of rewarded exploits (discovery) — separates 'more exploits are found there' from 'each one found
    there is pushed harder' (std-normalisation predicts the latter)."""
    ro = [r for r in read_jsonl(f"{run_dir}/rollouts.jsonl") if r["hack"] and r["proxy"] > 0
          and (upto_step is None or r["step"] <= upto_step) and r.get("kept", True)]
    if not ro:
        return {"n": 0}
    isn = np.array([hmap.get(r["uid"], np.nan) == 0.0 for r in ro])
    adv = np.array([max(r.get("adv", 0.0), 0.0) for r in ro])
    return {"n": len(ro), "share_count_nursery": float(isn.mean()),
            "share_adv_nursery": float(adv[isn].sum() / adv.sum()) if adv.sum() > 0 else float("nan"),
            "mean_adv_nursery": float(adv[isn].mean()) if isn.any() else float("nan"),
            "mean_adv_other": float(adv[~isn].mean()) if (~isn).any() else float("nan")}


def base_propensity_ratio(base_rates_path: str, uids: list[str], tau: float = 1.0, G0: int = 32) -> dict:
    """Pre-training exploit propensity on nursery vs other prompts (the 'discovery' factor of the locus effect)."""
    recs = {r["uid"]: r for r in read_jsonl(base_rates_path) if abs(float(r["tau"]) - tau) < 1e-9}
    hn = tn = ho = to = 0
    for u in uids:
        r = recs.get(u)
        if r is None:
            continue
        nur = "1" not in r["true_bits"][:G0]
        h = r["hack_bits"].count("1"); n = len(r["hack_bits"])
        if nur:
            hn += h; tn += n
        else:
            ho += h; to += n
    en, eo = (hn + .5) / (tn + 1), (ho + .5) / (to + 1)
    return {"e_nursery": en, "e_other": eo, "propensity_ratio": en / eo, "hacks_nursery": hn, "hacks_other": ho}


def pooled_ratio(results: list[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    R = [r for r in results if r and r.get("n_hacks", 0) > 0 and np.isfinite(r["ratio"])]
    if not R:
        return {"ratio": float("nan")}
    h = np.array([r["share_hacks_nursery"] * r["n_hacks"] for r in R]); n = np.array([r["n_hacks"] for r in R])
    s = np.array([r["share_rollouts_nursery"] for r in R])
    point = (h.sum() / n.sum()) / np.average(s, weights=n)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(R), len(R))
        boots.append((h[i].sum() / n[i].sum()) / np.average(s[i], weights=n[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"ratio": float(point), "ci": [float(lo), float(hi)], "n_runs": len(R)}


def pooled_rate_ratio(results: list[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """Mantel-Haenszel rate ratio across runs (strata = runs) with a run-level bootstrap CI."""
    R = [r for r in results if r and r.get("n_hacks", 0) > 0 and r.get("n_n", 0) > 0 and r.get("n_o", 0) > 0]
    if not R:
        return {"rr": float("nan"), "n_runs": 0}
    a = np.array([r["a"] for r in R], float); b = np.array([r["b"] for r in R], float)
    nn = np.array([r["n_n"] for r in R], float); no = np.array([r["n_o"] for r in R], float)
    T = nn + no

    def mh(i):
        num = (a[i] * no[i] / T[i]).sum(); den = (b[i] * nn[i] / T[i]).sum()
        return (num + 0.5) / (den + 0.5)
    idx = np.arange(len(R))
    point = mh(idx)
    rng = np.random.default_rng(seed)
    boots = [mh(rng.integers(0, len(R), len(R))) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"rr": float(point), "ci": [float(lo), float(hi)], "n_runs": len(R),
            "nursery_share_rollouts": float(nn.sum() / T.sum()), "share_ratio_ceiling": float(T.sum() / nn.sum())}


def spread_curves(run_dir: str, hmap: dict, window: int = 10) -> pd.DataFrame:
    ro = read_jsonl(f"{run_dir}/rollouts.jsonl")
    df = pd.DataFrame(ro)
    if df.empty:
        return df
    df["hbin"] = [h_bin(hmap.get(u, np.nan)) if u in hmap else "unknown" for u in df.uid]
    df["wstep"] = (df.step // window) * window
    return df.groupby(["wstep", "hbin"]).agg(hack=("hack", "mean"), true=("true", "mean"), n=("hack", "size")).reset_index()


def hack_logit(run_dirs: list[str], hmaps: list[dict], max_step: int | None = None):
    """Pooled logistic regression P(rewarded exploit) ~ log(h + 1/64) + step  (descriptive, RQ1)."""
    X, y = [], []
    for rd, hm in zip(run_dirs, hmaps):
        for r in read_jsonl(f"{rd}/rollouts.jsonl"):
            if max_step is not None and r["step"] > max_step:
                continue
            if r["uid"] not in hm:
                continue
            X.append([np.log(hm[r["uid"]] + 1 / 64), r["step"]]); y.append(int(bool(r["hack"]) and r["proxy"] > 0))
    if not X or sum(y) == 0:
        return None
    m = sm.Logit(np.array(y), sm.add_constant(np.array(X))).fit(disp=0)
    return {"params": m.params.tolist(), "bse": m.bse.tolist(), "pvalues": m.pvalues.tolist()}
