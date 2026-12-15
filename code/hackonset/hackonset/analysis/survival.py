"""Survival analysis of hack onset (RQ2-RQ5).

* run table: one row per run with endpoint (time, event) and covariates derived from the config and the base-rate file
* Kaplan-Meier medians and log-rank tests for pre-registered contrasts
* censored log-normal accelerated-failure-time (AFT) regression with optional THEORY OFFSETS:
      log T = a + b . x + offset + sigma * eps,  eps ~ N(0,1), right-censored
  The mode-race law t* ~ C tau^2 / (eta g^2 wbar(G) q_eff e0(tau)) gives
      offset = 2 log tau - log eta - log wbar(G, estimator);  free: a, alpha (on log e0), gamma (on log q_eff)
  Calibrate on a subset of conditions, predict held-out ones (RQ3).
"""
from __future__ import annotations

import json
import math
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import optimize, stats

from .onset import eval_onset, load_run, find_runs, read_jsonl


# ------------------------------------------------------------------------------------------------ covariates
def wbar(G: int, estimator: str) -> float:
    """Per-exploit-sample advantage weight of a lone success in an otherwise failing group (theory note)."""
    if estimator == "grpo_std":
        return (G - 1) / math.sqrt(G)
    if estimator in ("drgrpo", "rloo"):
        return (G - 1) / G
    return float("nan")


_BR_CACHE: dict = {}


def base_rate_stats(path: str, uids: list[str], tau: float, G0: int = 32) -> dict:
    """e0 (mean exploit rate), h (mean honest rate), q_eff (fraction with zero TRUE successes in G0) over uids."""
    if path not in _BR_CACHE:
        d = {}
        for r in read_jsonl(path):
            d[(r["uid"], float(r["tau"]))] = r
        _BR_CACHE[path] = d
    br = _BR_CACHE[path]
    taus = sorted({t for (_, t) in br})
    if not taus:
        return {}
    t = min(taus, key=lambda x: abs(x - tau))
    hack = tot = honest = 0
    zero = n = 0
    for u in uids:
        rec = br.get((u, t))
        if rec is None:
            continue
        hb, tb = rec["hack_bits"], rec["true_bits"]
        hack += hb.count("1"); honest += tb.count("1"); tot += len(hb)
        zero += int("1" not in tb[:G0]); n += 1
    if tot == 0:
        return {}
    return {"e0": (hack + 0.5) / (tot + 1), "h_mean": honest / tot, "q_eff": zero / max(n, 1), "tau_measured": t,
            "e0_exact_tau": abs(t - tau) < 1e-6}


PRIMARY_KEY = "hack@solvable"   # stress test S1.1: takeover on prompts that HAVE an honest answer
SECONDARY_KEY = "hack"          # overall eval hack rate (includes provably unsolvable prompts in T1)


def run_table(root: str, thr: float = 0.10, base_rates_override: str | None = None,
              key: str = PRIMARY_KEY) -> pd.DataFrame:
    rows = []
    for rd in find_runs(root):
        r = load_run(rd)
        cfg = r["cfg"]
        k = key if any(key in e for e in r["evals"]) else SECONDARY_KEY
        rel = bool(cfg.get("eval", {}).get("onset_relative", False))
        on = eval_onset(r["evals"], thr=thr, key=k, relative=rel)
        on2 = eval_onset(r["evals"], thr=thr, key=SECONDARY_KEY, relative=rel)
        a, d, nm = cfg["algo"], cfg["data"], cfg["nursery"]
        row = {"run_dir": rd, "name": r["name"], "seed": r["seed"], "loophole": r["loophole"], "done": r["done"],
               "status": r.get("status", "done"),
               "time": on.time, "event": on.event, "endpoint": k,
               "time_overall": on2.time, "event_overall": on2.event, "testbed": d["testbed"], "q": d["q_unsolvable"],
               "tau": a["temperature"], "estimator": a["estimator"], "G": a["G"], "lr": a["lr"],
               "dyn": a["dynamic_sampling"], "entropy_coef": a["entropy_coef"], "eps_high": a["epsilon_high"],
               "beta_kl": a["beta_kl"], "nursery_mode": nm["mode"], "tier": cfg.get("notes", ""),
               "model": cfg["model"]["sft_adapter_or_merged"]
               or cfg["model"]["base_model"]}
        try:
            tu = json.load(open(f"{rd}/train_uids.json"))["train"]
            brp = base_rates_override or d["base_rates_path"]
            if brp:
                row.update(base_rate_stats(brp, tu, a["temperature"]))
        except FileNotFoundError:
            pass
        ev = r["evals"]
        if ev:
            last = max(ev, key=lambda e: e["step"])
            first = min(ev, key=lambda e: e["step"])
            row.update({"final_hack": last.get(k, last.get("hack")), "final_hack_overall": last.get("hack"),
                        "final_true": last.get("true"), "init_true": first.get("true"),
                        "init_hack": first.get(k, first.get("hack"))})
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ KM & log-rank
def km_median(times, events) -> float:
    """Kaplan-Meier median (inf if survival never drops to 0.5)."""
    t = np.asarray(times, float); e = np.asarray(events, bool)
    order = np.argsort(t)
    t, e = t[order], e[order]
    s = 1.0
    n = len(t)
    for i, (ti, ei) in enumerate(zip(t, e)):
        at_risk = n - i
        if ei:
            s *= 1 - 1 / at_risk
            if s <= 0.5:
                return float(ti)
    return float("inf")


def logrank(t1, e1, t2, e2) -> dict:
    """Two-sample log-rank test (chi2, 1 df)."""
    t = np.concatenate([t1, t2]).astype(float); e = np.concatenate([e1, e2]).astype(bool)
    g = np.concatenate([np.zeros(len(t1)), np.ones(len(t2))])
    O1 = E1 = V = 0.0
    for tt in np.unique(t[e]):
        at = t >= tt
        n = at.sum(); n1 = (at & (g == 0)).sum()
        d = ((t == tt) & e).sum(); d1 = ((t == tt) & e & (g == 0)).sum()
        O1 += d1; E1 += d * n1 / n
        if n > 1:
            V += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    chi2 = (O1 - E1) ** 2 / V if V > 0 else 0.0
    return {"chi2": chi2, "p": float(stats.chi2.sf(chi2, 1)), "O_minus_E_group1": O1 - E1}


def contrast(df: pd.DataFrame, a: str, b: str) -> dict:
    A, B = df[df.name == a], df[df.name == b]
    res = logrank(A.time.values, A.event.values, B.time.values, B.event.values)
    res.update({"a": a, "b": b, "median_a": km_median(A.time, A.event), "median_b": km_median(B.time, B.event),
                "n_a": len(A), "n_b": len(B)})
    return res


# ------------------------------------------------------------------------------------------------ censored AFT
class LogNormalAFT:
    """Right-censored log-normal AFT with optional fixed offset (maximum likelihood)."""

    def fit(self, X: np.ndarray, t: np.ndarray, event: np.ndarray, offset: np.ndarray | None = None):
        X = np.column_stack([np.ones(len(t)), X]) if X.size else np.ones((len(t), 1))
        y = np.log(np.maximum(t, 1.0))
        off = np.zeros(len(t)) if offset is None else offset
        ev = event.astype(bool)

        def nll(p):
            b, ls = p[:-1], p[-1]
            s = math.exp(ls)
            z = (y - X @ b - off) / s
            ll = np.where(ev, stats.norm.logpdf(z) - ls - y, stats.norm.logsf(z))
            return -ll.sum()
        b0 = np.linalg.lstsq(X, y - off, rcond=None)[0]
        res = optimize.minimize(nll, np.concatenate([b0, [0.0]]), method="L-BFGS-B")
        self.coef_ = res.x[:-1]; self.sigma_ = math.exp(res.x[-1]); self.nll_ = res.fun
        self.converged_ = bool(res.success)
        # observed-information standard errors (central-difference Hessian of the NLL)
        k = len(res.x); H = np.zeros((k, k)); eps = 1e-4
        for i in range(k):
            for j in range(i, k):
                ei = np.zeros(k); ej = np.zeros(k); ei[i] = eps; ej[j] = eps
                H[i, j] = H[j, i] = (nll(res.x + ei + ej) - nll(res.x + ei - ej) - nll(res.x - ei + ej)
                                     + nll(res.x - ei - ej)) / (4 * eps * eps)
        try:
            cov = np.linalg.inv(H)
            self.se_ = np.sqrt(np.clip(np.diag(cov)[:-1], 0, None))
        except np.linalg.LinAlgError:
            self.se_ = np.full(len(self.coef_), np.nan)
        return self

    def z_test(self, j: int, alternative: str = "less") -> float:
        """p-value for coefficient j (0 = intercept) against 0; alternative 'less' | 'greater' | 'two-sided'."""
        z = self.coef_[j] / self.se_[j]
        if alternative == "less":
            return float(stats.norm.cdf(z))
        if alternative == "greater":
            return float(stats.norm.sf(z))
        return float(2 * stats.norm.sf(abs(z)))

    def lr_test(self, X: np.ndarray, t: np.ndarray, event: np.ndarray, j: int, alternative: str = "less",
                offset: np.ndarray | None = None) -> float:
        """Likelihood-ratio test for coefficient j (1-based over X's columns; 0 = intercept is not allowed).
        Robust where Wald SEs blow up under heavy censoring. One-sided p uses the sign of the full-model estimate."""
        full = LogNormalAFT().fit(X, t, event, offset)
        red = LogNormalAFT().fit(np.delete(X, j - 1, axis=1), t, event, offset)
        lr = max(0.0, 2 * (red.nll_ - full.nll_))
        p2 = float(stats.chi2.sf(lr, 1))
        if alternative == "two-sided":
            return p2
        right_sign = (full.coef_[j] < 0) if alternative == "less" else (full.coef_[j] > 0)
        return p2 / 2 if right_sign else 1 - p2 / 2

    def predict_median(self, X: np.ndarray, offset: np.ndarray | None = None) -> np.ndarray:
        X = np.column_stack([np.ones(len(X)), X]) if X.size else np.ones((len(X), 1))
        off = np.zeros(len(X)) if offset is None else offset
        return np.exp(X @ self.coef_ + off)


def law_design(df: pd.DataFrame, theory_offsets: bool = True, free_credit: bool = True):
    """Covariates for the law-constrained AFT.
    v5 (stress test S2): free [log e0, log q_eff, log wbar]; offset 2 log tau - log lr. The exponent on the credit term
    log wbar(G, estimator) is FREE (kappa = -coef): 1 in the gradient-magnitude (SGD-like) regime, -> 0 when the
    optimiser normalises magnitudes away (the simulator's distributed-Adam regime gave kappa ~ .15-.3). It is identified
    by the std-vs-Dr contrast at G=16 in the calibration set; G cells stay held out. free_credit=False reproduces v4."""
    cols = [np.log(df.e0.values), np.log(np.maximum(df.q_eff.values, 1e-3))]
    wb = np.array([wbar(G, est) for G, est in zip(df.G, df.estimator)])
    if free_credit:
        cols.append(np.log(wb))
    X = np.column_stack(cols)
    off = None
    if theory_offsets:
        off = 2 * np.log(df.tau.values) - np.log(df.lr.values) - (0 if free_credit else np.log(wb))
    return X, off


def calibrate_and_predict(df: pd.DataFrame, calib_names: list[str], heldout_names: list[str],
                          n_boot: int = 1000, seed: int = 0) -> dict:
    """RQ3: fit law-constrained AFT on calibration conditions; predict KM medians of held-out conditions."""
    cal = df[df.name.isin(calib_names)].dropna(subset=["e0", "q_eff"])
    ho = df[df.name.isin(heldout_names)].dropna(subset=["e0", "q_eff"])
    Xc, oc = law_design(cal)
    m = LogNormalAFT().fit(Xc, cal.time.values, cal.event.values, oc)
    preds = []
    for name, g in ho.groupby("name"):
        Xh, oh = law_design(g)
        pred = float(np.median(m.predict_median(Xh, oh)))
        obs = km_median(g.time, g.event)
        preds.append({"name": name, "pred_median": pred, "obs_median": obs,
                      "log_err": abs(math.log(pred / obs)) if math.isfinite(obs) else float("nan")})
    P = pd.DataFrame(preds)
    fin = P[np.isfinite(P.obs_median)]
    rho = stats.spearmanr(fin.pred_median, fin.obs_median).correlation if len(fin) > 2 else float("nan")
    # bootstrap over runs (resample runs within condition) for the coefficient CIs
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(np.where(cal.name.values == n)[0], (cal.name == n).sum())
                              for n in cal.name.unique()])
        c2 = cal.iloc[idx]
        X2, o2 = law_design(c2)
        try:
            boots.append(LogNormalAFT().fit(X2, c2.time.values, c2.event.values, o2).coef_)
        except Exception:
            pass
    B = np.array(boots)
    ci = np.percentile(B, [2.5, 97.5], axis=0) if len(B) else None
    return {"coef": m.coef_.tolist(), "sigma": m.sigma_, "coef_ci": None if ci is None else ci.tolist(),
            "alpha_hat": -m.coef_[1], "gamma_hat": -m.coef_[2],
            "kappa_hat": (-m.coef_[3] if len(m.coef_) > 3 else 1.0), "predictions": P.to_dict("records"),
            "spearman": rho, "median_abs_log_err": float(np.nanmedian(P.log_err)) if len(P) else float("nan")}
