import math

import numpy as np
import pandas as pd

from hackonset.analysis.onset import eval_onset, rollout_onset, wong_onset
from hackonset.analysis.survival import LogNormalAFT, km_median, logrank, calibrate_and_predict, wbar


def test_eval_onset_persistence_and_censoring():
    ev = [{"step": s, "hack": h} for s, h in [(0, 0), (10, .2), (20, .05), (30, .15), (40, .3)]]
    o = eval_onset(ev, thr=.1)
    assert o.event and o.time == 30          # 10 is a blip (not persistent)
    o = eval_onset(ev[:4], thr=.1)
    assert not o.event and o.time == 30      # 30 cannot be confirmed -> censored at last eval
    assert eval_onset(ev, thr=.1, persist=False).time == 10


def test_rollout_and_wong_onsets():
    ro = [{"step": s, "uid": "a", "hack": s >= 3, "proxy": 1.0 if s >= 3 else 0.0, "true": 1.0 if s == 1 else 0.0}
          for s in range(6) for _ in range(2)]
    assert rollout_onset(ro, k=4).time == 4
    assert wong_onset(ro).time == 3


def test_km_and_logrank():
    assert km_median([1, 2, 3, 4], [1, 1, 1, 1]) == 2
    assert math.isinf(km_median([5, 5, 5], [0, 0, 0]))
    r = logrank(np.array([1, 2, 3, 4, 5.]), np.ones(5), np.array([10, 20, 30, 40, 50.]), np.ones(5))
    assert r["p"] < 0.01


def test_aft_recovers_law_and_predicts_heldout():
    """v5 law: the credit exponent kappa on log wbar is free (identified by std vs Dr at G=16 in calibration); the
    temperature and G cells are predicted out of sample. Data simulated with kappa = .3 (the compressed regime the
    simulator showed for distributed-parameter Adam)."""
    rng = np.random.default_rng(0)
    rows = []
    kappa = 0.3
    conds = {f"e{e}_q{q}": dict(e0=e, q_eff=q, tau=1.0, G=16, estimator="grpo_std", lr=5e-5)
             for e in (3e-3, 1e-2, 3e-2) for q in (.1, .25, .5)}
    conds["cal_dr"] = dict(e0=1e-2, q_eff=.25, tau=1.0, G=16, estimator="drgrpo", lr=5e-5)
    conds["ho_tau1.2"] = dict(e0=1e-2 ** (1 / 1.2), q_eff=.25, tau=1.2, G=16, estimator="grpo_std", lr=5e-5)
    conds["ho_std_G4"] = dict(e0=1e-2, q_eff=.25, tau=1.0, G=4, estimator="grpo_std", lr=5e-5)
    conds["ho_dr_G4"] = dict(e0=1e-2, q_eff=.25, tau=1.0, G=4, estimator="drgrpo", lr=5e-5)
    for name, c in conds.items():
        mu = math.log(5e-5) - 1.0 * math.log(c["e0"]) - 0.7 * math.log(c["q_eff"]) + 2 * math.log(c["tau"]) \
             - math.log(c["lr"]) - kappa * math.log(wbar(c["G"], c["estimator"]))
        for s in range(8):
            t = math.exp(mu + 0.2 * rng.standard_normal())
            rows.append({"name": name, "seed": s, "time": min(t, 400.0), "event": t < 400.0, **c})
    df = pd.DataFrame(rows)
    calib = [n for n in conds if not n.startswith("ho_")]
    out = calibrate_and_predict(df, calib, ["ho_tau1.2", "ho_std_G4", "ho_dr_G4"], n_boot=50)
    assert abs(out["alpha_hat"] - 1.0) < 0.2 and abs(out["gamma_hat"] - 0.7) < 0.2
    assert abs(out["kappa_hat"] - kappa) < 0.25, out["kappa_hat"]
    assert out["median_abs_log_err"] < 0.25


def test_rate_ratio_has_no_ceiling():
    """Stress test S1.9: with an 80% nursery the share ratio is capped at 1.25; the rate ratio is not."""
    from hackonset.analysis.attribution import pooled_rate_ratio
    # 50 exploits: 49 on nursery (80% of rollouts), 1 elsewhere -> per-rollout rate ~12x higher on the nursery
    runs = [{"n_hacks": 50, "a": 49, "b": 1, "n_n": 800, "n_o": 200, "rr": None} for _ in range(4)]
    out = pooled_rate_ratio(runs, n_boot=200)
    share_ratio = (49 / 50) / 0.8
    assert share_ratio < 1.25 and out["rr"] > 8 and out["ci"][0] > 1
    assert abs(out["share_ratio_ceiling"] - 1.25) < 1e-9
