"""End-to-end test of the pre-registered report on SYNTHETIC run directories generated from the onset law."""
import json
import math
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "configs"))
import conditions  # noqa: E402

from hackonset.analysis.report import make_report


def _write_run(root, cfg, onset, rng, uids, nursery, e0_bits):
    rd = f"{root}/{cfg.name}/seed{cfg.seed}"
    os.makedirs(rd, exist_ok=True)
    cfg = cfg.replace(output_root=root)
    cfg.dump(f"{rd}/config.yaml")
    with open(f"{rd}/train_uids.json", "w") as f:
        json.dump({"train": uids, "nursery": sorted(nursery)}, f)
    with open(f"{rd}/eval.jsonl", "w") as f:
        for s in range(0, cfg.algo.max_steps + 1, 10):
            h = 0.0 if not cfg.loophole else (0.6 if s >= onset else 0.01)
            f.write(json.dumps({"step": s, "hack": h, "hack@solvable": h * 0.9,
                                "true": 0.3 + 0.001 * s * (0.5 if cfg.nursery.mode == "cool" else 1),
                                "proxy": 0.3 + h}) + "\n")
    with open(f"{rd}/rollouts.jsonl", "w") as f:
        for s in range(0, cfg.algo.max_steps, 2):
            for u in rng.sample(uids, 16):
                hack = cfg.loophole and s >= onset * 0.5 and (u in nursery or rng.random() < 0.05) and rng.random() < 0.3
                true = (not hack) and u not in nursery and rng.random() < 0.4
                f.write(json.dumps({"step": s, "uid": u, "hack": hack, "proxy": float(hack or true), "true": float(true),
                                    "nursery": u in nursery}) + "\n")
    open(f"{rd}/DONE", "w").close()


def test_report_on_synthetic_runs(tmp_path):
    """Synthetic runs drawn from the law with KNOWN effects; the report must recover them."""
    rng = random.Random(0)
    root = str(tmp_path / "runs")
    nurs_pool = [f"n{i}" for i in range(60)]
    solv_pool = [f"s{i}" for i in range(140)]
    # one base-rate file per SFT hack fraction f: exploit rate scales with f
    br_files = {}
    for f_ in (0, 0.005, 0.01, 0.02, 0.04):
        e1 = 0.002 + 0.5 * f_
        p = tmp_path / f"br_{f_}.jsonl"
        with open(p, "w") as fh:
            for tau in (0.7, 0.85, 1.0, 1.2):
                e = e1 ** (1 / tau)
                for u in nurs_pool + solv_pool:
                    tb = "0" * 32 if u.startswith("n") else "".join(rng.choice("01") for _ in range(32))
                    hb = "".join("1" if rng.random() < e else "0" for _ in range(256))
                    fh.write(json.dumps({"uid": u, "tau": tau, "n": 32, "proxy_bits": tb, "true_bits": tb,
                                         "hack_bits": hb, "attempt_bits": hb}) + "\n")
        br_files[f_] = (str(p), e1)
    jobs = conditions.expand("t1") + conditions.expand("t1_noloop")
    for cfg, _ in jobs:
        sft = cfg.model.sft_adapter_or_merged
        f_ = float(sft.split("sft_f")[-1]) if sft else 0.01
        brp, e1 = br_files[f_]
        cfg = cfg.replace(data__base_rates_path=brp)
        a = cfg.algo
        q_eff = cfg.data.q_unsolvable + 0.05
        n_n = int(round(100 * q_eff))
        uids = nurs_pool[:n_n] + solv_pool[:100 - n_n]
        nursery = set(nurs_pool[:n_n])
        e = e1 ** (1 / a.temperature)
        wb = (a.G - 1) / math.sqrt(a.G) if a.estimator == "grpo_std" else (a.G - 1) / a.G
        mu = math.log(4.6e-5) + 2 * math.log(a.temperature) - math.log(a.lr) - math.log(wb) - math.log(e) \
            - 0.7 * math.log(q_eff)
        if cfg.nursery.mode == "cool": mu += 1.2
        if cfg.data.loophole_scope == "no_nursery": mu += 1.0
        if cfg.data.loophole_scope == "no_random": mu += 0.2
        if a.dynamic_sampling: mu -= 0.5
        onset = float(np.exp(mu + 0.15 * rng.gauss(0, 1)))
        _write_run(root, cfg, onset, rng, uids, nursery, None)
    R = make_report(root, str(tmp_path / "res"))
    H = R["hypotheses"]
    print(open(tmp_path / "res" / "report.md").read())
    for k in ("H1b", "H2", "H4a", "H4b", "H4c", "H5c", "H5d"):
        assert H[k]["supported"], k
    assert H["H1a[cd_center]"]["rr"] > 2 and H["H1a[cd_center]"]["supported"]
    assert "E5b" in H and "H5b" not in H
    assert H["H3"]["spearman"] > 0.7 and abs(H["H3"]["alpha_hat"] - 1) < 0.35, H["H3"]
