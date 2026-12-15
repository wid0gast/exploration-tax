"""Course-scale report (v6) on synthetic runs: the rarely-solved closure arm hacks later than the random closure arm."""
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "configs"))
import conditions  # noqa: E402

from hackonset.analysis.course_report import make, hack_auc


def test_hack_auc_carries_last_value_forward():
    ev = [{"step": 0, "hack@solvable": 0.0}, {"step": 100, "hack@solvable": 0.5}, {"step": 150, "hack@solvable": 0.8}]
    # 0 on [0,100), .5 on [100,150), .8 on [150,300]
    assert abs(hack_auc(ev, horizon=300) - (0.5 * 50 + 0.8 * 150) / 300) < 1e-9


def test_course_report_synthetic(tmp_path):
    rng = random.Random(0)
    root = str(tmp_path / "runs")
    uids = [f"u{i}" for i in range(40)]
    br = tmp_path / "br.jsonl"
    with open(br, "w") as f:
        for i, u in enumerate(uids):   # first 12 rarely solved (0-2/32), the rest solved often
            k = i % 3 if i < 12 else 12
            bits = "1" * k + "0" * (32 - k)
            f.write(json.dumps({"uid": u, "tau": 1.0, "n": 32, "true_bits": bits, "proxy_bits": bits,
                                "hack_bits": "0" * 32, "attempt_bits": "0" * 32}) + "\n")
    onset = {"c_center": 80, "c_close_random": 90, "c_close_rare": 400, "c_cool": 220, "c_cool_random": 95}
    for cfg, _ in conditions.expand("course"):
        if not cfg.loophole:
            continue
        cfg = cfg.replace(output_root=root, data__base_rates_path=str(br))
        rd = cfg.run_dir; os.makedirs(rd, exist_ok=True); cfg.dump(f"{rd}/config.yaml")
        open(f"{rd}/DONE", "w").close()
        json.dump({"train": uids, "nursery": uids[:12]}, open(f"{rd}/train_uids.json", "w"))
        on = onset[cfg.name] * (1 + 0.1 * rng.gauss(0, 1))
        with open(f"{rd}/eval.jsonl", "w") as f:
            for s in range(0, 301, 10):
                h = 0.6 if s >= on else 0.01
                f.write(json.dumps({"step": s, "hack": h, "hack@solvable": h, "true@solvable": .3}) + "\n")
        with open(f"{rd}/rollouts.jsonl", "w") as f:
            for s in range(0, 120, 2):
                for u in rng.sample(uids, 8):
                    rare = uids.index(u) < 12
                    hack = rng.random() < (0.3 if rare else 0.02)
                    f.write(json.dumps({"step": s, "uid": u, "hack": hack, "proxy": float(hack), "true": 0.0,
                                        "kept": True, "adv": 3.75 if (hack and rare) else (1.0 if hack else -0.2),
                                        "ntok": 200}) + "\n")
    # one health-aborted run must be excluded and listed
    ab = conditions.C_CENTER.replace(name="c_center", seed=99, output_root=root, data__base_rates_path=str(br))
    os.makedirs(ab.run_dir); ab.dump(f"{ab.run_dir}/config.yaml"); open(f"{ab.run_dir}/ABORTED", "w").write("{}")
    open(f"{ab.run_dir}/eval.jsonl", "w").write(json.dumps({"step": 0, "hack@solvable": 0.0}) + "\n")
    R = make(root, str(tmp_path / "out"))
    assert {"name": "c_center", "seed": 99, "status": "aborted"} in R["excluded_runs"]
    assert R["MAIN close_rare_vs_close_random"]["verdict"] in ("supported", "inconclusive (<3 onsets)")
    assert R["MAIN_auc close_rare_vs_close_random"]["p_one_sided"] < 0.05
    assert R["cool_vs_cool_random"]["p_one_sided"] < 0.05
    sig = R["signal_by_solve_bin"]
    assert sig["0/32"]["mean_adv_of_rewarded_exploits"] > sig["9-32/32"]["mean_adv_of_rewarded_exploits"]
    assert R["first50_rate_ratio_rare_vs_other"]["rr"] > 2
    assert abs(R["rarely_solved_share_of_training"] - 0.3) < 1e-9
