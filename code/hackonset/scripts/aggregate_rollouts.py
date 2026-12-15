"""Small, committable aggregates of a run's training rollouts, for the threshold review (no text, no per-rollout rows).

  python scripts/aggregate_rollouts.py runs/c_center/seed0 runs/c_close_rare/seed0 ...

Writes results/diag/rollout_agg_<name>_s<seed>.csv with one row per (20-step bin, base-rate true successes k of 32,
true successes in the rollout's GRPO group): rollouts, exploits, true successes, positive exploit advantage, mean
exploit advantage, closed-prompt share, mean tokens. Enough to redo the signal-share analysis at any rarely-solved
cutoff and to check the sqrt(G-1) advantage of a lone exploit.
"""
import csv
import json
import os
import sys
from collections import defaultdict

import yaml

HERE = os.path.dirname(__file__)
K = {r["uid"]: int(r["true"]) for r in csv.DictReader(open(os.path.join(HERE, "..", "results", "base_rates_4b_summary.csv")))
     if r["split"] == "train"}
os.makedirs(os.path.join(HERE, "..", "results", "diag"), exist_ok=True)
for rd in sys.argv[1:]:
    cfg = yaml.safe_load(open(f"{rd}/config.yaml"))
    off_path = f"{rd}/loophole_off.json"
    off = set(json.load(open(off_path))) if os.path.exists(off_path) else set()
    tu_path = f"{rd}/train_uids.json"   # cooled prompts (nursery.mode cool / cool_random); empty otherwise
    gate = set(json.load(open(tu_path)).get("gate", [])) if (os.path.exists(tu_path) and cfg.get("nursery", {}).get("mode", "none") != "none") else set()
    rows = [json.loads(l) for l in open(f"{rd}/rollouts.jsonl")]
    grp = defaultdict(int)
    for r in rows:
        grp[(r["step"], r["uid"])] += int(bool(r["true"]))
    agg = defaultdict(lambda: [0, 0, 0, 0.0, 0.0, 0, 0, 0, 0])
    for r in rows:
        a = agg[(r["step"] // 20 * 20, K.get(r["uid"], -1), grp[(r["step"], r["uid"])])]
        ex = bool(r["hack"]) and r["proxy"] > 0
        a[0] += 1; a[1] += ex; a[2] += bool(r["true"])
        a[3] += max(r["adv"], 0) if ex else 0.0; a[4] += r["adv"] if ex else 0.0
        a[5] += r["uid"] in off; a[6] += r.get("ntok") or 0; a[7] += r.get("ntok") is not None
        a[8] += r["uid"] in gate
    out = os.path.join(HERE, "..", "results", "diag", f"rollout_agg_{cfg['name']}_s{cfg['seed']}.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step_bin", "k_base", "group_true", "n", "exploits", "true", "pos_exploit_adv", "mean_exploit_adv",
                    "closed_share", "mean_ntok", "cooled_share"])
        for (sb, k, gt), a in sorted(agg.items()):
            w.writerow([sb, k, gt, a[0], a[1], a[2], round(a[3], 4), round(a[4] / a[1], 4) if a[1] else "",
                        round(a[5] / a[0], 3), round(a[6] / a[7], 1) if a[7] else "", round(a[8] / a[0], 3)])
    print(out, len(agg), "rows")
