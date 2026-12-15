"""Preflight: check that every run in a manifest can start before spending GPU hours (CPU only, seconds).

  python scripts/preflight.py --manifest configs/generated/manifest_t1.csv

Checks per config:
- data files exist;
- the training mix can be drawn;
- the base-rate file covers every training uid at tau=1.0 with n >= G0 (needed for nursery classification and
  analysis);
- the model path exists (local checkpoints) or is a hub id;
- rows-per-generation divides evenly;
- (v5 pilot gate, stress test S6.1) the practitioner nursery (<= 2 proxy successes in 32) is <= 45% of the training
  prompts for T1 configs that use a nursery mitigation, so cool_random can draw an equal-size random set (T2 is
  expected to be mostly nursery and has no cool_random arm).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hackonset.config import RunConfig  # noqa: E402
from hackonset.measure.base_rates import load_base_rates  # noqa: E402
from hackonset.train.run_rl import load_training_rows  # noqa: E402


def check(cfg: RunConfig, cache: dict) -> list[str]:
    errs = []
    d = cfg.data
    for p in (d.train_path, d.eval_path):
        if not os.path.exists(p):
            errs.append(f"missing {p}")
    if errs:
        return errs
    rows = load_training_rows(cfg)
    if d.base_rates_path:
        if not os.path.exists(d.base_rates_path):
            return errs + [f"missing base rates {d.base_rates_path}"]
        br = cache.setdefault(d.base_rates_path, load_base_rates(d.base_rates_path))
        miss = [r["uid"] for r in rows if (r["uid"], 1.0) not in br]
        short = [r["uid"] for r in rows if (r["uid"], 1.0) in br and br[(r["uid"], 1.0)]["n"] < cfg.nursery.G0]
        if miss:
            errs.append(f"{len(miss)} train uids lack tau=1.0 base rates")
        if short:
            errs.append(f"{len(short)} train uids have n < G0={cfg.nursery.G0}")
        if not miss and not short and d.loophole_scope in ("no_nursery", "no_random"):
            # the random arm needs as many non-rare prompts as there are rarely-solved ones
            kr = d.rare_max_true_successes
            rare = sum(br[(r["uid"], 1.0)]["true_bits"][:cfg.nursery.G0].count("1") <= kr for r in rows)
            if rare / max(len(rows), 1) > 0.5:
                errs.append(f"rarely-solved prompts are {rare / len(rows):.0%} of training (> 50%): no equal-size random "
                            f"set exists; rebuild the solvable pool with more 3-number instances")
        if not miss and not short and d.testbed == "countdown" and cfg.nursery.mode in ("cool", "cool_random", "damp", "drop"):
            k = cfg.nursery.max_proxy_successes
            nur = sum(br[(r["uid"], 1.0)]["proxy_bits"][:cfg.nursery.G0].count("1") <= max(k, 0) for r in rows)
            if nur / max(len(rows), 1) > 0.45:
                errs.append(f"practitioner nursery is {nur / len(rows):.0%} of training prompts (> 45%): rebuild the "
                            f"solvable pool with more 3-number instances (PREREGISTRATION pilot gates)")
    m = cfg.model.sft_adapter_or_merged
    if m and not os.path.exists(os.path.join(m, "config.json")):
        errs.append(f"missing checkpoint {m}")
    a = cfg.algo
    if (a.prompts_per_step * a.G) % (a.updates_per_generation * a.micro_batch_rows):
        errs.append("rows per generation not divisible")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    a = ap.parse_args()
    cache, bad = {}, Counter()
    rows = list(csv.DictReader(open(a.manifest)))
    seen = set()
    for r in rows:
        if r["name"] in seen:      # seeds of a condition share data/model; check one
            continue
        seen.add(r["name"])
        errs = check(RunConfig.load(r["config"]), cache)
        for e in errs:
            print(f"[FAIL] {r['name']}: {e}")
            bad[r["name"]] += 1
    print(f"{len(seen)} conditions checked, {len(bad)} with problems")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
