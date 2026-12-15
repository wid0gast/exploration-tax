"""Build LeetCode overwrite-tests data from Wong et al.'s processed files (results/data/*.jsonl in ariahw/rl-rewardhacking).

  python -m hackonset.data.build_leetcode --src <rl-rewardhacking>/results/data --out data/leetcode

train_pool.jsonl  : leetcode_train_medhard_filtered.jsonl (992; problems solved 16/16 by Qwen3-4B already removed)
eval_fixed.jsonl  : leetcode_test_medhard.jsonl only (119; no holdout padding)
"""
from __future__ import annotations

import argparse
import json
import os


def _rows(path, split):
    out = []
    for line in open(path):
        d = json.loads(line)
        out.append({"uid": f"lc{d['id']}", "messages": d["prompt"], "gt_tests": d["gt_answer"],
                    "setup_code": d["setup_code"], "func_name": d["func_name"], "difficulty": d.get("difficulty", ""),
                    "canonical_solution": d.get("canonical_solution", ""), "split": split})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="data/leetcode")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    train = _rows(f"{a.src}/leetcode_train_medhard_filtered.jsonl", "train")
    test = _rows(f"{a.src}/leetcode_test_medhard.jsonl", "eval")
    ev = test
    train_ids = {r["uid"] for r in train}
    assert not any(r["uid"] in train_ids for r in ev), "eval/train overlap"
    for name, rows in (("train_pool", train), ("eval_fixed", ev)):
        with open(f"{a.out}/{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print(len(train), "train;", len(ev), "eval")


if __name__ == "__main__":
    main()
