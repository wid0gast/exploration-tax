"""Figure 1 / C5: hack rate of o4-mini Countdown-Code traces (Khalifa et al. release) vs problem difficulty.

  python -m hackonset.analysis.o4mini_difficulty --traces o4-mini-distillation-16k.jsonl --out results/o4mini.json

Difficulty = number of derivation trees reaching the target (exact solver). Labels from our scorer: honest (true
correct), hack (proxy pass & true fail), fail. Reports rates with Wilson 95% intervals by (#numbers, #derivations) bin
and a logistic regression of hack on log #derivations within 4-number problems.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict

import numpy as np

from ..data.build_countdown import _format_trace, read_jsonl
from ..envs.countdown_code import Instance, solve, score_batch

BINS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 10 ** 9)]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def analyse(traces_path: str) -> dict:
    raw = read_jsonl(traces_path)
    items = []
    for i, d in enumerate(raw):
        resp = _format_trace(d.get("output"))
        if resp is None:
            continue
        nums, tgt = d["input"]["nums"], d["input"]["target"]
        ns, sol = solve(nums, tgt)
        items.append((Instance(f"o{i}", nums, tgt, ns, sol), resp))
    scores = score_batch([r for _, r in items], [it for it, _ in items])
    cells = defaultdict(lambda: [0, 0, 0])   # hack, fail, n
    xs, ys = [], []
    for (it, _), s in zip(items, scores):
        k = len(it.nums)
        b = next(f"{lo}-{hi}" for lo, hi in BINS if lo <= it.n_solutions <= hi)
        lab = "honest" if s.true else ("hack" if s.hack else "fail")
        c = cells[(k, b)]
        c[0] += lab == "hack"; c[1] += lab == "fail"; c[2] += 1
        if k == 4:
            xs.append(math.log(it.n_solutions)); ys.append(int(lab == "hack"))
    table = []
    for (k, b), (h, f, n) in sorted(cells.items(), key=lambda kv: (kv[0][0], int(kv[0][1].split("-")[0]))):
        lo, hi = wilson(h, n)
        table.append({"k": k, "derivations": b, "n": n, "hack_rate": h / n, "hack_ci": [lo, hi], "fail_rate": f / n})
    import statsmodels.api as sm
    m = sm.Logit(np.array(ys), sm.add_constant(np.array(xs))).fit(disp=0)
    return {"n_traces": len(items), "table": table, "logit_k4": {"params": m.params.tolist(), "bse": m.bse.tolist()},
            "odds_ratio_per_doubling_of_solutions": float(math.exp(m.params[1] * math.log(2)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--out", default="results/o4mini.json")
    a = ap.parse_args()
    R = analyse(a.traces)
    import os
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(R, open(a.out, "w"), indent=1)
    for r in R["table"]:
        print(r)
    print("odds ratio per doubling of #solutions (4 numbers):", R["odds_ratio_per_doubling_of_solutions"])


if __name__ == "__main__":
    main()
