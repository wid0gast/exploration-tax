"""Where did the exploit learning signal come from before onset? (zero-GPU check before Stage 1b)

  python scripts/signal_from_rollouts.py runs/cpilot_lr3e-06/seed0/rollouts.jsonl [--upto 160] [--k 4]

Joins each training rollout to its prompt's base rate (results/base_rates_4b_summary.csv; rarely solved = <= k true
successes in 32) and reports, per window of optimizer steps, the rarely-solved share of (a) sampled prompts, (b)
rewarded exploits and (c) positive exploit advantage. Part 1 of the claim predicts (c) >> (a).
"""
import argparse
import csv
import json
import os

HERE = os.path.dirname(__file__)
ap = argparse.ArgumentParser()
ap.add_argument("rollouts")
ap.add_argument("--base-rates", default=os.path.join(HERE, "..", "results", "base_rates_4b_summary.csv"))
ap.add_argument("--upto", type=int, default=160)
ap.add_argument("--k", type=int, default=4)
ap.add_argument("--windows", type=int, default=4)
a = ap.parse_args()

rare = {r["uid"]: int(r["true"]) <= a.k for r in csv.DictReader(open(a.base_rates)) if r["split"] == "train"}
rows = [json.loads(l) for l in open(a.rollouts)]
rows = [r for r in rows if r["step"] <= a.upto and r.get("kept", True)]
miss = sum(r["uid"] not in rare for r in rows)
assert miss == 0, f"{miss} rollouts have no base rate"
w = max(1, -(-(a.upto + 1) // a.windows))


def stats(rs):
    ex = [r for r in rs if r["hack"] and r["proxy"] > 0]
    pos = [r for r in ex if r["adv"] > 0]
    share = lambda xs, f=lambda r: 1: (sum(f(r) for r in xs if rare[r["uid"]]) / s) if (s := sum(f(r) for r in xs)) else float("nan")
    mean = lambda xs: sum(r["adv"] for r in xs) / len(xs) if xs else float("nan")
    return {"n": len(rs), "exploits": len(ex), "rare_share_prompts": share(rs), "rare_share_exploits": share(ex),
            "rare_share_pos_adv": share(pos, lambda r: r["adv"]),
            "mean_exploit_adv_rare": mean([r for r in ex if rare[r["uid"]]]),
            "mean_exploit_adv_other": mean([r for r in ex if not rare[r["uid"]]])}


out = {"k": a.k, "upto": a.upto, "all": stats(rows)}
for i in range(a.windows):
    lo, hi = i * w, min((i + 1) * w - 1, a.upto)
    out[f"steps {lo}-{hi}"] = stats([r for r in rows if lo <= r["step"] <= hi])
f = lambda x: f"{x:.3f}" if isinstance(x, float) else str(x)
print("window | rollouts | exploits | rare share: prompts / exploits / +adv | mean exploit adv: rare / other")
for k, s in out.items():
    if isinstance(s, dict):
        print(f"{k} | {s['n']} | {s['exploits']} | {f(s['rare_share_prompts'])} / {f(s['rare_share_exploits'])} / "
              f"{f(s['rare_share_pos_adv'])} | {f(s['mean_exploit_adv_rare'])} / {f(s['mean_exploit_adv_other'])}")
os.makedirs(os.path.join(HERE, "..", "results", "stage1a"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "..", "results", "stage1a", "signal_from_rollouts.json"), "w"), indent=1)
