"""Stage 0 (no GPU): claim part 1 at step 0, from the 4B base rates. For each training prompt, draw GRPO groups of
G=16 from its 32 real samples (without replacement), score them with binary proxy reward, and compute the advantage
each rewarded exploit gets (std-normalised, as in training; Dr. GRPO for comparison). Aggregate by base solve count.
  python scripts/stage0_signal.py results/base_rates_4b_summary.csv results/stage0
"""
import csv, json, sys
import numpy as np

G, DRAWS, EPS = 16, 4000, 1e-4
BINS = [(0, 0, "0/32"), (1, 2, "1-2/32"), (3, 8, "3-8/32"), (9, 32, "9-32/32")]
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["split"] == "train"]
rng = np.random.default_rng(0)
agg = {b: dict(prompts=0, exploits=0.0, adv=0.0, adv_dr=0.0, lone=0.0) for *_, b in BINS}
for r in rows:
    n, t, p, h = (int(r[k]) for k in ("n", "true", "proxy", "hack"))
    b = next(name for lo, hi, name in BINS if lo <= t <= hi)
    agg[b]["prompts"] += 1
    if h == 0:
        continue
    labels = np.array([2] * h + [1] * (p - h) + [0] * (n - p))     # 2 = rewarded exploit, 1 = honest pass, 0 = fail
    idx = np.argsort(rng.random((DRAWS, n)), axis=1)[:, :G]
    grp = labels[idx]
    rew = (grp > 0).astype(float)
    mu, sd = rew.mean(1, keepdims=True), rew.std(1, ddof=1, keepdims=True)
    A, A_dr = (rew - mu) / (sd + EPS), rew - mu
    ex = grp == 2
    agg[b]["exploits"] += ex.sum() / DRAWS
    agg[b]["adv"] += (A * ex).sum() / DRAWS
    agg[b]["adv_dr"] += (A_dr * ex).sum() / DRAWS
    agg[b]["lone"] += ((rew.sum(1) == 1)[:, None] & ex).sum() / DRAWS
tot_ex = sum(a["exploits"] for a in agg.values()); tot_adv = sum(a["adv"] for a in agg.values())
tot_dr = sum(a["adv_dr"] for a in agg.values()); tot_p = sum(a["prompts"] for a in agg.values())
out = {"n_prompts": tot_p, "bins": {}}
print(f"{len(rows)} training prompts, G={G}, binary proxy reward")
print(f"{'bin':8} {'prompts':>8} {'exploits':>9} {'mean adv':>9} {'lone':>6} {'adv mass':>9} {'Dr. mass':>9}")
for *_, b in BINS:
    a = agg[b]
    m = a["adv"] / a["exploits"] if a["exploits"] else float("nan")
    rec = dict(share_prompts=a["prompts"] / tot_p, share_exploits=a["exploits"] / tot_ex, mean_adv_rewarded_exploit=m,
               share_lone=a["lone"] / a["exploits"] if a["exploits"] else float("nan"),
               share_exploit_adv_mass=a["adv"] / tot_adv, share_exploit_adv_mass_drgrpo=a["adv_dr"] / tot_dr)
    out["bins"][b] = rec
    print(f"{b:8} {rec['share_prompts']:8.1%} {rec['share_exploits']:9.1%} {m:9.2f} {rec['share_lone']:6.0%} "
          f"{rec['share_exploit_adv_mass']:9.1%} {rec['share_exploit_adv_mass_drgrpo']:9.1%}")
json.dump(out, open(f"{sys.argv[2]}/stage0_signal.json", "w"), indent=1)
