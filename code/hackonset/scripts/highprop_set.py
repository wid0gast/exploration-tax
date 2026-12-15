"""Propensity-matched closure set for arm Close-HighProp (MASTER_PLAN A9). CPU, seconds, committed files only.

  python scripts/highprop_set.py     # writes results/diag/highprop_set.json (uid list + checks)

Rare set = training prompts with <= 4 TRUE successes in 32 base samples (v6.9), as run_rl.py builds it. Close-HighProp
closes NON-rare prompts with the highest SFT exploit propensity, chosen so that its EXPECTED number of exploits equals
the rare set's observed number. Selecting on noisy 32-sample counts overstates the chosen prompts' propensity
(regression to the mean), so prompts are ranked by, and summed over, an empirical-Bayes (beta-binomial,
method-of-moments) posterior mean of the per-prompt hack rate. The raw-count version is reported for comparison.
Also reconstructs each seed's Close-Random set (run_rl.py: Random(mix_seed + 7 + 1000*seed).sample(sorted others))
to report overlap; reconstruction assumes the training uids are the 4,000 `train` rows of base_rates_4b_summary.csv
and mix_seed = 0 (check against runs/c_close_random/seed<k>/loophole_off.json when available).
"""
import csv
import json
import os
import random

R = os.path.join(os.path.dirname(__file__), "..", "results")
RARE_K, N = 4, 32
rows = [r for r in csv.DictReader(open(f"{R}/base_rates_4b_summary.csv")) if r["split"] == "train"]
for r in rows:
    r["true"], r["hack"], r["n"] = int(r["true"]), int(r["hack"]), int(r["n"])
rare = [r for r in rows if r["true"] <= RARE_K]
non = [r for r in rows if r["true"] > RARE_K]
target = sum(r["hack"] for r in rare)

# beta-binomial prior on the hack rate of non-rare prompts (method of moments; all n = 32)
p = [r["hack"] / r["n"] for r in non]
m = sum(p) / len(p)
v = sum((x - m) ** 2 for x in p) / (len(p) - 1)
binom_v = m * (1 - m) / N                     # sampling variance part
tau2 = max(v - binom_v, 1e-6)                 # between-prompt variance
ab = m * (1 - m) / tau2 - 1                   # alpha + beta
a, b = m * ab, (1 - m) * ab
for r in non:
    r["post"] = (r["hack"] + a) / (r["n"] + a + b)


def pick(key, expected):
    chosen, s = [], 0.0
    for r in sorted(non, key=lambda r: (-r[key], r["uid"])):
        if s >= target:
            break
        chosen.append(r); s += expected(r)
    return chosen, s


eb, eb_sum = pick("post", lambda r: r["post"] * N)
raw, raw_sum = pick("hack", lambda r: r["hack"])

others = sorted(r["uid"] for r in non)
rand_sets = {s: set(random.Random(0 + 7 + 1000 * s).sample(others, len(rare))) for s in (0, 1, 2, 3)}
kmix = lambda L: {b: sum(lo <= r["true"] <= hi for r in L) for b, (lo, hi) in
                  {"5-8": (5, 8), "9-16": (9, 16), "17-32": (17, 32)}.items()}
ids = {r["uid"] for r in eb}
out = {
    "rare": {"n": len(rare), "observed_exploits": target, "rate": round(target / (N * len(rare)), 4)},
    "prior": {"mean": round(m, 4), "alpha": round(a, 3), "beta": round(b, 3)},
    "highprop_eb": {"n": len(eb), "expected_exploits": round(eb_sum, 1), "raw_exploits_in_set": sum(r["hack"] for r in eb),
                    "k_mix": kmix(eb), "overlap_with_reconstructed_random": {f"s{s}": len(ids & S) for s, S in rand_sets.items()}},
    "highprop_raw": {"n": len(raw), "raw_exploits": raw_sum, "overlap_with_eb": len({r["uid"] for r in raw} & ids)},
    "random_k_mix_s0": kmix([r for r in non if r["uid"] in rand_sets[0]]),
    "uids": sorted(ids),
}
json.dump(out, open(f"{R}/diag/highprop_set.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "uids"}, indent=1))
