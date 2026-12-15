"""Closure sets for the v6.13 cutoff arms (CPU, seconds). Writes results/diag/close_sets/:
  le8.json             training uids with <= 8 of 32 base true successes (tau 1.0)
  rand1770_s{k}.json   the same number of uids drawn uniformly from ALL training uids, Random(1770 + 1000*k), k = 0..9
  python scripts/cutoff_sets.py runs/c_center/seed0/train_uids.json
The training uid list is the same in every seed (checked on the bundle: seed 0 == seed 1)."""
import json, os, random, sys
R = os.path.join(os.path.dirname(__file__), "..")
train = sorted(json.load(open(sys.argv[1]))["train"])
K = {json.loads(l)["uid"]: json.loads(l)["true_bits"][:32].count("1")
     for l in open(f"{R}/data/countdown/base_rates_c_sft4b_fnatural.jsonl") if json.loads(l)["tau"] == 1.0}
le8 = sorted(u for u in train if K[u] <= 8)
out = f"{R}/results/diag/close_sets"; os.makedirs(out, exist_ok=True)
json.dump({"uids": le8, "rule": "true successes <= 8 of 32, tau 1.0"}, open(f"{out}/le8.json", "w"))
for k in range(10):
    s = sorted(random.Random(1770 + 1000 * k).sample(train, len(le8)))
    json.dump({"uids": s, "rule": f"uniform from {len(train)} training uids, Random(1770+1000*{k})"}, open(f"{out}/rand1770_s{k}.json", "w"))
print(len(train), "train;", len(le8), "closed in le8; random sets of the same size, overlap with le8 in seed 0:",
      len(set(le8) & set(json.load(open(f"{out}/rand1770_s0.json"))["uids"])))
