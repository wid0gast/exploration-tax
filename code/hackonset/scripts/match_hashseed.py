"""Find a PYTHONHASHSEED that reproduces a run's training prompt order.

The order depends on the process's string-hash seed only through how the set of eval bin names iterates in
build_countdown._eval_matched (it breaks ties). So: map hash seeds to that iteration order cheaply, then check each
distinct order with the real training_mix in a fresh process against the run's train_uids.json.
  python scripts/match_hashseed.py runs/c_center/seed2/train_uids.json [--max 5000]
Run it before any resume, while train_uids.json still holds the original order. Prints the seed, or NONE.
"""
import argparse, json, os, subprocess, sys
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("train_uids")
ap.add_argument("--max", type=int, default=5000)
a = ap.parse_args()
target = json.load(open(a.train_uids))["train"]
cfg = yaml.safe_load(open(os.path.join(os.path.dirname(a.train_uids), "config.yaml")))["data"]
out = os.path.dirname(cfg["train_path"])

bins = []
for r in map(json.loads, open(f"{out}/eval_fixed.jsonl")):
    if r["bin"] != "unsolvable" and r["bin"] not in bins:
        bins.append(r["bin"])

ORDER = "import sys; print(' '.join({b for b in sys.argv[1:]}))"
MIX = ("import json, sys; from hackonset.data.build_countdown import training_mix; "
       "print(json.dumps([r['uid'] for r in training_mix(*sys.argv[1:2], int(sys.argv[2]), float(sys.argv[3]), "
       "int(sys.argv[4]), difficulty=sys.argv[5])]))")
tried = set()
for s in range(a.max):
    env = dict(os.environ, PYTHONHASHSEED=str(s))
    order = subprocess.run([sys.executable, "-c", ORDER, *bins], env=env, capture_output=True, text=True).stdout
    if order in tried:
        continue
    tried.add(order)
    got = json.loads(subprocess.run([sys.executable, "-c", MIX, out, str(cfg["n_train_prompts"]), str(cfg["q_unsolvable"]),
                                     str(cfg["mix_seed"]), cfg["difficulty_mix"]],
                                    env=env, capture_output=True, text=True, check=True).stdout)
    if got == target:
        print(s); sys.exit(0)
print(f"NONE ({len(tried)} distinct bin orders tried)"); sys.exit(1)
