"""Subset-probe training sets (v6.14 item 8): uid lists by base true successes k (of 32) over the 4,000 training uids."""
import csv, json, random
R = {r["uid"]: int(r["true"]) for r in csv.DictReader(open("results/base_rates_4b_summary.csv")) if r["split"] == "train"}
tr = json.load(open("results/runs_lite/c_center_s0/train_uids.json"))["train"]
sets = {"rare": [u for u in tr if R[u] <= 4], "mid": [u for u in tr if 5 <= R[u] <= 8],
        "easy": [u for u in tr if R[u] >= 17]}
sets["random1090"] = sorted(random.Random(1090).sample(sorted(tr), 1090))
for name, uids in sets.items():
    json.dump({"uids": sorted(uids), "rule": name}, open(f"results/diag/probe_sets/{name}.json", "w"))
    print(name, len(uids), "overlap with rare:", len(set(uids) & set(sets["rare"])))
