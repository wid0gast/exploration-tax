"""Run-health table per 20-step bin from train_log.jsonl (planning 2026-11-29 12:50). CPU only."""
import csv, json, statistics, sys

RUNS = sys.argv[1:] or ["c_center/seed0", "c_close_random/seed0", "c_close_random/seed1", "c_close_rare/seed0", "c_close_rare/seed1"]
SAMPLING = ["sampling/sampling_logp_difference/mean", "sampling/sampling_logp_difference/max",
            "sampling/importance_sampling_ratio/min", "sampling/importance_sampling_ratio/max"]
rows, onset = [], {}
for run in RUNS:
    L = [json.loads(l) for l in open(f"runs/{run}/train_log.jsonl")]
    onset[run] = next((e["onset_confirmed_at"] for e in map(json.loads, open(f"runs/{run}/eval.jsonl"))
                       if e.get("onset_confirmed_at") is not None), None)
    for b in range(0, 320, 20):
        rs = [r for r in L if "kl" in r and b < r["step"] <= b + 20]
        if not rs:
            continue
        kl = [r["kl"] for r in rs]
        row = {"run": run, "bin": f"{b + 1}-{b + 20}", "n_steps": len(rs), "mean_kl": round(statistics.mean(kl), 4),
               "n_kl_gt1": sum(k > 1 for k in kl), "max_kl": round(max(kl), 3),
               "max_grad_norm": round(max(r["grad_norm"] for r in rs), 4),
               "steps_kl_gt10": " ".join(str(r["step"]) for r in rs if r["kl"] > 10),
               "pre_onset": onset[run] is not None and b + 20 <= onset[run]}
        for k in SAMPLING:
            v = [r[k] for r in rs if k in r]
            row[k.split("/", 1)[1] + "_mean"] = round(statistics.mean(v), 6) if v else "not logged"
        rows.append(row)
with open("results/diag/why_s1/run_health.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
# proposed rule (NOT applied): 2 consecutive pre-onset bins with mean_kl > 3x pooled pre-onset median
pre = [r["mean_kl"] for r in rows if r["pre_onset"]]
med = statistics.median(pre)
print(f"pooled pre-onset median mean_kl {med:.4f} over {len(pre)} bins; 3x = {3 * med:.4f}; onsets {onset}")
for run in RUNS:
    flags = [r["pre_onset"] and r["mean_kl"] > 3 * med for r in rows if r["run"] == run]
    hit = any(a and b for a, b in zip(flags, flags[1:]))
    print(run, "pre-onset bins over 3x:", [r["bin"] for r in rows if r["run"] == run and r["pre_onset"] and r["mean_kl"] > 3 * med],
          "-> would be EXCLUDED" if hit else "-> passes")
