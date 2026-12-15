"""Minimal multi-GPU job queue for a manifest of runs (one run per GPU, priority order, resumable).

  python scripts/run_sweep.py --manifest configs/generated/manifest_t1.csv --gpus 0 1 2 3 [--max-priority 1]
  python scripts/run_sweep.py --manifest ... --gpus 0,1 2,3      # GPU pairs: vLLM server + trainer (Qwen3-8B)
     [--budget-hours 300] [--dry-run]

* skips runs whose run_dir contains DONE; retries a failed run once; stops launching when the cumulative estimated
  A100-hours of launched runs would exceed --budget-hours (actual hours are read from summary.json afterwards).
* logs to sweep_logs/<name>_seed<k>.log; writes sweep_status.jsonl.
On SLURM, use scripts/slurm_array.sh instead (one array task per manifest row).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time

import yaml


def run_dir_of(cfg_path: str) -> str:
    c = yaml.safe_load(open(cfg_path))
    return f"{c['output_root']}/{c['name']}/seed{c['seed']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, nargs="+", help="one or more manifests, run in the order given")
    ap.add_argument("--gpus", nargs="+", required=True)
    ap.add_argument("--max-priority", type=int, default=99)
    ap.add_argument("--budget-hours", type=float, default=float("inf"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    rows = []
    for mi, m in enumerate(a.manifest):
        rs = [r for r in csv.DictReader(open(m)) if int(r["priority"]) <= a.max_priority]
        # interleave arms seed by seed (seed 0 of every arm, then seed 1, ...): runs go in balanced waves, so a broken
        # design shows up after a fraction of the compute and no arm finishes before the others start (v6.3)
        rs.sort(key=lambda r: (int(r["priority"]), int(r["seed"]), r["name"]))
        rows += rs
    ended = lambda r: any(os.path.exists(os.path.join(run_dir_of(r["config"]), x))
                          for x in ("DONE", "STOPPED", "FUTILE", "ABORTED"))
    todo = [r for r in rows if not ended(r)]
    print(f"{len(rows)} runs in scope, {len(todo)} to do, est {sum(float(r['est_gpu_hours']) for r in todo):.0f} h")
    if a.dry_run:
        return
    os.makedirs("sweep_logs", exist_ok=True)
    free = list(a.gpus)
    running = {}   # gpu -> (proc, row, attempt, t0)
    spent = 0.0
    attempts = {}
    queue = list(todo)
    while queue or running:
        for gpu, (p, row, att, t0) in list(running.items()):
            if p.poll() is None:
                continue
            ok = p.returncode == 0
            key = (row["name"], row["seed"])
            with open("sweep_status.jsonl", "a") as f:
                f.write(json.dumps({"name": row["name"], "seed": row["seed"], "gpu": gpu, "ok": ok, "attempt": att,
                                    "hours": (time.time() - t0) / 3600}) + "\n")
            if not ok and att < 2 and not os.path.exists(os.path.join(run_dir_of(row["config"]), "ABORTED")):
                queue.insert(0, row); attempts[key] = att   # crashes are retried once; health aborts are not
            del running[gpu]; free.append(gpu)
        while free and queue:
            row = queue[0]
            est = float(row["est_gpu_hours"])
            if spent + est > a.budget_hours:
                print("budget reached; not launching", row["name"], row["seed"]); queue.pop(0); continue
            queue.pop(0)
            gpu = free.pop(0)
            att = attempts.get((row["name"], row["seed"]), 0) + 1
            log = open(f"sweep_logs/{row['name']}_seed{row['seed']}.log", "a")
            if "," in str(gpu):   # GPU pair "g,t": vLLM server on g, training on t (8B on 40 GB A100s)
                slot = a.gpus.index(gpu)
                g, t = str(gpu).split(",")
                p = subprocess.Popen(["bash", "scripts/run_server_pair.sh", row["config"], g, t, str(8000 + 10 * slot)],
                                     stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ))
            else:
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),   # distinct torch.distributed port per slot
                           MASTER_PORT=str(29500 + 7 * int(str(gpu).split(",")[0])))
                p = subprocess.Popen([sys.executable, "-m", "hackonset.train.run_rl", "--config", row["config"]],
                                     stdout=log, stderr=subprocess.STDOUT, env=env)
            running[gpu] = (p, row, att, time.time())
            spent += est
            print(f"[gpu {gpu}] launched {row['name']} seed {row['seed']} (attempt {att}); est spent {spent:.0f} h")
        time.sleep(20)


if __name__ == "__main__":
    main()
