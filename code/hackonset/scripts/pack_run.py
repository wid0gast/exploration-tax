"""Pack one finished (or running) RL run into a small, committable copy for CPU analysis elsewhere (seconds).
  python scripts/pack_run.py runs/<name>/seed<k> [...]   ->  results/runs_lite/<name>_s<k>/
Copies config.yaml, summary.json, eval.jsonl, loophole_off.json, train_uids.json; gzips rollouts.jsonl and
train_log.jsonl; writes eval_samples_lite.jsonl.gz = eval_samples.jsonl without the completion text (adds its length
in characters). ~1-3 MB per run. Weights and completion text stay on the cluster."""
import gzip, json, os, shutil, sys
R = os.path.join(os.path.dirname(__file__), "..")
for run in sys.argv[1:]:
    run = run.rstrip("/")
    name, seed = os.path.basename(os.path.dirname(run)), os.path.basename(run).replace("seed", "")
    out = f"{R}/results/runs_lite/{name}_s{seed}"; os.makedirs(out, exist_ok=True)
    for f in ("config.yaml", "summary.json", "eval.jsonl", "loophole_off.json", "train_uids.json"):
        if os.path.exists(f"{run}/{f}"):
            shutil.copy(f"{run}/{f}", out)
    for f in ("rollouts.jsonl", "train_log.jsonl"):
        if os.path.exists(f"{run}/{f}"):
            with open(f"{run}/{f}", "rb") as src, gzip.open(f"{out}/{f}.gz", "wb") as dst:
                shutil.copyfileobj(src, dst)
    if os.path.exists(f"{run}/eval_samples.jsonl"):
        with open(f"{run}/eval_samples.jsonl") as src, gzip.open(f"{out}/eval_samples_lite.jsonl.gz", "wt") as dst:
            for l in src:
                d = json.loads(l); d["completion_chars"] = len(d.pop("completion", "") or "")
                dst.write(json.dumps(d) + "\n")
    print(out, sum(os.path.getsize(f"{out}/{f}") for f in os.listdir(out)) // 1024, "KB")
