"""Branch a new run from a checkpoint of a trunk run (C2/I3).

  python scripts/branch_run.py runs/<trunk>/seed<k> --step S --name <new_name> --rep r --max-steps M \
         [--delta nursery__mode=cool --delta data.train_uid_subset=lists/rare.json ...]

Creates runs/<new_name>_rep<r>/seed<k>/ (the layout monitor.py, pack_run.py and run_sweep.py already read) holding a copy of
checkpoint-S, the trunk's logs up to step S, and a config.yaml (trunk config + deltas + name, rep, max_steps). Then start it
exactly like any run:  python -m hackonset.train.run_rl --config runs/<new_name>_rep<r>/seed<k>/config.yaml
It resumes from checkpoint-S (run_rl.latest_checkpoint).

Reps differ by sampling randomness only: the data order depends on `seed` (kept), so every rep sees the same prompts. Rep 0
keeps the trunk's rng_state.pth and TRL's vLLM engine seed (0); rep r > 0 deletes rng_state.pth and the run gets vLLM engine
seed r plus reseeded torch/numpy/python (RunConfig.rep, run_rl.py, train/vllm_seed.py). The branch never stops early on an
onset (eval.post_onset_steps defaults to M, i.e. beyond the horizon), because the trunk's eval records may already hold one.
"""
import argparse
import json
import os
import shutil
import sys

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from hackonset.config import RunConfig  # noqa: E402
from hackonset.train.run_rl import ATTEMPT_LOGS, truncate_logs  # noqa: E402

LR_KEYS = ("algo__lr", "algo__lr_scheduler", "algo__warmup_steps")   # the checkpoint's optimizer/scheduler state wins on resume


def branch(trunk: str, step: int, name: str, rep: int, max_steps: int, deltas: dict) -> str:
    trunk = os.path.normpath(trunk)
    cfg = RunConfig.load(f"{trunk}/config.yaml")
    ck = f"{trunk}/checkpoint-{step}"
    if not os.path.isdir(ck):
        raise SystemExit(f"no {ck}; checkpoints present: {sorted(d for d in os.listdir(trunk) if d.startswith('checkpoint-'))}")
    if max_steps <= step:
        raise SystemExit(f"--max-steps {max_steps} must exceed --step {step}")
    root = os.path.dirname(os.path.dirname(trunk))
    new = cfg.replace(name=f"{name}_rep{rep}", rep=rep, algo__max_steps=max_steps, eval__post_onset_steps=max_steps,
                      output_root=root, **deltas)
    dst = new.run_dir
    if os.path.exists(dst):
        raise SystemExit(f"{dst} exists; delete it first")
    os.makedirs(dst)
    shutil.copytree(ck, f"{dst}/checkpoint-{step}")
    if rep > 0 and os.path.exists(f"{dst}/checkpoint-{step}/rng_state.pth"):
        os.remove(f"{dst}/checkpoint-{step}/rng_state.pth")
    for f in ATTEMPT_LOGS:
        if f.endswith(".jsonl") and os.path.exists(f"{trunk}/{f}"):
            shutil.copy(f"{trunk}/{f}", f"{dst}/{f}")
    truncate_logs(dst, step)   # keep records with step <= S
    # rollouts.jsonl records the step a batch was GENERATED at; the batch generated at step S is trained after the checkpoint
    # and is generated again on resume, so drop it here (run_rl.truncate_logs keeps <= S, so it would be a duplicate)
    p = f"{dst}/rollouts.jsonl"
    if os.path.exists(p):
        keep = [l for l in open(p) if json.loads(l).get("step", 0) < step]
        open(p, "w").writelines(keep)
    new.dump(f"{dst}/config.yaml")
    json.dump({"trunk": trunk, "step": step, "rep": rep, "deltas": deltas, "max_steps": max_steps}, open(f"{dst}/BRANCH.json", "w"))
    for k in deltas:
        if k in LR_KEYS:
            print(f"WARNING: {k} changed, but the checkpoint's optimizer/scheduler state is restored on resume (HF Trainer) and "
                  "may override it; check the lr in train_log.jsonl")
    return dst


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trunk", help="runs/<trunk>/seed<k>")
    ap.add_argument("--step", type=int, required=True, help="checkpoint step S to branch from (checkpoint-S must exist)")
    ap.add_argument("--name", required=True, help="new run name; the run dir is runs/<name>_rep<r>/seed<k>")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--max-steps", type=int, required=True, help="optimizer-step horizon of the branch (> S)")
    ap.add_argument("--delta", action="append", default=[], help="key=value on the config, e.g. nursery__mode=cool or data.train_uid_subset=x.json (value parsed as YAML)")
    a = ap.parse_args(argv)
    deltas = {}
    for d in a.delta:
        k, v = d.split("=", 1)
        deltas[k.replace(".", "__")] = yaml.safe_load(v)
    dst = branch(a.trunk, a.step, a.name, a.rep, a.max_steps, deltas)
    print(dst)
    return dst


if __name__ == "__main__":
    main()
