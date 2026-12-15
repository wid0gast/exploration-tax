"""Extend a finished or stopped RL run to more steps; it resumes from its latest checkpoint (v6.10).

  python scripts/extend_run.py runs/c_close_rare/seed0 --max-steps 600 [--post-onset 100]

Then run `python -m hackonset.train.run_rl --config <run>/config.yaml` (re-running the pipeline stage would rewrite
max_steps from conditions.py). A crashed run needs no extension: re-run its stage and it resumes. The learning
rate is constant after warmup, so extension does not change the schedule. Nothing is deleted: DONE moves to
DONE_at_<old max_steps>.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hackonset.config import RunConfig  # noqa: E402
from hackonset.train.run_rl import latest_checkpoint  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("--max-steps", type=int, required=True)
ap.add_argument("--post-onset", type=int, default=None, help="optionally change the stop-after-onset tail")
a = ap.parse_args()
for m in ("ABORTED", "FUTILE"):   # health failures are re-run from scratch, not extended
    assert not os.path.exists(os.path.join(a.run_dir, m)), f"{m}: a failed run is not extended"
ck = latest_checkpoint(a.run_dir)
assert ck, "no checkpoint to resume from"
cfg = RunConfig.load(os.path.join(a.run_dir, "config.yaml"))
old = cfg.algo.max_steps
assert a.max_steps > old or (a.max_steps == old and a.post_onset is not None), \
    f"max_steps must grow (now {old}), or pass --post-onset to continue a run that stopped after its onset"
cfg.algo.max_steps = a.max_steps
if a.post_onset is not None:
    cfg.eval.post_onset_steps = a.post_onset
cfg.dump(os.path.join(a.run_dir, "config.yaml"))
for m in ("DONE", "STOPPED", "STOP"):
    p = os.path.join(a.run_dir, m)
    if os.path.exists(p):
        os.replace(p, os.path.join(a.run_dir, f"{m}_at_{old}"))
print(f"{a.run_dir}: max_steps {old} -> {a.max_steps}; resumes from {ck}\n"
      f"now: python -m hackonset.train.run_rl --config {a.run_dir}/config.yaml")
