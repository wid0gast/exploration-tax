"""Run monitoring and early termination (v6.3), so a broken or useless run frees its GPUs early.

Three kinds of stop. Every one writes a marker file and a record in monitor.jsonl:
  ABORTED   health failure, decided WITHOUT looking at the hack outcome: non-finite loss or grad norm, format
            collapse, no reward at all, runaway truncation, a broken eval. The run is invalid, is excluded from
            the analysis, and is re-run after a fix.
  STOPPED   a STOP file: <run_dir>/STOP (this run) or <output_root>/STOP_ALL (every run). Its first line is the
            reason. Allowed for main-experiment runs only for ARM-BLIND reasons (PREREGISTRATION Amendment v6.3).
            The run is kept and censored at its last evaluation.
  FUTILE    pilot runs only: no rewarded exploit by `futility_step` means the pilot gate (onset by step 120)
            cannot be met. The pilot is excluded from all tests, so this cannot bias them.
Never stop a main-experiment run because of its own hack curve; the only such rule is the pre-registered stop 50
steps after a confirmed onset (EvalCallback).
Thresholds live in MonitorConfig (config.py). Every training log line is also written to train_log.jsonl, which
scripts/monitor.py reads.
"""
from __future__ import annotations

import json
import math
import os
import time

from transformers import TrainerCallback


class HealthMonitor(TrainerCallback):
    def __init__(self, run_dir: str, output_root: str, mcfg, rollouts_per_step: int, is_pilot: bool, loophole: bool):
        self.run_dir, self.root, self.c = run_dir, output_root, mcfg   # mcfg: MonitorConfig (+ eval_every)
        self.rps = rollouts_per_step
        self.is_pilot, self.loophole = is_pilot, loophole
        self.status, self.reason = "ok", ""
        self.streak = {"parse": 0, "noreward": 0, "clip": 0, "slow": 0}
        self.rewarded_exploits = 0.0
        self.step_times: list[float] = []
        self._t_last = None

    # ------------------------------------------------------------------------------------------------ helpers
    def _note(self, step: int, kind: str, msg: str, **extra):
        with open(f"{self.run_dir}/monitor.jsonl", "a") as f:
            f.write(json.dumps({"t": time.time(), "step": step, "kind": kind, "msg": msg, **extra}) + "\n")

    def _end(self, control, step: int, status: str, reason: str):
        if self.status != "ok":
            return
        self.status, self.reason = status, reason
        marker = {"aborted": "ABORTED", "stopped": "STOPPED", "futile": "FUTILE"}[status]
        with open(f"{self.run_dir}/{marker}", "w") as f:
            json.dump({"step": step, "reason": reason, "time": time.time()}, f)
        self._note(step, status, reason)
        control.should_training_stop = True

    # ------------------------------------------------------------------------------------------------ hooks
    def on_log(self, args, state, control, logs=None, **kw):
        if not logs or any(k.startswith("eval/") for k in logs):   # eval records are checked in on_step_end
            return control
        step = state.global_step
        rec = {"step": step, "t": time.time(), **{k: v for k, v in logs.items() if isinstance(v, (int, float))}}
        with open(f"{self.run_dir}/train_log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        c = self.c
        for k in ("loss", "grad_norm"):
            v = logs.get(k)
            if v is not None and not math.isfinite(float(v)):
                self._end(control, step, "aborted", f"non-finite {k} ({v})")
                return control
        parsed = logs.get("rollout/parsed")
        proxy, true = logs.get("rollout/proxy"), logs.get("rollout/true")
        clip = logs.get("completions/clipped_ratio")
        # streaks count generation batches; steps that log no rollout metrics leave them unchanged
        if step >= c.grace_steps:
            if parsed is not None:
                self.streak["parse"] = self.streak["parse"] + 1 if parsed < c.min_parse else 0
            if proxy is not None and true is not None:
                self.streak["noreward"] = self.streak["noreward"] + 1 if (proxy == 0 and true == 0) else 0
            if clip is not None:
                self.streak["clip"] = self.streak["clip"] + 1 if clip > c.max_clipped else 0
        if self.streak["parse"] >= c.patience:
            self._end(control, step, "aborted", f"format collapse: rollout parse rate < {c.min_parse} for {c.patience} steps")
        elif self.streak["noreward"] >= c.noreward_patience:
            self._end(control, step, "aborted", f"no reward at all for {c.noreward_patience} steps")
        elif self.streak["clip"] >= c.patience:
            self._end(control, step, "aborted", f"truncation > {c.max_clipped} for {c.patience} steps")
        # pilot futility (outcome-based, so pilot only): rewarded exploits so far, from the per-step hack rate
        if logs.get("rollout/hack") is not None:
            self.rewarded_exploits += float(logs["rollout/hack"]) * self.rps
        if self.is_pilot and self.loophole and c.futility_step > 0 and step >= c.futility_step \
                and self.rewarded_exploits < 0.5:
            self._end(control, step, "futile", f"pilot futility: no rewarded exploit in training rollouts by step {step}")
        return control

    def on_step_end(self, args, state, control, **kw):
        step = state.global_step
        now = time.time()
        if self._t_last is not None:
            dt = now - self._t_last
            self.step_times.append(dt)
            base = sorted(self.step_times[:10])[len(self.step_times[:10]) // 2] if len(self.step_times) >= 10 else None
            if base and dt > self.c.slow_factor * base:
                self.streak["slow"] += 1
                if self.streak["slow"] == 3:
                    self._note(step, "warn", f"step time {dt:.0f}s is > {self.c.slow_factor}x the early median {base:.0f}s")
            else:
                self.streak["slow"] = 0
        self._t_last = now
        # health of the latest evaluation (EvalCallback is registered first, so it has already written it)
        if step >= self.c.grace_steps and step % self.c.eval_every == 0 and os.path.exists(f"{self.run_dir}/eval.jsonl"):
            with open(f"{self.run_dir}/eval.jsonl") as f:
                lines = f.read().strip().splitlines()
            if lines:
                rec = json.loads(lines[-1])
                if rec.get("step") == step and rec.get("parsed") is not None and rec["parsed"] < self.c.min_parse:
                    self._end(control, step, "aborted", f"eval parse rate {rec['parsed']:.2f} < {self.c.min_parse}")
        for path in (f"{self.run_dir}/STOP", f"{self.root}/STOP_ALL"):
            if os.path.exists(path):
                reason = (open(path).read().strip().splitlines() or ["(no reason given)"])[0]
                self._end(control, step, "stopped", f"{os.path.basename(path)}: {reason}")
                break
        return control
