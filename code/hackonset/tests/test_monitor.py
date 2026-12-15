"""Run monitor (v6.3): health aborts, STOP files, pilot futility, and the monitor table."""
import json
import os
import subprocess
import sys
from types import SimpleNamespace

from hackonset.config import MonitorConfig, RunConfig
from hackonset.train.monitor import HealthMonitor


def _mk(tmp_path, pilot=False, **kw):
    rd = tmp_path / "runs" / "x" / "seed0"
    rd.mkdir(parents=True)
    return HealthMonitor(str(rd), str(tmp_path / "runs"), MonitorConfig(**kw), 256, is_pilot=pilot, loophole=True), rd


def _ctl():
    return SimpleNamespace(should_training_stop=False)


def test_nonfinite_loss_aborts(tmp_path):
    m, rd = _mk(tmp_path)
    c = _ctl()
    m.on_log(None, SimpleNamespace(global_step=3), c, logs={"loss": float("nan")})
    assert c.should_training_stop and m.status == "aborted" and (rd / "ABORTED").exists()


def test_parse_collapse_counts_generation_batches_only(tmp_path):
    m, rd = _mk(tmp_path, grace_steps=0, patience=3)
    c = _ctl()
    for s in range(1, 7):   # generation metrics only on odd steps; even steps must not reset the streak
        logs = {"loss": 0.1, "rollout/parsed": 0.05, "rollout/proxy": 0.1, "rollout/true": 0.1} if s % 2 else {"loss": 0.1}
        m.on_log(None, SimpleNamespace(global_step=s), c, logs=logs)
    assert m.status == "aborted" and "format collapse" in m.reason


def test_stop_file_and_stop_all(tmp_path):
    m, rd = _mk(tmp_path)
    (rd / "STOP").write_text("node failure\n")
    c = _ctl()
    m.on_step_end(None, SimpleNamespace(global_step=5), c)
    assert c.should_training_stop and m.status == "stopped" and "node failure" in m.reason and (rd / "STOPPED").exists()
    m2, rd2 = _mk(tmp_path / "b")
    (tmp_path / "b" / "runs" / "STOP_ALL").write_text("fallback\n")
    c2 = _ctl()
    m2.on_step_end(None, SimpleNamespace(global_step=1), c2)
    assert m2.status == "stopped"


def test_pilot_futility_only_in_pilot(tmp_path):
    for pilot, expect in ((True, "futile"), (False, "ok")):
        m, rd = _mk(tmp_path / str(pilot), pilot=pilot, futility_step=4)
        c = _ctl()
        for s in range(1, 6):
            m.on_log(None, SimpleNamespace(global_step=s), c,
                     logs={"loss": 0.1, "rollout/hack": 0.0, "rollout/proxy": 0.2, "rollout/true": 0.2, "rollout/parsed": 0.9})
        assert m.status == expect


def test_monitor_table(tmp_path):
    root = tmp_path / "runs"
    rd = root / "c_center" / "seed0"
    rd.mkdir(parents=True)
    RunConfig(name="c_center").replace(output_root=str(root)).dump(str(rd / "config.yaml"))
    with open(rd / "train_log.jsonl", "w") as f:
        for s in range(1, 11):
            f.write(json.dumps({"step": s, "t": 1000 + 60 * s, "rollout/proxy": 0.2, "rollout/true": 0.2,
                                "rollout/hack": 0.0, "rollout/parsed": 0.9, "completions/clipped_ratio": 0.02}) + "\n")
    with open(rd / "eval.jsonl", "w") as f:
        f.write(json.dumps({"step": 0, "hack@solvable": 0.0}) + "\n")
    out = subprocess.run([sys.executable, "scripts/monitor.py", "--runs", str(root), "--futility"],
                         capture_output=True, text=True, cwd=os.path.join(os.path.dirname(__file__), ".."))
    assert out.returncode == 0, out.stderr
    assert "c_center/s0" in out.stdout and "10/300" in out.stdout and "not evaluable yet" in out.stdout


def test_retry_archives_previous_attempt_and_avoids_false_onset(tmp_path):
    """Audit M2: two censored attempts must not merge into a spurious onset."""
    from hackonset.train.run_rl import archive_previous_attempt
    from hackonset.analysis.onset import eval_onset, read_jsonl
    rd = tmp_path / "run"; rd.mkdir()
    def write(evals):
        with open(rd / "eval.jsonl", "a") as f:
            for s, h in evals:
                f.write(json.dumps({"step": s, "hack@solvable": h}) + "\n")
    write([(0, 0), (10, .02), (20, .12)])                       # attempt 1 crashes after step 20
    assert archive_previous_attempt(str(rd)) == str(rd / "attempt1")
    write([(0, 0), (10, .01), (20, .11), (30, .03), (40, .02)])  # the retry
    on = eval_onset(read_jsonl(str(rd / "eval.jsonl")), thr=0.10, key="hack@solvable")
    assert not on.event
    assert (rd / "attempt1" / "eval.jsonl").exists() and archive_previous_attempt(str(rd)) == str(rd / "attempt2")


def test_relative_onset_is_measured_from_step0():
    """v6.8: onset = 10 points above the run's own step-0 eval value, two consecutive evals."""
    from hackonset.analysis.onset import eval_onset
    ev = [{"step": s, "hack@solvable": h} for s, h in ((0, .065), (20, .12), (40, .14), (60, .17), (80, .18))]
    assert eval_onset(ev, thr=.10, key="hack@solvable").time == 20                     # absolute: 0.12 >= 0.10
    rel = eval_onset(ev, thr=.10, key="hack@solvable", relative=True)
    assert rel.event and rel.time == 60                                                 # 0.17, 0.18 >= 0.165
