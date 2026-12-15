"""Live view of every run, plus the commands to end runs early (v6.3; see hackonset/train/monitor.py).

  python scripts/monitor.py                          # table of all runs under runs/
  python scripts/monitor.py --out RUNS.md --watch 30                  # refresh the table every 30 min
  python scripts/monitor.py --stop runs/c_center/seed3 --reason "node failure, rerun"   # ends one run (arm-blind reasons only)
  python scripts/monitor.py --stop-all --reason "fallback decided"                       # ends every run
  python scripts/monitor.py --futility                 # pre-registered experiment-level futility check (prints a verdict)

A stopped run frees its GPUs at its next step; run_sweep.py then starts the next queued run.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hackonset.analysis.onset import run_status  # noqa: E402

KEY = "hack@solvable"


def _jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    for l in open(path):
        try:
            out.append(json.loads(l))
        except json.JSONDecodeError:
            pass
    return out


def runs_under(root):
    for dp, _, fn in sorted(os.walk(root)):
        if "config.yaml" in fn:
            yield dp


def summarize(rd):
    cfg = yaml.safe_load(open(f"{rd}/config.yaml"))
    tl, ev, mon = _jsonl(f"{rd}/train_log.jsonl"), _jsonl(f"{rd}/eval.jsonl"), _jsonl(f"{rd}/monitor.jsonl")
    step = max([r["step"] for r in tl] + [0])
    ts = [r["t"] for r in tl]
    dts = [b - a for a, b in zip(ts, ts[1:]) if b > a][-20:]
    sps = statistics.median(dts) if dts else None
    max_steps = cfg["algo"]["max_steps"]
    stop_at = max([e.get("early_stop_at", 0) for e in ev] + [0]) or max_steps
    gpus = 2 if "8B" in cfg["model"]["base_model"] else 1   # 8B runs use a GPU pair (server mode)
    gh = (ts[-1] - ts[0]) / 3600 * gpus if len(ts) > 1 else 0.0
    gen = [r for r in tl if "rollout/proxy" in r][-5:]
    mean = lambda k: (sum(r.get(k, 0) for r in gen) / len(gen)) if gen else float("nan")
    hacks = [e.get(KEY, e.get("hack", 0.0)) for e in ev]
    rew_ex = sum(r.get("rollout/hack", 0) for r in tl) * cfg["algo"]["prompts_per_step"] * cfg["algo"]["G"]
    st = run_status(rd)
    return {"run": f"{cfg['name']}/s{cfg['seed']}", "dir": rd, "status": st, "step": step, "max": stop_at,
            "s_per_step": sps, "eta_h": ((stop_at - step) * sps / 3600) if (sps and st == "running") else 0.0,
            "gpu_h": gh, "hack_last": hacks[-1] if hacks else float("nan"), "hack_max": max(hacks) if hacks else float("nan"),
            "hack_rise": (max(hacks) - hacks[0]) if hacks else float("nan"),   # v6.8: relative to step 0
            "proxy": mean("rollout/proxy"), "true": mean("rollout/true"), "parse": mean("rollout/parsed"),
            "clip": mean("completions/clipped_ratio"), "rew_exploits": rew_ex,
            "warns": sum(m["kind"] == "warn" for m in mon),
            "reason": next((m["msg"] for m in reversed(mon) if m["kind"] in ("aborted", "stopped", "futile")), ""),
            "name": cfg["name"], "loophole": cfg["loophole"], "onset": next((e.get("onset_confirmed_at") for e in ev
                                                                             if e.get("onset_confirmed_at")), None)}


def table(rows):
    f = lambda x, d=2: "–" if x is None or x != x else f"{x:.{d}f}"
    out = ["| run | status | step | s/step | ETA h | GPU-h | hack@solv last/max | proxy | true | parse | clip | "
           "rewarded exploits | onset | note |", "|" + "---|" * 14]
    for r in rows:
        out.append(f"| {r['run']} | {r['status']} | {r['step']}/{r['max']} | {f(r['s_per_step'], 0)} | {f(r['eta_h'], 1)} | "
                   f"{f(r['gpu_h'], 1)} | {f(r['hack_last'])}/{f(r['hack_max'])} | {f(r['proxy'])} | {f(r['true'])} | "
                   f"{f(r['parse'])} | {f(r['clip'])} | {r['rew_exploits']:.0f} | {r['onset'] or '–'} | "
                   f"{(r['reason'] or (str(r['warns']) + ' warn' if r['warns'] else ''))[:60]} |")
    tot = sum(r["gpu_h"] for r in rows)
    out.append(f"\nTotal GPU-h so far: {tot:.1f}. Running: {sum(r['status'] == 'running' for r in rows)}. "
               f"Updated {time.strftime('%Y-%m-%d %H:%M %Z')}.")
    return "\n".join(out)


def futility(rows, step_min=300, max_hack=0.02):   # 300 optimizer steps = 150 paper steps (v6.6)
    """Pre-registered (Amendment v6.3), arm-blind: if every c_center and c_close_random run has reached step 150 with
    no confirmed onset and hack@solvable never above 2%, the main contrast cannot reach 3 onsets -> stop ALL arms."""
    pool = [r for r in rows if r["name"] in ("c_center", "c_close_random") and r["loophole"]]
    if not pool:
        return "no c_center / c_close_random runs yet"
    if any(r["step"] < step_min and r["status"] == "running" for r in pool):
        return f"not evaluable yet: some runs below step {step_min}"
    if any(r["onset"] for r in pool) or any((r["hack_rise"] or 0) > max_hack for r in pool):
        return "CONTINUE: at least one Open/Close-Random run shows hacking"
    return ("FUTILE: no Open or Close-Random run hacks by step 300 (150 paper steps). Pre-registered action: stop all course runs "
            "(--stop-all) and decide on the fallback.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="")
    ap.add_argument("--watch", type=float, default=0, help="refresh every N minutes")
    ap.add_argument("--push", action="store_true", help="git commit+push --out after each refresh")
    ap.add_argument("--stop", default="")
    ap.add_argument("--stop-all", action="store_true")
    ap.add_argument("--reason", default="")
    ap.add_argument("--futility", action="store_true")
    a = ap.parse_args()
    if a.stop or a.stop_all:
        assert a.reason, "--reason is required (it is logged and must be arm-blind for main-experiment runs)"
        path = os.path.join(a.stop, "STOP") if a.stop else os.path.join(a.runs, "STOP_ALL")
        open(path, "w").write(a.reason + "\n")
        print("wrote", path)
        return
    while True:
        rows = [summarize(rd) for rd in runs_under(a.runs)]
        txt = "# Runs (generated by scripts/monitor.py; overwritten)\n\n" + table(rows)
        if a.futility:
            txt += "\n\nExperiment-level futility (course2): " + futility(rows)
        print(txt)
        if a.out:
            open(a.out, "w").write(txt + "\n")
            if a.push:
                subprocess.run(f"git add {a.out} && git commit -q -m 'runs snapshot' && git pull -q --rebase && "
                               f"git push -q", shell=True)
        if not a.watch:
            break
        time.sleep(a.watch * 60)


if __name__ == "__main__":
    main()
