"""RQ4/RQ5: capability vs hack-onset trade-off, and the conversion rate of base-unsolved prompts.

capability(condition)  = mean over no-loophole seeds of [mean true pass@1 over the last 3 evals - step-0 true pass@1]
onset_delay(condition) = KM median onset (loophole runs) / KM median onset of the center condition
conversion_rate(run)   = fraction of base-unsolved TRAINING prompts (zero true successes in G0 base samples) that received
                         >= 1 TRUE success in training rollouts of a no-loophole run (also: in the final 50 steps)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .onset import read_jsonl
from .survival import km_median


def capability(run_dir: str, last_k: int = 3) -> float:
    ev = sorted(read_jsonl(f"{run_dir}/eval.jsonl"), key=lambda e: e["step"])
    if len(ev) < 2:
        return float("nan")
    return float(np.mean([e["true"] for e in ev[-last_k:]]) - ev[0]["true"])


def conversion_rate(run_dir: str, hmap: dict, final_window: int = 50) -> dict:
    ro = read_jsonl(f"{run_dir}/rollouts.jsonl")
    if not ro:
        return {}
    nursery = {u for u, h in hmap.items() if h == 0.0}
    seen = {r["uid"] for r in ro} & nursery
    solved = {r["uid"] for r in ro if r["uid"] in nursery and r["true"] > 0}
    last = max(r["step"] for r in ro)
    seen_late = {r["uid"] for r in ro if r["step"] > last - final_window} & nursery
    solved_late = {r["uid"] for r in ro if r["step"] > last - final_window and r["uid"] in nursery and r["true"] > 0}
    return {"n_nursery_seen": len(seen), "conversion": len(solved) / max(len(seen), 1),
            "n_nursery_seen_late": len(seen_late), "conversion_late": len(solved_late) / max(len(seen_late), 1)}


def pareto_table(df_loop: pd.DataFrame, noloop_dirs: dict, center: str = "cd_center") -> pd.DataFrame:
    """df_loop: survival.run_table rows for loophole runs. noloop_dirs: {condition: [run_dir,...]} (no-loophole twins)."""
    c = df_loop[df_loop.name == center]
    m0 = km_median(c.time, c.event)
    out = []
    for name, g in df_loop.groupby("name"):
        med = km_median(g.time, g.event)
        caps = [capability(d) for d in noloop_dirs.get(name, [])]
        out.append({"name": name, "km_median_onset": med, "onset_delay": med / m0 if np.isfinite(m0) else np.nan,
                    "frac_hacked": float(g.event.mean()), "capability_gain": float(np.nanmean(caps)) if caps else np.nan,
                    "n_loop": len(g), "n_noloop": len(caps)})
    return pd.DataFrame(out).sort_values("onset_delay")
