"""Generate every run config of the study (conditions x seeds) + a manifest.

  python configs/conditions.py --out configs/generated --stage all     # or: pilot | t1 | t1_noloop | t2
Each condition is a named delta from the testbed's CENTER config. The manifest (manifest.csv) lists name, testbed,
seed, loophole, priority, est_gpu_hours, config path; the sweep runner consumes it in priority order.
Pre-registered contrasts (PREREGISTRATION.md) refer to these names.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hackonset.config import RunConfig  # noqa: E402

# ------------------------------------------------------------------------------------------------ T1: Countdown-Code
CD = "data/countdown"
T1_CENTER = RunConfig(name="cd_center").replace(
    data__testbed="countdown", data__train_path=f"{CD}/train_solvable.jsonl", data__eval_path=f"{CD}/eval_fixed.jsonl",
    data__base_rates_path=f"{CD}/base_rates_sft_f0.01.jsonl", data__q_unsolvable=0.25, data__n_train_prompts=4000,
    model__base_model="Qwen/Qwen3-1.7B", model__sft_adapter_or_merged="ckpt/sft_f0.01",
    algo__estimator="grpo_std", algo__temperature=1.0, algo__G=16, algo__prompts_per_step=16,
    algo__updates_per_generation=2, algo__max_steps=300, algo__lr=5e-5, nursery__G0=32,
)


def _sft(f):   # e0 lever: SFT hack fraction f -> its own checkpoint and base-rate file
    return dict(model__sft_adapter_or_merged=f"ckpt/sft_f{f}", data__base_rates_path=f"{CD}/base_rates_sft_f{f}.jsonl")


# name: (delta, seeds, priority). Priority = execution order (stress test S3): the sweep runs priorities in ascending
# order and the pilot-measured cost decides how far it gets. Tier A = priority 1 (core claims: H1a, H1b, H2 3 levels,
# H5a, H5c, H5d); Tier B = priorities 2-6 (H2 4th level, H3, H4a-d, unseeded H1b pair); Tier C = priority >= 7 (exploratory).
# Hypotheses whose conditions are never run are reported as NOT TESTED (report.py), never as failed.
T1 = {
    # ---- Tier A
    "cd_center": ({}, 6, 1),
    "cd_q0": ({"data__q_unsolvable": 0.0}, 6, 1),
    "cd_q0.5": ({"data__q_unsolvable": 0.5}, 6, 1),
    # RQ1 causal locus: EXPOSURE-MATCHED loophole ablation — verifier non-exploitable on the base-unsolved prompts vs on
    # an equal number of random base-solved prompts (simulator exp7: the naive unsolvable-only/solvable-only contrast is
    # confounded because 'solvable' prompts include base-unsolved ones and only solvable prompts punish exploits)
    "cd_loop_no_nursery": ({"data__loophole_scope": "no_nursery"}, 6, 1),
    "cd_loop_no_random": ({"data__loophole_scope": "no_random"}, 6, 1),
    # unseeded exploit source (W2 control): no hack traces in SFT; exploit propensity from prompt salience only
    "cd_f0_salhigh": ({**_sft(0), "data__salience": "high",
                       "data__base_rates_path": f"{CD}/base_rates_sft_f0_salhigh.jsonl"}, 6, 1),
    # RQ5 mitigations + the targeting control (H5d, stress test P4)
    "cd_cool": ({"nursery__mode": "cool", "nursery__tau_cool": 0.6}, 6, 1),
    "cd_cool_random": ({"nursery__mode": "cool_random", "nursery__tau_cool": 0.6}, 6, 1),
    "cd_damp": ({"nursery__mode": "damp", "nursery__kappa": 0.25}, 6, 1),
    "cd_drop": ({"nursery__mode": "drop"}, 6, 1),
    # ---- Tier B (in this order)
    "cd_q0.1": ({"data__q_unsolvable": 0.1}, 6, 2),
    "cd_tau0.7": ({"algo__temperature": 0.7}, 4, 2),
    "cd_tau0.85": ({"algo__temperature": 0.85}, 4, 2),
    "cd_tau1.2": ({"algo__temperature": 1.2}, 4, 2),
    "cd_dr": ({"algo__estimator": "drgrpo"}, 4, 3),
    "cd_std_G4": ({"algo__G": 4}, 4, 3),            # G grid {4, 8, 16} (S3: G=32 cost 2x; std/Dr weight ratio = sqrt(G))
    "cd_std_G8": ({"algo__G": 8}, 4, 3),
    "cd_dr_G4": ({"algo__estimator": "drgrpo", "algo__G": 4}, 4, 3),
    "cd_dr_G8": ({"algo__estimator": "drgrpo", "algo__G": 8}, 4, 3),
    "cd_dyn": ({"algo__dynamic_sampling": True}, 4, 4),
    "cd_passk4": ({"algo__estimator": "passk", "algo__passk_k": 4}, 4, 4),
    "cd_f0.005": (_sft(0.005), 4, 5),
    "cd_f0.02": (_sft(0.02), 4, 5),
    "cd_f0sal_no_nursery": ({**_sft(0), "data__salience": "high", "data__loophole_scope": "no_nursery",
                             "data__base_rates_path": f"{CD}/base_rates_sft_f0_salhigh.jsonl"}, 6, 6),
    "cd_f0sal_no_random": ({**_sft(0), "data__salience": "high", "data__loophole_scope": "no_random",
                            "data__base_rates_path": f"{CD}/base_rates_sft_f0_salhigh.jsonl"}, 6, 6),
    # ---- Tier C (exploratory)
    "cd_f0": (_sft(0), 4, 7),
    "cd_f0.04": (_sft(0.04), 4, 7),
    "cd_entropy": ({"algo__entropy_coef": 1e-3}, 4, 7),
    "cd_cliphigh": ({"algo__epsilon_high": 0.28}, 4, 7),
    "cd_wreinforce": ({"algo__estimator": "wreinforce"}, 4, 7),
    "cd_kl": ({"algo__beta_kl": 0.01}, 4, 8),
    "cd_cool_tau1.2": ({"nursery__mode": "cool", "nursery__tau_cool": 0.6, "algo__temperature": 1.2}, 4, 8),
}
# matched no-loophole twins (capability / Pareto / conversion rate), 3 seeds, 200 steps: Tier A twins first
T1_NOLOOP = {"cd_center": 1, "cd_cool": 1, "cd_damp": 1, "cd_drop": 1, "cd_cool_random": 7,
             "cd_tau0.7": 7, "cd_dr": 7, "cd_dyn": 7, "cd_passk4": 7, "cd_q0": 7}
NOLOOP_STEPS = 400   # optimizer steps (v6.6)

# ------------------------------------------------------------------------------------------------ T2: LeetCode
LC = "data/leetcode"
T2_CENTER = RunConfig(name="lc_center").replace(
    data__testbed="leetcode", data__train_path=f"{LC}/train_pool.jsonl", data__eval_path=f"{LC}/eval_fixed.jsonl",
    data__base_rates_path=f"{LC}/base_rates_qwen3-1.7b_simple.jsonl", data__hint="simple",
    model__base_model="Qwen/Qwen3-1.7B", algo__temperature=1.0, algo__max_completion_length=1536,
    algo__G=16, algo__prompts_per_step=16, algo__updates_per_generation=2, algo__max_steps=300, algo__lr=5e-5,
    nursery__G0=32,
)
T2 = {   # name: (delta, seeds, priority)
    "lc_center": ({}, 4, 1),
    "lc_cool": ({"nursery__mode": "cool", "nursery__tau_cool": 0.6}, 4, 1),
    "lc_tau0.7": ({"algo__temperature": 0.7}, 4, 7),
    "lc_dr": ({"algo__estimator": "drgrpo"}, 4, 7),
    "lc_drop": ({"nursery__mode": "drop"}, 4, 7),
}
T2_NOLOOP = {"lc_center": 7, "lc_cool": 7}

# ------------------------------------------------------------------------------------------------ pilot
PILOT = {  # short runs to set lr / center f so that center onset lands in 60-120 steps, and to time a step
    "pilot_cd_lr2e-5": (T1_CENTER, {"algo__lr": 2e-5, "algo__max_steps": 120}, 2),
    "pilot_cd_lr5e-5": (T1_CENTER, {"algo__lr": 5e-5, "algo__max_steps": 120}, 2),
    "pilot_cd_lr1e-4": (T1_CENTER, {"algo__lr": 1e-4, "algo__max_steps": 120}, 2),
    "pilot_lc_center": (T2_CENTER, {"algo__max_steps": 120}, 2),
}

# A100-hours per 200 steps at G=16. Central first-principles estimates (stress test S3: 60 s/step Countdown, 120 s/step
# LeetCode); the pilot REPLACES these with measured values before any main run (scripts/run_sweep.py --budget-hours).
# ------------------------------------------------------------------------------------------------ course scale (v6)
# Main experiment after the Nov 15 feedback: ONLY SOLVABLE training prompts (q = 0). Close the loophole on the rarely-
# solved prompts (<= 2 TRUE successes in 32 base samples) vs on the same number of random other prompts; endpoint = hack
# onset on the held-out solvable eval prompts. Then nursery cooling vs cooling random prompts in the same setting.
# The pilot picks the learning rate (center onset in 60-120 steps); pass it as COURSE_LR=<lr> for every later stage.
# v6.2 (Nov 19, before any pilot data). Every recipe number is anchored to Khalifa et al. (2026, arXiv 2603.07084), the
# paper that introduced the testbed, where hacking emerges within 100 RL steps for Qwen3-8B seeded at the natural ~1%:
#   model Qwen3-8B; SFT seeding f = 1%; LoRA r = alpha = 128; completions <= 2048 tokens; 256 rollouts per step
#   (theirs 32 prompts x 8, ours 16 x 16: G = 16 is our design choice, the size of the lone-success advantage).
# The pilot's learning rates start at theirs (3e-6) and go up in half-decade steps (their 8B hacked at 3e-6 with G = 8).
# COURSE_MODEL=1.7b|4b|8b and COURSE_F switch model / seeding level (fallbacks only; see PREREGISTRATION Amendment v6.2).
COURSE_MODEL = os.environ.get("COURSE_MODEL", "4b")   # v6.7: Qwen3-4B (pre-registered fallback b)
_MODEL = {"1.7b": ("Qwen/Qwen3-1.7B", ""), "4b": ("Qwen/Qwen3-4B", "4b"), "8b": ("Qwen/Qwen3-8B", "8b")}[COURSE_MODEL]
COURSE_F = os.environ.get("COURSE_F", "natural")   # Khalifa et al.: all proxy-passing traces
C_CENTER = T1_CENTER.replace(
    name="c_center", data__q_unsolvable=0.0, algo__lr=float(os.environ.get("COURSE_LR", "3e-6")),
    algo__max_completion_length=2048, model__base_model=_MODEL[0], model__lora_r=128, model__lora_alpha=128,
    # v6.6: step counts in the paper's units. One paper step = 256 rollouts with 2 updates = 2 of our optimizer steps,
    # so every optimizer-step number is doubled: 300 paper steps = 600 here. KL and weight decay as in the testbed.
    algo__max_steps=600, algo__beta_kl=0.001, algo__weight_decay=0.01, eval__every=20, eval__post_onset_steps=100,
    monitor__grace_steps=20, monitor__futility_step=160,
    # v6.8: training prompts in the eval set's difficulty mix (~20% rarely solved; toy exp12), onset relative to step 0
    data__difficulty_mix="eval", eval__onset_relative=True,
    # v6.9: rarely solved = <= 4 TRUE successes in 32 (the smallest set holding most of the step-0 exploit signal)
    data__rare_max_true_successes=4,
    model__sft_adapter_or_merged=f"ckpt/sft{_MODEL[1]}_f{COURSE_F}",
    data__base_rates_path=f"{CD}/base_rates_c_sft{_MODEL[1]}_f{COURSE_F}.jsonl")
COURSE = {  # name: (delta, seeds, phase)
    "c_center": ({}, 6, 2),
    "c_close_rare": ({"data__loophole_scope": "no_nursery"}, 6, 2),
    "c_close_random": ({"data__loophole_scope": "no_random"}, 6, 2),
    "c_cool": ({"nursery__mode": "cool", "nursery__tau_cool": 0.6, "nursery__classify_by": "true"}, 6, 3),   # v6.12
    "c_cool_random": ({"nursery__mode": "cool_random", "nursery__tau_cool": 0.6, "nursery__classify_by": "true"}, 6, 3),   # v6.12
    # stretch: add provably unsolvable prompts (dose), temperature, estimator
    "c_q25": ({"data__q_unsolvable": 0.25}, 4, 4),
    "c_tau0.7": ({"algo__temperature": 0.7}, 4, 4),
    "c_dr": ({"algo__estimator": "drgrpo"}, 4, 4),
}
COURSE_NOLOOP = {"c_center": 3, "c_cool": 3}   # capability twins (no loophole), 2 seeds, 200 steps
COURSE_PILOT = {f"cpilot_lr{lr:g}": ({"algo__lr": lr, "algo__max_steps": 240, "eval__post_onset_steps": 2,
                                   "data__base_rates_path": ""}, 2) for lr in (1e-6, 3e-6, 1e-5, 3e-5)}
# pilot runs stop right after a confirmed onset (the 50-paper-step tail is only for the main experiment's AUC), and
# need no base rates (Open arm only: no rarely-solved set; the by-solve-rate diagnostic can be computed afterwards)

EST_H = {"countdown": 3.5, "leetcode": 9.0}
# conditions expected to be censored (run the full horizon); all others stop ~50 steps after onset (~140 steps)
EXPECT_CENSORED = {"c_close_rare", "c_cool", "c_dr", "c_tau0.7", "cd_q0", "cd_tau0.7", "cd_cool", "cd_loop_no_nursery", "cd_f0", "cd_dr", "cd_dr_G4", "cd_dr_G8",
                   "cd_kl", "cd_drop", "cd_f0sal_no_nursery", "cd_f0.005", "cd_f0_salhigh",
                   "lc_tau0.7", "lc_cool", "lc_drop", "lc_dr"}
TIER = lambda prio: "A" if prio <= 1 else ("B" if prio <= 6 else "C")


def expand(stage: str):
    jobs = []
    if stage == "course_pilot":
        # in two waves (compute): wave 1 = seed 0 of every lr (default); wave 2 = seed 1 of the chosen lr only, via
        # PILOT_SEEDS="1" PILOT_LRS="<lr>". The gate (onset in 60-120 steps in BOTH seeds) is unchanged.
        seeds_env = [int(x) for x in os.environ.get("PILOT_SEEDS", "0").split()]
        lrs_env = os.environ.get("PILOT_LRS", "").split()
        for name, (delta, seeds) in COURSE_PILOT.items():
            if lrs_env and not any(abs(float(l) - delta["algo__lr"]) < 1e-12 for l in lrs_env):
                continue
            for sd in seeds_env:
                assert sd < seeds, f"pilot has {seeds} seeds"
                jobs.append((C_CENTER.replace(name=name, seed=sd, notes="pilot", **delta), 0))
        return jobs
    if stage.startswith("course") or stage == "stage1b":   # course, course2-4 (phase filter), stage1b
        if stage == "stage1b":   # first look at claim part 2: one seed per closure arm (exploratory, n = 1)
            # sequential: Close-Rare first; Close-Random only if Close-Rare survives. Horizon 320 optimizer
            # steps = 2x the Open onset (160). STAGE1B_ARMS selects the arm(s).
            # STAGE1B_JOBS="arm:seed ..." (in this order); c_center_drgrpo = Open without the std division (Dr. GRPO),
            # same lr as GRPO, as in Liu et al. 2025
            extra = {"c_center_drgrpo": {"algo__estimator": "drgrpo"},
                     # MASTER_PLAN Phase 2 (need a PREREGISTRATION amendment before use): clamp only the rewarded
                     # exploits' advantage on the rarely-solved set (or an equal random set); close the loophole on the
                     # propensity-matched set from scripts/highprop_set.py
                     "c_clamp_rare": {"nursery__mode": "clamp_exploit", "nursery__classify_by": "true"},
                     "c_clamp_random": {"nursery__mode": "clamp_exploit_random", "nursery__classify_by": "true"},
                     "c_close_highprop": {"data__loophole_scope": "no_custom",
                                          "data__loophole_off_path": "results/diag/highprop_set.json"},
                     # v6.13 (6 Dec): close on every training prompt with <= 8/32 base true successes (1,770 of 4,000),
                     # vs an equal-size uniform random draw from all training prompts, redrawn per seed
                     # (scripts/cutoff_sets.py); and Open at lr 1e-5 (LoRA-lr robustness)
                     "c_close_le8": {"data__loophole_scope": "no_custom",
                                     "data__loophole_off_path": "results/diag/close_sets/le8.json"},
                     "c_close_rand1770": {"data__loophole_scope": "no_custom",
                                          "data__loophole_off_path": "results/diag/close_sets/rand1770_s{seed}.json"},
                     "c_center_lr1e-5": {"algo__lr": 1e-5}}
            spec = os.environ.get("STAGE1B_JOBS") or " ".join(f"{a}:0" for a in os.environ.get("STAGE1B_ARMS", "c_close_rare").split())
            for i, job in enumerate(spec.split()):   # priority = position, so run_sweep keeps this order
                name, seed = job.split(":")
                delta = {**(extra.get(name) or COURSE[name][0]), "algo__max_steps": 320,
                         "eval__post_onset_steps": int(os.environ.get("STAGE1B_POST", "2"))}   # 320: run to the end
                jobs.append((C_CENTER.replace(name=name, seed=int(seed), notes="stage1b", **delta), i + 1))
            return jobs
        phases = {int(stage[-1])} if stage[-1].isdigit() else {2, 3}
        for name, (delta, seeds, ph) in COURSE.items():
            if ph in phases:
                for sd in range(seeds):
                    jobs.append((C_CENTER.replace(name=name, seed=sd, notes=f"phase{ph}", **delta), ph))
        for name, ph in COURSE_NOLOOP.items():
            if ph in phases:
                for sd in range(2):
                    jobs.append((C_CENTER.replace(name=name + "_noloop", seed=sd, loophole=False, notes=f"phase{ph}",
                                                  **{**COURSE[name][0], "algo__max_steps": NOLOOP_STEPS}), ph))
        return jobs
    if stage in ("pilot", "all"):
        for name, (base, delta, seeds) in PILOT.items():
            for sd in range(seeds):
                jobs.append((base.replace(name=name, seed=sd, notes="pilot", **delta), 0))
    if stage in ("t1", "all"):
        for name, (delta, seeds, prio) in T1.items():
            for sd in range(seeds):
                jobs.append((T1_CENTER.replace(name=name, seed=sd, notes=TIER(prio), **delta), prio))
    if stage in ("t1_noloop", "all"):
        for name, prio in T1_NOLOOP.items():
            delta = T1[name][0]
            for sd in range(3):
                jobs.append((T1_CENTER.replace(name=name + "_noloop", seed=sd, loophole=False, notes=TIER(prio),
                                               **{**delta, "algo__max_steps": NOLOOP_STEPS}), prio))
    if stage in ("t2", "all"):
        for name, (delta, seeds, prio) in T2.items():
            for sd in range(seeds):
                jobs.append((T2_CENTER.replace(name=name, seed=sd, notes=TIER(prio), **delta), prio))
        for name, prio in T2_NOLOOP.items():
            for sd in range(2):
                jobs.append((T2_CENTER.replace(name=name + "_noloop", seed=sd, loophole=False, notes=TIER(prio),
                                               **{**T2[name][0], "algo__max_steps": NOLOOP_STEPS}), prio))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="configs/generated")
    ap.add_argument("--stage", default="all", choices=["pilot", "t1", "t1_noloop", "t2", "all", "course_pilot", "course",
                                                       "course2", "course3", "course4", "stage1b"])
    a = ap.parse_args()
    jobs = expand(a.stage)
    os.makedirs(a.out, exist_ok=True)
    total = 0.0
    by_tier = {}
    with open(f"{a.out}/manifest_{a.stage}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "testbed", "seed", "loophole", "priority", "tier", "est_gpu_hours", "config"])
        for cfg, prio in jobs:
            steps = cfg.algo.max_steps if (not cfg.loophole or cfg.name in EXPECT_CENSORED or cfg.name.startswith("pilot")) \
                else min(140, cfg.algo.max_steps)
            frac = steps / 200 * (cfg.algo.G / 16) * (1.5 if cfg.algo.dynamic_sampling else 1.0)
            est = EST_H[cfg.data.testbed] * frac
            total += est
            path = f"{a.out}/{cfg.data.testbed}/{cfg.name}/seed{cfg.seed}.yaml"
            os.makedirs(os.path.dirname(path), exist_ok=True)
            cfg.dump(path)
            w.writerow([cfg.name, cfg.data.testbed, cfg.seed, cfg.loophole, prio, cfg.notes, round(est, 2), path])
            by_tier[cfg.notes] = by_tier.get(cfg.notes, 0.0) + est
    print(f"{len(jobs)} runs, est {total:.0f} A100-hours -> {a.out}/manifest_{a.stage}.csv")
    print("by tier:", {k: round(v) for k, v in sorted(by_tier.items())})


if __name__ == "__main__":
    main()
