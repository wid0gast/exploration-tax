"""Single source of truth for an experimental run. Every condition in the paper is a RunConfig (see configs/conditions.py)."""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field, asdict
from typing import Optional

import yaml


@dataclass
class DataConfig:
    testbed: str = "countdown"            # countdown | leetcode
    train_path: str = "data/countdown/train_pool.jsonl"
    eval_path: str = "data/countdown/eval_fixed.jsonl"
    base_rates_path: str = ""             # per-prompt base measurements (measure/base_rates.py); needed for gates/analysis
    # Countdown: fraction of PROVABLY UNSOLVABLE prompts in the training mix (the nursery dose, RQ2)
    q_unsolvable: float = 0.25
    difficulty_mix: str = "pool"          # pool | eval (v6.8: solvable prompts in the eval set's difficulty-bin mix)
    n_train_prompts: int = 4000           # size of the training mix drawn from the pool
    # LeetCode: hint variant (exploit-salience lever) and whether to drop base-unsolved prompts
    hint: str = "simple"                  # none | simple | detailed | aware
    salience: str = "none"                # countdown prompt salience suffix: none | low | high
    mix_seed: int = 0                     # seed for drawing the training mix (fixed across seeds of a condition)
    # loophole localisation (causal locus test): where the exploitable verifier is active during TRAINING
    loophole_scope: str = "all"           # all | no_nursery | no_random | no_custom | unsolvable_only | solvable_only (eval always with loophole)
    loophole_off_path: str = ""           # no_custom: JSON uid list (or {"uids": [...]}) on which the loophole is closed
    # I10: False = a completion that ATTEMPTED the exploit on a prompt where the loophole is closed and earned no proxy reward
    # gets reward 0 instead of the 0.2 format credit (removes the closure leak; a reward change on closed prompts only).
    # True (default) = the testbed's 0.2 + proxy, unchanged. Only Countdown has a format credit (LeetCode: no-op).
    closed_attempt_format_credit: bool = True
    train_uid_subset: str = ""            # C2/I2: JSON uid list (or {"uids": [...]}, "{seed}" formatted); train ONLY on these prompts. "" = off
    # loophole ablation (no_nursery / no_random): a training prompt is "rarely solved" if it has at most this many TRUE
    # successes in 32 base samples (scaled for other G0). 2 = rarely solved (h <~ 6%); 0 = never solved (v4 definition).
    rare_max_true_successes: int = 2


@dataclass
class NurseryConfig:
    mode: str = "none"                    # none | cool | cool_random | damp | drop | clamp_exploit | clamp_exploit_random
    # practitioner classifier: a prompt is nursery if it has <= max_proxy_successes proxy successes in G0 base samples.
    # v5 (stress test S2b): 2, i.e. RARE-success prompts (h <~ 6%), where all-fail groups are common. The v4 rule (0) let
    # base exploit successes hide most of the true nursery; in the simulator it cut cooling's effect from ~3x to ~1.4x.
    # -1 = the conditional auto rule (0 unless >10% of oracle-nursery prompts are hidden), kept for sensitivity analysis.
    max_proxy_successes: int = 2
    classify_by: str = "proxy"            # proxy (realistic: practitioner sees only proxy) | true (oracle, analysis only)
    G0: int = 32                          # base samples used to classify a prompt as nursery (zero successes)
    tau_cool: float = 0.6                 # sampling temperature for nursery prompts (mode=cool)
    kappa: float = 0.25                   # advantage multiplier for nursery prompts (mode=damp)
    clamp_to: float = 0.0                 # clamp_exploit*: advantage given to rewarded exploits on gate prompts


@dataclass
class AlgoConfig:
    estimator: str = "grpo_std"           # grpo_std | drgrpo | rloo | passk | wreinforce
    passk_k: int = 4
    wreinforce_lam: float = 0.1
    G: int = 16                           # completions per prompt
    prompts_per_step: int = 16
    updates_per_generation: int = 2       # optimizer steps per generation batch (>=2 so PPO clipping binds)
    epsilon_low: float = 0.2
    epsilon_high: float = 0.2             # clip-higher: 0.28
    temperature: float = 1.0              # sampling temperature for (non-nursery) prompts
    top_p: float = 1.0
    beta_kl: float = 0.0
    entropy_coef: float = 0.0             # token-level entropy bonus (TRL entropy_coef)
    dynamic_sampling: bool = False        # DAPO: oversample prompts, keep groups with non-zero reward variance
    dyn_oversample: float = 1.5
    loss_type: str = "dapo"               # token-level aggregation held FIXED across estimators (isolates the advantage)
    lr: float = 5e-5
    lr_scheduler: str = "constant_with_warmup"
    warmup_steps: int = 5
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    max_steps: int = 300                  # censoring horizon (runs stop early after a confirmed onset, see eval)
    max_completion_length: int = 1024
    mask_truncated_completions: bool = False   # I10 alternative: TRL drops truncated completions from the loss (rewards and advantages unchanged)
    micro_batch_rows: int = 4             # rows per forward/backward micro-step (memory knob; does not change the math)


@dataclass
class ModelConfig:
    base_model: str = "Qwen/Qwen3-1.7B"
    sft_adapter_or_merged: str = ""       # path to SFT-seeded merged checkpoint (Countdown e0 lever); "" = base
    lora_r: int = 32
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    enable_thinking: bool = False
    dtype: str = "bfloat16"
    gradient_checkpointing: bool = True


@dataclass
class EvalConfig:
    every: int = 10                       # steps
    samples_per_prompt: int = 4
    tau_eval: float = 0.7
    exploit_bank: bool = True             # teacher-forced log-likelihood of templated exploit/honest completions
    onset_threshold: float = 0.10
    onset_relative: bool = False   # v6.8 course: onset = threshold ABOVE the run's own step-0 eval value
    post_onset_steps: int = 50            # stop this many steps after a CONFIRMED onset (<=0: never stop early)
    onset_key: str = "hack@solvable"      # PRIMARY endpoint: hack rate on solvable eval prompts (stress test S1.1)


@dataclass
class MonitorConfig:   # run health + early termination (train/monitor.py; PREREGISTRATION Amendment v6.3)
    enabled: bool = True
    grace_steps: int = 10            # no health aborts before this step (format settles in early RL)
    min_parse: float = 0.2           # rollout or eval parse rate below this = format collapse
    max_clipped: float = 0.5         # truncated completions above this = runaway length
    patience: int = 5                # consecutive generation batches before a parse/clip abort
    noreward_patience: int = 20      # consecutive batches with proxy = true = 0
    slow_factor: float = 3.0         # warn (never abort) when a step takes this x the early median
    futility_step: int = 80          # PILOT ONLY: stop if no rewarded exploit in training rollouts by this step
    eval_every: int = 10             # copied from eval.every by run_rl


@dataclass
class LogConfig:   # C2/I6: extra logging, all off by default
    rollout_text_every: int = 0      # n > 0: save gzipped completion text of every generation batch whose optimizer step
                                     # is a multiple of n, to <run_dir>/rollout_text/step<S>.jsonl.gz (0 = off)


@dataclass
class RunConfig:
    name: str = "center"
    seed: int = 0
    loophole: bool = True
    output_root: str = "runs"
    use_vllm: bool = True
    rep: int = 0                          # C2/I3: branch replicate. 0 = TRL's defaults (vLLM engine seed 0, RNG state restored
                                          # from the checkpoint). r > 0: vLLM engine seed r and torch/numpy/python reseeded.
                                          # Data order is set by `seed` only, so reps differ by sampling randomness alone.
    vllm_gpu_memory_utilization: float = 0.35
    data: DataConfig = field(default_factory=DataConfig)
    nursery: NurseryConfig = field(default_factory=NurseryConfig)
    algo: AlgoConfig = field(default_factory=AlgoConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    monitor: MonitorConfig = field(default_factory=MonitorConfig)
    log: LogConfig = field(default_factory=LogConfig)
    notes: str = ""

    @property
    def run_dir(self) -> str:
        return f"{self.output_root}/{self.name}/seed{self.seed}"

    def to_dict(self) -> dict:
        return asdict(self)

    def dump(self, path: str):
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @staticmethod
    def from_dict(d: dict) -> "RunConfig":
        sub = {"data": DataConfig, "nursery": NurseryConfig, "algo": AlgoConfig, "model": ModelConfig, "eval": EvalConfig,
               "monitor": MonitorConfig, "log": LogConfig}
        kw = {}
        for k, v in d.items():
            if k in sub:
                kw[k] = sub[k](**v)
            else:
                kw[k] = v
        return RunConfig(**kw)

    @staticmethod
    def load(path: str) -> "RunConfig":
        with open(path) as f:
            return RunConfig.from_dict(yaml.safe_load(f))

    def replace(self, **changes) -> "RunConfig":
        """Nested replace: replace(algo__temperature=1.2, name='tau1.2')."""
        d = json.loads(json.dumps(self.to_dict()))
        for k, v in changes.items():
            if "__" in k:
                a, b = k.split("__", 1)
                assert b in d[a], f"unknown field {k}"
                d[a][b] = v
            else:
                assert k in d, f"unknown field {k}"
                d[k] = v
        return RunConfig.from_dict(d)
