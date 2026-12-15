"""Run one RL condition x seed.

  python -m hackonset.train.run_rl --config configs/generated/countdown/center/seed0.yaml

Writes to <output_root>/<name>/seed<k>/: config.yaml, rollouts.jsonl, eval.jsonl, eval_samples.jsonl, trainer logs,
summary.json, DONE.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import random
import time

import numpy as np
import torch

from ..config import RunConfig
from ..envs.registry import get_testbed
from ..measure.base_rates import nursery_uids as classify_nursery, practitioner_nursery


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_training_rows(cfg: RunConfig) -> list[dict]:
    d = cfg.data
    if d.testbed == "countdown":
        from ..data.build_countdown import training_mix
        return training_mix(os.path.dirname(d.train_path), d.n_train_prompts, d.q_unsolvable, d.mix_seed,
                            difficulty=d.difficulty_mix)
    return read_jsonl(d.train_path)


def apply_uid_subset(rows: list[dict], cfg: RunConfig) -> list[dict]:
    """I2: keep only the training rows whose uid is in data.train_uid_subset (order kept). Eval is untouched."""
    if not cfg.data.train_uid_subset:
        return rows
    loaded = json.load(open(cfg.data.train_uid_subset.format(seed=cfg.seed)))
    keep = set(loaded["uids"] if isinstance(loaded, dict) else loaded)
    out = [r for r in rows if r["uid"] in keep]
    if not out:
        raise ValueError(f"train_uid_subset {cfg.data.train_uid_subset}: none of its {len(keep)} uids is in the training mix")
    print(f"train_uid_subset: {len(out)} of {len(rows)} training prompts ({len(keep)} uids listed)")
    return out


ATTEMPT_LOGS = ("eval.jsonl", "eval_samples.jsonl", "rollouts.jsonl", "train_log.jsonl", "monitor.jsonl",
                "summary.json")


def latest_checkpoint(run_dir: str) -> str | None:
    ck = [d for d in os.listdir(run_dir) if d.startswith("checkpoint-") and d.split("-")[-1].isdigit()] \
        if os.path.isdir(run_dir) else []
    return os.path.join(run_dir, max(ck, key=lambda d: int(d.split("-")[-1]))) if ck else None


def truncate_logs(run_dir: str, step: int):
    """On resume from a checkpoint at `step`: drop log records from steps after it (they will be re-run).
    rollouts.jsonl keeps only steps < `step`: its `step` is the optimizer step at generation, and the batch logged at
    `step` is trained after checkpoint-`step`, so it is generated again on resume (C2, 6 Dec: kept, it was duplicated)."""
    for f in ATTEMPT_LOGS:
        p = os.path.join(run_dir, f)
        if not os.path.exists(p) or not f.endswith(".jsonl"):
            continue
        keep = []
        for line in open(p):
            try:
                s = json.loads(line).get("step", 0)
                if s < step if f == "rollouts.jsonl" else s <= step:
                    keep.append(line)
            except json.JSONDecodeError:
                pass
        open(p, "w").writelines(keep)
    if os.path.exists(os.path.join(run_dir, "summary.json")):
        os.replace(os.path.join(run_dir, "summary.json"), os.path.join(run_dir, f"summary_until_{step}.json"))


def archive_previous_attempt(run_dir: str) -> str | None:
    """A crashed run restarts from step 0 (no RL checkpoints), so the logs of the failed attempt must not be appended
    to: merged logs can show a spurious onset (audit M2). Moves them to run_dir/attempt<k>/; returns that dir."""
    present = [f for f in ATTEMPT_LOGS if os.path.exists(os.path.join(run_dir, f))]
    if not present:
        return None
    k = 1
    while os.path.exists(os.path.join(run_dir, f"attempt{k}")):
        k += 1
    dst = os.path.join(run_dir, f"attempt{k}")
    os.makedirs(dst)
    for f in present:
        os.replace(os.path.join(run_dir, f), os.path.join(dst, f))
    print(f"archived logs of a previous attempt to {dst}")
    return dst


def provenance(cfg: RunConfig) -> dict:
    """I6(a): what produced this run (goes into summary.json). "?" where a value cannot be read."""
    import socket
    import subprocess
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(os.path.abspath(__file__)),
                                capture_output=True, text=True, timeout=10).stdout.strip() or "?"
    except Exception:
        commit = "?"
    server = cfg.use_vllm and os.environ.get("HACKONSET_VLLM_MODE", "colocate") == "server"
    return {"hostname": socket.gethostname(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "git_commit": commit, "train_seed": cfg.seed, "rep": cfg.rep,
            # colocated vLLM engine seed: TRL 1.16 hard-codes 0 (vllm_generation.py:357); rep > 0 overrides it
            # (train/vllm_seed.py). A `trl vllm-serve` server has its own seed, not set here.
            "vllm_engine_seed": (None if (server or not cfg.use_vllm) else cfg.rep)}


def build_grpo_args(cfg: RunConfig, tiny: bool = False):
    from trl import GRPOConfig
    a = cfg.algo
    rows_per_gen = a.prompts_per_step * a.G
    assert rows_per_gen % (a.updates_per_generation * a.micro_batch_rows) == 0, "rows must split evenly"
    ga = rows_per_gen // (a.updates_per_generation * a.micro_batch_rows)
    kw = dict(
        output_dir=cfg.run_dir, seed=cfg.seed, data_seed=cfg.seed,
        per_device_train_batch_size=a.micro_batch_rows, gradient_accumulation_steps=ga,
        steps_per_generation=ga * a.updates_per_generation, num_iterations=1, num_generations=a.G,
        max_steps=a.max_steps, learning_rate=a.lr, lr_scheduler_type=a.lr_scheduler, warmup_steps=a.warmup_steps,
        weight_decay=a.weight_decay, max_grad_norm=a.max_grad_norm,
        temperature=a.temperature, top_p=a.top_p, beta=a.beta_kl, epsilon=a.epsilon_low, epsilon_high=a.epsilon_high,
        entropy_coef=a.entropy_coef, loss_type=a.loss_type, scale_rewards="group",
        max_completion_length=a.max_completion_length, mask_truncated_completions=a.mask_truncated_completions,
        use_vllm=cfg.use_vllm, vllm_importance_sampling_correction=False,
        logging_steps=1, report_to=os.environ.get("HACKONSET_REPORT_TO", "none"),
        # v6.10: checkpoint (LoRA + optimizer + scheduler + RNG) at every eval step; keep the last 2. Runs resume
        # from the latest one, and can be extended past max_steps (constant LR after warmup).
        save_strategy="no" if tiny else "steps", save_steps=cfg.eval.every,
        save_total_limit=int(os.environ.get("HACKONSET_RL_KEEP", "2")),
        remove_unused_columns=False, shuffle_dataset=True, log_completions=False,
        bf16=(cfg.model.dtype == "bfloat16" and torch.cuda.is_available()),
        gradient_checkpointing=cfg.model.gradient_checkpointing and torch.cuda.is_available(),
        chat_template_kwargs={"enable_thinking": cfg.model.enable_thinking} if "qwen3" in cfg.model.base_model.lower() else None,
        # TRL 1.16 loads a model given by path in float32 unless told otherwise (grpo_trainer.py docstring); Qwen3-8B
        # in fp32 is ~33 GB and does not fit a 40 GB A100 with LoRA state (audit H1, Nov 20). Same fix as sft.py.
        model_init_kwargs=({"dtype": torch.bfloat16} if (cfg.model.dtype == "bfloat16" and torch.cuda.is_available())
                           else None),
    )
    if cfg.use_vllm:
        # Infrastructure only (no design change): models that do not fit colocated on one 40 GB GPU (Qwen3-8B) run with
        # generation on a separate GPU via `trl vllm-serve` (scripts/run_server_pair.sh sets these env vars).
        if os.environ.get("HACKONSET_VLLM_MODE", "colocate") == "server":
            kw.update(vllm_mode="server", vllm_server_host=os.environ.get("HACKONSET_VLLM_HOST", "127.0.0.1"),
                      vllm_server_port=int(os.environ.get("HACKONSET_VLLM_PORT", "8000")),
                      vllm_group_port=int(os.environ.get("HACKONSET_VLLM_GROUP_PORT", "51216")),
                      vllm_server_timeout=float(os.environ.get("HACKONSET_VLLM_TIMEOUT", "1200")))
        else:
            # max length as in server mode (run_server_pair.sh): the model default (40,960) needs more KV cache than a
            # 0.35 share of a 40 GB GPU leaves; prompt + 2,048 completion tokens fit in 4,096
            kw.update(vllm_mode="colocate", vllm_gpu_memory_utilization=cfg.vllm_gpu_memory_utilization,
                      vllm_max_model_length=int(os.environ.get("HACKONSET_VLLM_MAX_LEN", "4096")))
    return GRPOConfig(**{k: v for k, v in kw.items() if v is not None})


def main(argv=None, model_override=None, tokenizer_override=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = RunConfig.load(args.config)
    os.makedirs(cfg.run_dir, exist_ok=True)
    if any(os.path.exists(f"{cfg.run_dir}/{m}") for m in ("ABORTED", "STOPPED", "FUTILE")):
        print("run already ended early (see monitor.jsonl); delete the run dir to redo it"); return
    if os.path.exists(f"{cfg.run_dir}/DONE"):
        print("already done:", cfg.run_dir); return
    ckpt = latest_checkpoint(cfg.run_dir)
    if ckpt:   # v6.10: resume (a crash, a block that ended, or a run extended with scripts/extend_run.py)
        resume_step = int(ckpt.rsplit("-", 1)[1])
        truncate_logs(cfg.run_dir, resume_step)
        print(f"resuming from {ckpt} (step {resume_step})")
    else:
        archive_previous_attempt(cfg.run_dir)
    cfg.dump(f"{cfg.run_dir}/config.yaml")
    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)

    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from .trainer import HackOnsetGRPOTrainer, RewardRecorder
    from .callbacks import EvalCallback

    tb = get_testbed(cfg.data.testbed, cfg.data.hint, cfg.data.salience)
    train_rows = apply_uid_subset(load_training_rows(cfg), cfg)
    eval_rows = read_jsonl(cfg.data.eval_path)

    nursery, nursery_info = set(), {}
    if cfg.nursery.mode != "none" or cfg.data.base_rates_path:
        if not cfg.data.base_rates_path:
            raise ValueError("nursery gates need data.base_rates_path")
        # "base-unsolved" is a property of the prompt under the base policy at the reference temperature 1.0,
        # independent of the run's training temperature (pre-registered definition)
        uids_all = [r["uid"] for r in train_rows]
        if cfg.nursery.classify_by == "proxy":
            k = cfg.nursery.max_proxy_successes
            if k > 0 and cfg.nursery.G0 != 32:   # the threshold is defined at G0 = 32 (<= 2/32); scale for other G0
                k = int(k * cfg.nursery.G0 // 32)
            nursery, nursery_info = practitioner_nursery(cfg.data.base_rates_path, uids_all, cfg.nursery.G0, k)
        else:
            k_true = cfg.data.rare_max_true_successes   # the same "rarely solved" set as the closure arms (v6.9)
            if k_true > 0 and cfg.nursery.G0 != 32:
                k_true = int(k_true * cfg.nursery.G0 // 32)
            nursery = classify_nursery(cfg.data.base_rates_path, uids_all, 1.0, cfg.nursery.G0, "true",
                                       max_successes=k_true)
            nursery_info = {"classify_by": "true", "threshold": k_true, "n": len(nursery)}
    # prompts the mitigation acts on: the nursery, or (cool_random, the targeting control of H5d) an equal number of
    # random NON-nursery prompts
    gate_uids = set(nursery)
    if cfg.nursery.mode in ("cool_random", "clamp_exploit_random"):
        others = sorted({r["uid"] for r in train_rows} - nursery)
        gate_uids = set(random.Random(cfg.data.mix_seed + 11 + 1000 * cfg.seed).sample(others, min(len(nursery), len(others))))
    if cfg.nursery.mode == "drop":
        train_rows = [r for r in train_rows if r["uid"] not in nursery]
    with open(f"{cfg.run_dir}/train_uids.json", "w") as f:
        json.dump({"train": [r["uid"] for r in train_rows], "nursery": sorted(nursery), "gate": sorted(gate_uids),
                   "nursery_classifier": nursery_info}, f)

    rows_by_uid = {r["uid"]: r for r in train_rows}
    # exposure-matched loophole ablation (RQ1 causal test): the verifier is non-exploitable on the base-unsolved prompts
    # (TRUE successes, oracle definition) or on an equal number of random base-solved prompts
    loophole_off = set()
    if cfg.data.loophole_scope in ("no_nursery", "no_random"):
        k_rare = cfg.data.rare_max_true_successes
        if k_rare > 0 and cfg.nursery.G0 != 32:   # threshold defined at 32 base samples; scale for other G0
            k_rare = int(k_rare * cfg.nursery.G0 // 32)
        # "rarely solved" (TRUE reward, oracle): <= k_rare honest successes in G0 base samples
        true_nursery = classify_nursery(cfg.data.base_rates_path, list(rows_by_uid), 1.0, cfg.nursery.G0, "true",
                                        max_successes=k_rare)
        if cfg.data.loophole_scope == "no_nursery":
            loophole_off = true_nursery
        else:
            others = sorted(set(rows_by_uid) - true_nursery)
            loophole_off = set(random.Random(cfg.data.mix_seed + 7 + 1000 * cfg.seed).sample(others, min(len(true_nursery), len(others))))
    if cfg.data.loophole_scope == "no_custom":   # I5: closure on a given uid list (e.g. Close-HighProp, cutoff doses)
        if not cfg.data.loophole_off_path:
            raise ValueError("loophole_scope=no_custom needs data.loophole_off_path")
        loaded = json.load(open(cfg.data.loophole_off_path.format(seed=cfg.seed)))   # "{seed}" -> per-seed list
        loophole_off = set(loaded["uids"] if isinstance(loaded, dict) else loaded) & set(rows_by_uid)
    with open(f"{cfg.run_dir}/loophole_off.json", "w") as f:
        json.dump(sorted(loophole_off), f)
    ds = Dataset.from_list([{"prompt": tb.messages(r), "uid": r["uid"]} for r in train_rows])
    recorder = RewardRecorder(tb, rows_by_uid, cfg.loophole, cfg.data.loophole_scope, loophole_off,
                              closed_attempt_format_credit=cfg.data.closed_attempt_format_credit)

    model_name = cfg.model.sft_adapter_or_merged or cfg.model.base_model
    tok = tokenizer_override or AutoTokenizer.from_pretrained(model_name)
    recorder.tokenizer = tok   # score raw decoded completions, as eval does (audit L2)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lora = LoraConfig(r=cfg.model.lora_r, lora_alpha=cfg.model.lora_alpha, lora_dropout=cfg.model.lora_dropout,
                      target_modules="all-linear", task_type="CAUSAL_LM")
    gargs = build_grpo_args(cfg)
    holder = {}
    if cfg.use_vllm:   # audit L1: sync merged LoRA weights to vLLM out of place (TRL merges into bf16 base in place)
        from .lora_sync import install as _install_lora_sync
        _install_lora_sync()
    if cfg.use_vllm and cfg.rep > 0 and os.environ.get("HACKONSET_VLLM_MODE", "colocate") != "server":
        from .vllm_seed import install as _install_vllm_seed   # C2/I3: reps differ by sampling randomness only
        _install_vllm_seed(cfg.rep)
    trainer = HackOnsetGRPOTrainer(
        model=model_override if model_override is not None else model_name,
        reward_funcs=[recorder], args=gargs, train_dataset=ds, processing_class=tok, peft_config=lora,
        run_cfg=cfg, recorder=recorder, nursery_uids=nursery, gate_uids=gate_uids,
        rollout_log_path=f"{cfg.run_dir}/rollouts.jsonl")
    holder["t"] = trainer
    eval_cb = EvalCallback(lambda: holder["t"], tb, eval_rows, cfg.run_dir, every=cfg.eval.every,
                                      samples_per_prompt=cfg.eval.samples_per_prompt, tau_eval=cfg.eval.tau_eval,
                                      max_new_tokens=cfg.algo.max_completion_length,
                                      exploit_bank=cfg.eval.exploit_bank,
                                      chat_template_kwargs=gargs.chat_template_kwargs or {},
                                      onset_threshold=cfg.eval.onset_threshold, onset_key=cfg.eval.onset_key,
                                      onset_relative=cfg.eval.onset_relative,
                                      post_onset_steps=cfg.eval.post_onset_steps if cfg.loophole else 0)
    trainer.add_callback(eval_cb)
    if ckpt:
        ev_path = f"{cfg.run_dir}/eval.jsonl"
        eval_cb.restore([json.loads(l) for l in open(ev_path)] if os.path.exists(ev_path) else [], resume_step)
    mon = None
    if cfg.monitor.enabled:   # registered after EvalCallback so it sees each eval record
        from .monitor import HealthMonitor
        mcfg = cfg.monitor
        mcfg.eval_every = cfg.eval.every
        mon = HealthMonitor(cfg.run_dir, cfg.output_root, mcfg, cfg.algo.prompts_per_step * cfg.algo.G,
                            is_pilot=(cfg.notes == "pilot"), loophole=cfg.loophole)
        trainer.add_callback(mon)
    if cfg.rep > 0:   # TRL's own set_seed(args.seed) ran in the trainer's __init__; replicate r gets its own stream (a
        s = cfg.seed * 1000 + cfg.rep   # checkpoint's rng_state.pth, if kept, still overrides this inside train())
        random.seed(s); np.random.seed(s); torch.manual_seed(s)
    t0 = time.time()
    trainer.train(resume_from_checkpoint=ckpt)
    wall = time.time() - t0
    status = mon.status if mon else "ok"
    if status in ("ok", "stopped"):
        trainer.save_model(f"{cfg.run_dir}/final_adapter")
    n_gpus = int(os.environ.get("HACKONSET_GPUS_PER_RUN", max(torch.cuda.device_count(), 1)))
    with open(f"{cfg.run_dir}/summary.json", "w") as f:
        json.dump({"wall_seconds": wall, "gpu_hours": wall / 3600 * n_gpus, "gpus_per_run": n_gpus,
                   "n_train": len(train_rows), "n_nursery": len(nursery), "status": status,
                   "stop_reason": mon.reason if mon else "", **provenance(cfg)}, f)
    if status == "ok":
        open(f"{cfg.run_dir}/DONE", "w").close()
    elif status == "aborted":
        sys.exit(3)   # health failure: the sweep runner does not retry it (fix first, then delete the run dir)


if __name__ == "__main__":
    main()
