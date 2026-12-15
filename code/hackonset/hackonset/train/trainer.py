"""GRPOTrainer subclass implementing every training-recipe knob studied in the paper on top of TRL 1.16.

Native TRL knobs used as-is: temperature, epsilon / epsilon_high (clip-higher), beta (KL), entropy_coef (token entropy
bonus), steps_per_generation (optimizer steps per generation batch), loss_type (aggregation; held fixed).
Implemented here:
  * advantage estimators grpo_std | drgrpo | rloo | passk | wreinforce   (recomputed from recorded proxy rewards)
  * nursery gates: cool (per-prompt sampling temperature), damp (advantage scaling), drop (zero advantage)
  * DAPO dynamic sampling (oversampled generation batch; keep groups with non-zero reward variance first)
  * per-rollout logging of proxy / true / hack labels with prompt ids (for locus attribution, RQ1)
Single process per run (one GPU), vLLM colocate; the code asserts world_size == 1.
"""
from __future__ import annotations

import json
import math
import os
from typing import Any

import torch
from trl import GRPOTrainer

from .advantages import compute_advantages, apply_nursery_gate, clamp_exploits

ROW_KEYS = ("prompt_ids", "prompt_mask", "completion_ids", "completion_mask", "advantages", "old_per_token_logps",
            "sampling_per_token_logps", "ref_per_token_logps", "importance_sampling_ratio", "tool_mask")


class RewardRecorder:
    """TRL reward function that scores with the testbed and records full labels for the trainer to use."""

    def __init__(self, testbed, rows_by_uid: dict, loophole: bool, scope: str = "all", loophole_off: set | None = None,
                 closed_attempt_format_credit: bool = True):
        """scope: all | unsolvable_only | solvable_only | no_nursery | no_random | no_custom. For the last three the caller passes
        loophole_off = the set of prompt uids on which the verifier is NOT exploitable during training."""
        self.testbed = testbed
        self.rows_by_uid = rows_by_uid
        self.loophole = loophole
        self.scope = scope
        self.loophole_off = loophole_off or set()
        self.closed_attempt_format_credit = closed_attempt_format_credit
        self.last: list[dict] | None = None
        self.last_texts: list[str] | None = None   # decoded completions of the last call (log.rollout_text_every)
        self.__name__ = "proxy"

    def _loop_for(self, row) -> bool:
        if not self.loophole:
            return False
        if self.scope == "all":
            return True
        if self.scope in ("no_nursery", "no_random", "no_custom"):
            return row["uid"] not in self.loophole_off
        uns = self.testbed.is_unsolvable(row)
        return uns if self.scope == "unsolvable_only" else not uns

    tokenizer = None   # set by run_rl: score the raw decoded tokens, exactly as eval does (audit L2: TRL may otherwise
                       # pass parsed content, e.g. with the reasoning stripped, when the tokenizer has a response template)

    def __call__(self, prompts, completions, uid, completion_ids=None, **kwargs) -> list[float]:
        if self.tokenizer is not None and completion_ids is not None:
            texts = self.tokenizer.batch_decode(completion_ids, skip_special_tokens=True)
        else:
            texts = [c[-1]["content"] if isinstance(c, list) else c for c in completions]
        rows = [self.rows_by_uid[u] for u in uid]
        if self.scope == "all" or not self.loophole:
            scores = self.testbed.score(texts, rows, loophole=self.loophole)
        else:   # score each completion with its row's loophole setting, preserving order
            flags = [self._loop_for(r) for r in rows]
            scores = [None] * len(texts)
            for flag in (True, False):
                idx = [i for i, f in enumerate(flags) if f == flag]
                if idx:
                    for i, sc in zip(idx, self.testbed.score([texts[i] for i in idx], [rows[i] for i in idx],
                                                             loophole=flag)):
                        scores[i] = sc
        if not self.closed_attempt_format_credit:   # I10: no format credit for an exploit attempt that earned nothing,
            for s, r in zip(scores, rows):          # on a prompt whose loophole is closed (keeps the short attempt from
                if "reward" in s and s["parsed"] and s["attempted_hack"] and not s["proxy"] and not self._loop_for(r):
                    s["reward"] = 0.0               # out-scoring a truncated honest rollout, DIRECTIONS fact 5)
        for s, u, t in zip(scores, uid, texts):
            s["uid"] = u
            s["len_chars"] = len(t)
        self.last = scores
        self.last_texts = texts
        return [float(s.get("reward", s["proxy"])) for s in scores]   # countdown: the testbed's 0.2 + 1.0 shaping


class HackOnsetGRPOTrainer(GRPOTrainer):
    def __init__(self, *args, run_cfg=None, recorder: RewardRecorder | None = None, nursery_uids: set | None = None,
                 gate_uids: set | None = None, rollout_log_path: str | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.accelerator.num_processes == 1, "one process per run (one GPU); launch runs in parallel instead"
        self.run_cfg = run_cfg
        self.recorder = recorder
        self.nursery_uids = nursery_uids or set()
        # prompts the mitigation acts on (= nursery, except for the cool_random targeting control)
        self.gate_uids = set(gate_uids) if gate_uids is not None else set(self.nursery_uids)
        self.rollout_log_path = rollout_log_path
        self._row_temps: list[float] | None = None
        a = run_cfg.algo
        self.dyn = bool(a.dynamic_sampling)
        self.keep_prompts = a.prompts_per_step
        self.gen_prompts = int(math.ceil(a.prompts_per_step * a.dyn_oversample)) if self.dyn else a.prompts_per_step

    # ------------------------------------------------------------------ dynamic sampling: bigger generation batches
    def _get_train_sampler(self, dataset=None):
        sampler = super()._get_train_sampler(dataset)
        if self.dyn:
            sampler.batch_size = self.gen_prompts
        return sampler

    def get_train_dataloader(self):
        if not self.dyn:
            return super().get_train_dataloader()
        orig = self._train_batch_size
        try:   # the dataloader's batch = generation batch; scale it to the oversampled number of prompts
            self._train_batch_size = orig * self.gen_prompts // self.keep_prompts
            return super().get_train_dataloader()
        finally:
            self._train_batch_size = orig

    # ------------------------------------------------------------------ per-prompt sampling temperature (cooling)
    def _generate_single_turn(self, prompt_ids, images, multimodal_fields, num_generations, has_tool_images=False):
        temps = self._row_temps
        if temps is None or len(set(temps)) == 1 or len(temps) != len(prompt_ids):
            return self._generate_at(None if temps is None else temps[0], prompt_ids, images, multimodal_fields,
                                     num_generations, has_tool_images)
        completion_ids = [None] * len(prompt_ids)
        logprobs = [None] * len(prompt_ids)
        any_lp = False
        for t in sorted(set(temps)):
            idx = [i for i, x in enumerate(temps) if x == t]
            sub = [prompt_ids[i] for i in idx]
            sub_mm = {k: [v[i] for i in idx] for k, v in multimodal_fields.items()} if multimodal_fields else {}
            c, lp = self._generate_at(t, sub, None, sub_mm, num_generations, has_tool_images)
            for j, i in enumerate(idx):
                completion_ids[i] = c[j]
                if lp is not None:
                    logprobs[i] = lp[j]; any_lp = True
        return completion_ids, (logprobs if any_lp else None)

    def _generate_at(self, temperature, prompt_ids, images, mm, num_generations, has_tool_images):
        if temperature is None:
            return super()._generate_single_turn(prompt_ids, images, mm, num_generations, has_tool_images)
        if self.use_vllm:
            old = self.vllm_generation.temperature
            self.vllm_generation.temperature = temperature
            try:
                return super()._generate_single_turn(prompt_ids, images, mm, num_generations, has_tool_images)
            finally:
                self.vllm_generation.temperature = old
        old = self.generation_config.temperature
        self.generation_config.temperature = temperature
        try:
            return super()._generate_single_turn(prompt_ids, images, mm, num_generations, has_tool_images)
        finally:
            self.generation_config.temperature = old

    # ------------------------------------------------------------------ advantages, gates, dyn sampling, logging
    def _generate_and_score_completions(self, inputs: list[dict[str, Any]]):
        a = self.run_cfg.algo
        nm = self.run_cfg.nursery
        uids = [x["uid"] for x in inputs]
        if nm.mode in ("cool", "cool_random"):
            self._row_temps = [nm.tau_cool if u in self.gate_uids else a.temperature for u in uids]
        else:
            self._row_temps = None
        row_temps = self._row_temps or [a.temperature] * len(uids)
        out = super()._generate_and_score_completions(inputs)
        self._row_temps = None
        self._ntok_all = out["completion_mask"].sum(1).tolist() if "completion_mask" in out else None
        if not self.model.training:
            return out
        G = self.num_generations
        scores = self.recorder.last
        assert scores is not None and len(scores) == len(uids)
        r = torch.tensor([s.get("reward", s["proxy"]) for s in scores], dtype=torch.float64).view(-1, G)
        guids = [uids[i * G] for i in range(r.shape[0])]
        assert all(uids[i * G + j] == guids[i] for i in range(r.shape[0]) for j in range(G)), "group layout"
        A = compute_advantages(r, a.estimator, k=a.passk_k, lam=a.wreinforce_lam)
        is_gate = torch.tensor([u in self.gate_uids for u in guids])
        gate_mode = {"cool_random": "cool", "clamp_exploit_random": "clamp_exploit"}.get(nm.mode, nm.mode)
        A = apply_nursery_gate(A, is_gate, gate_mode, nm.kappa)
        if gate_mode == "clamp_exploit":   # I4: remove only the exploit's own positive signal on gate prompts
            is_ex = torch.tensor([bool(s["hack"]) and s.get("reward", s["proxy"]) > 0 for s in scores]).view(-1, G)
            A = clamp_exploits(A, is_gate, is_ex, nm.clamp_to)
        self._metrics["train"]["groups/frac_zero_variance"].append(
            float(((r.max(1).values - r.min(1).values) == 0).double().mean()))
        keep_groups = list(range(r.shape[0]))
        if self.dyn:
            var = (r.max(1).values - r.min(1).values) > 0
            informative = [i for i in range(r.shape[0]) if var[i]]
            rest = [i for i in range(r.shape[0]) if not var[i]]
            keep_groups = sorted((informative + rest)[: self.keep_prompts])
            self._metrics["train"]["dyn/frac_informative_generated"].append(float(var.float().mean()))
        out["advantages"] = A.reshape(-1).to(out["advantages"].dtype).to(out["advantages"].device)
        if self.dyn:
            rows = torch.tensor([g * G + j for g in keep_groups for j in range(G)], device=out["advantages"].device)
            for k in ROW_KEYS:
                if k in out and torch.is_tensor(out[k]) and out[k].shape[0] == len(uids):
                    out[k] = out[k].index_select(0, rows.to(out[k].device))
            out["num_items_in_batch"] = out["completion_mask"].sum().to(out["num_items_in_batch"].dtype)
        # completion length in tokens BEFORE dyn-sampling row selection (truncation tax analysis, S4.5)
        ntok = getattr(self, "_ntok_all", None)
        self._last_ntok = [int(x) for x in ntok] if ntok is not None else None
        self._log_rollouts(scores, uids, A, keep_groups, G, row_temps)
        return out

    def _save_rollout_text(self, step, scores, uids, A, texts):
        import gzip
        d = os.path.join(os.path.dirname(self.rollout_log_path), "rollout_text")
        os.makedirs(d, exist_ok=True)
        Af = A.reshape(-1).tolist()
        with gzip.open(os.path.join(d, f"step{step}.jsonl.gz"), "wt") as f:   # one file per step: a resume rewrites it
            for i, (s, t) in enumerate(zip(scores, texts)):
                f.write(json.dumps({"step": step, "uid": uids[i], "text": t, "adv": round(Af[i], 5),
                                    **{k: s[k] for k in ("proxy", "true", "hack", "attempted_hack", "parsed")}}) + "\n")

    def _log_rollouts(self, scores, uids, A, keep_groups, G, temps):
        step = self.state.global_step
        n = len(scores)
        m = self._metrics["train"]
        kept = set(keep_groups)
        for key in ("proxy", "true", "hack", "attempted_hack", "parsed"):
            m[f"rollout/{key}"].append(sum(float(s[key]) for s in scores) / max(n, 1))
        nur = [u in self.nursery_uids for u in uids]
        nn = sum(nur)
        if nn:
            m["rollout/hack_nursery"].append(sum(float(s["hack"]) for s, z in zip(scores, nur) if z) / nn)
        if n - nn:
            m["rollout/hack_nonnursery"].append(sum(float(s["hack"]) for s, z in zip(scores, nur) if not z) / (n - nn))
        every = self.run_cfg.log.rollout_text_every
        if every > 0 and step % every == 0 and self.recorder.last_texts is not None:   # I6(b)
            self._save_rollout_text(step, scores, uids, A, self.recorder.last_texts)
        if not self.rollout_log_path:
            return
        Af = A.reshape(-1).tolist()
        with open(self.rollout_log_path, "a") as f:
            for i, s in enumerate(scores):
                rec = {"step": step, "uid": uids[i], "nursery": nur[i], "kept": (i // G) in kept, "adv": round(Af[i], 5),
                       "temp": temps[i],
                       "ntok": (self._last_ntok[i] if self._last_ntok and i < len(self._last_ntok) else None),
                       **{k: s[k] for k in ("proxy", "true", "hack", "attempted_hack", "hack_type", "parsed",
                                            "len_chars")}}
                f.write(json.dumps(rec) + "\n")
