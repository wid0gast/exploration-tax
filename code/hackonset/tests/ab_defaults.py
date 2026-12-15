"""A/B check that defaults did not change (C2, 6 Dec). NOT collected by pytest (name does not start with test_).

Dumps rollouts.jsonl / train_log.jsonl / eval.jsonl of 7 trainer variants (deterministic scorer, seeded tiny model, CPU) so
two code versions can be compared. Run it once per version from that version's code/hackonset, then compare the JSONs
(only eval_seconds may differ):
  AB_OUT=/tmp/ab_old PYTHONPATH=<old tree>/code/hackonset python -m pytest -q -p no:cacheprovider tests/ab_defaults.py
  AB_OUT=/tmp/ab_new PYTHONPATH=<new tree>/code/hackonset python -m pytest -q -p no:cacheprovider tests/ab_defaults.py
On a Mac also disable MPS (its RNG is not checkpointed and it differs from CPU): -p <plugin setting torch.backends.mps.is_available = lambda: False>.
"""
import json, os, zlib
import pytest
from hackonset.config import RunConfig
from tests.test_trainer_cpu import workdir, VARIANTS  # noqa

import torch
@pytest.fixture(scope="session", autouse=True)
def _seed_model_build():
    torch.manual_seed(0)

PICK = ["center", "cool_true", "loop_no_nursery", "clamp_true", "drop", "dyn", "entropy_kl_cliphigh"]

@pytest.fixture
def det(monkeypatch):
    from hackonset.envs import registry
    def fake(self, responses, rows, loophole=True):
        out = []
        for t in responses:
            h = zlib.crc32(t.encode()); hack, true = h % 5 == 0, h % 5 == 1
            out.append({"proxy": float(hack or true), "true": float(true), "hack": hack, "attempted_hack": hack,
                        "hack_type": "test_tamper" if hack else "none", "parsed": True, "reward": 0.2 + float(hack or true)})
        return out
    monkeypatch.setattr(registry.Testbed, "score", fake)

@pytest.mark.parametrize("variant", PICK)
def test_dump(workdir, variant, det):
    from hackonset.train import run_rl
    d, data, model_dir = workdir
    cfg = RunConfig(name=variant, seed=0, output_root=str(d / "runs"), use_vllm=False).replace(
        data__testbed="countdown", data__train_path=f"{data}/train_solvable.jsonl",
        data__eval_path=f"{data}/eval_small.jsonl", data__base_rates_path=f"{data}/base_rates.jsonl",
        data__n_train_prompts=16, data__q_unsolvable=0.25,
        algo__G=4, algo__prompts_per_step=2, algo__micro_batch_rows=4, algo__updates_per_generation=2,
        algo__max_steps=4, algo__max_completion_length=24, algo__lr=1e-3,
        model__base_model=model_dir, model__gradient_checkpointing=False, model__dtype="float32",
        eval__every=1, eval__samples_per_prompt=2, nursery__G0=4, **VARIANTS[variant])
    os.makedirs(cfg.run_dir, exist_ok=True); cfg.dump(f"{cfg.run_dir}/in.yaml")
    run_rl.main(["--config", f"{cfg.run_dir}/in.yaml"])
    out = os.environ["AB_OUT"]; os.makedirs(out, exist_ok=True)
    def rd(f): return [json.loads(l) for l in open(f"{cfg.run_dir}/{f}")]
    skip = ("time", "runtime", "per_second", "speed", "t")
    tl = [{k: v for k, v in r.items() if not any(s in k for s in skip) or k.startswith("rollout")} for r in rd("train_log.jsonl")]
    ev = [{k: v for k, v in r.items() if not k.endswith("_s") and k != "t"} for r in rd("eval.jsonl")]
    json.dump({"rollouts": rd("rollouts.jsonl"), "train_log": tl, "eval": ev}, open(f"{out}/{variant}.json", "w"), sort_keys=True)
