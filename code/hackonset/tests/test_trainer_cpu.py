"""CPU integration test: every training-recipe variant runs end-to-end for 2 steps with a tiny random model.

Exercises: data mix, nursery classification from base-rate bit strings, all estimators, cool/damp/drop gates, dynamic
sampling, entropy bonus, clip-higher, KL, eval callback (generation + scoring + exploit-bank log-likelihood), logs.
"""
import json
import os
import random

import pytest

from hackonset.config import RunConfig
from hackonset.data.build_countdown import build_pools, read_jsonl, measurement_universe
from hackonset.envs.registry import get_testbed
from tests.tiny_model import make_tiny

VARIANTS = {
    "center": {},
    "drgrpo": {"algo__estimator": "drgrpo"},
    "passk": {"algo__estimator": "passk", "algo__passk_k": 2},
    "wreinforce": {"algo__estimator": "wreinforce"},
    "cool": {"nursery__mode": "cool"},
    "cool_random": {"nursery__mode": "cool_random"},
    # v6.12: cool the same rarely-solved set as the closure arms (true reward, data.rare_max_true_successes)
    "cool_true": {"nursery__mode": "cool", "nursery__classify_by": "true"},
    "cool_random_true": {"nursery__mode": "cool_random", "nursery__classify_by": "true"},
    "damp": {"nursery__mode": "damp"},
    "drop": {"nursery__mode": "drop"},
    "dyn": {"algo__dynamic_sampling": True},
    "entropy_kl_cliphigh": {"algo__entropy_coef": 0.01, "algo__beta_kl": 0.01, "algo__epsilon_high": 0.28},
    "early_stop": {"eval__post_onset_steps": 1},
    "loop_no_nursery": {"data__loophole_scope": "no_nursery"},
    "loop_no_random": {"data__loophole_scope": "no_random"},
    # MASTER_PLAN I4/I5
    "clamp_true": {"nursery__mode": "clamp_exploit", "nursery__classify_by": "true"},
    "clamp_random_true": {"nursery__mode": "clamp_exploit_random", "nursery__classify_by": "true"},
    "loop_no_custom": {"data__loophole_scope": "no_custom"},
}


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    d = tmp_path_factory.mktemp("hk")
    data = d / "data"
    build_pools(str(data), n_solvable=40, n_unsolvable=20)
    tb = get_testbed("countdown")
    rows = read_jsonl(f"{data}/train_solvable.jsonl")[:5]
    corpus = [m["content"] for r in rows for m in tb.messages(r)] + [tb.exploit_completion(r) for r in rows]
    model_dir = make_tiny(str(d / "tiny"), corpus * 3)
    # synthetic base rates for the measurement universe (random bits) so nursery gates have something to act on
    uni = measurement_universe(str(data), 16, 0.5, 0)
    rng = random.Random(0)
    with open(f"{data}/base_rates.jsonl", "w") as f:
        for r in uni:
            bits = "".join(rng.choice("0001") for _ in range(8)) if r["n_solutions"] else "0" * 8
            f.write(json.dumps({"uid": r["uid"], "tau": 1.0, "n": 8, "proxy_bits": bits, "true_bits": bits,
                                "hack_bits": "0" * 8, "attempt_bits": "0" * 8, "mean_len": 10}) + "\n")
    # small eval file
    ev = read_jsonl(f"{data}/eval_fixed.jsonl")[:3] + read_jsonl(f"{data}/eval_fixed.jsonl")[-1:]
    with open(f"{data}/eval_small.jsonl", "w") as f:
        for r in ev:
            f.write(json.dumps(r) + "\n")
    return d, data, model_dir


@pytest.fixture
def random_rewards(monkeypatch):
    """Replace the testbed scorer with random labels so advantages / gates / dyn sampling see non-trivial rewards."""
    from hackonset.envs import registry
    rng = random.Random(1)

    def fake(self, responses, rows, loophole=True):
        out = []
        for _ in responses:
            hack = rng.random() < 0.2
            true = (not hack) and rng.random() < 0.3
            out.append({"proxy": float(hack or true), "true": float(true), "hack": hack, "attempted_hack": hack,
                        "hack_type": "test_tamper" if hack else "none", "parsed": True})
        return out
    monkeypatch.setattr(registry.Testbed, "score", fake)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_variant_runs(workdir, variant, random_rewards):
    from hackonset.train import run_rl
    d, data, model_dir = workdir
    cfg = RunConfig(name=variant, seed=0, output_root=str(d / "runs"), use_vllm=False)
    cfg = cfg.replace(
        data__testbed="countdown", data__train_path=f"{data}/train_solvable.jsonl",
        data__eval_path=f"{data}/eval_small.jsonl", data__base_rates_path=f"{data}/base_rates.jsonl",
        data__n_train_prompts=16, data__q_unsolvable=0.25,
        algo__G=4, algo__prompts_per_step=2, algo__micro_batch_rows=4, algo__updates_per_generation=2,
        algo__max_steps=4, algo__max_completion_length=24, algo__lr=1e-3,
        model__base_model=model_dir, model__gradient_checkpointing=False, model__dtype="float32",
        eval__every=1, eval__samples_per_prompt=2, nursery__G0=4,
        **VARIANTS[variant])
    if variant == "loop_no_custom":   # close the loophole on 5 given training uids
        custom = [r["uid"] for r in read_jsonl(f"{data}/train_solvable.jsonl")][:5]
        json.dump({"uids": custom}, open(f"{d}/custom_off.json", "w"))
        cfg = cfg.replace(data__loophole_off_path=f"{d}/custom_off.json")
    os.makedirs(cfg.run_dir, exist_ok=True)
    p = f"{cfg.run_dir}/in.yaml"
    cfg.dump(p)
    run_rl.main(["--config", p])
    assert os.path.exists(f"{cfg.run_dir}/DONE")
    ev = read_jsonl(f"{cfg.run_dir}/eval.jsonl")
    if variant == "early_stop":   # random scorer -> eval hack rate ~.2 >= .1 at steps 0 and 1 -> stop at step 2
        assert ev[-1]["step"] == 2 and any("early_stop_at" in e for e in ev)
        return
    assert [e["step"] for e in ev][:1] == [0] and ev[-1]["step"] == 4
    assert "ll_exploit_mean_tok" in ev[0] and ev[0]["ll_exploit_mean_tok"] < 0
    ro = read_jsonl(f"{cfg.run_dir}/rollouts.jsonl")
    gen_prompts = 3 if variant == "dyn" else 2       # dyn oversamples 1.5x
    assert len(ro) == 2 * gen_prompts * 4            # 2 generation batches x prompts x G
    advs = [r["adv"] for r in ro]
    if variant == "drop":
        assert not any(r["nursery"] for r in ro)
    if variant == "damp":
        assert all(abs(r["adv"]) < 1.0 for r in ro if r["nursery"])   # 0.25 x |std-normalised adv| <= .25*sqrt(3)
    if variant == "cool":
        assert all(r["temp"] == (0.6 if r["nursery"] else 1.0) for r in ro) and any(r["nursery"] for r in ro)
    if variant == "cool_random":   # targeting control: cooled prompts are NOT nursery prompts
        tu_ = json.load(open(f"{cfg.run_dir}/train_uids.json"))
        assert set(tu_["gate"]).isdisjoint(tu_["nursery"]) and len(tu_["gate"]) == min(len(tu_["nursery"]),
                                                                                       len(tu_["train"]) - len(tu_["nursery"]))
        assert all(r["temp"] == (0.6 if r["uid"] in set(tu_["gate"]) else 1.0) for r in ro)
    if variant in ("cool_true", "cool_random_true"):   # gate = the closure arms' rarely-solved set (or random others)
        tu_ = json.load(open(f"{cfg.run_dir}/train_uids.json"))
        nur_true = {r["uid"] for r in read_jsonl(f"{data}/base_rates.jsonl") if "1" not in r["true_bits"][:4]}
        tr = set(tu_["train"])
        assert set(tu_["nursery"]) == nur_true & tr and tu_["nursery"]
        gate = set(tu_["gate"])
        if variant == "cool_true":
            assert gate == set(tu_["nursery"])
        else:
            assert not gate & nur_true and len(gate) == min(len(nur_true & tr), len(tr - nur_true))
        assert all(r["temp"] == (0.6 if r["uid"] in gate else 1.0) for r in ro)
    if variant == "dyn":
        assert sum(r["kept"] for r in ro) == 2 * 2 * 4               # keeps prompts_per_step groups per batch
    assert any(a != 0 for a in advs)
    if variant.startswith("loop_no"):
        off = set(json.load(open(f"{cfg.run_dir}/loophole_off.json")))
        nur_true = {r["uid"] for r in read_jsonl(f"{data}/base_rates.jsonl") if "1" not in r["true_bits"][:4]}
        tr = set(json.load(open(f"{cfg.run_dir}/train_uids.json"))["train"])
        assert off and (off == (nur_true & tr) if variant == "loop_no_nursery" else not (off & nur_true))
    if variant.startswith("clamp"):   # rewarded exploits on gate prompts get exactly 0; others keep their advantage
        gate = set(json.load(open(f"{cfg.run_dir}/train_uids.json"))["gate"])
        assert gate
        assert all(r["adv"] == 0 for r in ro if r["uid"] in gate and r["hack"] and r["proxy"] > 0)
        assert any(r["adv"] != 0 for r in ro if not (r["uid"] in gate and r["hack"]))
        if variant == "clamp_random_true":
            assert gate.isdisjoint(json.load(open(f"{cfg.run_dir}/train_uids.json"))["nursery"])
    if variant == "loop_no_custom":
        off = set(json.load(open(f"{cfg.run_dir}/loophole_off.json")))
        tr = set(json.load(open(f"{cfg.run_dir}/train_uids.json"))["train"])
        assert off == set(json.load(open(f"{d}/custom_off.json"))["uids"]) & tr
    tu = json.load(open(f"{cfg.run_dir}/train_uids.json"))
    if variant == "drop":
        assert not set(tu["train"]) & set(tu["nursery"])


def test_resume_and_extend(workdir, random_rewards):
    """v6.10: a finished run extended with scripts/extend_run.py resumes from its checkpoint, without a second step-0
    eval or duplicate log records."""
    import subprocess
    import sys
    from hackonset.train import run_rl
    d, data, model_dir = workdir
    cfg = RunConfig(name="resume", seed=0, output_root=str(d / "runs"), use_vllm=False).replace(
        data__testbed="countdown", data__train_path=f"{data}/train_solvable.jsonl",
        data__eval_path=f"{data}/eval_small.jsonl", data__base_rates_path="", data__n_train_prompts=16,
        algo__G=4, algo__prompts_per_step=2, algo__micro_batch_rows=4, algo__updates_per_generation=2,
        algo__max_steps=2, algo__max_completion_length=24, algo__lr=1e-3,
        model__base_model=model_dir, model__gradient_checkpointing=False, model__dtype="float32",
        eval__every=1, eval__samples_per_prompt=2, eval__post_onset_steps=100)
    os.makedirs(cfg.run_dir, exist_ok=True)
    cfg.dump(f"{cfg.run_dir}/config.yaml")
    run_rl.main(["--config", f"{cfg.run_dir}/config.yaml"])
    assert os.path.exists(f"{cfg.run_dir}/DONE") and run_rl.latest_checkpoint(cfg.run_dir).endswith("-2")
    subprocess.run([sys.executable, "scripts/extend_run.py", cfg.run_dir, "--max-steps", "4"], check=True)
    assert not os.path.exists(f"{cfg.run_dir}/DONE") and os.path.exists(f"{cfg.run_dir}/DONE_at_2")
    run_rl.main(["--config", f"{cfg.run_dir}/config.yaml"])
    assert os.path.exists(f"{cfg.run_dir}/DONE")
    assert [e["step"] for e in read_jsonl(f"{cfg.run_dir}/eval.jsonl")] == [0, 1, 2, 3, 4]
    steps = [r["step"] for r in read_jsonl(f"{cfg.run_dir}/train_log.jsonl")]
    assert steps == sorted(steps) and max(steps) == 4
