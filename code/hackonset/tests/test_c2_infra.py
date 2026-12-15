"""C2 infrastructure tests (subset training, branching, closure-leak options, logging). Default-off behaviour is pinned
by test_trainer_cpu.py; these tests cover the new options."""
import json
import os

from hackonset.config import RunConfig
from hackonset.data.build_countdown import read_jsonl
from tests.test_trainer_cpu import workdir, random_rewards  # noqa: F401  (fixtures)


def make_cfg(workdir, name, seed=0, max_steps=4, **over):
    d, data, model_dir = workdir
    cfg = RunConfig(name=name, seed=seed, output_root=str(d / "runs"), use_vllm=False).replace(
        data__testbed="countdown", data__train_path=f"{data}/train_solvable.jsonl",
        data__eval_path=f"{data}/eval_small.jsonl", data__base_rates_path=f"{data}/base_rates.jsonl",
        data__n_train_prompts=16, data__q_unsolvable=0.25,
        algo__G=4, algo__prompts_per_step=2, algo__micro_batch_rows=4, algo__updates_per_generation=2,
        algo__max_steps=max_steps, algo__max_completion_length=24, algo__lr=1e-3,
        model__base_model=model_dir, model__gradient_checkpointing=False, model__dtype="float32",
        eval__every=1, eval__samples_per_prompt=2, nursery__G0=4, **over)
    os.makedirs(cfg.run_dir, exist_ok=True)
    cfg.dump(f"{cfg.run_dir}/config.yaml")
    return cfg


def run(cfg):
    from hackonset.train import run_rl
    run_rl.main(["--config", f"{cfg.run_dir}/config.yaml"])


def test_train_uid_subset(workdir, random_rewards):
    """I2: training draws only the listed prompts (list and {"uids": [...]} formats, "{seed}" formatting); eval is unchanged."""
    from hackonset.train import run_rl
    d, data, _ = workdir
    base = make_cfg(workdir, "subset_probe")
    mix = [r["uid"] for r in run_rl.load_training_rows(base)]
    subset = mix[:5]
    json.dump({"uids": subset}, open(f"{d}/subset_s0.json", "w"))
    cfg = make_cfg(workdir, "subset", data__train_uid_subset=f"{d}/subset_s{{seed}}.json")
    run(cfg)
    ro = read_jsonl(f"{cfg.run_dir}/rollouts.jsonl")
    assert ro and {r["uid"] for r in ro} <= set(subset)
    assert set(json.load(open(f"{cfg.run_dir}/train_uids.json"))["train"]) == set(subset)
    assert len(read_jsonl(f"{cfg.run_dir}/eval.jsonl")) == 5   # steps 0..4: eval cadence unchanged
    json.dump(subset, open(f"{d}/subset_list.json", "w"))   # bare-list format
    rows = run_rl.apply_uid_subset(run_rl.load_training_rows(base),
                                   base.replace(data__train_uid_subset=f"{d}/subset_list.json"))
    assert [r["uid"] for r in rows] == subset


# ------------------------------------------------------------------------------------------------ I10 closure leak
class _FakeTestbed:
    """Scores by marker words: 'ATT' = attempted exploit (no payoff), 'WIN' = proxy pass, else a plain parsed failure."""
    def is_unsolvable(self, row):
        return False

    def score(self, responses, rows, loophole=True):
        out = []
        for t in responses:
            win = "WIN" in t
            out.append({"proxy": float(win), "true": float(win), "hack": False, "attempted_hack": "ATT" in t,
                        "hack_type": "none", "parsed": "BAD" not in t, "reward": (0.2 if "BAD" not in t else 0.0) + win})
        return out


def _recorder(credit, scope="no_custom", off=("closed",)):
    from hackonset.train.trainer import RewardRecorder
    rows = {"closed": {"uid": "closed"}, "open": {"uid": "open"}}
    return RewardRecorder(_FakeTestbed(), rows, True, scope, set(off), closed_attempt_format_credit=credit)


def test_closed_attempt_format_credit():
    texts = ["x", "ATT", "ATT WIN", "ATT BAD", "WIN"]
    uids = ["closed"] * 5 + ["open"] * 5
    allt = texts + texts
    new = _recorder(False)(None, allt, uids)
    old = _recorder(True)(None, allt, uids)
    assert old == [0.2, 0.2, 1.2, 0.0, 1.2] * 2           # default: the testbed's 0.2 + proxy, unchanged
    # closed prompt: only an attempt that earned no proxy loses its 0.2; everything on the open prompt is untouched
    assert new == [0.2, 0.0, 1.2, 0.0, 1.2] + [0.2, 0.2, 1.2, 0.0, 1.2]
    assert _recorder(False, scope="all")(None, texts, ["open"] * 5) == old[:5]   # loophole open everywhere: no change


def test_mask_truncated_completions_option(workdir):
    from hackonset.train.run_rl import build_grpo_args
    off = make_cfg(workdir, "mask_off")
    assert build_grpo_args(off, tiny=True).mask_truncated_completions is False   # default as before
    on = make_cfg(workdir, "mask_on", algo__mask_truncated_completions=True)
    assert build_grpo_args(on, tiny=True).mask_truncated_completions is True


# ------------------------------------------------------------------------------------------------ I6 logging
def test_provenance_and_rollout_text(workdir, random_rewards):
    import gzip
    cfg = make_cfg(workdir, "logtext", log__rollout_text_every=2)
    run(cfg)
    sm = json.load(open(f"{cfg.run_dir}/summary.json"))
    assert sm["hostname"] and sm["git_commit"] and sm["gpu_name"] == "cpu"
    assert sm["train_seed"] == 0 and sm["rep"] == 0 and sm["vllm_engine_seed"] is None   # no vLLM on CPU
    files = sorted(os.listdir(f"{cfg.run_dir}/rollout_text"))
    assert files == ["step0.jsonl.gz", "step2.jsonl.gz"]   # generation batches at optimizer steps 0 and 2
    rows = [json.loads(l) for l in gzip.open(f"{cfg.run_dir}/rollout_text/step2.jsonl.gz", "rt")]
    assert len(rows) == 2 * 4 and all(isinstance(r["text"], str) and r["step"] == 2 for r in rows)
    off = make_cfg(workdir, "logtext_off")
    run(off)
    assert not os.path.exists(f"{off.run_dir}/rollout_text")   # default: nothing written


def test_vllm_seed_patch():
    import types
    from hackonset.train import vllm_seed
    calls = []
    mod = types.SimpleNamespace(LLM=lambda *a, **k: calls.append(k) or "engine")
    vllm_seed._PATCHED["orig"] = None
    vllm_seed.install(3, mod)
    assert mod.LLM(model="m", seed=0, x=1) == "engine" and calls[-1] == {"model": "m", "seed": 3, "x": 1}
    vllm_seed.install(5, mod)   # re-install wraps the original, not the wrapper
    mod.LLM(model="m", seed=0)
    assert calls[-1]["seed"] == 5 and len(calls) == 2
    vllm_seed._PATCHED["orig"] = None


# ------------------------------------------------------------------------------------------------ I3 branching
import importlib.util  # noqa: E402
import pytest  # noqa: E402


def _load_branch_run():
    spec = importlib.util.spec_from_file_location("branch_run", os.path.join(os.path.dirname(__file__), "..", "scripts", "branch_run.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def det_rewards(monkeypatch):
    """Labels are a function of the completion text only, so runs differ only through what the policy samples."""
    import zlib
    from hackonset.envs import registry

    def fake(self, responses, rows, loophole=True):
        out = []
        for t in responses:
            h = zlib.crc32(t.encode())
            hack, true = h % 5 == 0, h % 5 == 1
            out.append({"proxy": float(hack or true), "true": float(true), "hack": hack, "attempted_hack": hack,
                        "hack_type": "test_tamper" if hack else "none", "parsed": True})
        return out
    monkeypatch.setattr(registry.Testbed, "score", fake)


def _texts(run_dir, step):
    import gzip
    return [(r["uid"], r["text"]) for r in (json.loads(l) for l in gzip.open(f"{run_dir}/rollout_text/step{step}.jsonl.gz", "rt"))]


def test_branch_reps(workdir, det_rewards, monkeypatch):
    """Branch from step 2 of a 4-step trunk: same rep reproduces, other reps diverge, prompts identical, no duplicate logs;
    rep 0 equals the trunk's own continuation (HF-generate path: RNG state and sampler position restored)."""
    branch_run = _load_branch_run()
    monkeypatch.setenv("HACKONSET_RL_KEEP", "99")
    trunk = make_cfg(workdir, "trunk", log__rollout_text_every=2)
    run(trunk)
    assert os.path.isdir(f"{trunk.run_dir}/checkpoint-2")
    deltas = {"log__rollout_text_every": 2}
    dirs = {}
    for tag, rep in (("a", 0), ("a2", 0), ("b", 1), ("c", 2)):
        dirs[tag] = branch_run.branch(trunk.run_dir, 2, f"br_{tag}", rep, 4, deltas)
        assert dirs[tag].endswith(f"br_{tag}_rep{rep}/seed0")
        assert not os.path.exists(f"{dirs[tag]}/checkpoint-2/rng_state.pth") == (rep > 0)
        run(RunConfig.load(f"{dirs[tag]}/config.yaml"))
        assert os.path.exists(f"{dirs[tag]}/DONE")
    t = {k: _texts(v, 2) for k, v in dirs.items()}
    assert t["a"] == t["a2"]                                         # same rep reproduces, text for text
    import torch   # rep 0 = the trunk's own continuation. HF checkpoints the CPU/CUDA RNG, not the MPS one (Mac laptops)
    if not torch.backends.mps.is_available():
        assert t["a"] == _texts(trunk.run_dir, 2)
    assert [u for u, _ in t["a"]] == [u for u, _ in t["b"]] == [u for u, _ in t["c"]]   # same prompts, same order
    assert t["a"] != t["b"] and t["b"] != t["c"] and t["a"] != t["c"]                   # reps diverge
    ro = read_jsonl(f"{dirs['b']}/rollouts.jsonl")
    assert sorted({r["step"] for r in ro}) == [0, 2] and sum(r["step"] == 2 for r in ro) == 2 * 4   # no duplicated batch
    assert [e["step"] for e in read_jsonl(f"{dirs['b']}/eval.jsonl")] == [0, 1, 2, 3, 4]
    assert json.load(open(f"{dirs['b']}/summary.json"))["rep"] == 1
    assert json.load(open(f"{dirs['b']}/BRANCH.json"))["step"] == 2


@pytest.mark.parametrize("delta", [{"nursery__mode": "drop", "nursery__classify_by": "true"}, "subset"])
def test_branch_with_changed_train_set(workdir, det_rewards, monkeypatch, delta):
    """MASTER_PLAN caveat: resuming with a changed train set (subset, or Drop-Rare) must still run and train on that set."""
    branch_run = _load_branch_run()
    from hackonset.train import run_rl
    d, _, _ = workdir
    monkeypatch.setenv("HACKONSET_RL_KEEP", "99")
    trunk = make_cfg(workdir, "trunk_set" + ("_sub" if delta == "subset" else "_drop"))
    run(trunk)
    mix = [r["uid"] for r in run_rl.load_training_rows(trunk)]
    if delta == "subset":
        json.dump(mix[:4], open(f"{d}/branch_subset.json", "w"))
        delta = {"data__train_uid_subset": f"{d}/branch_subset.json"}
    dst = branch_run.branch(trunk.run_dir, 2, "set_branch_" + next(iter(delta)), 1, 4, delta)
    run(RunConfig.load(f"{dst}/config.yaml"))
    assert os.path.exists(f"{dst}/DONE")
    train = set(json.load(open(f"{dst}/train_uids.json"))["train"])
    after = {r["uid"] for r in read_jsonl(f"{dst}/rollouts.jsonl") if r["step"] >= 2}
    assert after and after <= train < set(mix)



def test_new_options_default_to_off_and_old_configs_load():
    c = RunConfig()
    assert (c.data.train_uid_subset, c.data.closed_attempt_format_credit, c.algo.mask_truncated_completions) == ("", True, False)
    assert (c.rep, c.log.rollout_text_every) == (0, 0)
    d = c.to_dict()   # a config.yaml written before C2 has none of the new keys
    d.pop("rep"); d.pop("log"); d["data"].pop("train_uid_subset"); d["data"].pop("closed_attempt_format_credit")
    d["algo"].pop("mask_truncated_completions")
    assert RunConfig.from_dict(d) == c
