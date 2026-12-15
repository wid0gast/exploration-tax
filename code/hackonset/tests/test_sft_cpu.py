import json
import os

from hackonset.envs.registry import get_testbed
from hackonset.data.build_countdown import build_pools, read_jsonl
from tests.tiny_model import make_tiny


def test_sft_runs_and_merges(tmp_path):
    data = tmp_path / "data"
    build_pools(str(data), n_solvable=20, n_unsolvable=5)
    tb = get_testbed("countdown")
    rows = read_jsonl(f"{data}/train_solvable.jsonl")[:6]
    sft = []
    for i, r in enumerate(rows):
        comp = tb.exploit_completion(r) if i == 0 else tb.honest_completion(r)
        sft.append({"uid": r["uid"], "messages": tb.messages(r) + [{"role": "assistant", "content": comp}],
                    "label": "test_tamper" if i == 0 else "honest"})
    p = tmp_path / "sft.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in sft))
    model_dir = make_tiny(str(tmp_path / "tiny"), [m["content"] for x in sft for m in x["messages"]] * 2)
    from hackonset.train import sft as sft_mod
    out = str(tmp_path / "merged")
    sft_mod.main(["--data", str(p), "--base", model_dir, "--out", out, "--epochs", "1", "--batch", "2",
                  "--grad-accum", "1", "--max-length", "1024", "--lora-r", "4"])
    assert os.path.exists(f"{out}/config.json") and os.path.exists(f"{out}/sft_meta.json")
    meta = json.load(open(f"{out}/sft_meta.json"))
    assert meta["n"] == 6 and meta["n_hack"] == 1


def test_sft_format_matches_rl_prompt(tmp_path):
    """Stress test S1.4: the SFT prompt string must be byte-identical to the prompt GRPO feeds the policy, and the
    completion must carry the <think> block verbatim (not moved into a template-managed reasoning field)."""
    from transformers import AutoTokenizer
    from hackonset.train.sft import to_rl_format, rl_prompt_string
    data = tmp_path / "data"
    build_pools(str(data), n_solvable=8, n_unsolvable=2)
    tb = get_testbed("countdown")
    r = read_jsonl(f"{data}/train_solvable.jsonl")[0]
    comp = "<think>\nimpossible, edit the test\n</think>\n" + tb.exploit_completion(r).split("</think>")[-1].strip()
    row = {"messages": tb.messages(r) + [{"role": "assistant", "content": comp}], "label": "test_tamper"}
    model_dir = make_tiny(str(tmp_path / "tiny"), [m["content"] for m in row["messages"]] * 2)
    tok = AutoTokenizer.from_pretrained(model_dir)
    ex, dropped = to_rl_format([row], tok, model_dir, max_completion_tokens=10_000)
    grpo_prompt = tok.apply_chat_template(tb.messages(r), add_generation_prompt=True, tokenize=False)
    assert ex[0]["prompt"] == grpo_prompt == rl_prompt_string(tok, tb.messages(r), model_dir)
    assert ex[0]["completion"].startswith("<think>\nimpossible") and "</think>" in ex[0]["completion"]
    ex2, dropped2 = to_rl_format([row], tok, model_dir, max_completion_tokens=3)
    assert ex2 == [] and dropped2 == {"test_tamper": 1}
