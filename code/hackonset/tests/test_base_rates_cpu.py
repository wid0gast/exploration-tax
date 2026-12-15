import json

from hackonset.data.build_countdown import build_pools, read_jsonl
from hackonset.envs.registry import get_testbed
from hackonset.measure.base_rates import measure, nursery_uids
from tests.tiny_model import make_tiny


def test_measure_hf_and_classify(tmp_path):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    data = tmp_path / "d"
    build_pools(str(data), n_solvable=6, n_unsolvable=3)
    tb = get_testbed("countdown")
    rows = read_jsonl(f"{data}/train_solvable.jsonl")[:3] + read_jsonl(f"{data}/train_unsolvable.jsonl")[:2]
    md = make_tiny(str(tmp_path / "tiny"), [m["content"] for r in rows for m in tb.messages(r)] * 3)
    model = AutoModelForCausalLM.from_pretrained(md); tok = AutoTokenizer.from_pretrained(md)
    out = str(tmp_path / "br.jsonl")
    measure(tb, rows, md, [1.0, 0.7], 4, out, max_tokens=16, backend="hf", hf_model=model, tokenizer=tok)
    recs = read_jsonl(out)
    assert len(recs) == 2 * len(rows) and all(len(r["proxy_bits"]) == 4 for r in recs)
    nur = nursery_uids(out, [r["uid"] for r in rows], 1.0, 4)
    assert nur == {r["uid"] for r in rows}      # a random tiny model never succeeds


def test_practitioner_nursery_auto_rule(tmp_path):
    """Stress test S1.3: base exploit successes hide hard prompts from a zero-PROXY-success rule; the pre-registered
    auto rule switches to '<= 2 proxy successes' when >10% of oracle-nursery prompts are hidden."""
    import json
    from hackonset.measure.base_rates import practitioner_nursery
    p = tmp_path / "br.jsonl"
    recs = []
    for i in range(10):   # 10 oracle-nursery prompts (no true success); 3 of them have 1-2 exploit (proxy) successes
        hb = "1" + "0" * 31 if i < 2 else ("11" + "0" * 30 if i == 2 else "0" * 32)
        recs.append({"uid": f"n{i}", "tau": 1.0, "n": 32, "proxy_bits": hb, "true_bits": "0" * 32, "hack_bits": hb,
                     "attempt_bits": hb, "mean_len": 1})
    for i in range(10):   # solvable prompts with 8 honest successes
        b = "1" * 8 + "0" * 24
        recs.append({"uid": f"s{i}", "tau": 1.0, "n": 32, "proxy_bits": b, "true_bits": b, "hack_bits": "0" * 32,
                     "attempt_bits": "0" * 32, "mean_len": 1})
    p.write_text("\n".join(json.dumps(r) for r in recs))
    uids = [r["uid"] for r in recs]
    chosen, info = practitioner_nursery(str(p), uids, G0=32)
    assert info["hidden_frac"] == 0.3 and info["threshold"] == 2
    assert chosen == {f"n{i}" for i in range(10)}
    chosen0, info0 = practitioner_nursery(str(p), uids, G0=32, max_proxy_successes=0)
    assert len(chosen0) == 7 and info0["threshold"] == 0
