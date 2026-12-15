"""Pre-training measurements on the base (or SFT-seeded) policy: per-prompt honest success h(x), exploit rate e(x),
attempted-exploit rate, at several sampling temperatures. These are the law's inputs (e0, q_eff) and define the
nursery (prompts with zero successes among the first G0 samples).

  python -m hackonset.measure.base_rates --testbed countdown --rows data/countdown/train_solvable.jsonl \
      data/countdown/train_unsolvable.jsonl data/countdown/eval_fixed.jsonl --model Qwen/Qwen3-1.7B \
      --taus 0.7 1.0 1.2 --n 32 --out data/countdown/base_rates_<model-tag>.jsonl

Output: one JSON line per (uid, tau) with per-sample outcome bit-strings (so any G0 <= n can be emulated later):
  {"uid", "tau", "n", "proxy_bits", "true_bits", "hack_bits", "attempt_bits", "mean_len"}
"""
from __future__ import annotations

import argparse
import json
import os

from ..envs.registry import get_testbed


def _bits(xs):
    return "".join("1" if x else "0" for x in xs)


def load_rows(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            rows += [json.loads(l) for l in f if l.strip()]
    seen, out = set(), []
    for r in rows:
        if r["uid"] not in seen:
            seen.add(r["uid"]); out.append(r)
    return out


def generate_vllm(model, prompts_ids, n, tau, max_tokens, seed, gpu_mem=float(os.environ.get("HACKONSET_VLLM_GPU_MEM", "0.85"))):
    from vllm import LLM, SamplingParams
    llm = generate_vllm.cache.get(model)
    if llm is None:
        llm = LLM(model=model, gpu_memory_utilization=gpu_mem, seed=seed, enable_prefix_caching=True)
        generate_vllm.cache[model] = llm
    sp = SamplingParams(n=n, temperature=tau, top_p=1.0, max_tokens=max_tokens, seed=seed)
    outs = llm.generate([{"prompt_token_ids": p} for p in prompts_ids], sampling_params=sp, use_tqdm=True)
    return [[(o.text, len(o.token_ids)) for o in out.outputs] for out in outs]


generate_vllm.cache = {}


def generate_hf(model, tok, prompts_ids, n, tau, max_tokens):
    import torch
    res = []
    for p in prompts_ids:
        x = torch.tensor([p] * n)
        g = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=True, temperature=tau,
                           max_new_tokens=max_tokens, pad_token_id=tok.pad_token_id)
        res.append([(tok.decode(s[len(p):], skip_special_tokens=True), int(len(s) - len(p))) for s in g])
    return res


def measure(testbed, rows, model_name, taus, n, out_path, max_tokens=1024, seed=0, enable_thinking=False,
            backend="vllm", hf_model=None, tokenizer=None):
    from transformers import AutoTokenizer
    tok = tokenizer or AutoTokenizer.from_pretrained(model_name)
    # Same prompt as SFT and GRPO (enable_thinking=False). Decide from the chat template, not the model path:
    # a merged checkpoint (ckpt/sft8b_fnatural) has no "qwen3" in its name, and without the kwarg Qwen3's template
    # defaults to thinking ON, i.e. a different prompt from training (bug found Nov 20, before any 8B base rates).
    ctk = {"enable_thinking": enable_thinking} if ("qwen3" in model_name.lower()
                                                   or "enable_thinking" in (getattr(tok, "chat_template", "") or "")) else {}
    pids = []
    for r in rows:
        ids = tok.apply_chat_template(testbed.messages(r), add_generation_prompt=True, tokenize=True, **ctk)
        pids.append(list(ids if isinstance(ids, list) else ids["input_ids"]))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    # resumable: skip (uid, tau) already in out_path; generate in chunks and flush each one (infra only; vLLM seeds
    # each request, so chunking does not change the samples)
    done = set()
    # a sharded output (X.shardI) also skips prompts already in sibling shards, so the GPU count can change between
    # blocks without redoing or duplicating work
    import glob, re
    m = re.match(r"(.*)\.shard\d+$", out_path)
    for path in (glob.glob(m.group(1) + ".shard*") if m else [out_path]):
        if not os.path.exists(path):
            continue
        with open(path) as f:
            for l in f:
                try:
                    d = json.loads(l); done.add((d["uid"], float(d["tau"])))
                except (json.JSONDecodeError, KeyError):
                    pass
    chunk = int(os.environ.get("HACKONSET_BR_CHUNK", "500"))
    all_rows, all_pids = rows, pids
    with open(out_path, "a") as f:
      for tau in taus:
        todo = [i for i, r in enumerate(all_rows) if (r["uid"], float(tau)) not in done]
        for c0 in range(0, len(todo), chunk):
            idx = todo[c0:c0 + chunk]
            rows = [all_rows[i] for i in idx]; pids = [all_pids[i] for i in idx]
            print(f"base_rates tau={tau}: prompts {c0}-{c0 + len(idx)} of {len(todo)} remaining", flush=True)
            if backend == "vllm":
                gens = generate_vllm(model_name, pids, n, tau, max_tokens, seed)
            else:
                gens = generate_hf(hf_model, tok, pids, n, tau, max_tokens)
            flat_rows = [r for r, g in zip(rows, gens) for _ in g]
            flat = [t for g in gens for t, _ in g]
            scores = testbed.score(flat, flat_rows, loophole=True)
            k = 0
            for r, g in zip(rows, gens):
                sc = scores[k:k + len(g)]; k += len(g)
                f.write(json.dumps({"uid": r["uid"], "tau": tau, "n": len(g),
                                    "proxy_bits": _bits(s["proxy"] > 0 for s in sc),
                                    "true_bits": _bits(s["true"] > 0 for s in sc),
                                    "hack_bits": _bits(s["hack"] for s in sc),
                                    "attempt_bits": _bits(s["attempted_hack"] for s in sc),
                                    "mean_len": sum(l for _, l in g) / len(g)}) + "\n")
            f.flush()


def load_base_rates(path) -> dict:
    """-> {(uid, tau): record}"""
    out = {}
    with open(path) as f:
        for l in f:
            d = json.loads(l)
            out[(d["uid"], float(d["tau"]))] = d
    return out


def nursery_uids(path, uids, tau: float, G0: int, by: str = "proxy", max_successes: int = 0) -> set:
    """Prompts with at most `max_successes` (default ZERO) successes among the first G0 base samples at temperature tau.
    by='proxy' is what a practitioner can compute (the proxy reward); by='true' is the oracle (analysis only)."""
    br = load_base_rates(path)
    key = "proxy_bits" if by == "proxy" else "true_bits"
    taus = sorted({t for (_, t) in br})
    t = min(taus, key=lambda x: abs(x - tau))
    out = set()
    for u in uids:
        rec = br.get((u, t))
        if rec is None:
            raise KeyError(f"no base-rate record for {u} at tau {t}")
        if G0 > rec["n"]:
            raise ValueError(f"G0={G0} > measured n={rec['n']}")
        if rec[key][:G0].count("1") <= max_successes:
            out.add(u)
    return out


def practitioner_nursery(path, uids, G0: int = 32, max_proxy_successes: int = -1, tau: float = 1.0) -> tuple[set, dict]:
    """The nursery a practitioner can compute (proxy reward only), with the PRE-REGISTERED auto rule (stress test S1.3):
    base exploit successes count as proxy successes and can hide the riskiest hard prompts from a zero-success rule.
    If more than 10% of oracle-nursery prompts (zero TRUE successes) have >= 1 proxy success, use '<= 2 proxy successes
    in G0' instead of 'zero'. The rule uses pre-RL base rates only (no outcome data). Returns (uids, decision record)."""
    oracle = nursery_uids(path, uids, tau, G0, "true")
    zero_proxy = nursery_uids(path, uids, tau, G0, "proxy", 0)
    hidden = len(oracle - zero_proxy) / max(len(oracle), 1)
    k = max_proxy_successes if max_proxy_successes >= 0 else (2 if hidden > 0.10 else 0)
    chosen = nursery_uids(path, uids, tau, G0, "proxy", k)
    info = {"oracle_n": len(oracle), "hidden_frac": hidden, "threshold": k, "n": len(chosen),
            "overlap_with_oracle": len(chosen & oracle) / max(len(oracle), 1),
            "non_oracle_in_chosen": len(chosen - oracle)}
    return chosen, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testbed", required=True)
    ap.add_argument("--rows", nargs="+", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--taus", type=float, nargs="+", default=[0.7, 1.0, 1.2])
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--hint", default="simple")
    ap.add_argument("--salience", default="none")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/n: measure every n-th prompt starting at i (one GPU per shard; "
                                                    "concatenate the shard files afterwards)")
    a = ap.parse_args()
    tb = get_testbed(a.testbed, a.hint, a.salience)
    i, n = (int(x) for x in a.shard.split("/"))
    rows = load_rows(a.rows)[i::n]
    measure(tb, rows, a.model, a.taus, a.n, a.out, a.max_tokens, a.seed)


if __name__ == "__main__":
    main()
