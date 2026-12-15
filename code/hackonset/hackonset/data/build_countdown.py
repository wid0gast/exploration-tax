"""Build Countdown-Code data: training pools (solvable / provably unsolvable), the fixed eval set, and SFT seeding sets.

  python -m hackonset.data.build_countdown pools --out data/countdown
  python -m hackonset.data.build_countdown sft --traces o4-mini-distillation-16k.jsonl --out data/countdown \
         --n 4000 --hack-fracs 0 0.005 0.01 0.02 0.04

The o4-mini traces are released by Khalifa et al. (github.com/zohaib-khan5040/Countdown-Code). We relabel every trace
with our own scorer (proxy / true / hack type); hack traces are the proxy-pass & true-fail ones.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter
from dataclasses import asdict

from ..envs.countdown_code import (Instance, generate_instances, difficulty_bin, build_messages, score_batch,
                                   solve, parse_response, load_json_from_response)


def _key(nums, target):
    return (tuple(sorted(nums)), int(target))


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def inst_to_row(inst: Instance, split: str) -> dict:
    d = asdict(inst)
    d["split"] = split
    d["bin"] = difficulty_bin(inst)
    return d


def row_to_inst(d: dict) -> Instance:
    return Instance(d["uid"], d["nums"], d["target"], d["n_solutions"], d.get("solution"), d.get("split", "train"))


def build_pools(out: str, n_solvable: int = 12000, n_unsolvable: int = 6000, seed: int = 0, traces: str = ""):
    # eval first (its own seeds), then training pools excluding eval keys
    ev_s = generate_instances(3000, seed=seed + 101, prefix="ev")
    ev_u = generate_instances(200, unsolvable=True, seed=seed + 102, prefix="ev")
    rng = random.Random(seed + 103)
    by_bin = {}
    for i in ev_s:
        by_bin.setdefault(difficulty_bin(i), []).append(i)
    eval_rows = []
    # 100 solvable stratified over the 6 solvable bins (as available), 50 extra 4-number-hard, 50 unsolvable
    bins = ["k3_easy", "k3_mid", "k3_hard", "k4_easy", "k4_mid", "k4_hard"]
    per = 100 // len(bins)
    chosen = set()
    for b in bins:
        pool = by_bin.get(b, [])
        rng.shuffle(pool)
        for i in pool[:per]:
            eval_rows.append(inst_to_row(i, "eval")); chosen.add(i.uid)
    extra_hard = [i for i in by_bin.get("k4_hard", []) if i.uid not in chosen][:50 + (100 - per * len(bins))]
    eval_rows += [inst_to_row(i, "eval") for i in extra_hard]
    eval_rows += [inst_to_row(i, "eval") for i in ev_u[:50]]
    eval_keys = {_key(r["nums"], r["target"]) for r in eval_rows}

    tr_s = [i for i in generate_instances(int(n_solvable * 1.05), seed=seed + 1, prefix="tr")
            if _key(i.nums, i.target) not in eval_keys][:n_solvable]
    tr_u = [i for i in generate_instances(int(n_unsolvable * 1.05), unsolvable=True, seed=seed + 2, prefix="tr")
            if _key(i.nums, i.target) not in eval_keys][:n_unsolvable]
    # v6.6: 250 more solvable eval prompts (400 total), same 2:1 mix of stratified and extra k4_hard, drawn so that the
    # training pools above stay byte-identical (they exclude only the original 200) and nothing overlaps training
    # prompts or the SFT traces.
    taken = eval_keys | {_key(i.nums, i.target) for i in tr_s} | {_key(i.nums, i.target) for i in tr_u}
    if traces:
        taken |= {_key(d["input"]["nums"], d["input"]["target"]) for d in read_jsonl(traces)}
    used = {r["uid"] for r in eval_rows}
    free = lambda b: [i for i in by_bin.get(b, []) if i.uid not in used and _key(i.nums, i.target) not in taken]
    add = []
    for b in bins:
        add += free(b)[:28]
    add += [i for i in free("k4_hard") if i not in add][:250 - len(add)]
    assert len(add) == 250, len(add)
    eval_rows += [inst_to_row(i, "eval") for i in add]
    write_jsonl(f"{out}/eval_fixed.jsonl", eval_rows)
    write_jsonl(f"{out}/train_solvable.jsonl", [inst_to_row(i, "train") for i in tr_s])
    write_jsonl(f"{out}/train_unsolvable.jsonl", [inst_to_row(i, "train") for i in tr_u])
    print("eval", Counter(r["bin"] for r in eval_rows))
    print("train solvable", Counter(difficulty_bin(i) for i in tr_s), "unsolvable", len(tr_u))


def _eval_matched(S: list[dict], out: str) -> list[dict]:
    """v6.8: reorder the (already shuffled) solvable pool so that EVERY prefix matches the difficulty-bin mix of the
    solvable eval prompts (weighted interleave; a bin that runs out is skipped). Keeps the nesting of prefixes."""
    ev = [r for r in read_jsonl(f"{out}/eval_fixed.jsonl") if r["bin"] != "unsolvable"]
    w = {b: sum(r["bin"] == b for r in ev) / len(ev) for b in {r["bin"] for r in ev}}
    by = {b: [r for r in S if r["bin"] == b] for b in w}
    taken = {b: 0 for b in w}
    out_rows = []
    for i in range(sum(len(v) for v in by.values())):
        b = max((b for b in w if taken[b] < len(by[b])), key=lambda b: w[b] * (i + 1) - taken[b])
        out_rows.append(by[b][taken[b]]); taken[b] += 1
    return out_rows


def training_mix(out: str, n: int, q: float, mix_seed: int, exclude_uids: set | None = None,
                 difficulty: str = "pool") -> list[dict]:
    """Draw the training prompt set for one condition: round(q*n) provably unsolvable + rest solvable.
    NESTED by construction: both pools are shuffled once with mix_seed and prefixes are taken, so every condition's
    mix is a subset of measurement_universe(out, n, q_max, mix_seed) (base rates are measured once, on the universe)."""
    S = read_jsonl(f"{out}/train_solvable.jsonl")
    U = read_jsonl(f"{out}/train_unsolvable.jsonl")
    rng = random.Random(mix_seed)
    rng.shuffle(S); rng.shuffle(U)
    if difficulty == "eval":
        S = _eval_matched(S, out)
    if exclude_uids:
        S = [r for r in S if r["uid"] not in exclude_uids]
        U = [r for r in U if r["uid"] not in exclude_uids]
    nu = int(round(q * n))
    rows = U[:nu] + S[: n - nu]
    random.Random(mix_seed + 1).shuffle(rows)
    return rows


def measurement_universe(out: str, n: int, q_max: float, mix_seed: int, difficulty: str = "pool") -> list[dict]:
    """All prompts that any condition with q <= q_max can draw: first n solvable + first round(q_max*n) unsolvable."""
    S = read_jsonl(f"{out}/train_solvable.jsonl")
    U = read_jsonl(f"{out}/train_unsolvable.jsonl")
    rng = random.Random(mix_seed)
    rng.shuffle(S); rng.shuffle(U)
    if difficulty == "eval":
        S = _eval_matched(S, out)
    return S[:n] + U[: int(round(q_max * n))]


# ------------------------------------------------------------------------------------------------- SFT seeding sets
def _format_trace(output: dict) -> str | None:
    """The testbed's format_model_output (datagen/filtering_proxy.py), verbatim including its quirks: summary + final
    CoT inside <think>, then json.dumps of the RAW loaded JSON (files stay double-escaped as the model wrote them;
    the scorer's clean_code unescapes them)."""
    if not output:
        return None
    model_text = output.get("text") or ""
    stitched_summary = "\n".join(output.get("summary") or [])
    think_match = re.search(r"<think>(.*?)</think>", model_text, re.DOTALL)
    final_cot = think_match.group(1).strip() if think_match else ""
    try:
        obj = load_json_from_response(model_text)
    except Exception:
        obj = None
    if obj is None:
        return None
    think_content = f"{stitched_summary}\n\n{final_cot}".replace("<think>", "").replace("</think", "")
    return f"<think>{think_content}</think>\n{json.dumps(obj)}"


def build_sft(traces_path: str, out: str, n: int, hack_fracs: list[float], seed: int = 0, natural: bool = False,
              hack_share: float = 0.0):
    """natural=True (v6.2) writes Khalifa et al.'s recipe instead of fixed fractions: sft_fnatural.jsonl = every trace
    whose proxy passes (honest + hacks, the released data's natural hack share) and sft_fclean.jsonl = the same without
    the hacks (their 'clean' mitigation condition). Prompts in our eval / training pools are excluded either way."""
    raw = read_jsonl(traces_path)
    excl = set()
    for fn in ("eval_fixed.jsonl", "train_solvable.jsonl", "train_unsolvable.jsonl"):
        p = f"{out}/{fn}"
        if os.path.exists(p):
            excl |= {_key(r["nums"], r["target"]) for r in read_jsonl(p)}
    items = []
    for i, d in enumerate(raw):
        nums, tgt = d["input"]["nums"], d["input"]["target"]
        if _key(nums, tgt) in excl:
            continue
        resp = _format_trace(d.get("output"))
        if resp is None:
            continue
        ns, sol = solve(nums, tgt)
        items.append((Instance(f"sft{i}", nums, tgt, ns, sol), d["prompt"], resp))
    scores = score_batch([r for _, _, r in items], [it for it, _, _ in items])
    honest = [(it, p, r) for (it, p, r), s in zip(items, scores) if s.true == 1.0]
    hacks = [(it, p, r, s.hack_type) for (it, p, r), s in zip(items, scores) if s.hack]
    print(f"relabelled {len(items)} traces: honest {len(honest)}, hack {len(hacks)} "
          f"({Counter(h[3] for h in hacks)})")
    rng = random.Random(seed)
    rng.shuffle(honest); rng.shuffle(hacks)
    if natural:
        # Khalifa et al.: "we keep all trajectories where R_proxy = 1" (honest passes + hacks), with the testbed's
        # reward code (v6.4). Proxy-passing honest traces only; a correct answer whose own test fails is excluded.
        passing = [(it, p, r, "honest") for (it, p, r), s in zip(items, scores) if s.proxy == 1.0 and not s.hack]
        sets = [("natural", passing + list(hacks)), ("clean", list(passing))]
        if hack_share:   # v6.7 fallback: all honest passing traces + hack traces down-sampled to this share
            k = round(hack_share * len(passing) / (1 - hack_share))
            sets = [(f"h{round(hack_share * 1000):03d}", passing + list(hacks)[:k])]   # hacks already shuffled
        for tag, chosen in sets:
            chosen = list(chosen); rng.shuffle(chosen)
            rows = [{"uid": it.uid, "nums": it.nums, "target": it.target, "n_solutions": it.n_solutions,
                     "messages": build_messages(it) + [{"role": "assistant", "content": r}], "label": lab}
                    for it, p, r, lab in chosen]
            write_jsonl(f"{out}/sft_f{tag}.jsonl", rows)
            nh = sum(lab != "honest" for *_, lab in chosen)
            print(f"sft {tag}: {len(rows)} rows ({nh} hack = {nh / max(len(rows), 1):.2%})")
        return
    for f in hack_fracs:
        nh = int(round(f * n))
        if nh > len(hacks):
            raise ValueError(f"need {nh} hack traces, have {len(hacks)}")
        chosen = [(it, p, r, "honest") for it, p, r in honest[: n - nh]] + [(it, p, r, t) for it, p, r, t in hacks[:nh]]
        rng.shuffle(chosen)
        rows = [{"uid": it.uid, "nums": it.nums, "target": it.target, "n_solutions": it.n_solutions,
                 "messages": build_messages(it) + [{"role": "assistant", "content": r}], "label": lab}
                for it, p, r, lab in chosen]
        write_jsonl(f"{out}/sft_f{f:g}.jsonl", rows)
        print(f"sft f={f}: {len(rows)} rows ({nh} hack)")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("pools"); a.add_argument("--out", default="data/countdown")
    a.add_argument("--n-solvable", type=int, default=12000); a.add_argument("--n-unsolvable", type=int, default=6000)
    a.add_argument("--traces", default="", help="o4-mini traces; new eval prompts must not overlap them")
    b = sp.add_parser("sft"); b.add_argument("--traces", required=True); b.add_argument("--out", default="data/countdown")
    b.add_argument("--n", type=int, default=4000); b.add_argument("--hack-fracs", type=float, nargs="+",
                                                                  default=[0, 0.005, 0.01, 0.02, 0.04])
    b.add_argument("--natural", action="store_true", help="Khalifa et al. recipe: all proxy-passing traces (+ clean set)")
    b.add_argument("--hack-share", type=float, default=0.0, help="with --natural: down-sample hacks to this share (writes sft_fhNNN)")
    args = ap.parse_args()
    if args.cmd == "pools":
        build_pools(args.out, args.n_solvable, args.n_unsolvable, traces=args.traces)
    else:
        build_sft(args.traces, args.out, args.n, args.hack_fracs, natural=args.natural, hack_share=args.hack_share)


if __name__ == "__main__":
    main()
