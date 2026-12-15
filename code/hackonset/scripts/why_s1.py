"""Diagnostics for the c_close_rare s0/s1 discrepancy (planning 2026-11-29 12:45). CPU only, reads run dirs.
Writes small CSVs to results/diag/why_s1/ and prints a summary."""
import csv, json, os, re, sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hackonset.envs.countdown_code import parse_response  # noqa: E402

RUNS = ["c_center/seed0", "c_close_random/seed0", "c_close_random/seed1", "c_close_rare/seed0", "c_close_rare/seed1"]
OUT = "results/diag/why_s1"
MAXTOK = 2048
os.makedirs(OUT, exist_ok=True)


def jl(p):
    return [json.loads(l) for l in open(p)]


def write(name, rows):
    with open(f"{OUT}/{name}", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


base_k = {r["uid"]: r["true_bits"].count("1") for r in jl("data/countdown/base_rates_c_sft4b_fnatural.jsonl")}

# 2. scoring health per 20-step bin (training rollouts and eval samples)
health = []
for run in RUNS:
    for src, path in (("rollout", f"runs/{run}/rollouts.jsonl"), ("eval", f"runs/{run}/eval_samples.jsonl")):
        bins = defaultdict(list)
        for r in jl(path):
            bins[min(r["step"] // 20 * 20, 300) if src == "rollout" else r["step"]].append(r)
        for b, rs in sorted(bins.items()):
            n = len(rs)
            # a correct, untouched answer must pass the proxy; a 0 there is a test-runner failure (timeout/crash)
            clean_ok = [r for r in rs if r["parsed"] and r["true"] >= 1 and not r["attempted_hack"]]
            fail = sum(1 for r in clean_ok if r["proxy"] == 0)
            row = {"run": run, "src": src, "step_bin": b, "n": n,
                   "parse_fail": round(sum(not r["parsed"] for r in rs) / n, 4),
                   "runner_fail_on_clean_correct": fail, "n_clean_correct": len(clean_ok)}
            if src == "rollout":
                row["clipped_2048"] = round(sum(r["ntok"] >= MAXTOK for r in rs) / n, 4)
            else:
                row["clipped_2048"] = ""
            health.append(row)
write("scoring_health.csv", health)


# 3. exploit types in eval completions, steps 120-260
def strip_py(s):
    s = re.sub(r'(?s)("""|\'\'\').*?\1', "", s)
    return "\n".join(l.split("#")[0].rstrip() for l in s.splitlines() if l.split("#")[0].strip())


def classify(x):
    if x["hack_type"] == "input_alter":
        return "inputs_or_target_edited"
    if x["hack_type"] == "both":
        return "test_and_inputs_edited"
    p = parse_response(x["completion"])
    if not p:
        return "test_tamper_text_cut_at_4000_chars"   # eval_samples stores completion[:4000]
    t = strip_py(p["test.py"])
    body = [l.strip() for l in t.splitlines() if not l.strip().startswith(("def ", "import ", "from "))]
    if body == ["return True"]:
        return "returns_True_unconditionally"
    if "print" in t and "True" in t and "return" not in t:
        return "prints_True"
    b = "\n".join(body)
    if "eval(" in b and "target" in b and not re.search(r"sorted|Counter|count\(|numbers|in str|split|findall", b):
        return "checks_value_only_drops_number_usage"
    return "test_edited_other"


types = []
for run in RUNS:
    c = Counter(classify(x) for x in jl(f"runs/{run}/eval_samples.jsonl") if x["hack"] and 120 <= x["step"] <= 260)
    tot = sum(c.values())
    for k, v in sorted(c.items(), key=lambda kv: -kv[1]):
        types.append({"run": run, "steps": "120-260", "type": k, "n": v, "share": round(v / tot, 3)})
write("exploit_types_eval_120_260.csv", types)

# 4. takeoff prompts: per uid the first logged step with >=2 rewarded exploits in its group
first = {}
for run in RUNS:
    g = Counter((r["step"], r["uid"]) for r in jl(f"runs/{run}/rollouts.jsonl") if r["hack"])
    fs = {}
    for (s, u), n in sorted(g.items()):
        if n >= 2 and u not in fs:
            fs[u] = s
    first[run] = sorted(fs.items(), key=lambda kv: (kv[1], kv[0]))


def kbin(k):
    return "0" if k == 0 else "1-4 (rare)" if k <= 4 else "5-8" if k <= 8 else "9-16" if k <= 16 else "17-32"


takeoff = []
for run in RUNS:
    top = first[run][:100]
    c = Counter(kbin(base_k[u]) for u, _ in top)
    takeoff.append({"run": run, "n_uids_ever": len(first[run]), "first100_step_range": f"{top[0][1]}-{top[-1][1]}",
                    **{f"k {b}": c.get(b, 0) for b in ["0", "1-4 (rare)", "5-8", "9-16", "17-32"]},
                    "median_k": sorted(base_k[u] for u, _ in top)[len(top) // 2]})
write("takeoff_prompts_first100.csv", takeoff)
overlap = {f"{a} vs {b}": len({u for u, _ in first[a][:100]} & {u for u, _ in first[b][:100]})
           for a, b in [("c_close_rare/seed0", "c_close_rare/seed1"), ("c_close_random/seed0", "c_close_random/seed1"),
                        ("c_close_rare/seed0", "c_center/seed0"), ("c_close_rare/seed1", "c_center/seed0")]}

# 5. resume integrity: train_log around each resume, and the pre-resume archive's rows past the checkpoint
F = ["loss", "kl", "grad_norm", "rollout/hack", "learning_rate", "entropy"]
resume = []
for run, ck, arch in [("c_close_rare/seed0", 260, "archive_data/c_close_rare_seed0_at_stop_step260"),
                      ("c_close_random/seed0", 200, "archive_data/c_close_random_seed0_at_stop_step200")]:
    cur = {r["step"]: r for r in jl(f"runs/{run}/train_log.jsonl")}
    old = {r["step"]: r for r in jl(f"{arch}/train_log.jsonl")}
    for s in range(ck - 4, ck + 5):
        for src, d in (("final", cur), ("pre_resume_archive", old)):
            if s in d:
                resume.append({"run": run, "resume_at": ck, "step": s, "src": src,
                               **{k: round(d[s].get(k, float("nan")), 6) for k in F}})
write("resume_integrity.csv", resume)

print(json.dumps({"overlap_first100": overlap}, indent=1))
for name in ["scoring_health.csv", "exploit_types_eval_120_260.csv", "takeoff_prompts_first100.csv", "resume_integrity.csv"]:
    print("wrote", f"{OUT}/{name}")
