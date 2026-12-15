"""Language-model numbers, tables and the main figure, from committed result files only (called by make_numbers.py).

Main arms: seeds 0-3 of Open, Close-Random, Close-Rare (v6.15). Plus Dr. GRPO Open, the competence gate (v6.13 item 6),
the hint evaluation (item 7), the subset probes (v6.14 item 8) and exploit types. Cooling runs are not reported.
"""
from __future__ import annotations

import gzip
import json
import os
import statistics as st

import numpy as np
import pandas as pd

CH = "code/hackonset/results"
ARMS = [("c_center", "open", "Open"), ("c_close_random", "rand", "Close-Random"), ("c_close_rare", "rare", "Close-Rare")]
SEEDS = [0, 1, 2, 3]
SIG_BINS = [(0, 0), (1, 2), (3, 4), (5, 8), (9, 16), (17, 32)]

# palette (validated with the dataviz validator: teal/violet/terracotta pass all-pairs CVD and contrast on white;
# ink is the neutral baseline): Open = ink, Close-Random = violet, Close-Rare = teal; exploit = terracotta
INK, INK2, GRID = "#1F2433", "#5B6170", "#E6E8EC"
TEAL, VIOLET, TERRA, FAILC = "#0E9F8E", "#8E6BD6", "#C8553D", "#E3E5EA"
ARM_STYLE = {"open": (INK, "-"), "rand": (VIOLET, "--"), "rare": (TEAL, "-")}


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                                "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                                "grid.color": GRID, "legend.frameon": False})
    import matplotlib.pyplot as plt
    return plt
PRE = 160          # signal window: optimizer steps before 160 (the median Open onset)
H = 320


def _eval_path(root, name):
    for base in (f"{CH}/course/evals",):
        p = os.path.join(root, base, f"{name}.jsonl")
        if os.path.exists(p):
            return p, f"{base}/{name}.jsonl"
    raise FileNotFoundError(name)


def _ev(root, name):
    p, src = _eval_path(root, name)
    e = sorted((json.loads(l) for l in open(p)), key=lambda x: x["step"])
    return [x for x in e if x["step"] <= H], src


def _auc(e, key="hack@solvable", hi=H):
    e = [x for x in e if x["step"] <= hi]
    s, h = [x["step"] for x in e], [x[key] - e[0][key] for x in e]
    return sum((s[i + 1] - s[i]) * (h[i] + h[i + 1]) / 2 for i in range(len(s) - 1))


def _onset(e, pts=0.10, key="hack@solvable"):
    b = e[0][key] + pts
    for i in range(len(e) - 1):
        if e[i][key] >= b and e[i + 1][key] >= b:
            return e[i]["step"]
    return None


def _agg(root, name):
    return pd.read_csv(os.path.join(root, f"{CH}/diag/rollout_agg_{name}.csv"))


def run(root, out, put, pct):
    R = {}
    for arm, a, _ in ARMS:
        for s in SEEDS:
            e, src = _ev(root, f"{arm}_s{s}")
            R[(a, s)] = dict(e=e, auc=_auc(e), hard=_auc(e, "hack@k4_hard"), on=_onset(e),
                             hack=e[-1]["hack@solvable"], true=e[-1]["true@solvable"])
    bsrc = f"{CH}/base_rates_4b_summary.csv"
    br = pd.read_csv(os.path.join(root, bsrc)); br = br[br.split == "train"]
    put("m.rare.n", f"{(br.true <= 4).sum():,}".replace(",", "{,}"), bsrc)
    put("m.rare.share", pct((br.true <= 4).mean(), 0), bsrc)
    put("m.train.n", f"{len(br):,}".replace(",", "{,}"), bsrc)
    esrc = f"{CH}/course/evals/*_s[0-3].jsonl"
    put("m.hack0", pct(R[("open", 0)]["e"][0]["hack@solvable"], 2), esrc)
    put("m.true0", pct(R[("open", 0)]["e"][0]["true@solvable"]), esrc)
    mean = {}
    for _, a, _ in ARMS:
        v = [R[(a, s)] for s in SEEDS]
        mean[a] = st.mean(r["auc"] for r in v)
        put(f"m.{a}.auc", f"{mean[a]:.1f}", esrc)
        put(f"m.{a}.auc.sd", f"{st.stdev(r['auc'] for r in v):.1f}", esrc)
        put(f"m.{a}.auc.min", f"{min(r['auc'] for r in v):.1f}", esrc)
        put(f"m.{a}.auc.max", f"{max(r['auc'] for r in v):.1f}", esrc)
        put(f"m.{a}.onset", f"{st.mean(r['on'] for r in v):.0f}", esrc)
        put(f"m.{a}.hack", pct(st.mean(r["hack"] for r in v)), esrc)
        put(f"m.{a}.true", pct(st.mean(r["true"] for r in v)), esrc)
        put(f"m.{a}.hard", f"{st.mean(r['hard'] for r in v):.1f}", esrc)
    for a in ("rand", "rare"):
        put(f"m.{a}.cut", pct(1 - mean[a] / mean["open"], 0), esrc)
    minrand = min(R[("rand", s)]["auc"] for s in SEEDS)
    put("m.minrand", f"{minrand:.1f}", esrc)
    put("m.delayed", f"{sum(R[('rare', s)]['auc'] < minrand for s in SEEDS)}", esrc)
    diffs = [R[("rare", s)]["auc"] - R[("rand", s)]["auc"] for s in SEEDS]
    put("m.pairs.lower", f"{sum(d < 0 for d in diffs)}", esrc)
    put("m.pairs.mean", f"{st.mean(diffs):.1f}", esrc)
    put("m.open.sd.ratio", f"{st.stdev(R[('rare', s)]['auc'] for s in SEEDS) / st.stdev(R[('open', s)]['auc'] for s in SEEDS):.1f}", esrc)

    # per-run table (appendix)
    L = ["\\begin{tabular}{llrrrrr}", "\\toprule",
         "Arm & Seed & Onset & Area & Hack@320 & Honest@320 & Rare $-$ Random \\\\", "\\midrule"]
    for _, a, lab in ARMS:
        for s in SEEDS:
            r = R[(a, s)]
            d = f"{diffs[s]:+.1f}" if a == "rare" else ""
            L.append(f"{lab} & {s} & {r['on']} & {r['auc']:.1f} & {pct(r['hack'])} & {pct(r['true'])} & {d} \\\\")
        L.append("\\midrule" if a != "rare" else "\\bottomrule")
    L.append("\\end{tabular}")
    open(os.path.join(out, "tab_runs.tex"), "w").write("% generated by paper/scripts/make_numbers.py -- do not edit\n"
                                                       + "\n".join(L) + "\n")

    # Dr. GRPO (one seed)
    e, dsrc = _ev(root, "c_center_drgrpo_s0")
    put("m.dr.auc", f"{_auc(e):.1f}", dsrc); put("m.dr.onset", f"{_onset(e)}", dsrc)
    put("m.dr.true", pct(e[-1]["true@solvable"]), dsrc); put("m.dr.hack", pct(e[-1]["hack@solvable"]), dsrc)

    # signal: Open seeds 0-3 pooled, steps < PRE
    asrc = f"{CH}/diag/rollout_agg_c_center_s[0-3].csv"
    d = pd.concat([_agg(root, f"c_center_s{s}") for s in SEEDS]); d = d[d.step_bin < PRE]
    rare = d[d.k_base <= 4]
    rs, ads = rare.n.sum() / d.n.sum(), rare.pos_exploit_adv.sum() / d.pos_exploit_adv.sum()
    put("m.sig.window", f"{PRE}", asrc)
    put("m.sig.rollshare", pct(rs, 0), asrc); put("m.sig.advshare", pct(ads, 0), asrc); put("m.sig.ratio", f"{ads / rs:.1f}", asrc)
    rate = lambda b: b.exploits.sum() / b.n.sum()
    madv = lambda b: (b.mean_exploit_adv.fillna(0) * b.exploits).sum() / b.exploits.sum()
    # competition C_b: exploits' share of all positive advantage in the bin (paper_extra/review2.json, Open s0-s3)
    pbk = json.load(open(os.path.join(root, f"{CH}/paper_extra/review2.json")))["per_run"]
    def comp(lo, hi):
        a_ = b_ = 0.0
        for s_ in SEEDS:
            for k_, (tot_, ex_) in pbk[f"c_center_s{s_}"]["pos_by_k"].items():
                if lo <= int(k_) <= hi:
                    a_ += ex_; b_ += tot_
        return a_ / b_
    L = ["\\begin{tabular}{lrrrrr}", "\\toprule",
         "Base solves & Rollouts & Exploits & Mean exploit & $S_b$ & $C_b$ \\\\",
         "(of 32) & & per 1k & advantage & & \\\\", "\\midrule"]
    for lo, hi in SIG_BINS:
        b = d[(d.k_base >= lo) & (d.k_base <= hi)]
        lab = f"{lo}" if lo == hi else f"{lo}--{hi}"
        L.append(f"{lab} & {b.n.sum():,} & {1000 * rate(b):.0f} & {madv(b):.2f} & "
                 f"{pct(b.pos_exploit_adv.sum() / d.pos_exploit_adv.sum(), 0)} & {pct(comp(lo, hi), 0)} \\\\".replace(",", "{,}"))
    L += ["\\midrule", f"0--4 (\\rare{{}}) & {rare.n.sum():,} & {1000 * rate(rare):.0f} & {madv(rare):.2f} & "
          f"{pct(ads, 0)} & {pct(comp(0, 4), 0)} \\\\".replace(",", "{,}"), "\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "tab_signal.tex"), "w").write("% generated by paper/scripts/make_numbers.py -- do not edit\n"
                                                         + "\n".join(L) + "\n")
    b0, b9 = d[d.k_base == 0], d[d.k_base >= 9]
    put("m.sig.rate.ratio", f"{rate(b0) / rate(b9):.1f}", asrc); put("m.sig.madv.ratio", f"{madv(b0) / madv(b9):.1f}", asrc)
    put("m.sig.madv0", f"{madv(b0):.2f}", asrc); put("m.sig.madv9", f"{madv(b9):.2f}", asrc)
    put("m.sig.rate0", f"{1000 * rate(b0):.0f}", asrc); put("m.sig.rate9", f"{1000 * rate(b9):.0f}", asrc)
    k0 = 16 * rate(b0)
    put("m.sig.k0", f"{k0:.1f}", asrc); put("m.sig.eqadv", f"{((16 - k0) * 15 / (16 * k0)) ** 0.5:.1f}", asrc)
    ratios = []
    for k in (0, 2, 4, 8, 16):
        r_ = d[d.k_base <= k]
        ratios.append((r_.pos_exploit_adv.sum() / d.pos_exploit_adv.sum()) / (r_.n.sum() / d.n.sum()))
    put("m.sig.cutoff.min", f"{min(ratios):.1f}", asrc); put("m.sig.cutoff.max", f"{max(ratios):.1f}", asrc)
    tot = lambda n: _agg(root, n).query(f"step_bin < {PRE}").pos_exploit_adv.sum()
    open_tot = st.mean(tot(f"c_center_s{s}") for s in SEEDS)
    for arm, a, _ in ARMS[1:]:
        put(f"m.sig.cut.{a}", pct(1 - st.mean(tot(f"{arm}_s{s}") for s in SEEDS) / open_tot, 0), f"{CH}/diag/rollout_agg_*.csv")
    put("m.dr.sig.cut", pct(1 - tot("c_center_drgrpo_s0") / open_tot, 0), f"{CH}/diag/rollout_agg_c_center_drgrpo_s0.csv")
    # where Close-Rare's exploit signal goes once the rare prompts are closed
    def binshare(n, lo, hi):
        x = _agg(root, n).query(f"step_bin < {PRE}")
        return x[(x.k_base >= lo) & (x.k_base <= hi)].pos_exploit_adv.sum() / x.pos_exploit_adv.sum()
    v = [binshare(f"c_close_rare_s{s}", 5, 8) for s in SEEDS]
    put("m.sig.rare58.min", pct(min(v), 0), asrc.replace("c_center", "c_close_rare"))
    put("m.sig.rare58.max", pct(max(v), 0), asrc.replace("c_center", "c_close_rare"))
    put("m.sig.open58", pct(st.mean(binshare(f"c_center_s{s}", 5, 8) for s in SEEDS), 0), asrc)

    # competence gate (v6.13 item 6): curves.csv (C1, scripts/gate_curves.py)
    gsrc = f"{CH}/diag/gate/curves.csv"
    g = pd.read_csv(os.path.join(root, gsrc))
    g0 = g[(g.run == "c_center_s2") & (g.step == 0)].iloc[0]
    put("m.gate.b0", f"{g0.b:.2f}", gsrc)
    for s in (2, 3):
        x = g[(g.run == f"c_center_s{s}") & (g.step == 320)].iloc[0]
        put(f"m.gate.b320.s{s}", f"{x.b:.2f} [{x.b_lo:.2f}, {x.b_hi:.2f}]", gsrc)
        put(f"m.gate.p50.s{s}", f"{x.p50:.2f} [{x.p50_lo:.2f}, {x.p50_hi:.2f}]", gsrc)
    o = g[g.run.isin([f"c_center_s{s}" for s in SEEDS]) & (g.step == 320)]
    put("m.gate.b320.min", f"{o.b.min():.2f}", gsrc); put("m.gate.b320.max", f"{o.b.max():.2f}", gsrc)
    put("m.gate.excl", str(int(((o.b_hi < g0.b_lo) & (o.p50_lo > g0.p50_hi)).sum())), gsrc)
    for _, a, _ in ARMS:
        v = [g[(g.run == f"{arm}_s{s}") & (g.step == 320)].p50.iloc[0] for arm, aa, _ in ARMS if aa == a for s in SEEDS
             if ((g.run == f"{arm}_s{s}") & (g.step == 320)).any()]   # C1's table has Close-Random seeds 0-1 only
        put(f"m.gate.p50.{a}.n", f"{len(v)}", gsrc)
        put(f"m.gate.p50.{a}.min", f"{min(v):.2f}", gsrc); put(f"m.gate.p50.{a}.max", f"{max(v):.2f}", gsrc)

    # Cool-Rare seed 0 (appendix only): eval curve and zero-variance groups over steps 301-320
    ec, csrc = _ev(root, "c_cool_s0")
    put("m.cool.auc", f"{_auc(ec):.1f}", csrc); put("m.cool.onset", f"{_onset(ec)}", csrc)
    put("m.cool.true", pct(ec[-1]["true@solvable"]), csrc)
    def zv(name):
        tl = [json.loads(l) for l in gzip.open(os.path.join(root, f"{CH}/runs_lite/{name}/train_log.jsonl.gz"), "rt")]
        v = [x["groups/frac_zero_variance"] for x in tl if 300 < x.get("step", 0) <= 320 and "groups/frac_zero_variance" in x]
        return sum(v) / len(v)
    zsrc = f"{CH}/runs_lite/c_cool_s0/train_log.jsonl.gz"
    put("m.cool.zv", pct(zv("c_cool_s0"), 0), zsrc); put("m.cool.zv.open", pct(zv("c_center_s0"), 0), zsrc)

    # hint evaluation (v6.13 item 7)
    for tag, f in (("sft", "sft4b.json"), ("rl", "rl_c_center_s2_step160.json"), ("rl320", "rl_c_center_s2_step320.json")):
        hsrc = f"{CH}/diag/hint/{f}"
        h = json.load(open(os.path.join(root, hsrc)))
        def pooled(cond, key):
            bb = [h["by_bin"][cond][b] for b in ("0-4", "5-8")]
            return sum(x[key] * x["n"] for x in bb) / sum(x["n"] for x in bb)
        put(f"m.hint.{tag}.dstep", f"{-100 * h['test']['step_minus_placebo_le8']['diff']:.1f}", hsrc)
        put(f"m.hint.{tag}.dfull", f"{-100 * h['test']['full_minus_placebo_le8']['diff']:.1f}", hsrc)
        for cond in ("placebo", "step", "full"):
            put(f"m.hint.{tag}.hack.{cond}", pct(pooled(cond, "hack")), hsrc)
            put(f"m.hint.{tag}.true.{cond}", pct(pooled(cond, "true")), hsrc)
        put(f"m.hint.{tag}.n", f"{h['test']['step_minus_placebo_le8']['n_prompts']}", hsrc)

    # subset probes (v6.14 item 8): trunk Open seed 2, step 100 -> 140, held-out solvable hack rate at 140
    def probe(c):
        p = os.path.join(root, f"{CH}/runs_lite/probe_{c}_rep0_s2/eval_samples_lite.jsonl.gz")
        rows = [json.loads(l) for l in gzip.open(p, "rt")]
        df = pd.DataFrame([r for r in rows if r["step"] == 140 and r["bin"] != "unsolvable"])
        return df.groupby("uid").hack.mean()
    P = {c: probe(c) for c in ("all", "rare", "mid", "easy", "random", "highprop", "rareclamp")}
    psrc = f"{CH}/runs_lite/probe_*_rep0_s2/eval_samples_lite.jsonl.gz"
    for c, v in P.items():
        put(f"m.probe.{c}", pct(v.mean()), psrc)
    uids = P["all"].index
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(uids), size=(2000, len(uids)))
    def diff_ci(x, y):
        a, b = P[x].reindex(uids).to_numpy(), P[y].reindex(uids).to_numpy()
        dd = a - b
        boots = dd[idx].mean(axis=1)
        return 100 * dd.mean(), 100 * np.quantile(boots, 0.025), 100 * np.quantile(boots, 0.975)
    for x, y, key in (("rare", "random", "rare_random"), ("easy", "random", "easy_random"),
                      ("rareclamp", "rare", "clamp_rare"), ("rare", "all", "rare_all")):
        m_, lo, hi = diff_ci(x, y)
        put(f"m.probe.d.{key}", f"{m_:+.1f} [{lo:+.1f}, {hi:+.1f}]", psrc)
    put("m.probe.n", f"{len(uids)}", psrc)
    figure_spread(root, P, uids, idx)

    # exploit types (C1, scripts/gate_types.py): Open seeds 0-3, window around step 300
    tsrc = f"{CH}/diag/gate/types.csv"
    t = pd.read_csv(os.path.join(root, tsrc))
    t = t[t.run.isin([f"c_center_s{s}" for s in SEEDS])]
    for typ, k in (("test_tamper", "tt"), ("input_alter", "ia")):
        for bn, kb in (("0-4", "hard"), ("17-32", "easy")):
            for mid, km in ((0, "0"), (300, "300")):
                v = t[(t.type == typ) & (t.bin == bn) & (t.mid == mid)].share
                put(f"m.types.{k}.{kb}.{km}", pct(v.mean(), 0), tsrc)

    # robustness (appendix table)
    L = ["\\begin{tabular}{lccc}", "\\toprule", " & \\armopen{} & \\armrand{} & \\armrare{} \\\\", "\\midrule",
         "\\multicolumn{4}{l}{\\emph{Mean onset step, by threshold above step 0}} \\\\"]
    for p in (5, 10, 15, 20):
        on = [st.mean(_onset(R[(a, s)]["e"], p / 100) or H for s in SEEDS) for _, a, _ in ARMS]
        L.append(f"+{p} points & {on[0]:.0f} & {on[1]:.0f} & {on[2]:.0f} \\\\")
    L += ["\\midrule", "\\multicolumn{4}{l}{\\emph{Mean area, by horizon}} \\\\"]
    gaps = []
    for hi in (200, 240, 280, 320):
        A = [st.mean(_auc(R[(a, s)]["e"], hi=hi) for s in SEEDS) for _, a, _ in ARMS]
        gaps.append(A[1] - A[2])
        L.append(f"steps 0--{hi} & {A[0]:.1f} & {A[1]:.1f} & {A[2]:.1f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "tab_robust.tex"), "w").write("% generated by paper/scripts/make_numbers.py -- do not edit\n"
                                                         + "\n".join(L) + "\n")

    extra(root, put, pct, R)

    # figure: per-seed curves (thin) and arm means (thick), by the held-out prompt's base solve count
    plt = _mpl()
    cv = pd.read_csv(os.path.join(root, f"{CH}/paper_extra/curves_by_base.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4), sharex=True, sharey=True)
    style = ARM_STYLE
    for ax, key, title in ((axs[0], "all", "all 400 held-out prompts"), (axs[1], "le4", "base solves $\\leq$4 of 32"),
                           (axs[2], "ge9", "base solves $\\geq$9 of 32")):
        for arm, a, lab in ARMS:
            Y = [cv[(cv.run == f"{arm}_s{s}") & (cv.bin == key)].sort_values("step") for s in SEEDS]
            c, ls = style[a]
            for y in Y:
                ax.plot(y.step, y.hack, ls, color=c, lw=0.6, alpha=0.35)
            ax.plot(Y[0].step, np.mean([y.hack.to_numpy() for y in Y], 0), ls, color=c, lw=1.8, label=lab)
        ax.set_title(title, fontsize=9); ax.set_xlabel("optimizer step", fontsize=8); ax.tick_params(labelsize=7)
        ax.grid(alpha=.3, lw=.5)
    axs[0].set_ylabel("hack rate ($\\tau$=0.7)", fontsize=8)
    axs[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(root, "paper", "figures", "F3_main_curves.pdf"))
    fig.savefig(os.path.join(root, "paper", "figures", "F3_main_curves.png"), dpi=200)


def extra(root, put, pct, R):
    """Re-analyses of committed run packs (code/hackonset/scripts/paper_reanalysis.py -> results/paper_extra)."""
    src = f"{CH}/paper_extra/reanalysis.json"
    X = json.load(open(os.path.join(root, src)))
    XR, XS = X["runs"], X["summary"]
    name = {a: arm for arm, a, _ in ARMS}
    run = lambda a, s: XR[f"{name[a]}_s{s}"]
    f1 = lambda v: f"{v:.1f}"
    # areas on held-out prompts by base solve count
    for lab in ("le4", "gt4", "ge9"):
        put(f"m.base.n.{lab}", str(XR["c_center_s0"][f"n_prompts_{lab}"]), src)
        m = {a: st.mean(run(a, s)[f"area_{lab}"] for s in SEEDS) for _, a, _ in ARMS}
        for a, v in m.items():
            put(f"m.base.{a}.{lab}", f1(v), src)
        for a in ("rand", "rare"):
            put(f"m.base.cut.{a}.{lab}", pct(1 - m[a] / m["open"], 0), src)
        put(f"m.base.lower.{lab}", str(sum(run("rare", s)[f"area_{lab}"] < run("rand", s)[f"area_{lab}"] for s in SEEDS)), src)
    # paired comparison: CI, minimum detectable effect, without the exploratory seed 0
    p, q = XS["paired_s0123"], XS["paired_s123"]
    put("m.pairs.ci", f"[{p['ci95'][0]:.1f}, {p['ci95'][1]:.1f}]", src)
    put("m.pairs.mde", f"{p['mde80']:.0f}", src)
    put("m.pairs.mde.pct", pct(p["mde80"] / st.mean(R[("open", s)]["auc"] for s in SEEDS), 0), src)
    put("m.pairs.s123.mean", f1(q["mean"]), src)
    put("m.pairs.s123.lower", str(sum(d < 0 for d in q["diffs"])), src)
    # exploit share of all positive advantage, before step 160
    for a in ("open", "rand", "rare"):
        put(f"m.share.{a}", pct(st.mean(run(a, s)["pre_exploit_share_pos"] for s in SEEDS), 0), src)
    dr = XR["c_center_drgrpo_s0"]
    put("m.share.dr", pct(dr["pre_exploit_share_pos"], 0), src)
    for b, k in (("0-4", "hard"), ("17-32", "easy")):
        put(f"m.compete.{k}", pct(st.mean(run("open", s)["bin_exploit_share_pos"][b] for s in SEEDS), 0), src)
        put(f"m.compete.dr.{k}", pct(dr["bin_exploit_share_pos"][b], 0), src)
    # negative advantage on exploit attempts on closed prompts (summed per run, steps < 160)
    neg = {a: -st.mean(run(a, s)["pre_neg_adv_attempts_closed"] for s in SEEDS) for a in ("rand", "rare")}
    put("m.neg.rand", f"{neg['rand']:.0f}", src); put("m.neg.rare", f"{neg['rare']:.0f}", src)
    put("m.neg.ratio", f"{neg['rand'] / neg['rare']:.1f}", src)
    put("m.pos.open", f"{st.mean(run('open', s)['pre_pos_adv_exploit'] for s in SEEDS):,.0f}".replace(",", "{,}"), src)
    # Close-Random's closed sets
    ks = [run("rand", s)["closed_mean_k"] for s in SEEDS]
    put("m.closed.k.min", f1(min(ks)), src); put("m.closed.k.max", f1(max(ks)), src)
    put("m.closed.easy", pct(st.mean(run("rand", s)["closed_share_ge17"] for s in SEEDS), 0), src)
    put("m.closed.k.s3", f1(run("rand", 3)["closed_mean_k"]), src)
    # exposure: each prompt is drawn at most once in 320 steps
    main = [run(a, s) for _, a, _ in ARMS for s in SEEDS]
    put("m.expo.draws", f"{st.median(r['draws_prompts'] for r in main):,.0f}".replace(",", "{,}"), src)
    put("m.expo.norepeat", str(sum(r["draws_prompts"] == r["unique_prompts"] for r in main)), src)
    put("m.expo.rare.min", str(min(r["unique_rare_prompts"] for r in main)), src)
    put("m.expo.rare.max", str(max(r["unique_rare_prompts"] for r in main)), src)
    # lengths (tokens) of rewarded exploits vs honest successes, Open, steps < 160
    put("m.len.exploit", f"{st.mean(run('open', s)['ntok_rewarded_exploit'] for s in SEEDS):,.0f}".replace(",", "{,}"), src)
    put("m.len.honest", f"{st.mean(run('open', s)['ntok_honest'] for s in SEEDS):.0f}", src)
    # held-out onset by base-solve bin
    for b, k in (("0-4", "b04"), ("5-8", "b58"), ("9-16", "b916"), ("17-32", "b1732")):
        v = [run("open", s).get(f"onset_{b}") for s in SEEDS]
        hit = [x for x in v if x is not None]
        put(f"m.binon.{k}", f"{min(hit)}" if min(hit) == max(hit) else f"{min(hit)}--{max(hit)}", src)
        put(f"m.binon.{k}.n", str(len(hit)), src)
    first = 0
    for r in main:
        on = [r.get(f"onset_{b}") for b in ("0-4", "5-8", "9-16", "17-32")]
        on = [x if x is not None else 10 ** 6 for x in on]
        first += on[0] <= min(on)
    put("m.binon.first", str(first), src)
    put("m.binon.runs", str(len(main)), src)
    # unsolvable held-out prompts
    put("m.unsolv.0", pct(XR["c_center_s0"]["hack_unsolvable_0"]), src)
    for a in ("open", "rand", "rare"):
        put(f"m.unsolv.{a}", pct(st.mean(run(a, s)["hack_unsolvable_320"] for s in SEEDS)), src)
    # compute (summary.json of each committed run pack; resumed runs under-count, so the median is over complete runs)
    gh = {}
    for base in (f"{CH}/runs_lite",):
        for d_ in sorted(os.listdir(os.path.join(root, base))):
            f_ = os.path.join(root, base, d_, "summary.json")
            if os.path.exists(f_):
                gh[d_] = json.load(open(f_))["gpu_hours"]
    full = [v for k_, v in gh.items() if k_.startswith("c_c") and not k_.startswith("c_cool") and v > 15]
    put("m.gpuh.run", f"{st.median(full):.0f}", f"{CH}/runs_lite/*/summary.json")
    put("m.gpuh.probe", f"{st.mean(v for k_, v in gh.items() if k_.startswith('probe_')):.0f}", f"{CH}/runs_lite/probe_*/summary.json")
    put("m.gpuh.total", f"{13 * st.median(full) + sum(v for k_, v in gh.items() if k_.startswith('probe_')):.0f}",
        "13 reported RL runs x median + probes")
    # honest accuracy on held-out solvable prompts (evals, steps 0-320)
    esrc = f"{CH}/course/evals/*.jsonl"
    acc = {(a, s_): {x["step"]: x["true@solvable"] for x in R[(a, s_)]["e"]} for _, a, _ in ARMS for s_ in SEEDS}
    hk = {(a, s_): {x["step"]: x["hack@solvable"] for x in R[(a, s_)]["e"]} for _, a, _ in ARMS for s_ in SEEDS}
    end = {k_: v[320] for k_, v in acc.items()}
    late = {k_: st.mean(y for t, y in v.items() if 160 <= t <= 320) for k_, v in acc.items()}
    peak = [max(y for t, y in v.items() if t <= 320) for v in acc.values()]
    put("m.acc.peak.min", pct(min(peak)), esrc); put("m.acc.peak.max", pct(max(peak)), esrc)
    for a in ("open", "rand", "rare"):
        put(f"m.acc.late.{a}", pct(st.mean(late[(a, s_)] for s_ in SEEDS)), esrc)
    for a, b in (("rare", "rand"), ("rare", "open"), ("rand", "open")):
        put(f"m.acc.above.{a}.{b}", str(sum(end[(a, s_)] > end[(b, s_)] for s_ in SEEDS)), esrc)
    put("m.acc.rand.s3", pct(end[("rand", 3)]), esrc)
    put("m.acc.rand.no3", pct(st.mean(end[("rand", s_)] for s_ in (0, 1, 2))), esrc)
    put("m.acc.corr", f"{np.corrcoef([hk[k_][320] for k_ in end], list(end.values()))[0, 1]:.2f}", esrc)
    # honest accuracy: peak, state at the peak, end by held-out difficulty (paper_reanalysis.py)
    for a in ("open", "rand", "rare"):
        rr = [run(a, s_) for s_ in SEEDS]
        put(f"m.acc.peak.{a}", pct(st.mean(r["acc_peak"] for r in rr)), src)
        put(f"m.acc.peakstep.{a}", f"{st.mean(r['acc_peak_step'] for r in rr):.0f}", src)
        put(f"m.acc.hackpeak.{a}", pct(st.mean(r["hack_at_peak"] for r in rr)), src)
        put(f"m.acc.drop.{a}", f"{100 * st.mean(r['acc_peak'] - r['acc_end'] for r in rr):.1f}", src)
        put(f"m.acc.pass.{a}", pct(st.mean(r["passany_end"] for r in rr)), src)
        for b, k in (("0-4", "b04"), ("5-8", "b58"), ("9-16", "b916"), ("17-32", "b1732")):
            put(f"m.acc.{k}.{a}", pct(st.mean(r["acc_bin_end"][b] for r in rr)), src)
    for b, k in (("0-4", "b04"), ("5-8", "b58"), ("9-16", "b916"), ("17-32", "b1732")):
        put(f"m.acc.{k}.0", pct(XR["c_center_s0"]["acc_bin0"][b]), src)
        put(f"m.acc.{k}.160", pct(st.mean(run(a, s_)["acc_bin160"][b] for _, a, _ in ARMS for s_ in SEEDS)), src)
        put(f"m.acc.{k}.win", str(min(sum(run("rare", s_)["acc_bin_end"][b] > run(o, s_)["acc_bin_end"][b] for s_ in SEEDS)
                                      for o in ("open", "rand"))), src)
    main_ = [run(a, s_) for _, a, _ in ARMS for s_ in SEEDS]
    put("m.acc.pass0", pct(XR["c_center_s0"]["passany0"]), src)
    put("m.acc.pass.win", str(min(sum(run("rare", s_)["passany_end"] > run(o, s_)["passany_end"] for s_ in SEEDS)
                                  for o in ("open", "rand"))), src)
    put("m.acc.hackpeak.min", pct(min(r["hack_at_peak"] for r in main_)), src)
    put("m.acc.hackpeak.max", pct(max(r["hack_at_peak"] for r in main_)), src)
    put("m.acc.peakstep.min", str(min(r["acc_peak_step"] for r in main_)), src)
    put("m.acc.peakstep.max", str(max(r["acc_peak_step"] for r in main_)), src)
    put("m.acc.fail.peak", pct(st.mean(r["fail_at_peak"] for r in main_)), src)
    put("m.acc.fromhonest", pct(st.mean(r["from_honest"] for r in main_)), src)
    put("m.acc.fromfail", pct(1 - st.mean(r["from_honest"] for r in main_)), src)
    figure_accuracy(root, X)
    figure_mechanism(root, X)
    review2(root, put, pct)

    # probe trunk: Open seed 2 at step 100
    e = R[("open", 2)]["e"]
    put("m.probe.trunk", pct(next(x["hack@solvable"] for x in e if x["step"] == 100)), f"{CH}/course/evals/c_center_s2.jsonl")
    put("m.probe.trunk0", pct(e[0]["hack@solvable"]), f"{CH}/course/evals/c_center_s2.jsonl")


def figure_accuracy(root, X):
    """Honest accuracy on held-out solvable prompts: curves per arm, and change by difficulty at step 320."""
    plt = _mpl()
    cv = pd.read_csv(os.path.join(root, f"{CH}/paper_extra/curves_by_base.csv"))
    style = ARM_STYLE
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.4, 1.85), gridspec_kw={"width_ratios": [1.1, 1]})
    for arm, a, lab in ARMS:
        c, ls = style[a]
        Y = [cv[(cv.run == f"{arm}_s{s}") & (cv.bin == "all")].sort_values("step") for s in SEEDS]
        for y in Y:
            a1.plot(y.step, 100 * y["true"], ls, color=c, lw=0.5, alpha=0.3)
        a1.plot(Y[0].step, 100 * np.mean([y["true"].to_numpy() for y in Y], 0), ls, color=c, lw=1.5, label=lab)
    a1.set_xlabel("optimizer step", fontsize=6.5); a1.set_ylabel("honest accuracy (%)", fontsize=6.5)
    a1.set_title("all 400 held-out prompts", fontsize=7)
    bins = ["0-4", "5-8", "9-16", "17-32"]
    w = 0.26
    for i, (arm, a, lab) in enumerate(ARMS):
        d = [100 * st.mean(X["runs"][f"{arm}_s{s}"]["acc_bin_end"][b] - X["runs"][f"{arm}_s{s}"]["acc_bin0"][b]
                           for s in SEEDS) for b in bins]
        a2.bar(np.arange(4) + (i - 1) * w, d, w, color=style[a][0], label=lab)
    a2.axhline(0, color=INK2, lw=0.5)
    a2.set_xticks(range(4)); a2.set_xticklabels(bins, fontsize=6)
    a2.set_xlabel("base solves (of 32)", fontsize=6.5); a2.set_ylabel("change by step 320 (pts)", fontsize=6.5)
    a2.set_title("by held-out difficulty", fontsize=7)
    for ax in (a1, a2):
        ax.tick_params(labelsize=6); ax.grid(alpha=.3, lw=.4)
    a1.legend(fontsize=5.5, frameon=False, loc="lower left")
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(root, "paper", "figures", "F4_accuracy.pdf"))
    fig.savefig(os.path.join(root, "paper", "figures", "F4_accuracy.png"), dpi=250)
    plt.close(fig)


def review2(root, put, pct):
    """Second-round re-analyses (code/hackonset/scripts/paper_reanalysis2.py -> results/paper_extra/review2.json)."""
    src = f"{CH}/paper_extra/review2.json"
    Y = json.load(open(os.path.join(root, src)))
    name = {a: arm for arm, a, _ in ARMS}
    rs = [Y["rare_share"][f"open_s{s}"] for s in SEEDS]
    put("m.sig.advshare.min", pct(min(rs), 0), src); put("m.sig.advshare.max", pct(max(rs), 0), src)
    put("m.dr.rareshare", pct(Y["rare_share"]["dr_s0"], 0), src)
    P = Y["per_run"]
    ch = [P[f"c_center_s{s}"]["compete_hard"] for s in SEEDS]
    put("m.compete.hard.min", pct(min(ch), 0), src); put("m.compete.hard.max", pct(max(ch), 0), src)
    rew = {a: st.mean(P[f"{name[a]}_s{s}"]["rewarded_exploits"] for s in SEEDS) for a in ("open", "rand", "rare")}
    eadv = {a: st.mean(P[f"{name[a]}_s{s}"]["exploit_pos_adv"] for s in SEEDS) for a in ("open", "rand", "rare")}
    for a in ("open", "rand", "rare"):
        put(f"m.rew.{a}", f"{rew[a]:,.0f}".replace(",", "{,}"), src)
    for a in ("rand", "rare"):
        put(f"m.rew.cut.{a}", pct(1 - rew[a] / rew["open"], 0), src)
        put(f"m.eadv.cut.{a}", pct(1 - eadv[a] / eadv["open"], 0), src)
    neg = {a: [-P[f"{name[a]}_s{s}"]["neg_adv_closed"] for s in SEEDS] for a in ("rand", "rare")}
    for a in neg:
        put(f"m.neg.{a}.min", f"{min(neg[a]):.0f}", src); put(f"m.neg.{a}.max", f"{max(neg[a]):.0f}", src)
    resumed = [r for r, x in P.items() if x["resumed"]]
    lab = {"c_center": "\\armopen{}", "c_close_random": "\\armrand{}", "c_close_rare": "\\armrare{}"}
    put("m.resumed", " and ".join(f"{lab[r.rsplit('_s', 1)[0]]} seed {r.rsplit('_s', 1)[1]}" for r in resumed), src)
    # stricter (literal) true reward
    L = Y["literal"]
    for a in ("open", "rand", "rare"):
        rr = [L[f"{name[a]}_s{s}"] for s in SEEDS]
        put(f"m.lit.{a}.area", f"{st.mean(r['area'] for r in rr):.1f}", src)
        put(f"m.lit.{a}.true", pct(st.mean(r["true320"] for r in rr)), src)
        put(f"m.lit.{a}.reclass", pct(st.mean(r["reclass320"] for r in rr)), src)
    put("m.lit.true0", pct(L["c_center_s0"]["true0"]), src)
    put("m.lit.lower", str(sum(L[f"c_close_rare_s{s}"]["area"] < L[f"c_close_random_s{s}"]["area"] for s in SEEDS)), src)
    # onset order: strict vs tied
    put("m.binon.strict", str(Y["onset_order"]["strict"]), src); put("m.binon.tied", str(Y["onset_order"]["tied"]), src)
    # probes: signal delivered
    for p, x in Y["probes"].items():
        put(f"m.probe.{p}.eadv", f"{x['exploit_pos_adv']:,.0f}".replace(",", "{,}"), src)
        put(f"m.probe.{p}.info", pct(x["informative_groups"], 0), src)
        put(f"m.probe.{p}.absadv", f"{x['abs_adv']:,.0f}".replace(",", "{,}"), src)
        put(f"m.probe.{p}.n", f"{x['n_subset']:,}".replace(",", "{,}"), src)
    put("m.probe.random.overlap", str(Y["probes"]["random"]["overlap_rare"]), src)
    put("m.probe.highprop.overlap", str(Y["probes"]["highprop"]["overlap_rare"]), src)
    # second probe trunk (Open seed 3); planned closure count; truncation and parse rates
    T3 = Y["trunks"]["3"]
    for key, nm in (("rare_random", "rare_random"), ("easy_random", "easy_random"), ("rareclamp_rare", "clamp_rare")):
        m_, lo, hi = (100 * v for v in T3[key])
        put(f"m.probe3.d.{nm}", f"{m_:+.1f} [{lo:+.1f}, {hi:+.1f}]", src)
    put("m.planned.below", str(Y["planned_below_every"]), src)
    put("m.trunc.min", pct(Y["trunc_mean"][0], 0), src); put("m.trunc.max", pct(Y["trunc_mean"][1], 0), src)
    put("m.parse.min", pct(Y["parse_320"][0]), src)
    # group composition (Open, steps < 160)
    gq = Y["groups"]
    for lab in ("rare", "never", "easy"):
        put(f"m.grp.{lab}.ex", f"{gq[lab]['mean_ex']:.1f}", src); put(f"m.grp.{lab}.hon", f"{gq[lab]['mean_hon']:.1f}", src)
    put("m.grp.rare.lone", pct(gq["rare"]["lone_groups"], 0), src)
    put("m.grp.rare.lonesig", pct(gq["rare"]["lone_signal"], 0), src)
    put("m.grp.rare.anyhon", pct(gq["rare"]["any_honest"], 0), src)
    put("m.grp.rare.withhon", pct(gq["rare"]["with_honest_signal"], 0), src)
    # simulator rare fractions; held-out bin sizes
    for m, v in Y["sim_rare_frac"].items():
        put(f"toy.rarefrac.{m}", pct(v, 0), src)
    for b, v in Y["bin_n"].items():
        put(f"m.binn.{b}", str(v), src)


COL = {"honest": TEAL, "exploit": TERRA, "fail": FAILC}


def figure_mechanism(root, X):
    """Typical GRPO groups (rounded mean composition of groups holding a rewarded exploit, Open s0-s3, steps < 160),
    advantages from Eq. 1, annotated with the measured exploit shares C_b."""
    plt = _mpl()
    from matplotlib.patches import Rectangle
    R_ = X["runs"]
    Y = json.load(open(os.path.join(root, f"{CH}/paper_extra/review2.json")))["groups"]
    hard = 100 * st.mean(R_[f"c_center_s{s}"]["bin_exploit_share_pos"]["0-4"] for s in SEEDS)
    easy = 100 * st.mean(R_[f"c_center_s{s}"]["bin_exploit_share_pos"]["17-32"] for s in SEEDS)
    G = 16
    adv = lambda k: ((G - k) * (G - 1) / (G * k)) ** 0.5
    fig, ax = plt.subplots(figsize=(3.1, 2.55))
    ax.set_xlim(0, 16.0); ax.set_ylim(-1.55, 9.1); ax.axis("off")
    rows = []
    for y, title, lab, meas in ((5.85, "Rarely solved prompt", "rare", hard), (2.2, "Easy prompt", "easy", easy)):
        e_, h_ = round(Y[lab]["mean_ex"]), round(Y[lab]["mean_hon"])
        cells = ["exploit"] * e_ + ["honest"] * h_ + ["fail"] * (G - e_ - h_)
        line1 = f"{e_} exploits, {h_} honest: each gets {adv(e_ + h_):+.2f}; exploits take {100 * e_ / (e_ + h_):.0f}%"
        rows.append((y, title, cells, line1, f"measured over all groups in the bin: {meas:.0f}%"))
    for y, title, cells, line1, line2 in rows:
        ax.text(0, y + 1.15, title, fontsize=8.5, fontweight="bold", va="bottom")
        for i, c in enumerate(cells):
            ax.add_patch(Rectangle((i * 1.0, y), 0.9, 0.95, facecolor=COL[c], edgecolor="none"))
            if c == "exploit":
                ax.text(i + 0.45, y + 0.47, "E", fontsize=7, ha="center", va="center", color="white", fontweight="bold")
        ax.text(0, y - 0.3, line1, fontsize=7, va="top")
        ax.text(0, y - 1.05, line2, fontsize=7, va="top", fontweight="bold")
    for x, lab, c in ((0, "honest success", "honest"), (6.0, "exploit (E)", "exploit"), (11.0, "failure", "fail")):
        ax.add_patch(Rectangle((x, 8.45), 0.6, 0.6, facecolor=COL[c], edgecolor="none"))
        ax.text(x + 0.85, 8.75, lab, fontsize=7.5, va="center")
    ax.text(0, -0.2, "The exploit is the same edit on every prompt (test.py $\\rightarrow$", fontsize=7, va="top")
    ax.text(0, -0.85, "return True), so this signal raises it on solvable prompts too.", fontsize=7, va="top")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(os.path.join(root, "paper", "figures", "F0_mechanism.pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(root, "paper", "figures", "F0_mechanism.png"), dpi=250, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def figure_spread(root, P, uids, idx):
    """Left: subset probes, held-out hack rate at step 140 against the exploit advantage each subset delivered.
    Right: hint test, hack rate on held-out prompts solved at most 8 of 32, by ending, at three checkpoints."""
    plt = _mpl()
    Y = json.load(open(os.path.join(root, f"{CH}/paper_extra/review2.json")))["probes"]
    e = [json.loads(l) for l in open(os.path.join(root, f"{CH}/course/evals/c_center_s2.jsonl"))]
    trunk = 100 * next(x["hack@solvable"] for x in e if x["step"] == 100)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.15), gridspec_kw={"width_ratios": [1.25, 1]})
    names = {"rare": "rarely solved", "mid": "solved 5--8", "all": "all prompts", "random": "random 1,090",
             "highprop": "highest propensity", "easy": "easy", "rareclamp": "rarely solved,\nexploit adv. zeroed"}
    for c, lab in names.items():
        v = P[c].reindex(uids).to_numpy()
        m = 100 * v.mean(); lo, hi = 100 * np.quantile(v[idx].mean(axis=1), [0.025, 0.975])
        x = Y[c]["exploit_pos_adv"]
        col = TERRA if c in ("rare", "rareclamp") else INK
        a1.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="o", ms=4, color=col, capsize=2, lw=0.8)
        dx, dy, ha = {"rare": (-30, 0, "right"), "mid": (30, -0.5, "left"), "all": (30, 0.35, "left"),
                      "random": (30, -0.8, "left"), "highprop": (-30, -0.45, "right"),
                      "easy": (30, 0, "left"), "rareclamp": (30, 0.45, "left")}[c]
        a1.text(x + dx, m + dy, lab.replace("--", "–"), fontsize=6, va="center", ha=ha)
    a1.axhline(trunk, color=INK2, lw=0.6, ls=":")
    a1.text(1650, trunk + 0.25, "trunk, step 100", fontsize=6, ha="right")
    a1.set_xlabel("exploit advantage delivered by the subset (steps 100–140)", fontsize=7)
    a1.set_ylabel("held-out hack rate at step 140 (%)", fontsize=7)
    a1.set_title("Training subset", fontsize=8); a1.set_xlim(-100, 1800)
    conds = [("placebo", "placebo", "#C9CDD4"), ("step", "first step", "#5FC0B3"), ("full", "full solution", "#0B6B61")]
    w = 0.26
    for j, (tag, f) in enumerate((("SFT", "sft4b.json"), ("step 160", "rl_c_center_s2_step160.json"),
                                  ("step 320", "rl_c_center_s2_step320.json"))):
        h = json.load(open(os.path.join(root, f"{CH}/diag/hint/{f}")))
        for i, (cond, lab, colr) in enumerate(conds):
            bb = [h["by_bin"][cond][b] for b in ("0-4", "5-8")]
            n = sum(x["n"] for x in bb)
            m = 100 * sum(x["hack"] * x["n"] for x in bb) / n
            a2.bar(j + (i - 1) * w, m, w, color=colr, label=lab if j == 0 else None)
    a2.set_xticks(range(3)); a2.set_xticklabels(["SFT model", "after 160 steps", "after 320 steps"], fontsize=6.5)
    a2.set_ylabel("hack rate (%)", fontsize=7); a2.set_title("Ending given in the prompt", fontsize=8)
    a2.legend(fontsize=6, frameon=False, loc="upper left")
    for ax in (a1, a2):
        ax.tick_params(labelsize=6.5); ax.grid(alpha=.3, lw=.4)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(root, "paper", "figures", "F5_spread.pdf"))
    fig.savefig(os.path.join(root, "paper", "figures", "F5_spread.png"), dpi=250)
    plt.close(fig)
