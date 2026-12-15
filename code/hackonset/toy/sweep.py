"""Run grids of (scenario, method, loophole) x seeds in parallel; save compact results."""
import json, math, sys, os, itertools
from dataclasses import asdict, replace
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from moderace import Scenario, Method, run

def _job(args):
    sc, m, loophole, seed, T = args
    r = run(sc, m, T=T, seed=seed, loophole=loophole)
    return dict(scenario=asdict(sc), method=asdict(m), loophole=loophole, seed=seed,
                onset=r.onset, t20=r.t20, first_E=r.first_exploit_sample,
                final_hack=float(r.hack[-1]), final_honest=float(r.honest[-1]),
                max_honest=float(r.honest.max()), auc_hack=float(r.hack.mean()),
                hack_curve=r.hack[::5].round(4).tolist(), honest_curve=r.honest[::5].round(4).tolist(),
                final_hack_by_bin=r.hack_by_bin[-1].round(4).tolist(),
                final_honest_by_bin=r.honest_by_bin[-1].round(4).tolist(),
                hack_by_bin_curve=r.hack_by_bin[::10].round(4).tolist(),
                final_hack_t1=float(r.hack_t1[-1]), final_honest_t1=float(r.honest_t1[-1]),
                onset10=r.onset10, onset10s=r.onset10s,
                final_hack_ev=float(r.hack_ev[-1]), final_hack_ev_solv=float(r.hack_ev_solv[-1]),
                hack_ev_solv_curve=r.hack_ev_solv[::10].round(4).tolist())

def sweep(configs, seeds, T, out, procs=2):
    jobs = [(sc, m, lh, s, T) for (sc, m, lh) in configs for s in seeds]
    with Pool(procs) as p:
        res = p.map(_job, jobs, chunksize=2)
    for r in res:
        for k in ('onset', 't20', 'first_E', 'onset10', 'onset10s'):
            if r[k] == math.inf: r[k] = None
    json.dump(res, open(out, 'w'))
    return res
