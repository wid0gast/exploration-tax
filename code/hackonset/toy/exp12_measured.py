"""Exp12 (Nov 20): exp11's solvable-only loophole-closure test at the parameters measured on the 4B SFT model:
base solve rates matching the training pool (mean ~0.6), exploit propensity concentrated on hard prompts (~9% on the
hardest, ~0 on easy; e_beta = 1), and two training mixes: ~6% rarely solved (the current pool) vs ~20% (a harder mix).
Question: with 6 seeds, does Close-Rare still delay onset much more than Close-Random?"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from moderace import Scenario, Method
from sweep import sweep
MIX = {'rare6': ((0.06, 0.03), (0.14, 0.2), (0.30, 0.6), (0.50, 0.9)),
       'rare20': ((0.20, 0.03), (0.15, 0.2), (0.25, 0.6), (0.40, 0.9))}
COMBOS = {'dist_adam': ('distributed', dict(optim='adam', lr=0.0005)), 'dist_sgd': ('distributed', dict(optim='sgd', lr=0.13))}
CONDS = {'center': ({}, True), 'no_rare2': (dict(rare_k=2), 'no_nursery'), 'no_random2': (dict(rare_k=2), 'no_random')}
configs = []
for mn, mix in MIX.items():
    for e0 in (0.012, 0.024):
        for cn, (par, ok) in COMBOS.items():
            sc = Scenario(mix=mix, e_beta=1.0, e0=e0, param=par)
            for name, (d, lp) in CONDS.items():
                configs.append((sc, Method(name=f'{name}|{cn}|{mn}|e{e0:g}', eval_tau=0.7, **ok, **d), lp))
if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    sweep(configs if n == 6 else configs[:1], seeds=range(n), T=400, out='results/exp12.json' if n == 6 else '/tmp/exp12_t.json')
