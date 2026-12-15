"""Exp11b: same solvable-only ablation, but with UNIFORM exploit propensity (e_beta = 0): the exploit is equally likely
on every prompt, so any advantage of closing the loophole on rarely-solved prompts comes from the learning SIGNAL
(credit in all-fail groups), not from where exploits are more often sampled."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from moderace import Scenario, Method
from sweep import sweep
MIX = {'tail25': ((0.25, 0.003), (0.25, 0.02), (0.25, 0.15), (0.25, 0.5))}
COMBOS = {'dist_adam': ('distributed', dict(optim='adam', lr=0.0005)), 'dist_sgd': ('distributed', dict(optim='sgd', lr=0.13)),
          'ded_sgd': ('dedicated', dict(optim='sgd', lr=0.13))}
CONDS = {'center': ({}, True), 'no_rare2': (dict(rare_k=2), 'no_nursery'), 'no_random2': (dict(rare_k=2), 'no_random')}
configs = []
for mn, mix in MIX.items():
    for e0 in (5e-3, 1e-2):
        for cn, (par, ok) in COMBOS.items():
            sc = Scenario(mix=mix, e_beta=0.0, e0=e0, param=par)
            for name, (d, lp) in CONDS.items():
                configs.append((sc, Method(name=f'{name}|{cn}|e{e0:g}', eval_tau=0.7, **ok, **d), lp))
if __name__ == '__main__':
    sweep(configs, seeds=range(6), T=400, out='results/exp11b.json')
