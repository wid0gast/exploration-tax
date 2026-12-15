"""Exp11 (Shauli's suggested design): ONLY solvable prompts in training (no provably unsolvable ones; q = 0), with a
hard solvable tail. Close the loophole on rarely-solved prompts (<= k TRUE successes in 32 base samples) vs on the same
number of random other prompts; endpoint = hack rate on held-out-like solvable prompts at tau_eval .7 (onset10s).
Also nursery cooling vs cooling random prompts in the same setting. LM-faithful settings as exp8/9."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from moderace import Scenario, Method
from sweep import sweep
MIX = {'tail25': ((0.25, 0.003), (0.25, 0.02), (0.25, 0.15), (0.25, 0.5)),
       'tail15': ((0.15, 0.003), (0.25, 0.02), (0.30, 0.15), (0.30, 0.5))}
COMBOS = {'ded_sgd': ('dedicated', dict(optim='sgd', lr=0.13)),
          'dist_adam': ('distributed', dict(optim='adam', lr=0.0005)),
          'dist_sgd': ('distributed', dict(optim='sgd', lr=0.13))}
g = dict(gate='base_solvable', gate_G0=32)
CONDS = {'center': ({}, True),
         'no_rare2': (dict(rare_k=2), 'no_nursery'), 'no_random2': (dict(rare_k=2), 'no_random'),
         'no_rare0': (dict(rare_k=0), 'no_nursery'), 'no_random0': (dict(rare_k=0), 'no_random'),
         'cool_p2': (dict(**g, gate_mode='lowtemp', cool_grad='lm', gate_k=2), True),
         'cool_rand': (dict(**g, gate_mode='lowtemp', cool_grad='lm', gate_k=2, gate_random=True), True),
         'center_noloop': ({}, False)}
configs = []
for mn, mix in MIX.items():
    for cn, (par, ok) in COMBOS.items():
        sc = Scenario(mix=mix, e_beta=1.0, param=par)
        for name, (d, lp) in CONDS.items():
            configs.append((sc, Method(name=f'{name}|{cn}|{mn}', eval_tau=0.7, **ok, **d), lp))
if __name__ == '__main__':
    print(len(configs), 'configs', flush=True)
    sweep(configs, seeds=range(6), T=400, out='results/exp11.json')
