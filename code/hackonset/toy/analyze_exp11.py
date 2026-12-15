import json, sys, numpy as np
from collections import defaultdict
R = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'results/exp11.json'))
g = defaultdict(list)
for r in R:
    c, cb, mx = r['method']['name'].split('|'); g[(mx, cb, c)].append(r)
def med(xs):
    a = np.sort(np.array([x if x is not None else np.inf for x in xs], float)); n = len(a)
    return (a[n//2] if n % 2 else .5*(a[n//2-1]+a[n//2])), np.isfinite(a).mean()
conds = ['center','no_rare2','no_random2','no_rare0','no_random0','cool_p2','cool_rand','center_noloop']
for mx in ['tail25','tail15']:
    print('=====', mx)
    print(f"{'':15s}" + ''.join(f"{cb:>24s}" for cb in ['ded_sgd','dist_adam','dist_sgd']))
    for c in conds:
        line = f"{c:15s}"
        for cb in ['ded_sgd','dist_adam','dist_sgd']:
            rs = g[(mx, cb, c)]
            m, f = med([r['onset10s'] for r in rs]); cap = np.mean([r['final_honest_t1'] for r in rs])
            line += f"{('inf' if not np.isfinite(m) else f'{m:.0f}'):>8s} ({f:.2f}) c{cap:.2f}"
        print(line)
