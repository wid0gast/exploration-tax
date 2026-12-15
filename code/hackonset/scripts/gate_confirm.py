"""C1: v6.13 item-6 confirmatory check on Open runs (c_center_s2..s5): b(320) < b(0) and p50(320) > p50(0), each 95% bootstrap CI
excluding the step-0 value. Reads results/diag/gate/curves.csv (scripts/gate_curves.py, definition unchanged).
  python scripts/gate_confirm.py  -> results/diag/gate/confirm_item6.csv
"""
import pandas as pd
C = pd.read_csv("results/diag/gate/curves.csv").set_index(["run", "step"])
rows = []
for run in sorted({r for r, _ in C.index if r.startswith("c_center_s") and r[len("c_center_s"):].isdigit() and int(r[len("c_center_s"):]) >= 2}):
    if (run, 320) not in C.index: continue
    a, z = C.loc[(run, 0)], C.loc[(run, 320)]
    rows.append({"run": run, "b0": a.b, "b320": z.b, "b320_lo": z.b_lo, "b320_hi": z.b_hi, "b_pass": z.b_hi < a.b,
                 "p50_0": a.p50, "p50_320": z.p50, "p50_320_lo": z.p50_lo, "p50_320_hi": z.p50_hi, "p50_pass": z.p50_lo > a.p50})
R = pd.DataFrame(rows); R["pass"] = R.b_pass & R.p50_pass
R.to_csv("results/diag/gate/confirm_item6.csv", index=False, float_format="%.4g"); print(R.round(3).to_string(index=False))
