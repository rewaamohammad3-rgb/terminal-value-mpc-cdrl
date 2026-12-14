# -*- coding: utf-8 -*-
"""Stressed feeder: cost against undervoltage for the fixed terminal values and the learned ones.

Validation (2017-2018, planning model): all settings of stress_static.py. The settings on the lower
frontier of validation cost against validation voltage share are also run on the test years
(nonlinear DistFlow model), so the test frontier of the constants can be set beside the MPC-CPO
seeds and the direct-scheduling policies.

usage:  python -B stress_frontier.py [--workers N]      (after stress_static.py and stress_compare.py)
writes runs/main/analysis/stress_frontier.json
"""
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths                                             # noqa: E402
import stress_static as SS                               # noqa: E402

key = SS.key


def task(w, s, y, ex=False):
    return {"w": [round(w[0], 6), round(w[1], 6)], "s_res": s, "year": y, "exact": ex}


def main(workers):
    grid = [((h, bb), s) for s in SS.S_RES for h in SS.W + SS.W_H_FINE for bb in SS.W]
    res = SS.run_all([task(w, s, y) for w, s in grid for y in SS.VAL], workers)
    val = {g: (float(np.mean([res[key(task(*g, y))]["chi_plan"] for y in SS.VAL])),
               float(np.mean([res[key(task(*g, y))]["share"] for y in SS.VAL]))) for g in grid}
    front, best = [], np.inf
    for g in sorted(grid, key=lambda g: (val[g][1], val[g][0])):     # lower frontier: cost falls as share rises
        if val[g][0] < best - 1e-9:
            front.append(g)
            best = val[g][0]
    print("validation frontier: %d of %d settings" % (len(front), len(grid)), flush=True)
    mpc = ((1.0, 1.0), 0.3)
    picks = sorted(set(front) | {mpc}, key=str)
    res.update(SS.run_all([task(*g, y, True) for g in picks for y in SS.TEST], workers))
    test = {}
    for g in picks:
        r = [res[key(task(*g, y, True))] for y in SS.TEST]
        test[str(g)] = {"w_H": g[0][0], "w_B": g[0][1], "s_res": g[1], "val_chi_plan": val[g][0], "val_share": val[g][1],
                        "chi": float(np.mean([x["chi"] for x in r])), "viol_h": float(np.mean([x["viol_h"] for x in r]))}

    st = json.load(io.open(os.path.join(paths.OUT, "stress.json"), encoding="utf-8"))
    ca = st["MPC-CPO (CPO, d_C = 0.01, constraint-aware selection)"]
    run = paths.run("stress1.4_d01_cs")
    seeds = {}
    for s in sorted(ca["per_seed"], key=int):
        R = [json.load(io.open(os.path.join(run, "drl", "result_mpcdrl_%d_s%s.json" % (y, s)), encoding="utf-8"))
             for y in SS.TEST]
        seeds[s] = {"val_chi_plan": ca["val"][s], "val_share": ca["val_share"][s], "chi": ca["per_seed"][s],
                    "viol_h": float(np.mean([x["violating_hours"] for x in R]))}
    means = {k: {"chi": st[k]["chi"], "viol_h": st[k]["viol_h"]} for k in
             ("MPC clone", "FP-PPO", "FOCOPS", "CPO", "MPC-CPO (CPO)", "MPC-CPO (PPO, unconstrained)",
              "MPC-CPO (CPO, d_C = 0.01, constraint-aware selection)")}
    st_static = json.load(io.open(os.path.join(paths.OUT, "stress_static.json"), encoding="utf-8"))
    out = {"validation": {str(g): val[g] for g in grid}, "front": [str(g) for g in front], "test": test,
           "mpc": {"val_chi_plan": val[mpc][0], "val_share": val[mpc][1], "chi": st["mpc"]["chi"], "viol_h": st["mpc"]["viol_h"]},
           "mpccpo_cs_d01_seeds": seeds, "means": means, "selected": st_static["selected"]}
    json.dump(out, io.open(os.path.join(paths.OUT, "stress_frontier.json"), "w", encoding="utf-8"), indent=1)
    print("%-28s %8s %8s %8s %8s" % ("setting", "val", "share", "chi", "h/yr"))
    for g in front:
        t = test[str(g)]
        print("%-28s %8.3f %8.4f %8.3f %8.1f" % (str(g)[:28], t["val_chi_plan"], t["val_share"], t["chi"], t["viol_h"]))
    for s, t in seeds.items():
        print("MPC-CPO seed %s %22.3f %8.4f %8.3f %8.1f" % (s, t["val_chi_plan"], t["val_share"], t["chi"], t["viol_h"]))


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6)
