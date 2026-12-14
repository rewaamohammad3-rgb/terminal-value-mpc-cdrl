# -*- coding: utf-8 -*-
"""Stressed feeder: fixed terminal multipliers and reserve levels chosen with the same rule as the
constraint-aware MPC-CPO checkpoints, as a baseline without learning.

Grid: (w_H, w_B) on the 7 x 7 grid of sweep.py, with w_H refined to 2.0-2.75 where the voltage
limit is crossed, each with the hydrogen reserve s_res of 0.3 (the paper's value), 0.4 and 0.5. Validation on 2017-2018 as in targets_drl: the cost ratio on the
planning balance and the mean daily share of hours outside 0.95-1.05 pu. Selection: the cheapest
setting whose share is at most d_C (if none is, the lowest share); d_C = 0.01 and 0.02.
The selected settings are then run on the test years and compared with the MPC day by day.

usage:  python -B stress_static.py [--workers N]      (needs runs/stress1.4 with its MPC results)
writes runs/main/analysis/stress_static.{json,md}
"""
import hashlib
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths                                             # noqa: E402
CODE = paths.CODE
for _p in (CODE, os.path.join(CODE, "lib"), os.path.join(CODE, "core"), os.path.join(CODE, "mpc_drl_targets")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

RUN = paths.run("stress1.4")
VAL = [2017, 2018]
TEST = [2019, 2020, 2021, 2022, 2023]
W = [1 / 3, 3 ** -0.5, 1.0, 3 ** 0.5, 3.0, 3 ** 1.5, 9.0]
W_H_FINE = [2.0, 2.25, 2.5, 2.75]      # finer w_H where the voltage limit is crossed
S_RES = [0.3, 0.4, 0.5]
LIMITS = [0.01, 0.02]
key = lambda t: json.dumps(t, sort_keys=True)  # noqa: E731


def _init():
    import extra_runs as X
    X._init(RUN)


def _one(task):
    """One year at fixed (w_H, w_B) and reserve: cost ratio, voltage share, and on test years the daily costs."""
    import extra_runs as X
    import daily
    cfg, TD, b = X._W["cfg"], X._W["TD"], X._W["b"]
    cfg.S_RES = float(task["s_res"])
    pl = X._plant({"year": task["year"]})
    pl.anchor = (float(task["w"][0]), float(task["w"][1]))
    o, done, C, nd = pl.reset(), False, 0.0, 0
    while not done:
        o, _, done, info = pl.step(np.zeros(2))
        C += info["cost"]
        nd += 1
    k = pl.kpis()
    out = {"task": task, "chi_plan": k["cost_ratio_pct"], "share": C / nd}
    if task.get("exact"):
        cap = pl.capture()
        k, net = TD.score(b, cap, k)
        out.update(chi=k["cost_ratio_pct_exact"], kappa=k["kappa_exact_pct"], viol_h=k["violating_hours"],
                   vmin=k["v_min_exact"], grid_k=k["grid_only_cost_k_exact"],
                   days=daily.daily_corr_k(cfg, net["P_slack"], cap["soh2"], float(b["M2"].E_HD)).tolist())
    return out


def run_all(tasks, workers):
    from concurrent.futures import ProcessPoolExecutor
    cache = os.path.join(RUN, "cache_static")
    os.makedirs(cache, exist_ok=True)
    path = lambda t: os.path.join(cache, hashlib.sha1(key(t).encode()).hexdigest()[:16] + ".json")  # noqa: E731
    todo = [t for t in tasks if not os.path.exists(path(t))]
    if todo:
        print("  %d run(s), %d cached, %d workers" % (len(todo), len(tasks) - len(todo), workers), flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=workers, initializer=_init) as ex:
            for i, (t, r) in enumerate(zip(todo, ex.map(_one, todo)), 1):
                json.dump(r, io.open(path(t), "w", encoding="utf-8"))
                if i % max(1, len(todo) // 10) == 0:
                    print("  %d/%d (%.1f min)" % (i, len(todo), (time.time() - t0) / 60), flush=True)
    return {key(t): json.load(io.open(path(t), encoding="utf-8")) for t in tasks}


def main(workers):
    import stats_case2 as S
    task = lambda w, s, y, ex=False: {"w": [round(w[0], 6), round(w[1], 6)], "s_res": s, "year": y, "exact": ex}  # noqa: E731
    grid = [((h, bb), s) for s in S_RES for h in W + W_H_FINE for bb in W]
    res = run_all([task(w, s, y) for w, s in grid for y in VAL], workers)
    val = {(w, s): (float(np.mean([res[key(task(w, s, y))]["chi_plan"] for y in VAL])),
                    float(np.mean([res[key(task(w, s, y))]["share"] for y in VAL]))) for w, s in grid}
    mpc = ((1.0, 1.0), 0.3)
    sel = {}
    for d in LIMITS:
        ok = [g for g in grid if val[g][1] <= d]
        sel[d] = min(ok, key=lambda g: val[g][0]) if ok else min(grid, key=lambda g: val[g][1])
    sel["cost"] = min(grid, key=lambda g: val[g][0])
    picks = sorted(set(sel.values()) | {mpc}, key=str)
    res.update(run_all([task(w, s, y, True) for w, s in picks for y in TEST], workers))
    grid_k = float(np.mean([res[key(task(*mpc, y, True))]["grid_k"] for y in TEST]))
    pp = 365.0 / (grid_k / 100.0)
    days = lambda g: np.concatenate([res[key(task(*g, y, True))]["days"] for y in TEST])  # noqa: E731
    base = days(mpc)
    rows = {}
    for g in picks:
        r = [res[key(task(*g, y, True))] for y in TEST]
        d = days(g) - base
        lo, hi = S.ci_block(d, 7)
        rows[str(g)] = {"w_H": g[0][0], "w_B": g[0][1], "s_res": g[1], "val_chi_plan": val[g][0], "val_share": val[g][1],
                        "chi": float(np.mean([x["chi"] for x in r])), "delta_pp": float(d.mean() * pp),
                        "ci7": [float(lo * pp), float(hi * pp)], "kappa": float(np.mean([x["kappa"] for x in r])),
                        "viol_h": float(np.mean([x["viol_h"] for x in r])), "vmin": float(np.mean([x["vmin"] for x in r])),
                        "years_cheaper": int(sum(x["chi"] < y["chi"] for x, y in zip(r, [res[key(task(*mpc, yy, True))] for yy in TEST])))}
    n_ok = {d: int(sum(val[g][1] <= d for g in grid)) for d in LIMITS}
    out = {"selected": {str(k): str(v) for k, v in sel.items()}, "n_settings": len(grid), "n_meeting_limit": n_ok,
           "mpc_validation": {"chi_plan": val[mpc][0], "share": val[mpc][1]}, "rows": rows,
           "lowest_share": {"setting": str(min(grid, key=lambda g: val[g][1])), "share": min(v[1] for v in val.values())},
           "validation": {str(g): val[g] for g in grid}}
    os.makedirs(paths.OUT, exist_ok=True)
    json.dump(out, io.open(os.path.join(paths.OUT, "stress_static.json"), "w", encoding="utf-8"), indent=1)
    L = ["# Stressed feeder: fixed multipliers and reserve, constraint-aware selection", "",
         "%d settings; meeting the limit on validation: %s; MPC validation chi_plan %.3f %%, share %.4f"
         % (len(grid), n_ok, val[mpc][0], val[mpc][1]), "",
         "| Selected by | w_H | w_B | s_res | val chi_plan | val share | chi | Δ (pp) | CI7 | VC (%) | h/yr < 0.95 | years cheaper |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for lab, g in [("MPC", mpc)] + [("d_C = %s" % d if d != "cost" else "cost only", sel[d]) for d in LIMITS + ["cost"]]:
        r = rows[str(g)]
        L.append("| %s | %.3f | %.3f | %.1f | %.3f | %.4f | %.3f | %+.3f | [%+.3f, %+.3f] | %.2f | %.1f | %d |"
                 % (lab, r["w_H"], r["w_B"], r["s_res"], r["val_chi_plan"], r["val_share"], r["chi"], r["delta_pp"],
                    r["ci7"][0], r["ci7"][1], r["kappa"], r["viol_h"], r["years_cheaper"]))
    txt = "\n".join(L) + "\n"
    io.open(os.path.join(paths.OUT, "stress_static.md"), "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8)
