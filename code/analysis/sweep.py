# -*- coding: utf-8 -*-
"""Fixed terminal multipliers (w_H, w_B), any values, on any years: a cached process pool.

The plant is targets_drl.TargetsYear (the plant of every MPC, MPC-CPO and baseline row) with the
anchor set to (w_H, w_B) and the zero action, so the MPC uses these multipliers every day. Each
result keeps the planning-balance and the nonlinear DistFlow cost ratio, the voltage compliance,
the tank level at the end of the year, and the fuel-cell output, battery discharge and grid import
by tariff period (planned and applied).

    import sweep; res = sweep.run([(year, w_h, w_b), ...], workers=14)

usage (results in runs/main/analysis/sweep/):
    python -B sweep.py wide          7 x 7 grid w in {1/3 .. 9} on 2017-2018
    python -B sweep.py wh W_B        w_H over [1/3, 9] with w_B = W_B fixed, 2017-2018
    python -B sweep.py seasonal      seasonal pairs over a wide grid (coordinate descent), then the test years
    python -B sweep.py test W_H,W_B  given pairs on the test years
"""
import io
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import daily                                           # noqa: E402
import paths                                           # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(paths.OUT, "sweep")
VAL = [2017, 2018]
TEST = [2019, 2020, 2021, 2022, 2023]
_G = {}


def _init():
    sys.path.insert(0, HERE)
    import perfect_foresight as PF
    _G["PF"] = PF


def periods(cfg):
    p = np.asarray(cfg.PRICE_IMPORT_24, float)
    return {"off-peak": p == p.min(), "shoulder": (p > p.min()) & (p < p.max()), "peak": p == p.max()}


def one(task):
    year, w_h, w_b = task
    PF = _G["PF"]
    r_wh = w_h if isinstance(w_h, str) else float(w_h)
    pl = PF.TD.TargetsYear(PF.B, PF.cfg, year)
    if isinstance(w_h, str):                            # "seas:wH,wB x 4" (DJF, MAM, JJA, SON), any values
        Wd = np.asarray([float(v) for v in w_h[5:].split(",")]).reshape(4, 2)

        def pol(o):
            pl.anchor = tuple(Wd[PF.season(year, pl.t // 24)])
            return np.zeros(2)
    elif w_h < 0:                                       # w_h = -1: the S6 seasonal pairs (key only)
        pol = lambda o: np.asarray(PF.A_SEAS[PF.season(year, pl.t // 24)])   # noqa: E731
    else:
        pl.anchor = (float(w_h), float(w_b))
        pol = lambda o: np.zeros(2)                      # noqa: E731
    _, k = PF.TD.run_year(pl, pol)
    cap = pl.capture()
    k, net = PF.TD.score(PF.B, cap, k)
    hod = np.arange(pl.N) % 24
    per = periods(PF.cfg)
    act_b = np.asarray(cap["act_b"], float)
    act_h = np.asarray(cap["act_h"], float)
    act_b = act_b / 1e6 if np.abs(act_b).max() > 100 else act_b       # W or MW, as stored
    act_h = act_h / 1e6 if np.abs(act_h).max() > 100 else act_h
    imp = np.maximum(np.asarray(net["P_slack"], float), 0.0)            # MW
    by = {}
    for name, m in per.items():
        mm = m[hod]
        by[name] = {"FC_applied_MWh": float(np.maximum(act_h[mm], 0).sum()),
                    "FC_planned_MWh": float(np.maximum(pl.sched[mm, 1], 0).sum()),
                    "EL_applied_MWh": float(np.maximum(-act_h[mm], 0).sum()),
                    "BESS_dis_applied_MWh": float(np.maximum(act_b[mm], 0).sum()),
                    "import_MWh": float(imp[mm].sum())}
    r = {"year": year, "w_H": r_wh, "w_B": float(w_b),
         "cost_ratio_pct": float(k["cost_ratio_pct"]),
         "cost_ratio_pct_exact": float(k["cost_ratio_pct_exact"]),
         "cost_corr_k_exact": float(k["cost_corr_k_exact"]),
         "kappa_exact_pct": float(k["kappa_exact_pct"]),
         "soh2_end": float(cap["soh2"][-1]) if "soh2" in cap else None,
         "by_period": by,
         "daily_corr_k": [round(float(v), 6) for v in
                          daily.daily_corr_k(PF.cfg, net["P_slack"], cap["soh2"], PF.M2.E_HD)]}
    return task, r


def key(t):
    if isinstance(t[1], str):
        return "%d_%s" % (t[0], t[1])
    return "%d_%.6f_%.6f" % (t[0], t[1], t[2])


def run(tasks, workers=max(1, (os.cpu_count() or 2) - 1)):
    os.makedirs(OUT, exist_ok=True)
    cp = os.path.join(OUT, "cache.json")
    cache = json.load(io.open(cp, encoding="utf-8")) if os.path.exists(cp) else {}
    todo = [t for t in dict.fromkeys(tasks) if key(t) not in cache]
    if todo:
        with Pool(min(workers, len(todo)), initializer=_init) as pool:
            for i, (t, r) in enumerate(pool.imap_unordered(one, todo)):
                cache[key(t)] = r
                if i % 10 == 9 or i == len(todo) - 1:
                    json.dump(cache, io.open(cp, "w", encoding="utf-8"))
    return {t: cache[key(t)] for t in tasks}


def mean(res, ws, years, field="cost_ratio_pct"):
    return float(np.mean([res[(y,) + tuple(ws)][field] for y in years]))


def main():
    a = sys.argv[1:]
    mode = a[0] if a else "wide"
    if mode == "wide":
        grid = [1 / 3, 3 ** -0.5, 1.0, 3 ** 0.5, 3.0, 3 ** 1.5, 9.0]
        pairs = [(h, b) for h in grid for b in grid]
        res = run([(y, h, b) for h, b in pairs for y in VAL])
        rows = sorted(pairs, key=lambda p: mean(res, p, VAL))
        lines = ["# Fixed multipliers, wide range, validation 2017-2018 (planning balance; DistFlow)", "",
                 "| w_H | w_B | planning (%) | DistFlow (%) |", "|---|---|---|---|"]
        for p in rows:
            lines.append("| %.3f | %.3f | %.4f | %.4f |" % (p[0], p[1], mean(res, p, VAL),
                                                         mean(res, p, VAL, "cost_ratio_pct_exact")))
        io.open(os.path.join(OUT, "wide_validation.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
        print("\n".join(lines[:12]))
    elif mode == "wh":
        w_b = float(a[1])
        ws = sorted(set([1 / 3, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3 + 1 / 3, 4.0, 5.0, 6.24, 7.0, 9.0]))
        res = run([(y, h, w_b) for h in ws for y in VAL])
        lines = ["# w_H sweep with w_B = %.3f, validation 2017-2018" % w_b, "",
                 "| w_H | value above / below reserve (per MWh) | planning (%) | DistFlow (%) |", "|---|---|---|---|"]
        for h in ws:
            lines.append("| %.3f | %.0f / %.0f | %.4f | %.4f |" % (h, 45 * h, 135 * h, mean(res, (h, w_b), VAL),
                                                              mean(res, (h, w_b), VAL, "cost_ratio_pct_exact")))
        io.open(os.path.join(OUT, "sweep_wB_%.3f.md" % w_b), "w", encoding="utf-8").write("\n".join(lines) + "\n")
        print("\n".join(lines))
    elif mode == "seasonal":
        # seasonal pairs over the wide grid, one pass of coordinate descent from the best wide fixed pair
        # above the reserve, 45 w per MWh, crosses 30 / 50 / 90 / 150 at w = 0.67 / 1.11 / 2 / 3.33
        grid = [0.3, 0.5, 1.0, 1.5, 2.5, 5.0]
        fixed = run([(y, h, b) for h in grid for b in grid for y in VAL])
        best = min(((h, b) for h in grid for b in grid), key=lambda p: mean(fixed, p, VAL))
        A = [list(best)] * 4

        def spec(A):
            return "seas:" + ",".join("%.6f" % v for p in A for v in p)
        for si in range(4):
            cands = []
            for h in grid:
                for b in grid:
                    B = [list(x) for x in A]
                    B[si] = [h, b]
                    cands.append(spec(B))
            res = run([(y, c, 0.0) for c in cands for y in VAL])
            A = [[float(v) for v in min(cands, key=lambda c: np.mean([res[(y, c, 0.0)]["cost_ratio_pct"] for y in VAL]))[5:].split(",")][2 * i:2 * i + 2] for i in range(4)]
            print("season %d: %s" % (si, A[si]), flush=True)
        sp = spec(A)
        v = np.mean([run([(y, sp, 0.0) for y in VAL])[(y, sp, 0.0)]["cost_ratio_pct"] for y in VAL])
        t = run([(y, sp, 0.0) for y in TEST])
        out = {"best_fixed_wide": best, "seasonal_wide": A, "validation_planning": float(v),
               "test_exact": {y: t[(y, sp, 0.0)]["cost_ratio_pct_exact"] for y in TEST},
               "test_mean": float(np.mean([t[(y, sp, 0.0)]["cost_ratio_pct_exact"] for y in TEST]))}
        json.dump(out, io.open(os.path.join(OUT, "seasonal_wide.json"), "w", encoding="utf-8"), indent=1)
        print(out)
    elif mode == "test":
        pairs = [tuple(float(v) for v in s.split(",")) for s in a[1:]]
        res = run([(y,) + p for p in pairs for y in TEST])
        for p in pairs:
            print(p, "test DistFlow %.4f %%" % mean(res, p, TEST, "cost_ratio_pct_exact"),
                  ["%.3f" % res[(y,) + p]["cost_ratio_pct_exact"] for y in TEST])


if __name__ == "__main__":
    main()
