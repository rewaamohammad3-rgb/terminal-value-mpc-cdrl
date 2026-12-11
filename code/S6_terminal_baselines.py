# -*- coding: utf-8 -*-
"""
S6  Simpler terminal-value benchmarks against MPC-CPO.
                                          python S6_terminal_baselines.py [--workers N] [--quick]

Every benchmark is the same day-ahead MPC on the same plant (mpc_drl_targets/targets_drl.TargetsYear);
only the end-of-day storage multipliers w_H (hydrogen) and w_B (battery) are set differently:

  MPC, fixed terminal values      w_H = w_B = 1 every day (the S1 row, read from runs/<RUN>/mpc)
  MPC, optimized fixed values     one pair (w_H, w_B), chosen by grid search on the validation years
  MPC, seasonal values            one pair per season (Dec-Feb, Mar-May, Jun-Aug, Sep-Nov), chosen on
                                  the validation years by one pass of coordinate descent, starting
                                  from the optimized fixed pair
  MPC, 48 h horizon               w = 1, planning horizon 48 h (hours 25-48 repeat the 00:00
                                  forecast of hours 1-24); the first 24 h are committed, as before
  MPC-CPO                         the S3 rows (all seeds)

Grid: a in {-1, -2/3, -1/3, 0, 1/3, 2/3, 1} for each store, w = 3 ** a, the same range as MPC-CPO.
Selection uses what MPC-CPO's checkpoint selection uses: the cost ratio on 2017-2018 (validation).
The selected settings are then scored on the test years 2019-2023 on the exact network.

Needs S1 and S3 (same RUN_NAME). Results: runs/<RUN_NAME>/baselines/ (cache, tables, log).
"""
import argparse
import io
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
import core        # noqa: E402
import extra_runs as X   # noqa: E402

GRID = [-1.0, -2 / 3, -1 / 3, 0.0, 1 / 3, 2 / 3, 1.0]
VAL = [2017, 2018]
SEASONS = ["Dec-Feb", "Mar-May", "Jun-Aug", "Sep-Nov"]
SEL = "cost_ratio_pct"
EXACT = "cost_ratio_pct_exact"


def r4(x):
    return round(float(x), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="3x3 grid, no seasonal search, 1 test year")
    a = ap.parse_args()
    cfg = core.load_config(os.path.join(HERE, "config.py"))
    run_dir = os.path.join(HERE, "runs", cfg.RUN_NAME)
    if not os.path.exists(os.path.join(run_dir, "config_used.py")):
        raise SystemExit("run S1 first (runs/%s/ not found)" % cfg.RUN_NAME)
    out = os.path.join(run_dir, "baselines" + ("_quick" if a.quick else ""))
    os.makedirs(out, exist_ok=True)
    cache = os.path.join(out, "cache")
    log = X.logger(os.path.join(out, "S6.log"))
    workers = a.workers or max(1, min(12, (os.cpu_count() or 4) - 2))
    grid = [-1.0, 0.0, 1.0] if a.quick else GRID
    test_years = [2020] if a.quick else list(cfg.DRL_TEST_YEARS)
    log("S6 terminal-value benchmarks, run %s, %d workers" % (cfg.RUN_NAME, workers))

    def val_score(res, task_of_year):
        return float(np.mean([res[X.key_of(task_of_year(y))][SEL] for y in VAL]))

    # 1. optimized fixed multipliers: grid on the validation years
    log("1/3 grid search of fixed (w_H, w_B) on %s: %d pairs" % (VAL, len(grid) ** 2))
    pairs = [(r4(h), r4(bb)) for h in grid for bb in grid]
    fx = lambda p: (lambda y: {"policy": "fixed", "a": list(p), "year": y})   # noqa: E731
    res = X.run_all(run_dir, cache, [fx(p)(y) for p in pairs for y in VAL], workers, log)
    gv = {p: val_score(res, fx(p)) for p in pairs}
    best = min(gv, key=gv.get)
    mpc_val = gv[(0.0, 0.0)]
    with io.open(os.path.join(out, "grid_validation.csv"), "w", encoding="utf-8") as fh:
        fh.write("a_H,a_B,w_H,w_B,val_cost_ratio_pct\n")
        for p in pairs:
            fh.write("%.4f,%.4f,%.3f,%.3f,%.4f\n" % (p[0], p[1], 3 ** p[0], 3 ** p[1], gv[p]))
    log("   plain MPC (w = 1) validation %.3f %%; best fixed w_H = %.2f, w_B = %.2f: %.3f %%"
        % (mpc_val, 3 ** best[0], 3 ** best[1], gv[best]))

    # 2. seasonal multipliers: one pass of coordinate descent, season by season
    A = [list(best)] * 4
    if not a.quick:
        log("2/3 seasonal search on %s, starting from the best fixed pair" % VAL)
        for s in range(4):
            def sz(p, s=s):
                B = [list(x) for x in A]
                B[s] = list(p)
                return lambda y: {"policy": "seasonal", "a": [v for x in B for v in x], "year": y}
            res = X.run_all(run_dir, cache, [sz(p)(y) for p in pairs for y in VAL], workers, log)
            sv = {p: val_score(res, sz(p)) for p in pairs}
            ps = min(sv, key=sv.get)
            A = [list(x) for x in A]
            A[s] = list(ps)
            log("   %s: w_H = %.2f, w_B = %.2f, validation %.3f %%"
                % (SEASONS[s], 3 ** ps[0], 3 ** ps[1], sv[ps]))
        seas_val = val_score(res, lambda y: {"policy": "seasonal", "a": [v for x in A for v in x],
                                             "year": y})
    else:
        seas_val = float("nan")

    # 3. test years, exact network
    log("3/3 test years %s on the exact network" % test_years)
    variants = [("MPC, optimized fixed values", lambda y: {"policy": "fixed", "a": list(best),
                                                           "year": y, "exact": True}),
                ("MPC, 48 h horizon", lambda y: {"policy": "fixed", "a": [0.0, 0.0], "horizon": 48,
                                                 "year": y, "exact": True})]
    if not a.quick:
        variants.insert(1, ("MPC, seasonal values",
                            lambda y: {"policy": "seasonal", "a": [v for x in A for v in x],
                                       "year": y, "exact": True}))
    res = X.run_all(run_dir, cache, [f(y) for _, f in variants for y in test_years], workers, log)
    h48_val = None
    if not a.quick:
        r48 = X.run_all(run_dir, cache, [{"policy": "fixed", "a": [0.0, 0.0], "horizon": 48,
                                          "year": y} for y in VAL], workers, log)
        h48_val = float(np.mean([r48[X.key_of({"policy": "fixed", "a": [0.0, 0.0], "horizon": 48,
                                                "year": y})][SEL] for y in VAL]))

    # table: per test year, exact network
    def kpi_mpc(y):
        return core.read_json(os.path.join(run_dir, "mpc", "kpi_%d.json" % y))

    def kpi_cpo(y, s):
        p = os.path.join(run_dir, "drl", "result_mpcdrl_%d_s%d.json" % (y, s))
        return core.read_json(p) if os.path.exists(p) else None

    seeds = [s for s in range(10) if kpi_cpo(test_years[0], s)]
    rows = [("MPC, fixed values (w = 1)", {y: kpi_mpc(y) for y in test_years}, mpc_val)]
    vals = {"MPC, optimized fixed values": gv[best], "MPC, seasonal values": seas_val,
            "MPC, 48 h horizon": h48_val}
    for name, f in variants:
        rows.append((name, {y: res[X.key_of(f(y))] for y in test_years}, vals[name]))
    cpo_val = {}
    for s in seeds:
        h = core.read_json(os.path.join(run_dir, "drl", "history_mpcdrl_train_s%d.json" % s))
        cpo_val[s] = min(x["val_score"] for x in h if "val_score" in x)
    if seeds:
        mean_k = {}
        for y in test_years:
            ks = [kpi_cpo(y, s) for s in seeds]
            mean_k[y] = {EXACT: float(np.mean([k[EXACT] for k in ks])),
                         "cost_corr_k_exact": float(np.mean([k["cost_corr_k_exact"] for k in ks])),
                         "kappa_exact_pct": float(np.min([k["kappa_exact_pct"] for k in ks]))}
        rep = min(cpo_val, key=cpo_val.get)
        rows.append(("MPC-CPO, mean of %d seeds" % len(seeds), mean_k, float(np.mean(list(cpo_val.values())))))
        rows.append(("MPC-CPO, seed %d (selected on validation)" % rep,
                     {y: kpi_cpo(y, rep) for y in test_years}, cpo_val[rep]))

    m0 = np.mean([rows[0][1][y][EXACT] for y in test_years])
    c0 = np.mean([rows[0][1][y]["cost_corr_k_exact"] for y in test_years])
    head = (["Method", "validation (%)"] + [str(y) for y in test_years]
            + ["mean (%)", "Δ vs MPC (pp)", "Δ cost (k/yr)", "κ_V exact (%)"])
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    tex = []
    summary = {"settings": {"best_fixed": {"w_H": 3 ** best[0], "w_B": 3 ** best[1]},
                            "seasonal": {SEASONS[i]: {"w_H": 3 ** A[i][0], "w_B": 3 ** A[i][1]}
                                         for i in range(4)},
                            "validation_years": VAL, "grid_a": grid}, "rows": {}}
    for name, ks, v in rows:
        ys = [ks[y][EXACT] for y in test_years]
        mu = float(np.mean(ys))
        dc = float(np.mean([ks[y]["cost_corr_k_exact"] for y in test_years]) - c0)
        kap = float(np.min([ks[y]["kappa_exact_pct"] for y in test_years]))
        cells = ([name, "---" if v is None or v != v else "%.3f" % v] + ["%.3f" % x for x in ys]
                 + ["%.3f" % mu, "---" if name.startswith("MPC, fixed") else "%+.3f" % (mu - m0),
                    "---" if name.startswith("MPC, fixed") else "%+.1f" % dc, "%.2f" % kap])
        md.append("| " + " | ".join(cells) + " |")
        tex.append(" & ".join(c.replace("%", r"\%").replace("Δ", r"$\Delta$") for c in cells) + r" \\")
        summary["rows"][name] = dict(validation=v, per_year=dict(zip(test_years, ys)), mean=mu,
                                     d_pp=mu - m0, d_cost_k=dc, kappa_min=kap)
    note = ("Corrected cost ratio (%%) on the exact network, test years %s; validation = cost ratio on "
            "%s used for selection. Best fixed pair w_H = %.2f, w_B = %.2f. Seasonal pairs (w_H, w_B): %s."
            % (test_years, VAL, 3 ** best[0], 3 ** best[1],
               "; ".join("%s %.2f/%.2f" % (SEASONS[i], 3 ** A[i][0], 3 ** A[i][1]) for i in range(4))))
    with io.open(os.path.join(out, "S6_terminal_baselines.md"), "w", encoding="utf-8") as fh:
        fh.write(note + "\n\n" + "\n".join(md) + "\n")
    with io.open(os.path.join(out, "S6_terminal_baselines.tex"), "w", encoding="utf-8") as fh:
        fh.write("% " + note + "\n" + "\n".join(tex) + "\n")
    core.dump_json(summary, os.path.join(out, "S6_summary.json"))
    log(note)
    for l in md:
        log(l)


if __name__ == "__main__":
    main()
