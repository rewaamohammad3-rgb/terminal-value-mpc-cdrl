# -*- coding: utf-8 -*-
"""Market-data scenario: constant terminal values against the base-case MPC-CPO policies.

Two kinds of constants, both without learning:
  transferred  the constants tuned on the base case, applied without re-tuning: the best fixed pair
               (w_H = w_B = 3^(2/3)), the seasonal pairs and the separate hydrogen slopes (120 / 95
               cu/MWh, w_B = 2.08), as MPC-CPO is applied without retraining;
  re-tuned     separate hydrogen slopes and w_B selected on 2017-2018 of the scenario, on a grid that
               spans the scenario's import prices (slopes 30-225 cu/MWh, w_B 1/3-9).
Each row on the test years: chi on the nonlinear DistFlow model, paired CI against the MPC (7-day
blocks), MPC-CPO minus the row (seeds and days resampled), test years cheaper than the MPC, voltage
compliance, undervoltage hours, electrolyzer input and fuel-cell output.

usage:  python -B opsd_constants.py [--workers N]      (after opsd_scenario.py and opsd_compare.py)
writes runs/opsd/opsd_constants.{json,md}
"""
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import opsd_scenario as O                                # noqa: E402

key = lambda t: json.dumps(t, sort_keys=True)  # noqa: E731
V = [30.0, 45.0, 60.0, 75.0, 90.0, 105.0, 120.0, 135.0, 150.0, 175.0, 200.0, 225.0]
W_B = [1 / 3, 3 ** -0.5, 1.0, 3 ** 0.5, 2.08, 3.0, 3 ** 1.5, 9.0]
SEASONAL_A = [0.0, 1.0, -1 / 3, 2 / 3, -1 / 3, 1.0, 2 / 3, 2 / 3]     # (a_H, a_B) for DJF, MAM, JJA, SON


def slopes(lo, hi, wb, y, ex=False):
    return {"policy": "fixed_w", "w": [1.0, wb], "year": y, "exact": ex, "slopes": [lo / O.LAM_REF, hi / O.LAM_REF]}


def mpc(y, ex=True):
    return {"policy": "fixed_w", "w": [1.0, 1.0], "year": y, "exact": ex}


def fixed(y, ex=True):
    return {"policy": "fixed", "a": [2 / 3, 2 / 3], "year": y, "exact": ex}


def seasonal(y, ex=True):
    return {"policy": "seasonal", "a": SEASONAL_A, "year": y, "exact": ex}


def cpo(s, y, ex=True):
    return {"policy": "mpcdrl", "seed": s, "year": y, "exact": ex}


def main(workers):
    import stats_case2 as S
    log = print
    grid = [(lo, hi, wb) for wb in W_B for lo in V for hi in V if hi <= lo]
    log("1/3 re-tuning grid: %d settings x %d validation years" % (len(grid), len(O.VAL)))
    res = O.run_all([slopes(*g, y) for g in grid for y in O.VAL], workers, log)
    val = {g: float(np.mean([res[key(slopes(*g, y))]["cost_ratio_pct"] for y in O.VAL])) for g in grid}
    best = min(grid, key=lambda g: val[g])
    top = sorted(grid, key=lambda g: val[g])[:10]
    log("  best %s: %.3f %%" % (best, val[best]))

    rows = {"MPC": lambda y, ex=True: mpc(y, ex),
            "Transferred: tuned fixed pair": fixed,
            "Transferred: seasonal pairs": seasonal,
            "Transferred: separate slopes (120 / 95, w_B 2.08)": lambda y, ex=True: slopes(120.0, 95.0, 2.08, y, ex),
            "Re-tuned: separate slopes and w_B": lambda y, ex=True: slopes(*best, y, ex)}
    log("2/3 validation and test runs of the constants and MPC-CPO")
    tasks = [f(y, False) for f in rows.values() for y in O.VAL] + [f(y) for f in rows.values() for y in O.TEST]
    tasks += [cpo(s, y) for s in O.SEEDS for y in O.TEST] + [cpo(s, y, False) for s in O.SEEDS for y in O.VAL]
    res.update(O.run_all(tasks, workers, log))

    log("3/3 statistics")
    g_only = float(np.mean([res[key(mpc(y))]["grid_only_cost_k_exact"] for y in O.TEST]))
    pp = 365.0 / (g_only / 100.0)
    days = lambda ts: np.concatenate([res[key(t)]["days"] for t in ts]) / 1e3  # noqa: E731
    base = days([mpc(y) for y in O.TEST])
    D = np.array([days([cpo(s, y) for y in O.TEST]) for s in O.SEEDS])
    chi_mpc = {y: res[key(mpc(y))]["cost_ratio_pct_exact"] for y in O.TEST}

    def stats(ts_by_year, val_score, cpo_rows=None):
        flat = [t for ts in ts_by_year.values() for t in ts]
        chi_y = {y: float(np.mean([res[key(t)]["cost_ratio_pct_exact"] for t in ts])) for y, ts in ts_by_year.items()}
        m = lambda k: float(np.mean([res[key(t)][k] for t in flat]))  # noqa: E731
        r = {"validation": val_score, "chi": float(np.mean(list(chi_y.values()))),
             "delta_pp": float(np.mean(list(chi_y.values())) - np.mean(list(chi_mpc.values()))),
             "years_cheaper": int(sum(chi_y[y] < chi_mpc[y] - 1e-9 for y in O.TEST)), "per_year": chi_y,
             "vc_pct": m("kappa_exact_pct"), "under_h": m("under_hours"), "v_min": float(min(res[key(t)]["v_min_exact"] for t in flat)),
             "EL_in_MWh": m("EL_in_MWh"), "FC_out_MWh": m("FC_out_MWh"),
             "import_MWh": m("import_MWh_exact"), "export_MWh": m("export_MWh_exact")}
        if cpo_rows is None:
            d = days([ts_by_year[y][0] for y in O.TEST]) - base
            r["ci7_vs_mpc"] = [float(x * pp) for x in S.ci_block(d, 7)]
            dd = D - days([ts_by_year[y][0] for y in O.TEST])
            r["cpo_minus_row_pp"] = float(dd.mean() * pp)
            r["cpo_minus_row_ci7"] = [float(x * pp) for x in S.ci_block(dd.mean(0), 7)]
            r["cpo_minus_row_ci7_seeds_days"] = [float(x * pp) for x in S.ci_two_level(dd, 7)]
        else:
            r["ci7_vs_mpc"] = [float(x * pp) for x in S.ci_block(D.mean(0) - base, 7)]
            r["ci7_vs_mpc_seeds_days"] = [float(x * pp) for x in S.ci_two_level(D - base, 7)]
        return r

    out = {"grid": {"v": V, "w_B": W_B, "n": len(grid)}, "best": {"v_lo": best[0], "v_hi": best[1], "w_B": best[2]},
           "best_on_edge": bool(best[0] in (V[0], V[-1]) or best[1] in (V[0], V[-1]) or best[2] in (W_B[0], W_B[-1])),
           "top10": [[g[0], g[1], g[2], val[g]] for g in top], "rows": {}}
    for name, f in rows.items():
        vs = float(np.mean([res[key(f(y, False))]["cost_ratio_pct"] for y in O.VAL]))
        out["rows"][name] = stats({y: [f(y)] for y in O.TEST}, vs)
    vs = float(np.mean([[res[key(cpo(s, y, False))]["cost_ratio_pct"] for y in O.VAL] for s in O.SEEDS]))
    out["rows"]["MPC-CPO (base policies, ten-seed mean)"] = stats({y: [cpo(s, y) for s in O.SEEDS] for y in O.TEST}, vs, True)
    P = np.load(os.path.join(O.RUN, "opsd_profiles.npz"))
    pi, pe = P["price_import"], P["price_export"]
    hm = pi[:len(pi) // 24 * 24].reshape(-1, 24).mean(0)
    out["prices"] = {"import_mean": float(pi.mean()), "import_min": float(pi.min()), "import_max": float(pi.max()),
                     "import_p5": float(np.percentile(pi, 5)), "import_p95": float(np.percentile(pi, 95)),
                     "import_hourly_mean_min": float(hm.min()), "import_hourly_mean_max": float(hm.max()),
                     "export_mean": float(pe.mean()), "export_zero_h": int((pe <= 0).sum())}
    out["load_year"] = {y: 2015 + (y - 2005) % 5 for y in O.VAL + O.TEST}
    import core
    core.dump_json(out, os.path.join(O.RUN, "opsd_constants.json"))

    L = ["# Market-data scenario: transferred and re-tuned constants", "",
         "Re-tuning grid: %d settings (slopes %s cu/MWh, below >= above; w_B %s); best %s, validation %.3f %%%s"
         % (len(grid), V, ["%.3g" % w for w in W_B], best, val[best], " (ON THE GRID EDGE)" if out["best_on_edge"] else ""), "",
         "| Row | val chi_plan | chi | Δ (pp) | CI7 vs MPC | years cheaper | MPC-CPO − row (pp) | CI7 seeds+days | VC (%) | h < 0.95 | EL in | FC out |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in out["rows"].items():
        c = r.get("cpo_minus_row_ci7_seeds_days")
        L.append("| %s | %.3f | %.3f | %+.3f | [%+.3f, %+.3f] | %d | %s | %s | %.2f | %.1f | %.0f | %.0f |" % (
            name, r["validation"], r["chi"], r["delta_pp"], r["ci7_vs_mpc"][0], r["ci7_vs_mpc"][1], r["years_cheaper"],
            "%+.3f" % r["cpo_minus_row_pp"] if c else "---", "[%+.3f, %+.3f]" % tuple(c) if c else "---",
            r["vc_pct"], r["under_h"], r["EL_in_MWh"], r["FC_out_MWh"]))
    L += ["", "Prices: %s" % json.dumps({k: round(v, 1) for k, v in out["prices"].items()}),
          "Load years: %s" % out["load_year"], "Top 10 on validation: %s" % out["top10"]]
    txt = "\n".join(L) + "\n"
    io.open(os.path.join(O.RUN, "opsd_constants.md"), "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6)
