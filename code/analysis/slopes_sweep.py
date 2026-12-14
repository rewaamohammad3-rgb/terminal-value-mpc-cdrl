# -*- coding: utf-8 -*-
"""Separate hydrogen slopes: fixed terminal values with the below-reserve and above-reserve slopes
chosen independently, instead of one multiplier w_H that scales both.

The hydrogen value is min(a_lo * S, a_hi * S + (a_lo - a_hi) * s_res) per MWh of fuel-cell output at
the reference price (90 cu/MWh), so a slope a is a price of 90 * a cu/MWh. The grid is set in price
space around the tariff levels (30, 50, 90, 150 cu/MWh), with v_hi <= v_lo so the value stays concave,
and with w_B = 1 or the tuned 2.08. The pair with the lowest validation cost ratio (chi_plan, 2017-2018)
is run on the test years and compared day by day with the MPC.

usage:  python -B slopes_sweep.py [--workers N]
writes runs/main/analysis/slopes_sweep.json and .md
"""
import io
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perfect_foresight as PF                        # noqa: E402
import extra_runs as X                                # noqa: E402
import stats_case2 as S                               # noqa: E402

VAL = [2017, 2018]
TEST = list(range(2019, 2024))
LAM_REF = 90.0
V_LO = [100.0, 120.0, 135.0, 149.0]
V_HI = [30.0, 45.0, 60.0, 80.0, 95.0, 110.0, 130.0, 149.0]
W_B = [1.0, 2.08]
SEL = "cost_ratio_pct"
SEL_TEST = "cost_ratio_pct_exact"


def task(v_lo, v_hi, w_b, y):
    return {"policy": "fixed_w", "w": [1.0, w_b], "year": y, "exact": y in TEST,
            "slopes": [v_lo / LAM_REF, v_hi / LAM_REF]}


def paired_days(v_lo, v_hi, w_b):
    X._init(PF.RUN)
    TD, b = X._W["TD"], X._W["b"]
    out = []
    for y in TEST:
        t = task(v_lo, v_hi, w_b, y)
        pl = X._plant(t)
        pl.anchor = (1.0, w_b)
        _, k = TD.run_year(pl, X._policy(t, pl))
        cap = pl.capture()
        k, net = TD.score(b, cap, k)
        d = S.daily(net["P_slack"], cap["soh2"], S.E_HD)
        assert abs(d.sum() - k["cost_corr_k_exact"]) < 0.05, (y, d.sum(), k["cost_corr_k_exact"])
        out.append(d)
    return np.concatenate(out)


def main():
    workers = 8
    if "--workers" in sys.argv:
        workers = int(sys.argv[sys.argv.index("--workers") + 1])
    cache = os.path.join(PF.RUN, "baselines", "cache")
    grid = [(lo, hi, wb) for wb in W_B for lo in V_LO for hi in V_HI if hi <= lo]
    res = X.run_all(PF.RUN, cache, [task(lo, hi, wb, y) for lo, hi, wb in grid for y in VAL], workers)
    val = {g: float(np.mean([res[X.key_of(task(*g, y))][SEL] for y in VAL])) for g in grid}
    mpc_val = float(np.mean([res[X.key_of(task(135.0, 45.0, 1.0, y))][SEL] for y in VAL]))
    best = min(grid, key=lambda g: val[g])
    print("validation: MPC %.3f %%, best %s %.3f %%" % (mpc_val, best, val[best]))

    tt = [task(*best, y) for y in TEST]
    res.update(X.run_all(PF.RUN, cache, tt, workers))
    test = {y: res[X.key_of(task(*best, y))][SEL_TEST] for y in TEST}
    mpc = {y: S.kpi(y)[SEL_TEST] for y in TEST}
    d = paired_days(*best) - S.series_mpc()
    gridc = float(np.mean([S.kpi(y)["grid_only_cost_k_exact"] for y in TEST]))
    pp = 365.0 / (gridc / 100.0)
    out = {"grid": [{"v_lo": g[0], "v_hi": g[1], "w_B": g[2], "validation_pct": val[g]} for g in grid],
           "mpc_validation_pct": mpc_val,
           "best": {"v_lo": best[0], "v_hi": best[1], "w_B": best[2]},
           "test_pct": test, "test_mean_pct": float(np.mean(list(test.values()))),
           "mpc_test_mean_pct": float(np.mean(list(mpc.values()))),
           "delta_pp": float(np.mean(list(test.values())) - np.mean(list(mpc.values()))),
           "days_better": int((d < -0.001).sum()), "days_worse": int((d > 0.001).sum())}
    for blk in (7, 14, 30):
        out["ci%d" % blk] = [float(x * pp) for x in S.ci_block(d, blk)]
    json.dump(out, io.open(os.path.join(PF.OUT, "slopes_sweep.json"), "w", encoding="utf-8"), indent=1)

    md = ["Validation cost ratio chi_plan (%%), 2017-2018, MPC = %.3f" % mpc_val, ""]
    for wb in W_B:
        md += ["w_B = %.2f" % wb, "", "| v_lo \\ v_hi | " + " | ".join("%.0f" % h for h in V_HI) + " |",
               "|---|" + "---|" * len(V_HI)]
        for lo in V_LO:
            md.append("| %.0f | " % lo + " | ".join("%.3f" % val[(lo, hi, wb)] if hi <= lo else "-"
                                                     for hi in V_HI) + " |")
        md.append("")
    md += ["Best on validation: v_lo %.0f, v_hi %.0f cu/MWh, w_B %.2f" % best, "",
           "| | " + " | ".join(str(y) for y in TEST) + " | mean | delta (pp) | 95% CI (7-day) |",
           "|---|" + "---|" * (len(TEST) + 3),
           "| Separate slopes | " + " | ".join("%.3f" % test[y] for y in TEST)
           + " | %.3f | %+.3f | [%+.2f, %+.2f] |" % (out["test_mean_pct"], out["delta_pp"], *out["ci7"])]
    io.open(os.path.join(PF.OUT, "slopes_sweep.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
