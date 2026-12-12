# -*- coding: utf-8 -*-
"""Water-value baseline: fixed multipliers set from the marginal values of the perfect-foresight bound.

For every training year (2005-2016) the whole-year bound is solved, and the duals of the battery and
tank balances at the end of each day are turned into the multipliers that would make the planner's
terminal values equal to them. The medians over all training days give one fixed pair, which is
clipped to the action range [1/3, 3] and run on the validation and test years like the tuned pair.

usage:  python -B water_value.py [--workers N]
writes runs/main/analysis/water_value.json and .md
"""
import io
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perfect_foresight as PF                        # noqa: E402
import clarabel                                       # noqa: E402
import extra_runs as X                                # noqa: E402
import stats_case2 as S                               # noqa: E402

M2 = PF.M2
H = PF.H_DAY
TRAIN = list(range(2005, 2017))
VAL = [2017, 2018]
TEST = list(range(2019, 2024))
S_RES, A_LO, A_HI, LAM_B = 0.3, 1.5, 0.5, 0.5
SEL = "cost_ratio_pct"
SEL_TEST = "cost_ratio_pct_exact"


def solve_year(L, pv, wd, soc0, bump=None):
    P, c, A, bb, cones = PF.build(L, pv, wd, soc0, PF.SOH2_0, None, PF.SOH2_0)
    if bump is not None:
        bb = bb.copy()
        bb[bump] += 0.01
    st = clarabel.DefaultSettings()
    st.verbose = False
    st.tol_gap_abs = st.tol_gap_rel = st.tol_feas = 1e-8
    st.max_iter = 400
    sol = clarabel.DefaultSolver(P, c, A, bb, cones, st).solve()
    assert "Solved" in str(sol.status), sol.status
    return sol


def year_multipliers(y):
    L, pv, wd, soc0, _ = PF.year_data(y)
    n = len(L)
    sol = solve_year(L, pv, wd, soc0)
    x = np.asarray(sol.x)[:PF.NK * n].reshape(n, PF.NK)
    z = np.asarray(sol.z)
    lam_b, lam_h = z[n:2 * n], z[2 * n:3 * n]
    # sign of the tank dual, from one more 0.01 of tank at the end of day 100
    k = 24 * 100 + 23
    fd = (float(sol.obj_val) - float(solve_year(L, pv, wd, soc0, bump=2 * n + k).obj_val)) / 0.01
    sign = 1.0 if fd * float(lam_h[k]) >= 0 else -1.0
    e = np.arange(H - 1, n, H)
    sh = x[e, PF.SH]
    slope = np.where(sh < S_RES, A_LO, A_HI)
    w_h = sign * lam_h[e] / (M2.E_HD * slope)
    w_b = sign * lam_b[e] / (LAM_B * M2.E_B)
    v_h = sign * lam_h[e] / M2.E_HD * PF.PREF
    return w_h, w_b, v_h


def paired_days(w):
    """Daily corrected costs of the water-value pair on the test years, for the paired CI."""
    X._init(PF.RUN)
    TD, b = X._W["TD"], X._W["b"]
    out = []
    for y in TEST:
        task = {"policy": "fixed_w", "w": w, "year": y, "exact": True}
        pl = X._plant(task)
        pl.anchor = tuple(float(v) for v in w)
        _, k = TD.run_year(pl, X._policy(task, pl))
        cap = pl.capture()
        k, net = TD.score(b, cap, k)
        d = S.daily(net["P_slack"], cap["soh2"], S.E_HD)
        assert abs(d.sum() - k["cost_corr_k_exact"]) < 0.05, (y, d.sum(), k["cost_corr_k_exact"])
        out.append(d)
    return np.concatenate(out)


def main():
    workers = 6
    if "--workers" in sys.argv:
        workers = int(sys.argv[sys.argv.index("--workers") + 1])
    path = os.path.join(PF.OUT, "water_value_duals.json")
    duals = json.load(io.open(path, encoding="utf-8")) if os.path.exists(path) else {}
    for y in TRAIN:
        if str(y) in duals:
            continue
        w_h, w_b, v_h = year_multipliers(y)
        duals[str(y)] = {"w_H": w_h.tolist(), "w_B": w_b.tolist(), "v_H": v_h.tolist()}
        print(y, "median w_H %.3f  w_B %.3f  v_H %.1f" % (np.median(w_h), np.median(w_b), np.median(v_h)),
              flush=True)
        json.dump(duals, io.open(path, "w", encoding="utf-8"))
    wh = np.concatenate([duals[str(y)]["w_H"] for y in TRAIN])
    wb = np.concatenate([duals[str(y)]["w_B"] for y in TRAIN])
    vh = np.concatenate([duals[str(y)]["v_H"] for y in TRAIN])
    raw = [float(np.median(wh)), float(np.median(wb))]
    w = [float(np.clip(v, 1 / 3, 3)) for v in raw]
    print("water value: median w_H %.3f, w_B %.3f -> used %.3f, %.3f" % (raw[0], raw[1], w[0], w[1]))

    cache = os.path.join(PF.RUN, "baselines", "cache")
    task = lambda y: {"policy": "fixed_w", "w": w, "year": y, "exact": y in TEST}   # noqa: E731
    res = X.run_all(PF.RUN, cache, [task(y) for y in VAL + TEST], workers)
    val = float(np.mean([res[X.key_of(task(y))][SEL] for y in VAL]))
    test = {y: res[X.key_of(task(y))][SEL_TEST] for y in TEST}
    mpc = {y: json.load(io.open(os.path.join(PF.RUN, "mpc", "kpi_%d.json" % y), encoding="utf-8"))[SEL_TEST]
           for y in TEST}
    d = paired_days(w) - S.series_mpc()
    grid = float(np.mean([S.kpi(y)["grid_only_cost_k_exact"] for y in TEST]))
    pp = 365.0 / (grid / 100.0)
    out = {"train_years": TRAIN, "median_w_raw": raw, "w_used": w,
           "v_H_median": float(np.median(vh)), "share_days_v_H_150": float(np.mean(np.abs(vh - 150) < 1)),
           "validation_pct": val, "test_pct": test, "test_mean_pct": float(np.mean(list(test.values()))),
           "mpc_test_mean_pct": float(np.mean(list(mpc.values()))),
           "delta_pp": float(np.mean(list(test.values())) - np.mean(list(mpc.values()))),
           "delta_daily_pp": float(d.mean() * pp),
           "days_better": int((d < -0.001).sum()), "days_worse": int((d > 0.001).sum())}
    for b in (7, 14, 30):
        out["ci%d" % b] = [float(x * pp) for x in S.ci_block(d, b)]
    json.dump(out, io.open(os.path.join(PF.OUT, "water_value.json"), "w", encoding="utf-8"), indent=1)
    md = ["| | w_H | w_B | validation (%) | " + " | ".join(str(y) for y in TEST) + " | mean (%) | delta (pp) |",
          "|---|---|---|---|" + "---|" * len(TEST) + "---|---|",
          "| Water value | %.3f | %.3f | %.3f | " % (w[0], w[1], val)
          + " | ".join("%.3f" % test[y] for y in TEST) + " | %.3f | %+.3f [%+.2f, %+.2f] |" % (out["test_mean_pct"], out["delta_pp"], *out["ci7"])]
    io.open(os.path.join(PF.OUT, "water_value.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
