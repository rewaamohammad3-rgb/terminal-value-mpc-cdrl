"""Paired confidence intervals for the longer-horizon and perfect-forecast runs (horizon_runs.py)."""
import json
import os
import sys

import numpy as np

import stats_case2 as S

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(S.RUN, "horizon")
PAIRS = [("h48_repeat", "mpc"), ("h168_repeat", "mpc"), ("h24_perfect", "mpc"), ("h168_perfect", "mpc"),
         ("h168_perfect", "h24_perfect"), ("h168_repeat", "h48_repeat")]


def series(name):
    return np.concatenate([np.load(os.path.join(RUNS, "%s_%d.npz" % (name, y)))["daily_corr_k"] for y in S.YEARS])


def chi(name):
    return [json.load(open(os.path.join(RUNS, "%s_%d.json" % (name, y))))["cost_ratio_pct_exact"] for y in S.YEARS]


def main(out=os.path.join(S.OUT, "horizon7d.json")):
    grid = float(np.mean([S.kpi(y)["grid_only_cost_k_exact"] for y in S.YEARS]))
    pp = 365.0 / (grid / 100.0)
    res = {}
    for name, ref in PAIRS:
        d = series(name) - (S.series_mpc() if ref == "mpc" else series(ref))
        c = chi(name)
        r = {"chi": c, "mean": float(np.mean(c)), "d_pp": float(d.mean() * pp)}
        for b in (7, 14, 30):
            r["ci%d" % b] = [float(x * pp) for x in S.ci_block(d, b)]
        r["days_better"] = int((d < -0.001).sum())
        r["days_worse"] = int((d > 0.001).sum())
        key = "%s_vs_%s" % (name, "h48" if ref == "h48_repeat" else ref)
        res[key] = r
        print("%-30s chi %.3f  d %+.3f pp  CI7 [%+.2f, %+.2f]" % (key, r["mean"], r["d_pp"], *r["ci7"]))
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
