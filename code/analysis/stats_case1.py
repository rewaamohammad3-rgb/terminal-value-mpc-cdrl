# -*- coding: utf-8 -*-
"""Statistics for Case 1 (direct-scheduling CDRL policies, ten seeds) and the 12-year cloning run.

For each method (MPC clone, FP-PPO, PD-PPO, FOCOPS, CPO): ten-seed mean change of the cost ratio
against the MPC on the 1826 paired test days, seed std, CIs (days only and seeds + days, 7/14/30-day
blocks), validation scores and kept checkpoints, and the same summary for runs/clone12 (clone on
2005-2016 MPC schedules). Also the training-return diagnosis: year-adjusted return trend for every
method and for the no-entropy-bonus FP-PPO run (runs/ppo_ent0).

usage: python -B stats_case1.py  ->  runs/main/analysis/stats_case1.{json,md}
"""
import io
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats_case2 as S  # noqa: E402

ALGOS = ["il", "fpppo", "pdppo", "focops", "cpo"]


def seeds_of(run, tag):
    d = os.path.join(run, "drl")
    return sorted({int(f.split("_s")[-1][:-5]) for f in os.listdir(d) if f.startswith("result_%s_2019_s" % tag)
                   and all(os.path.exists(os.path.join(d, "result_%s_%d_s%s" % (tag, y, f.split("_s")[-1])))
                           for y in S.YEARS)})


def summary(run, tag, base, pp):
    ss = seeds_of(run, tag)
    if not ss:
        return None
    D, R = [], []
    for s in ss:
        D.append(S.series_drl(tag, s, run) - base)
        R.append([json.load(io.open(os.path.join(run, "drl", "result_%s_%d_s%d.json" % (tag, y, s)), encoding="utf-8"))
                  for y in S.YEARS])
    D = np.array(D)
    per = [float(d.mean() * pp) for d in D]
    chi = [float(np.mean([r[i]["cost_ratio_pct_exact"] for i in range(len(S.YEARS))])) for r in R]
    out = {"seeds": ss, "n": len(ss), "mean_pp": float(D.mean() * pp),
           "seed_std_pp": float(np.std(per, ddof=1)) if len(ss) > 1 else 0.0,
           "chi_mean": float(np.mean(chi)), "per_seed_pp": per,
           "val": [r[0].get("val_score_pct") for r in R], "episode": [r[0].get("best_episode") for r in R],
           "ci_days": {b: [float(x * pp) for x in S.ci_block(D.mean(0), b)] for b in (7, 14, 30)},
           "ci_two_level": {b: [float(x * pp) for x in S.ci_two_level(D, b)] for b in (7, 14, 30)} if len(ss) > 1 else {}}
    for key in ("cost_corr_k_exact", "self_sufficiency_pct_exact", "import_MWh_exact", "export_MWh_exact",
                "EL_in_MWh", "FC_out_MWh", "bess_out_MWh", "loss_MWh", "import_cost_k_exact",
                "export_rev_k_exact", "v_min_exact", "v_max_exact"):
        v = [np.mean([r[i].get(key, np.nan) for i in range(len(S.YEARS))]) for r in R]
        out[key] = float(np.nanmean(v))
    return out


def trend(run, tag, seeds, y=2019):
    """Training return minus the mean return of its training year (over all runs given), per episode."""
    H = []
    for s in seeds:
        p = os.path.join(run, "drl", "history_%s_%d_s%d.json" % (tag, y, s))
        if os.path.exists(p):
            H.append(json.load(io.open(p, encoding="utf-8")))
    return H


def main():
    g = float(np.mean([S.kpi(y)["grid_only_cost_k_exact"] for y in S.YEARS]))
    pp = 365.0 / (g / 100.0)
    base = S.series_mpc()
    res = {"main": {}, "clone12": {}}
    for a in ALGOS:
        res["main"][a] = summary(S.RUN, a, base, pp)
        res["clone12"][a] = summary(S.paths.run("clone12"), a, base, pp)
    # training-return diagnosis
    allH = {a: trend(S.RUN, a, range(10)) for a in ("fpppo", "pdppo", "focops", "cpo")}
    allH["ent0"] = trend(S.paths.run("ppo_ent0"), "fpppo", range(10))
    yr = {}
    for hs in allH.values():
        for h in hs:
            for x in h[1:]:
                yr.setdefault(x["year"], []).append(x["train_return"])
    ym = {k: np.mean(v) for k, v in yr.items()}
    diag = {}
    for a, hs in allH.items():
        if not hs:
            continue
        A = np.array([[x["train_return"] - ym[x["year"]] for x in h[1:]] for h in hs])
        ep = np.arange(1, A.shape[1] + 1)
        slopes = [float(np.polyfit(ep, r, 1)[0] * 100) for r in A]
        diag[a] = {"n": len(hs), "slope_per_100ep_mean": float(np.mean(slopes)), "slopes": slopes,
                   "first50_minus_last50": float((A[:, -50:].mean() - A[:, :50].mean())),
                   "log_std": [[h[1].get("log_std"), h[-1].get("log_std")] for h in hs]}
    res["return_diagnosis"] = diag
    out = os.path.join(S.OUT, "stats_case1.json")
    json.dump(res, io.open(out, "w", encoding="utf-8"), indent=1, default=str)
    L = ["# Case 1 statistics", "", "| Run | Method | seeds | chi (%) | d (pp) | seed std | CI days 7/30 | CI seeds+days 7/30 | kept episodes |",
         "|---|---|---|---|---|---|---|---|---|"]
    for run in ("main", "clone12"):
        for a in ALGOS:
            r = res[run][a]
            if not r:
                continue
            tl = r["ci_two_level"]
            L.append("| %s | %s | %d | %.3f | %+.3f | %.3f | [%+.2f,%+.2f] / [%+.2f,%+.2f] | %s | %s |" % (
                run, a, r["n"], r["chi_mean"], r["mean_pp"], r["seed_std_pp"], *r["ci_days"][7], *r["ci_days"][30],
                ("[%+.2f,%+.2f] / [%+.2f,%+.2f]" % (*tl[7], *tl[30])) if tl else "-", r["episode"]))
    L += ["", "Return diagnosis: " + json.dumps({k: {kk: v[kk] for kk in ("n", "slope_per_100ep_mean", "first50_minus_last50")}
                                                 for k, v in diag.items()})]
    io.open(os.path.join(S.OUT, "stats_case1.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
