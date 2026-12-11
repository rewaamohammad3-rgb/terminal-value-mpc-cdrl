# -*- coding: utf-8 -*-
"""Statistics for Case 2 (MPC-CPO, ten seeds) and the reference runs.

* paired daily tank-corrected cost differences against the MPC (1826 test days);
* moving-block bootstrap CIs with 7-, 14- and 30-day blocks;
* two-level bootstrap of the ten-seed mean (seeds resampled, then day blocks), so the CI carries
  both the seed-to-seed and the day-to-day variance;
* sign tests over seeds and over seed-years (the latter shares weather, so it is not independent);
* distribution of the validation-selected outcome: for every subset of k seeds, the seed with the
  best validation score is "selected" and its test effect recorded.

usage: python -B stats_case2.py   (reads runs/main; writes runs/main/analysis/stats_case2.{json,md})
"""
import io
import itertools
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths                                           # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
CODE, RUN, OUT = paths.CODE, paths.MAIN, paths.OUT
SWEEP = os.path.join(OUT, "sweep", "cache.json")
YEARS = [2019, 2020, 2021, 2022, 2023]
PRICE = np.array([50] * 7 + [90] * 10 + [150] * 6 + [50], float)
P_EX, P_REF = 30.0, 90.0
N_BOOT = 10000


def daily(p_slack, soh2, e_hd, s0=0.5):
    ps = np.asarray(p_slack, float)
    n = len(ps)
    c = PRICE[np.arange(n) % 24] * np.clip(ps, 0, None) - P_EX * np.clip(-ps, 0, None)
    sh = np.asarray(soh2, float)[:n]
    out = []
    for d in range(int(np.ceil(n / 24))):
        s = slice(24 * d, min(24 * d + 24, n))
        start = s0 if d == 0 else sh[24 * d - 1]
        out.append(c[s].sum() + P_REF * e_hd * (start - sh[s.stop - 1]))
    return np.array(out) / 1e3


def kpi(y):
    return json.load(io.open(os.path.join(RUN, "mpc", "kpi_%d.json" % y), encoding="utf-8"))


E_HD = kpi(2019)["plant"]["tank_return_MWh"]


def series_mpc():
    out = []
    for y in YEARS:
        net = np.load(os.path.join(RUN, "mpc", "network_%d.npz" % y))
        tr = np.load(os.path.join(RUN, "mpc", "trace_%d.npz" % y))
        d = daily(net["P_slack"], tr["soh2"], E_HD)
        assert abs(d.sum() - kpi(y)["cost_corr_k_exact"]) < 0.05, (y, d.sum(), kpi(y)["cost_corr_k_exact"])
        out.append(d)
    return np.concatenate(out)


def series_drl(tag, s, run=RUN):
    out = []
    for y in YEARS:
        net = np.load(os.path.join(run, "drl", "network_%s_%d_s%d.npz" % (tag, y, s)))
        tr = np.load(os.path.join(run, "drl", "traces", "%s_%d_s%d.npz" % (tag, y, s)))
        out.append(daily(net["P_slack"], tr["soh2"], E_HD))
    return np.concatenate(out)


def series_sweep(wh, wb):
    c = json.load(io.open(SWEEP, encoding="utf-8"))
    return np.concatenate([np.asarray(c["%d_%.6f_%.6f" % (y, wh, wb)]["daily_corr_k"]) for y in YEARS])


def block_idx(rng, n, block, nb):
    starts = rng.integers(0, n - block + 1, nb)
    return (starts[:, None] + np.arange(block)).ravel()[:n]


def ci_block(d, block, seed=0):
    rng = np.random.default_rng(seed)
    n = len(d)
    nb = int(np.ceil(n / block))
    m = np.array([d[block_idx(rng, n, block, nb)].mean() for _ in range(N_BOOT)])
    return np.percentile(m, [2.5, 97.5])


def ci_two_level(D, block, seed=0):
    """D: seeds x days. Resample seeds with replacement, then the same day blocks for all of them."""
    rng = np.random.default_rng(seed)
    k, n = D.shape
    nb = int(np.ceil(n / block))
    m = np.empty(N_BOOT)
    for b in range(N_BOOT):
        si = rng.integers(0, k, k)
        di = block_idx(rng, n, block, nb)
        m[b] = D[si][:, di].mean()
    return np.percentile(m, [2.5, 97.5])


def sign_p(w, n):
    k = min(w, n - w)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def main():
    os.makedirs(OUT, exist_ok=True)
    g = float(np.mean([kpi(y)["grid_only_cost_k_exact"] for y in YEARS]))
    pp = 365.0 / (g / 100.0)                       # pp per (k cu per day)
    base = series_mpc()
    seeds = sorted({int(f.split("_s")[-1][:-5]) for f in os.listdir(os.path.join(RUN, "drl"))
                    if f.startswith("result_mpcdrl_2019_s")})
    res = {"seeds": seeds, "grid_only_k": g}
    D, per = [], {}
    for s in seeds:
        r = [json.load(io.open(os.path.join(RUN, "drl", "result_mpcdrl_%d_s%d.json" % (y, s)), encoding="utf-8"))
             for y in YEARS]
        d = series_drl("mpcdrl", s) - base
        D.append(d)
        yearly = [r[i]["cost_ratio_pct_exact"] - kpi(y)["cost_ratio_pct_exact"] for i, y in enumerate(YEARS)]
        per[s] = {"val": r[0]["val_score_pct"], "episode": r[0]["best_episode"], "test_pp": float(d.mean() * pp),
                  "test_pp_kpi": float(np.mean(yearly)), "yearly_pp": yearly,
                  "ci7": [float(x * pp) for x in ci_block(d, 7)]}
    D = np.array(D)
    mean = D.mean(0)
    res["per_seed"] = per
    res["mean_pp"] = float(mean.mean() * pp)
    res["seed_std_pp"] = float(np.std([per[s]["test_pp"] for s in seeds], ddof=1))
    res["ci_days"] = {b: [float(x * pp) for x in ci_block(mean, b)] for b in (7, 14, 30)}
    res["ci_two_level"] = {b: [float(x * pp) for x in ci_two_level(D, b)] for b in (7, 14, 30)}
    sy = [v for s in seeds for v in per[s]["yearly_pp"]]
    better, worse = sum(v < -1e-6 for v in sy), sum(v > 1e-6 for v in sy)
    res["seed_years"] = {"better": better, "dearer": worse, "equal": len(sy) - better - worse,
                         "p": sign_p(better, better + worse)}
    sb = sum(per[s]["test_pp"] < -1e-6 for s in seeds)
    sw = sum(per[s]["test_pp"] > 1e-6 for s in seeds)
    res["seeds_sign"] = {"better": sb, "dearer": sw, "p": sign_p(sb, sb + sw) if sb + sw else 1.0}
    # validation-selected outcome
    best = min(seeds, key=lambda s: (per[s]["val"], s))
    res["selected_all"] = {"seed": best, "test_pp": per[best]["test_pp"], "ci7": per[best]["ci7"],
                           "ci30": [float(x * pp) for x in ci_block(D[seeds.index(best)], 30)]}
    sel = {}
    for k in (1, 3, 5):
        out = []
        for sub in itertools.combinations(seeds, k):
            b = min(sub, key=lambda s: (per[s]["val"], s))
            out.append(per[b]["test_pp"])
        out = np.array(out)
        sel[k] = {"n_subsets": len(out), "mean": float(out.mean()), "p5": float(np.percentile(out, 5)),
                  "p50": float(np.median(out)), "p95": float(np.percentile(out, 95)),
                  "share_below_zero": float((out < -1e-6).mean())}
    res["selection_distribution"] = sel
    rho = np.corrcoef([per[s]["val"] for s in seeds], [per[s]["test_pp"] for s in seeds])[0, 1]
    res["val_test_corr"] = float(rho)
    # reference runs with longer blocks
    ref = {}
    noh2 = os.path.join(paths.run("battery_only"), "mpc")
    def s_noh2():
        out = []
        for y in YEARS:
            net = np.load(os.path.join(noh2, "network_%d.npz" % y))
            tr = np.load(os.path.join(noh2, "trace_%d.npz" % y))
            out.append(daily(net["P_slack"], tr["soh2"], E_HD))
        return np.concatenate(out)
    seas = series_sweep(-1.0, 0.0)
    cands = {"tuned_fixed": lambda: series_sweep(2.0801599979683227, 2.0801599979683227) - base,
             "seasonal": lambda: seas - base,
             "battery_only": lambda: s_noh2() - base,
             "mpccpo_mean_minus_seasonal": lambda: mean + base - seas,
             "mpccpo_selected_minus_seasonal": lambda: D[seeds.index(best)] + base - seas}
    for name, fn in cands.items():
        try:
            d = fn()
            ref[name] = {"pp": float(d.mean() * pp), **{"ci%d" % b: [float(x * pp) for x in ci_block(d, b)] for b in (7, 14, 30)}}
        except Exception as e:                       # noqa: BLE001
            ref[name] = {"error": repr(e)}
    res["reference"] = ref
    json.dump(res, io.open(os.path.join(OUT, "stats_case2.json"), "w", encoding="utf-8"), indent=1)
    L = ["# Case 2 statistics (ten seeds, 1826 paired test days)", "",
         "Ten-seed mean %+.3f pp, seed std %.3f pp" % (res["mean_pp"], res["seed_std_pp"]), "",
         "| Block | CI, days only | CI, seeds and days |", "|---|---|---|"]
    for b in (7, 14, 30):
        L.append("| %d d | [%+.3f, %+.3f] | [%+.3f, %+.3f] |" % ((b,) + tuple(res["ci_days"][b]) + tuple(res["ci_two_level"][b])))
    L += ["", "Seed-years better/dearer/equal %(better)d/%(dearer)d/%(equal)d, sign p %(p).3f" % res["seed_years"],
          "Seeds better/dearer %(better)d/%(dearer)d, sign p %(p).3f" % res["seeds_sign"],
          "Validation-test correlation over seeds %.2f" % rho, "",
          "| Seed | kept ep | val (%) | test (pp) | CI 7 d |", "|---|---|---|---|---|"]
    for s in seeds:
        L.append("| %d | %d | %.3f | %+.3f | [%+.3f, %+.3f] |" % (s, per[s]["episode"], per[s]["val"], per[s]["test_pp"], *per[s]["ci7"]))
    L += ["", "Selected over all ten: seed %(seed)d, %(test_pp)+.3f pp" % res["selected_all"], "",
          "| Seeds available | subsets | mean | 5th pct | median | 95th pct | share < 0 |", "|---|---|---|---|---|---|---|"]
    for k in (1, 3, 5):
        x = sel[k]
        L.append("| %d | %d | %+.3f | %+.3f | %+.3f | %+.3f | %.2f |" % (k, x["n_subsets"], x["mean"], x["p5"], x["p50"], x["p95"], x["share_below_zero"]))
    L += ["", "Reference runs: " + json.dumps(ref)]
    io.open(os.path.join(OUT, "stats_case2.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
