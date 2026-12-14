# -*- coding: utf-8 -*-
"""Market-data scenario: paired comparison of MPC-CPO with the re-tuned slopes, validation scores,
and what the base-case policies do differently from the MPC under the scenario prices.

usage:  python -B opsd_compare.py [--workers N]      (after opsd_scenario.py run)
writes runs/opsd/opsd_compare.json
"""
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import opsd_scenario as O                                # noqa: E402

H = O.H
key = lambda t: json.dumps(t, sort_keys=True)  # noqa: E731


def _trace(task):
    """One test year with the daily multipliers, end-of-day states and hourly battery and grid power."""
    import extra_runs as X
    TD = X._W["TD"]
    pl = X._plant(task)
    if task["policy"] == "fixed_w":
        pl.anchor = tuple(float(v) for v in task["w"])
    base = X._policy(task, pl)
    acts = []

    def pol(o):
        a = np.asarray(base(o), float)
        acts.append(a.copy())
        return a
    _, k = TD.run_year(pl, pol)
    cap = pl.capture()
    n = len(cap["soc"]) // H * H
    nd = n // H
    w = 3.0 ** np.clip(np.array(acts, float).reshape(-1, 2), -1, 1) if acts else np.ones((nd, 2))
    soc, tank = np.asarray(cap["soc"], float), np.asarray(cap["soh2"], float)
    ab = np.asarray(cap["act_b"], float)[:n] / 1e6          # battery power, + discharge
    ah = np.asarray(cap["act_h"], float)[:n] / 1e6          # hydrogen power, + fuel cell
    imp = np.asarray(cap["P_def"], float)[:n] / 1e6
    hr = lambda x: x.reshape(nd, H).mean(0).tolist()  # noqa: E731
    return {"task": task, "w": w[:nd].tolist(), "soc_end": soc[H - 1:n:H].tolist(),
            "tank_end": tank[H - 1:n:H].tolist(), "bat_h": hr(ab), "h2_h": hr(ah), "imp_h": hr(imp),
            "chi_plan": k["cost_ratio_pct"]}


def run_traces(tasks, workers):
    from concurrent.futures import ProcessPoolExecutor
    cache = os.path.join(O.RUN, "cache_trace")
    os.makedirs(cache, exist_ok=True)
    import hashlib
    path = lambda t: os.path.join(cache, hashlib.sha1(key(t).encode()).hexdigest()[:16] + ".json")  # noqa: E731
    todo = [t for t in tasks if not os.path.exists(path(t))]
    if todo:
        print("  %d traced run(s), %d workers" % (len(todo), workers), flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=workers, initializer=O.init) as ex:
            for t, r in zip(todo, ex.map(_trace, todo)):
                json.dump(r, io.open(path(t), "w", encoding="utf-8"))
        print("  done (%.1f min)" % ((time.time() - t0) / 60), flush=True)
    return {key(t): json.load(io.open(path(t), encoding="utf-8")) for t in tasks}


def main(workers):
    import stats_case2 as S
    res0 = json.load(io.open(os.path.join(O.RUN, "opsd_results.json"), encoding="utf-8"))
    b = res0["best_slopes"]
    slopes = lambda y, ex=True: {"policy": "fixed_w", "w": [1.0, b["w_B"]], "year": y, "exact": ex,  # noqa: E731
                                 "slopes": [b["v_lo"] / O.LAM_REF, b["v_hi"] / O.LAM_REF]}
    mpc = lambda y, ex=True: {"policy": "fixed_w", "w": [1.0, 1.0], "year": y, "exact": ex}  # noqa: E731
    cpo = lambda s, y, ex=True: {"policy": "mpcdrl", "seed": s, "year": y, "exact": ex}  # noqa: E731

    # cached test runs, plus MPC-CPO on the validation years of the scenario
    tasks = ([mpc(y) for y in O.TEST] + [slopes(y) for y in O.TEST] + [cpo(s, y) for s in O.SEEDS for y in O.TEST]
             + [cpo(s, y, False) for s in O.SEEDS for y in O.VAL])
    res = O.run_all(tasks, workers)
    grid = float(np.mean([res[key(mpc(y))]["grid_only_cost_k_exact"] for y in O.TEST]))
    pp = 365.0 / (grid / 100.0)
    days = lambda ts: np.concatenate([res[key(t)]["days"] for t in ts]) / 1e3  # noqa: E731
    base = days([mpc(y) for y in O.TEST])
    sl = days([slopes(y) for y in O.TEST])
    D = np.array([days([cpo(s, y) for y in O.TEST]) for s in O.SEEDS])
    chi = lambda ts: float(np.mean([res[key(t)]["cost_ratio_pct_exact"] for t in ts]))  # noqa: E731
    out = {"pp_per_kcu_day": pp}

    def cmp(name, a, bb, two=None):
        d = a - bb
        r = {"delta_pp": float(d.mean() * pp)}
        for blk in (7, 14, 30):
            r["ci%d" % blk] = [float(x * pp) for x in S.ci_block(d, blk)]
        if two is not None:
            r["ci7_seeds_days"] = [float(x * pp) for x in S.ci_two_level(two, 7)]
        r["days_lower"], r["days_higher"] = int((d < -1e-3).sum()), int((d > 1e-3).sum())
        out[name] = r
    cmp("cpo_minus_mpc", D.mean(0), base, D - base)
    cmp("slopes_minus_mpc", sl, base)
    cmp("cpo_minus_slopes", D.mean(0), sl, D - sl)
    out["per_year"] = {y: {"mpc": chi([mpc(y)]), "slopes": chi([slopes(y)]),
                           "cpo": float(np.mean([chi([cpo(s, y)]) for s in O.SEEDS]))} for y in O.TEST}
    out["cpo_years_cheaper"] = int(sum(out["per_year"][y]["cpo"] < out["per_year"][y]["mpc"] for y in O.TEST))
    out["slopes_years_cheaper"] = int(sum(out["per_year"][y]["slopes"] < out["per_year"][y]["mpc"] for y in O.TEST))
    out["validation"] = {"mpc": res0["validation_mpc"], "slopes": res0["validation_best"],
                         "cpo_mean": float(np.mean([[res[key(cpo(s, y, False))]["cost_ratio_pct"] for y in O.VAL]
                                                    for s in O.SEEDS])),
                         "cpo_per_seed": [float(np.mean([res[key(cpo(s, y, False))]["cost_ratio_pct"] for y in O.VAL]))
                                          for s in O.SEEDS]}
    out["test"] = {"mpc": chi([mpc(y) for y in O.TEST]), "slopes": chi([slopes(y) for y in O.TEST]),
                   "cpo_mean": float(np.mean([chi([cpo(s, y) for y in O.TEST]) for s in O.SEEDS])),
                   "cpo_seed2": chi([cpo(2, y) for y in O.TEST])}
    # by season (DJF, MAM, JJA, SON): mean daily gain of MPC-CPO over the MPC, in pp of the annual ratio
    doy = np.concatenate([np.arange(len(res[key(mpc(y))]["days"])) for y in O.TEST])
    month = np.concatenate([(np.datetime64("%d-01-01" % y) + np.arange(len(res[key(mpc(y))]["days"]))).astype("datetime64[M]").astype(int) % 12
                            for y in O.TEST])
    season = np.array([0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 0])[month]
    dcp = D.mean(0) - base
    out["cpo_gain_by_season_pp"] = {nm: float(dcp[season == i].sum() / 5 * 100 / grid) for i, nm in enumerate(("DJF", "MAM", "JJA", "SON"))}
    out["slopes_gain_by_season_pp"] = {nm: float((sl - base)[season == i].sum() / 5 * 100 / grid) for i, nm in enumerate(("DJF", "MAM", "JJA", "SON"))}
    del doy

    # behaviour: multipliers, end-of-day states, hourly battery and grid power
    tr = run_traces([mpc(y, False) for y in O.TEST] + [cpo(s, y, False) for s in O.SEEDS for y in O.TEST], workers)
    m = [tr[key(mpc(y, False))] for y in O.TEST]
    c = [tr[key(cpo(s, y, False))] for s in O.SEEDS for y in O.TEST]
    cat = lambda rs, f: np.concatenate([np.asarray(r[f], float) for r in rs])  # noqa: E731
    wc = np.concatenate([np.asarray(r["w"], float) for r in c])
    mon = np.concatenate([(np.datetime64("%d-01-01" % r["task"]["year"]) + np.arange(len(r["w"]))).astype("datetime64[M]").astype(int) % 12 for r in c])
    sea = np.array([0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 0])[mon]
    out["behaviour"] = {
        "w_H_median": float(np.median(wc[:, 0])), "w_B_median": float(np.median(wc[:, 1])),
        "w_H_by_season": {nm: float(np.median(wc[sea == i, 0])) for i, nm in enumerate(("DJF", "MAM", "JJA", "SON"))},
        "w_B_by_season": {nm: float(np.median(wc[sea == i, 1])) for i, nm in enumerate(("DJF", "MAM", "JJA", "SON"))},
        "soc_end_mpc": float(cat(m, "soc_end").mean()), "soc_end_cpo": float(cat(c, "soc_end").mean()),
        "tank_end_mpc": float(cat(m, "tank_end").mean()), "tank_end_cpo": float(cat(c, "tank_end").mean()),
        "bat_h_mpc": np.mean([r["bat_h"] for r in m], 0).tolist(), "bat_h_cpo": np.mean([r["bat_h"] for r in c], 0).tolist(),
        "h2_h_mpc": np.mean([r["h2_h"] for r in m], 0).tolist(), "h2_h_cpo": np.mean([r["h2_h"] for r in c], 0).tolist(),
        "imp_h_mpc": np.mean([r["imp_h"] for r in m], 0).tolist(), "imp_h_cpo": np.mean([r["imp_h"] for r in c], 0).tolist()}
    P = np.load(os.path.join(O.RUN, "opsd_profiles.npz"))
    pi = np.asarray(P["price_import"], float)
    out["behaviour"]["price_import_h"] = pi[:len(pi) // H * H].reshape(-1, H).mean(0).tolist()
    import core
    core.dump_json(out, os.path.join(O.RUN, "opsd_compare.json"))
    print(json.dumps({k: v for k, v in out.items() if k != "behaviour"}, indent=1))
    bh = out["behaviour"]
    print({k: v for k, v in bh.items() if not isinstance(v, list)})
    for k in ("price_import_h", "bat_h_mpc", "bat_h_cpo", "h2_h_mpc", "h2_h_cpo", "imp_h_mpc", "imp_h_cpo"):
        print("%-15s" % k, " ".join("%6.2f" % v for v in bh[k]))


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6)
