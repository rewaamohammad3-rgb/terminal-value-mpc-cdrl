# -*- coding: utf-8 -*-
"""Real-shape demand, day-ahead prices and grid charging (Open Power System Data, time series 2020-10-06).

Demand: the German hourly load (ENTSO-E actual load, 2015-2019), scaled per year to the mean of the
base demand of the weather year; weather year y uses load year 2015 + (y - 2005) mod 5. The planner's
24 h demand forecast is the TSO's day-ahead load forecast, scaled the same way.
Prices: the DE-LU day-ahead price of 2019, by hour of the year (local time). Import price =
k * spot + 30 cu/MWh grid fee, with k such that the import price averages 90 cu/MWh; export price =
max(k * spot, 0) (the site curtails at negative prices). The planner sees the next 24 h of prices.
Grid charging: the planner's net-load bounds and the real-time no-charging-while-importing rule are
switched off, so storage may charge from the grid.

Runs on the scenario: the MPC; the separate hydrogen slopes, re-tuned on 2017-2018 of the scenario
with the grid of slopes_sweep.py; MPC-CPO with the ten policies trained on the base case (not retrained).

usage:  python -B opsd_scenario.py setup CSV
        python -B opsd_scenario.py run [--workers N]
writes runs/opsd/
"""
import io
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
for _p in (CODE, os.path.join(CODE, "lib"), os.path.join(CODE, "core"), os.path.join(CODE, "mpc_drl_targets"), HERE):
    sys.path.insert(0, _p)

MAIN = os.path.join(CODE, "runs", "main")
RUN = os.path.join(CODE, "runs", "opsd")
H = 24
VAL = [2017, 2018]
TEST = list(range(2019, 2024))
LAM_REF = 90.0
FEE = 30.0
V_LO = [100.0, 120.0, 135.0, 149.0]
V_HI = [30.0, 45.0, 60.0, 80.0, 95.0, 110.0, 130.0, 149.0]
W_B = [1.0, 2.08]
SEEDS = list(range(10))
_S = {}


def setup(csv):
    import pandas as pd
    os.makedirs(os.path.join(RUN, "drl"), exist_ok=True)
    d = pd.read_csv(csv, usecols=["cet_cest_timestamp", "DE_load_actual_entsoe_transparency",
                                  "DE_load_forecast_entsoe_transparency", "DE_LU_price_day_ahead"])
    d["ts"] = pd.to_datetime(d.cet_cest_timestamp.str.slice(0, 19))
    d = d.set_index("ts").drop(columns="cet_cest_timestamp").interpolate(limit_direction="both")
    out = {}
    for y in range(2015, 2020):
        s = d[d.index.year == y]
        out["load_%d" % y] = s["DE_load_actual_entsoe_transparency"].to_numpy(float)
        out["fcst_%d" % y] = s["DE_load_forecast_entsoe_transparency"].to_numpy(float)
    spot = d[d.index.year == 2019]["DE_LU_price_day_ahead"].to_numpy(float)
    k = (LAM_REF - FEE) / spot.mean()
    out["spot_2019"] = spot
    out["price_import"] = k * spot + FEE
    out["price_export"] = np.clip(k * spot, 0, None)
    np.savez_compressed(os.path.join(RUN, "opsd_profiles.npz"), **out)
    with io.open(os.path.join(MAIN, "config_used.py"), encoding="utf-8") as fh:
        cfg = fh.read()
    cfg = cfg.replace('RUN_NAME = "main"', 'RUN_NAME = "opsd"')
    cfg += ("\n# ---- OPSD scenario: grid charging allowed\nPLANNER_NET_BOUNDS = False\n"
            "PLANNER_GROSS_CHARGE = False\nRT_NO_SHED_CHARGING = False\n")
    with io.open(os.path.join(RUN, "config_used.py"), "w", encoding="utf-8") as fh:
        fh.write(cfg)
    if not os.path.isdir(os.path.join(RUN, "forecasts")):
        shutil.copytree(os.path.join(MAIN, "forecasts"), os.path.join(RUN, "forecasts"))
    for s in SEEDS:
        shutil.copyfile(os.path.join(MAIN, "drl", "agent_mpcdrl_s%d.pt" % s),
                        os.path.join(RUN, "drl", "agent_mpcdrl_s%d.pt" % s))
    print("spot 2019: mean %.1f EUR/MWh, min %.1f, max %.1f; k = %.3f; import mean %.1f, export mean %.1f cu/MWh"
          % (spot.mean(), spot.min(), spot.max(), k, out["price_import"].mean(), out["price_export"].mean()))


def _series(a, n):
    a = np.asarray(a, float)
    return a[:n] if len(a) >= n else np.r_[a, np.repeat(a[-24:], (n - len(a)) // 24 + 1)][:n]


def init():
    """Worker setup: the base runner, then the hourly prices and the OPSD demand."""
    import extra_runs as X
    X._init(RUN)
    import tariff4 as G4
    TD, b = X._W["TD"], X._W["b"]
    M2 = b["M2"]
    P = np.load(os.path.join(RUN, "opsd_profiles.npz"))
    PI, PE = _series(P["price_import"], 8784), _series(P["price_export"], 8784)
    _S.update(PI=PI, PE=PE, P=P)

    def _econ(cfg, imp_mw, exp_mw, load_mw, soh2_0, soh2_end, E_HD, hour0=0):
        n = len(imp_mw)
        pi, pe = PI[hour0:hour0 + n], PE[hour0:hour0 + n]
        imp_cost, exp_rev = float(np.sum(pi * imp_mw)), float(np.sum(pe * exp_mw))
        h2 = (soh2_0 - soh2_end) * E_HD * LAM_REF
        grid_only = float(np.sum(pi * load_mw))
        cost = imp_cost - exp_rev
        load = float(np.sum(load_mw))
        return {"cost_k": cost / 1e3, "cost_corr_k": (cost + h2) / 1e3,
                "cost_ratio_pct": 100.0 * (cost + h2) / grid_only, "grid_only_cost_k": grid_only / 1e3,
                "import_MWh": float(np.sum(imp_mw)), "export_MWh": float(np.sum(exp_mw)),
                "import_cost_k": imp_cost / 1e3, "export_rev_k": exp_rev / 1e3, "h2_correction_k": h2 / 1e3,
                "self_sufficiency_pct": 100.0 * (1.0 - float(np.sum(imp_mw)) / load),
                "peak_import_MW": float(np.max(imp_mw)) if n else 0.0}

    def day_reward(cfg, env, sl, dh2_mwh):
        imp = np.asarray(env.log["P_def"][sl]) / 1e6
        exp = np.asarray(env.log["P_curt"][sl]) / 1e6
        c = float(np.sum(PI[sl] * imp) - np.sum(PE[sl] * exp)) / LAM_REF
        return -c + dh2_mwh, c
    G4._econ = _econ
    G4.day_reward = day_reward
    base_plant = X._plant

    def plant(task):
        pl = base_plant(task)
        y, n = pl.year, len(pl.df)
        yl = 2015 + (y - 2005) % 5
        L0 = pl.df["P_load_W"].to_numpy(float)
        sc = L0.mean() / P["load_%d" % yl][:n].mean()
        L = _series(P["load_%d" % yl], n) * sc
        Lf = _series(P["fcst_%d" % yl], n + H) * sc
        pl.df = pl.df.copy()
        pl.df["P_load_W"] = L
        F = np.array(b["forecasts"](y)[:n], dtype=float)
        F[:, :, 0] = np.stack([Lf[t:t + H] for t in range(n)])
        pl._F = F / 1e6
        nv, DEF, CUR = M2.NV, M2.DEF, M2.CUR
        orig = pl.step

        def step(a):
            t0 = pl.t
            for k in range(pl.ctl.H):
                pl.c0[nv * k + DEF] = PI[min(t0 + k, len(PI) - 1)] / LAM_REF * M2.DT_H
                pl.c0[nv * k + CUR] = -PE[min(t0 + k, len(PE) - 1)] / LAM_REF * M2.DT_H
            return orig(a)
        pl.step = step
        return pl
    X._plant = plant
    import extra_runs
    extra_runs._plant = plant


def _run(task):
    """One year, scored once; with "days", also the daily corrected costs at the scenario prices."""
    import extra_runs as X
    t0 = time.time()
    TD, b = X._W["TD"], X._W["b"]
    pl = X._plant(task)
    if task["policy"] == "fixed_w":
        pl.anchor = tuple(float(v) for v in task["w"])
    _, k = TD.run_year(pl, X._policy(task, pl))
    if task.get("exact"):
        import stats_case2 as S
        cap = pl.capture()
        k, net = TD.score(b, cap, k)
        ps = np.asarray(net["P_slack"], float)
        n = len(ps)
        h = np.arange(n)
        grid = _S["PI"][h] * np.clip(ps, 0, None) - _S["PE"][h] * np.clip(-ps, 0, None)
        sh = np.asarray(cap["soh2"], float)
        nd = n // H
        start = np.r_[0.5, sh[H - 1:H * nd - 1:H]]
        end = sh[H - 1:H * nd:H]
        d = grid[:H * nd].reshape(nd, H).sum(1) + LAM_REF * S.E_HD * (start[:nd] - end[:nd])
        assert abs(d.sum() / 1e3 - k["cost_corr_k_exact"]) < 0.05 * max(1.0, abs(k["cost_corr_k_exact"])) / 10
        k["days"] = d.tolist()
    k.update(task=task, wall=(time.time() - t0) / 60)
    return k


def run_all(tasks, workers, log=print):
    import hashlib
    from concurrent.futures import ProcessPoolExecutor, as_completed
    cache = os.path.join(RUN, "cache")
    os.makedirs(cache, exist_ok=True)
    path = lambda t: os.path.join(cache, hashlib.sha1(json.dumps(t, sort_keys=True).encode()).hexdigest()[:16] + ".json")  # noqa: E731
    out, todo = {}, []
    for t in tasks:
        if os.path.exists(path(t)):
            out[json.dumps(t, sort_keys=True)] = json.load(io.open(path(t), encoding="utf-8"))
        else:
            todo.append(t)
    if todo:
        log("  %d run(s), %d cached, %d workers" % (len(todo), len(tasks) - len(todo), workers))
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=workers, initializer=init) as ex:
            futs = {ex.submit(_run, t): t for t in todo}
            for i, f in enumerate(as_completed(futs), 1):
                t, k = futs[f], f.result()
                import core
                core.dump_json(k, path(t))
                out[json.dumps(t, sort_keys=True)] = json.load(io.open(path(t), encoding="utf-8"))
                if i % max(1, len(todo) // 10) == 0 or i == len(todo):
                    log("  %d/%d (%.1f min)" % (i, len(todo), (time.time() - t0) / 60))
    return out


def run(workers):
    key = lambda t: json.dumps(t, sort_keys=True)  # noqa: E731

    def slopes(lo, hi, wb, y, exact=False):
        return {"policy": "fixed_w", "w": [1.0, wb], "year": y, "exact": exact,
                "slopes": [lo / LAM_REF, hi / LAM_REF]}
    grid = [(lo, hi, wb) for wb in W_B for lo in V_LO for hi in V_HI if hi <= lo]
    res = run_all([slopes(*g, y) for g in grid for y in VAL], workers)
    val = {g: float(np.mean([res[key(slopes(*g, y))]["cost_ratio_pct"] for y in VAL])) for g in grid}
    mpc_val = val[(135.0, 45.0, 1.0)]
    best = min(grid, key=lambda g: val[g])
    print("validation: MPC %.3f %%, best slopes %s %.3f %%" % (mpc_val, best, val[best]), flush=True)

    mpc = lambda y: {"policy": "fixed_w", "w": [1.0, 1.0], "year": y, "exact": True}  # noqa: E731
    cpo = lambda s, y: {"policy": "mpcdrl", "seed": s, "year": y, "exact": True}  # noqa: E731
    tasks = [mpc(y) for y in TEST] + [slopes(*best, y, True) for y in TEST] + [cpo(s, y) for s in SEEDS for y in TEST]
    res.update(run_all(tasks, workers))

    import stats_case2 as S
    base = np.concatenate([res[key(mpc(y))]["days"] for y in TEST])
    grid_only = float(np.mean([res[key(mpc(y))]["grid_only_cost_k_exact"] for y in TEST]))
    pp = 365.0 / (grid_only / 100.0)
    rows = {}

    def row(name, ts):
        chi = [np.mean([res[key(t)]["cost_ratio_pct_exact"] for t in tt]) for tt in ts]
        days = np.mean([np.concatenate([res[key(t)]["days"] for t in tt]) for tt in ts], axis=0)
        d = (days - base) / 1e3            # daily costs in cu, the CI helper works in k cu
        rows[name] = {"chi": float(np.mean(chi)), "chi_seed_std": float(np.std(chi)),
                      "delta_pp": float(np.mean(chi) - np.mean([res[key(mpc(y))]["cost_ratio_pct_exact"] for y in TEST])),
                      "ci7": [float(x * pp) for x in S.ci_block(d, 7)],
                      "kappa_min": float(min(res[key(t)]["kappa_exact_pct"] for tt in ts for t in tt)),
                      "import_MWh": float(np.mean([res[key(t)]["import_MWh_exact"] for tt in ts for t in tt])),
                      "export_MWh": float(np.mean([res[key(t)]["export_MWh_exact"] for tt in ts for t in tt]))}
    row("MPC", [[mpc(y) for y in TEST]])
    row("Separate slopes (re-tuned)", [[slopes(*best, y, True) for y in TEST]])
    row("MPC-CPO (base policies, ten-seed mean)", [[cpo(s, y) for y in TEST] for s in SEEDS])
    out = {"validation_mpc": mpc_val, "best_slopes": {"v_lo": best[0], "v_hi": best[1], "w_B": best[2]},
           "validation_best": val[best], "rows": rows,
           "seeds_better": int(sum(np.mean([res[key(cpo(s, y))]["cost_ratio_pct_exact"] for y in TEST])
                                   < rows["MPC"]["chi"] for s in SEEDS))}
    import core
    core.dump_json(out, os.path.join(RUN, "opsd_results.json"))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "setup":
        setup(sys.argv[2])
    else:
        w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6
        run(w)
