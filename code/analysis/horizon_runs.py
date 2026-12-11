# -*- coding: utf-8 -*-
"""The MPC with a 7-day (168 h) planning horizon.

Same plant, real-time layer, terminal values (w = 1) and nonlinear DistFlow scoring as the MPC row;
only the first 24 h of each plan are committed and the plan is re-solved at 00:00 every day.

  h48_repeat    48 h horizon, hours 25-48 repeat the 00:00 LSTM forecast   (check: the 48 h row of S6, 27.113 %)
  h168_repeat   168 h horizon, days 2-7 repeat the 00:00 LSTM forecast     (horizon length only)
  h24_perfect   24 h horizon, perfect forecasts                            (check: 25.434 %)
  h168_perfect  168 h horizon, perfect 7-day forecasts                     (value of a true week-ahead outlook)

Perfect forecasts are the realized load, PV and wind; after the last day of a year they repeat that
day (as in the perfect-foresight runs). Each task writes runs/main/horizon/<name>_<year>.{json,npz}.

usage:  python -B analysis/horizon_runs.py [workers]
"""
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
RUN = os.path.join(CODE, "runs", "main")
OUT = os.path.join(RUN, "horizon")
sys.path[:0] = [os.path.join(CODE, "lib"), os.path.join(CODE, "mpc_drl_targets"), HERE]
YEARS = [2019, 2020, 2021, 2022, 2023]
VARIANTS = {"h48_repeat": (48, "repeat"), "h168_repeat": (168, "repeat"),
            "h24_perfect": (24, "perfect"), "h168_perfect": (168, "perfect")}
H = 24


def _truth(env, horizon):
    a = np.stack([env.P_load, env.P_pv, env.P_wind], axis=1) / 1e6         # MW, (N, 3)
    pad = np.concatenate([a, np.tile(a[-H:], (horizon // H + 2, 1))], axis=0)
    return pad


def run_task(name, year):
    import extra_runs as X
    X._init(RUN)
    TD, b, cfg = X._W["TD"], X._W["b"], X._W["cfg"]
    import dayahead
    horizon, fc = VARIANTS[name]
    t0w = time.time()

    class Plant(TD.TargetsYear):
        def __init__(self):
            super(Plant, self).__init__(b, cfg, year)
            if horizon != H:
                self.ctl = dayahead.new_controller(b, cfg, horizon=horizon)
                self.c0 = self.ctl.c.copy()
                k = np.arange(self.ctl.H) * b["M2"].NV
                self.i_bd, self.i_bc = k + b["M2"].BD, k + b["M2"].BC
            self.truth = None

        def reset(self):
            if fc == "perfect":
                # realized load, PV and wind as the forecast of every hour (also in the observation)
                o = super(Plant, self).reset()
                tr = _truth(self.env, H)
                n = self.N
                self._F = np.stack([tr[t:t + H] for t in range(n)], axis=0)
                self.F = self._F
                self.truth = _truth(self.env, horizon)
                return o
            return super(Plant, self).reset()

        def step(self, a):
            if self.ctl.H == H:
                return super(Plant, self).step(a)
            from run_stage2 import terminal_target
            orig, t0, me = dayahead.plan_day, self.t, self

            def plan_long(b_, ctl, soc, soh2, Fday, pbp, php, s_term):
                if fc == "perfect":
                    f = me.truth[t0:t0 + ctl.H]
                else:
                    f = np.concatenate([me.F[t0, :H]] * (ctl.H // H), axis=0)
                s_long = terminal_target(t0, me.N, ctl.H, me.soh2_0, me.s_res)
                return orig(b_, ctl, soc, soh2, f, pbp, php, s_long)
            dayahead.plan_day = plan_long
            try:
                return super(Plant, self).step(a)
            finally:
                dayahead.plan_day = orig

    pl = Plant()
    a0 = np.zeros(2)
    _, k = TD.run_year(pl, lambda o: a0)
    cap = pl.capture()
    k, net = TD.score(b, cap, k)
    import stats_case2 as S
    d = S.daily(net["P_slack"], cap["soh2"], S.E_HD)
    k.update(variant=name, horizon=int(pl.ctl.H), forecast=fc, year=year,
             daily_sum_k=float(d.sum()), wall_minutes=(time.time() - t0w) / 60.0)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, "%s_%d.npz" % (name, year)), daily_corr_k=d,
                        soh2=np.asarray(cap["soh2"], np.float32))
    import core
    core.dump_json(k, os.path.join(OUT, "%s_%d.json" % (name, year)))
    return name, year, k["cost_ratio_pct_exact"], k["wall_minutes"]


def main():
    from concurrent.futures import ProcessPoolExecutor, as_completed
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    todo = [(n, y) for n in VARIANTS for y in YEARS
            if not os.path.exists(os.path.join(OUT, "%s_%d.json" % (n, y)))]
    print("%d task(s), %d workers" % (len(todo), workers), flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_task, n, y) for n, y in todo]
        for f in as_completed(futs):
            n, y, r, mins = f.result()
            print("%s  %-13s %d  cost ratio %.3f %%  (%.1f min)" % (time.strftime("%H:%M:%S"), n, y, r, mins),
                  flush=True)


if __name__ == "__main__":
    main()
