import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core       # noqa: E402
import dayahead   # noqa: E402


def main():
    run_dir, year = sys.argv[1], int(sys.argv[2])
    cfg = core.load_config(os.path.join(run_dir, "config_used.py"))
    b = core.bootstrap(cfg, run_dir)
    import drl_env as E
    E.PROD_DATA = b["forecast_dir"]
    core.set_defaults(E.Plant.__init__, s_conv=float(cfg.S_CONV_MVA), horizon=24)
    DA = dayahead.make_plant_class(E, b)

    t0 = time.time()
    pl = DA(year=year)
    obs, act, rew, cost = [], [], [], []
    o = pl.reset_day()
    pol = dayahead.mpc_policy(b, cfg, pl)
    done = False
    while not done:
        a = pol(o)
        obs.append(o)
        act.append(a)
        o, r, done, info = pl.step_day(a)
        rew.append(r)
        cost.append(info["cost"])
    k = pl.metrics(exact=False)
    out = os.path.join(run_dir, "demos")
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "demo_%d.npz" % year),
                        obs=np.asarray(obs, np.float32), act=np.asarray(act, np.float32),
                        reward=np.asarray(rew, np.float64), cost=np.asarray(cost, np.float64),
                        deficit=k["D_L_corrected_pct"])
    print("demos %d: %d days, MPC cost ratio on the DRL plant %.3f %%, %.1f min"
          % (year, len(obs), k.get("cost_ratio_pct", float("nan")), (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
