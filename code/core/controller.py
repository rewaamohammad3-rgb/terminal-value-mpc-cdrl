"""Hourly simulation loop of the planner and the real-time layer, and the soft end-of-year tank target."""
import time

import numpy as np


import planner as M2
import indicators as IND
from dispatch import Dispatch

W = M2.W
m = M2.m
BD, BC, HD, HC = M2.BD, M2.BC, M2.HD, M2.HC
TERM_WINDOW_H = 2000  # about three months of gradual refill


def terminal_target(t, N, horizon, soh2_0, s_res):
    """The tank level required at the end of the horizon, ramped over the closing window."""
    frac = (t + horizon - (N - TERM_WINDOW_H)) / float(TERM_WINDOW_H)
    if frac <= 0.0:
        return None
    return s_res + (soh2_0 - s_res) * min(frac, 1.0)


def perfect(year, horizon):
    """(N, H, 3) perfect foresight of load, pv and wind in MW, padded by repeating the last day."""
    d = W.build(year)
    a = np.stack([d["load"], d["pv"], d["wind"]], axis=1) / 1e6
    n = len(a)
    pad = np.concatenate([a, np.tile(a[-24:], (horizon // 24 + 2, 1))], axis=0)
    return np.stack([pad[t:t + horizon] for t in range(n)], axis=0)


def run(year=2020, horizon=48, rho=0.01, lam_v=10.0, lam_term=800.0, terminal=True,
        fc_min=0.15, el_min=0.15, min_run_h=2, soh2_0=0.5, s_res=0.3, s_conv=1.0,
        hours=None, verbose=False):
    df = W.profile_frame(year)
    if hours:
        df = df.iloc[:int(hours)].reset_index(drop=True)
    feeder = m.Feeder(m.CAPACITORS_MVAR)
    env = m.THESSEnv(df, 3600.0, feeder, hfc_p=m.HFCParams(), soh2_0=soh2_0)
    env.reset()
    env.sc = IND.NoSC()
    F = perfect(year, horizon)[:env.N]
    L_true = env.P_load / 1e6
    R_true = env.P_res / 1e6

    ctl = M2.MPC2(horizon=horizon, rho=rho, lam_v=lam_v, lam_term=lam_term, s_res=s_res,
                  s_conv=s_conv)
    dsp = Dispatch(s_res=s_res, fc_min=fc_min, el_min=el_min, min_run_h=min_run_h)
    pb_prev = ph_prev = 0.0
    N = env.N
    t0, solve_s, fails = time.time(), [], 0
    q_log = np.zeros(N)
    for t in range(N):
        Lh, pvh, wdh = F[t, :, 0], F[t, :, 1], F[t, :, 2]
        Rh = pvh + wdh
        s_term = terminal_target(t, N, horizon, soh2_0, s_res) if terminal else None
        ts = time.time()
        x = ctl.solve(env.bess.soc, env.hfc.soh2, Lh, Rh, pvh, wdh, pb_prev, ph_prev, s_term)
        solve_s.append(time.time() - ts)
        if x is None:
            fails += 1
            pb = ph = 0.0
            e = L_true[t] - R_true[t]
        else:
            pb, ph = x[BD] - x[BC], x[HD] - x[HC]
            e = (L_true[t] - R_true[t]) - (Lh[0] - Rh[0])
        pb, ph = dsp(env, pb, ph, e)
        pb_prev, ph_prev = pb, ph
        if s_conv:
            room = max(0.0, s_conv ** 2 - ph ** 2) ** 0.5
            q_log[t] = float(np.clip(ctl.q_applied, -room, room))
        env.step(t, pb * 1e6, 0.0, ph * 1e6)
        if verbose and t % 2000 == 0:
            print("   t=%5d  SoC %.3f  SoH2 %.3f" % (t, env.bess.soc, env.hfc.soh2), flush=True)

    volt = M2.voltage_study_q(env, q_log if s_conv else None)
    k = IND.five(env, volt, soh2_0)
    k.update(year=year, horizon=horizon, rho=rho, lam_v=lam_v, lam_term=lam_term,
             terminal=terminal, fc_min=fc_min, el_min=el_min, min_run_h=min_run_h,
             s_res=s_res, s_conv=s_conv, hours=env.N, forecast="perfect",
             infeasible=fails,
             q_mean_abs_Mvar=float(np.abs(q_log).mean()),
             q_max_abs_Mvar=float(np.abs(q_log).max()),
             q_hours_pct=100.0 * float(np.mean(np.abs(q_log) > 1e-6)),
             solve_ms=1000 * float(np.mean(solve_s)),
             minutes=(time.time() - t0) / 60)
    return k
