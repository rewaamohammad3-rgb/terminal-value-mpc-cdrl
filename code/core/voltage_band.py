"""Battery ratings, the voltage guard band and the year runner used by the day-ahead controller."""
import time


import numpy as np


import planner as M2
import indicators as IND
import forecast as FC
from dispatch import Dispatch
from controller import terminal_target

m = M2.m
W = M2.W
BD, BC, HD, HC = M2.BD, M2.BC, M2.HD, M2.HC
TEST = W.TEST_YEARS


def set_bess(c_rated=8000.0, p_max=1200e3, soc_min=0.20, soc_max=0.90):
    """Rescale the battery in both the controller and the plant."""
    p = m.BESSParams(C_rated=c_rated, P_max=p_max, SoC_min=soc_min, SoC_max=soc_max)
    M2.E_B = m.BESS(p).v_oc(0.6) * p.C_rated * 3600 / 3.6e9
    M2.A_B = p.eta_c * M2.DT_H / M2.E_B
    M2.P_B = p.P_max / 1e6
    M2.SOC_MIN, M2.SOC_MAX = p.SoC_min, p.SoC_max
    return p


class VBand:
    """The hydrogen band the realised weather allows, with the reactive power reopened if needed."""

    STEP = 0.005

    def __init__(self, load_mw, pv_mw, wind_mw, q, s_conv, p_min_fc=0.0, p_min_el=0.0):
        self.weather = (load_mw, pv_mw, wind_mw)
        self.q_planned = q
        self.s_conv = s_conv
        self.p_min_fc = p_min_fc
        self.p_min_el = p_min_el
        self.q = q
        self.reopened = False

    def _band(self, pb, q):
        cap = max(0.0, self.s_conv ** 2 - q ** 2) ** 0.5 if self.s_conv else None
        return M2.ph_band(*self.weather, pb, q=q, cap=cap)

    def _operable(self, lo, hi):
        """Does [lo, hi] contain a hydrogen power the unit can actually be asked for?"""
        if lo <= 0.0 <= hi:
            return True
        if max(lo, self.p_min_fc) <= min(hi, M2.P_FC):
            return True
        return max(lo, -M2.P_EL) <= min(hi, -self.p_min_el)

    def __call__(self, pb):
        self.q, self.reopened = self.q_planned, False
        lo, hi = self._band(pb, self.q_planned)
        if lo <= hi or not self.s_conv:
            return lo, hi
        best = usable = None
        n = int(round(self.s_conv / self.STEP))
        for i in range(-n, n + 1):  # only ever reached on an empty band
            q = i * self.STEP
            a, b = self._band(pb, q)
            if a > b:
                continue
            d = abs(q - self.q_planned)
            if best is None or d < best[0]:
                best = (d, q, a, b)
            if self._operable(a, b) and (usable is None or d < usable[0]):
                usable = (d, q, a, b)
        pick = usable or best
        if pick is None:
            return lo, hi  # nothing opens it, keep the empty band
        self.q, self.reopened = pick[1], True
        return pick[2], pick[3]


def run(year=2020, forecast="lstm", horizon=48, rho=0.01, lam_v=10.0, lam_term=800.0,
        terminal=True, fc_min=0.15, el_min=0.15, min_run_h=2, s_conv=1.0, vclip=True,
        c_rated=8000.0, p_max=1200e3, soc_min=0.20, soc_max=0.90,
        soh2_0=0.5, s_res=0.3, hours=None):
    bess = set_bess(c_rated, p_max, soc_min, soc_max)
    df = W.profile_frame(year)
    if hours:
        df = df.iloc[:int(hours)].reset_index(drop=True)
    feeder = m.Feeder(m.CAPACITORS_MVAR)
    env = m.THESSEnv(df, 3600.0, feeder, bess_p=bess, hfc_p=m.HFCParams(), soh2_0=soh2_0)
    env.reset()
    env.sc = IND.NoSC()
    N = env.N

    F = FC.forecasts(year, forecast)[:N]  # (N, 48, 3) load, pv, wind in W
    L_true, R_true = env.P_load / 1e6, env.P_res / 1e6

    ctl = M2.MPC2(horizon=horizon, rho=rho, lam_v=lam_v, lam_term=lam_term,
                  s_res=s_res, s_conv=s_conv)
    dsp = Dispatch(s_res=s_res, fc_min=fc_min, el_min=el_min, min_run_h=min_run_h)
    pb_prev = ph_prev = 0.0
    q_log = np.zeros(N)
    t0, solve_s, fails, reopened = time.time(), [], 0, 0
    for t in range(N):
        Lh = F[t, :horizon, 0] / 1e6
        pvh = F[t, :horizon, 1] / 1e6
        wdh = F[t, :horizon, 2] / 1e6
        s_term = terminal_target(t, N, horizon, soh2_0, s_res) if terminal else None
        ts = time.time()
        x = ctl.solve(env.bess.soc, env.hfc.soh2, Lh, pvh + wdh, pvh, wdh,
                      pb_prev, ph_prev, s_term)
        solve_s.append(time.time() - ts)
        if x is None:
            fails += 1
            pb = ph = 0.0
            e = L_true[t] - R_true[t]
        else:
            pb, ph = x[BD] - x[BC], x[HD] - x[HC]
            e = (L_true[t] - R_true[t]) - (Lh[0] - (pvh[0] + wdh[0]))
        band = None
        qh = float(np.clip(ctl.q_applied, -s_conv, s_conv)) if s_conv else 0.0
        q_used = qh
        if vclip:
            band = VBand(L_true[t], env.P_pv[t] / 1e6, env.P_wind[t] / 1e6, qh, s_conv,
                         p_min_fc=fc_min * M2.P_FC, p_min_el=el_min * M2.P_EL)
        pb, ph = dsp(env, pb, ph, e, band)
        if band is not None:
            q_used = band.q
            reopened += band.reopened
        pb_prev, ph_prev = pb, ph
        if s_conv:
            room = max(0.0, s_conv ** 2 - ph ** 2) ** 0.5
            q_log[t] = float(np.clip(q_used, -room, room))
        env.step(t, pb * 1e6, 0.0, ph * 1e6)

    volt = M2.voltage_study_q(env, q_log if s_conv else None)
    k = IND.five(env, volt, soh2_0)
    k.update(year=year, forecast=forecast, horizon=horizon, rho=rho, lam_v=lam_v,
             terminal=terminal, fc_min=fc_min, s_conv=s_conv, vclip=vclip, c_rated=c_rated,
             p_max_MW=p_max / 1e6, soc_min=soc_min, soc_max=soc_max,
             usable_MWh=M2.E_B * (soc_max - soc_min), hours=N, infeasible=fails,
             q_reopened=reopened,
             solve_ms=1000 * float(np.mean(solve_s)), minutes=(time.time() - t0) / 60)
    return k
