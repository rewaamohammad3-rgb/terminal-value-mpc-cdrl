"""The microgrid as a reinforcement learning environment for the direct-scheduling agents."""
import os

import numpy as np

import settings
import indicators as IND
import forecast as FC
import voltage_band as S3
import dispatch as DSP
import planner as M2
import distflow as NP

m, W = M2.m, M2.W
PROD_DATA = settings.forecast_dir()
YEARS = (2019, 2020, 2021, 2022, 2023)
MODE = "planner"
_ORIG_FC = FC.forecasts


def _forecasts(year, mode="lstm"):
    """The saved 24 h forecasts that the planner also uses."""
    if mode == MODE:
        return np.load(os.path.join(PROD_DATA, settings.FORECAST % year))
    return _ORIG_FC(year, mode)


FC.forecasts = _forecasts
S3.FC.forecasts = _forecasts

LOAD_SCALE, PV_SCALE, WIND_SCALE = 4.0, 2.0, 4.0
V_LO_STAT, V_HI_STAT = 0.95 ** 2, 1.05 ** 2  # the statutory band, in V squared


def _mpc_action(year, pl):
    """The controller's committed action for every hour of `year`, in the agent's own units."""
    import glob
    pat = os.environ.get("DRL_MPC_TRACE", "trace_%d.npz") % year
    hit = sorted(glob.glob(pat))
    if not hit:
        raise FileNotFoundError(
            "the residual agent needs the controller's trace for %d; none matches %s"
            % (year, pat))
    tr = np.load(hit[0])
    cb, ch, qh = tr["cmd_b"] / 1e6, tr["cmd_h"] / 1e6, tr["qh"]
    a = np.empty((len(cb), 3), np.float64)
    a[:, 0] = cb / pl.P_B
    a[:, 1] = np.where(ch >= 0, ch / pl.P_FC, ch / pl.P_EL)
    a[:, 2] = qh / pl.s_conv if pl.s_conv else 0.0
    return np.clip(a, -1.0, 1.0)
ACT_DIM = 3  # battery, hydrogen, reactive


class Plant(object):

    STEP_Q = 0.005  # Mvar, the grid VBand walks when it has to reopen q

    def __init__(self, year=2020, horizon=24, residual=False, res_scale=1.0,
                 s_conv=1.0, soh2_0=0.5, s_res=0.3,
                 shield=True, obs_forecast=True, voltage_cost=True,
                 fc_min=0.15, el_min=0.15, min_run_h=2,
                 lam_c=0.10, lam_b=0.5, eps=0.01, lam_v=10.0, lam_term=800.0, rho=0.01):
        settings.apply()
        self.year, self.H, self.s_conv = year, horizon, s_conv
        self.soh2_0, self.s_res = soh2_0, s_res
        self.shield, self.obs_forecast, self.voltage_cost = shield, obs_forecast, voltage_cost
        self.residual = residual
        self.res_scale = float(res_scale)
        self.fc_min, self.el_min, self.min_run_h = fc_min, el_min, min_run_h
        self.lam_c, self.lam_b, self.eps = lam_c, lam_b, eps
        self.lam_v, self.lam_term, self.rho = lam_v, lam_term, rho

        bess = S3.set_bess()
        self.P_B, self.P_FC, self.P_EL = M2.P_B, M2.P_FC, M2.P_EL
        self.A_mpc = _mpc_action(year, self) if residual else None
        self.SOC_MIN, self.SOC_MAX = M2.SOC_MIN, M2.SOC_MAX
        self.E_B, self.A_B, self.DT_H = M2.E_B, M2.A_B, M2.DT_H
        self.ETA_C = M2._B.eta_c
        self.V_LO, self.V_HI = M2.V_LO, M2.V_HI
        self.GB, self.GQ, self.GH = M2.GB, M2.GQ, M2.GH

        df = W.profile_frame(year)
        feeder = m.Feeder(m.CAPACITORS_MVAR)
        self.env = m.THESSEnv(df, 3600.0, feeder, bess_p=bess, hfc_p=m.HFCParams(),
                              soh2_0=soh2_0)
        self.env.reset()
        self.env.sc = IND.NoSC()
        self.N = self.env.N

        self.L = self.env.P_load / 1e6
        self.PV = self.env.P_pv / 1e6
        self.WD = self.env.P_wind / 1e6
        self.net = self.L - self.PV - self.WD

        self.BLO, self.BHI = M2.v_base(self.L, self.PV, self.WD)

        F = _forecasts(year, MODE)[:self.N]
        if F.shape[1] < horizon:
            raise ValueError("forecast horizon %d is shorter than %d" % (F.shape[1], horizon))
        self.F = F[:, :horizon, :] / 1e6  # (N, H, 3) in MW
        self.Fnet = self.F[:, :, 0] - self.F[:, :, 1] - self.F[:, :, 2]

        hod = np.arange(self.N) % 24
        doy = (np.arange(self.N) // 24) % 366
        self.cal = np.stack([np.sin(2 * np.pi * hod / 24.0), np.cos(2 * np.pi * hod / 24.0),
                             np.sin(2 * np.pi * doy / 366.0), np.cos(2 * np.pi * doy / 366.0)],
                            axis=1)

        self.dsp = DSP.Dispatch(s_res=s_res, fc_min=fc_min, el_min=el_min, min_run_h=min_run_h)
        self.qg = None  # the reopening grid, built lazily
        self.obs_dim = len(self._obs(0, 0.0, 0.0))
        self.reset()

    def _obs(self, t, pb_prev, ph_prev):
        e = self.env
        head = [(e.bess.soc - 0.55) / 0.35, (e.hfc.soh2 - 0.5) / 0.5,
                self.net[t] / LOAD_SCALE,
                pb_prev / self.P_B, ph_prev / self.P_FC,
                t / float(self.N),
                self._term_target(t) or 0.0]
        head.extend(self.cal[t])
        if self.residual:
            head.extend(self.A_mpc[t])
        if self.obs_forecast:
            head.extend(self.Fnet[t] / LOAD_SCALE)
            head.extend(self.F[t, :, 0] / LOAD_SCALE)
            head.extend(self.F[t, :, 1] / PV_SCALE)
            head.extend(self.F[t, :, 2] / WIND_SCALE)
        return np.asarray(head, dtype=np.float32)

    def _term_target(self, t):
        """The planner's own terminal tank ramp, so the agent sees the same closing pressure."""
        return S3.terminal_target(t, self.N, self.H, self.soh2_0, self.s_res)

    def _band(self, t, pb, q):
        """The hydrogen range that holds the guarded band, identical to M2.ph_band."""
        shift = self.GB * pb + self.GQ * q
        lo = float(np.max((self.V_LO - (self.BLO[t] + shift)) / self.GH))
        hi = float(np.min((self.V_HI - (self.BHI[t] + shift)) / self.GH))
        cap = (max(0.0, self.s_conv ** 2 - q ** 2) ** 0.5) if self.s_conv else None
        lo_lim = -self.P_EL if cap is None else max(-self.P_EL, -cap)
        hi_lim = self.P_FC if cap is None else min(self.P_FC, cap)
        return max(lo, lo_lim), min(hi, hi_lim)

    def _operable(self, lo, hi):
        if lo <= 0.0 <= hi:
            return True
        if max(lo, self.fc_min * self.P_FC) <= min(hi, self.P_FC):
            return True
        return max(lo, -self.P_EL) <= min(hi, -self.el_min * self.P_EL)

    def _reopen(self, t, pb, q_planned):
        """VBand's search for the nearest q that opens a usable band, vectorised over the grid."""
        if self.qg is None:
            n = int(round(self.s_conv / self.STEP_Q))
            self.qg = np.arange(-n, n + 1) * self.STEP_Q
        qg = self.qg
        A = self.V_LO - (self.BLO[t] + self.GB * pb)
        B = self.V_HI - (self.BHI[t] + self.GB * pb)
        lo = np.max((A[None, :] - self.GQ[None, :] * qg[:, None]) / self.GH[None, :], axis=1)
        hi = np.min((B[None, :] - self.GQ[None, :] * qg[:, None]) / self.GH[None, :], axis=1)
        cap = np.sqrt(np.maximum(0.0, self.s_conv ** 2 - qg ** 2))
        lo = np.maximum(lo, np.maximum(-self.P_EL, -cap))
        hi = np.minimum(hi, np.minimum(self.P_FC, cap))
        ok = lo <= hi
        if not ok.any():
            return q_planned, None
        order = np.argsort(np.abs(qg - q_planned))
        best = None
        for i in order:
            if not ok[i]:
                continue
            if best is None:
                best = i
            if self._operable(lo[i], hi[i]):
                return float(qg[i]), (float(lo[i]), float(hi[i]))
        return float(qg[best]), (float(lo[best]), float(hi[best]))

    def _slack(self, t, pb, ph, q):
        """The planner's own voltage slack for this hour, in V squared units."""
        v = self.BLO[t] + self.GB * pb + self.GQ * q + self.GH * ph
        u = self.BHI[t] + self.GB * pb + self.GQ * q + self.GH * ph
        under = max(0.0, float(np.max(self.V_LO - v)))
        over = max(0.0, float(np.max(u - self.V_HI)))
        return under + over

    def _viol(self, t, pb, ph, q):
        """Is any monitored bus outside the statutory band this hour, on the linearised model?"""
        v = self.BLO[t] + self.GB * pb + self.GQ * q + self.GH * ph
        u = self.BHI[t] + self.GB * pb + self.GQ * q + self.GH * ph
        return float(np.min(v) < V_LO_STAT or np.max(u) > V_HI_STAT)

    def reset(self):
        self.env.reset()
        self.env.sc = IND.NoSC()
        self.dsp.reset()
        self.t = 0
        self.pb_prev = self.ph_prev = 0.0
        self.q_log = np.zeros(self.N)
        self.reopened = 0
        self.cost_hours = 0  # hours outside the statutory band, the constraint
        self.guard_hours = 0
        return self._obs(0, 0.0, 0.0)

    def project(self, a):
        """The plant envelope, applied to a raw action in [-1, 1]^3. Returns pb, ph, q in MW."""
        if self.residual:
            a = np.clip(self.res_scale * np.asarray(a, np.float64)
                        + self.A_mpc[min(self.t, self.N - 1)], -1.0, 1.0)
        e = self.env
        soc, soh2 = e.bess.soc, e.hfc.soh2
        lim_d = min(self.P_B, max(0.0, (soc - self.SOC_MIN) * self.E_B / (self.ETA_C * self.DT_H)))
        lim_c = min(self.P_B, max(0.0, (self.SOC_MAX - soc) * self.E_B / (self.ETA_C * self.DT_H)))
        pb = min(max(float(a[0]) * self.P_B, -lim_c), lim_d)

        q = float(np.clip(float(a[2]) * self.s_conv, -self.s_conv, self.s_conv)) \
            if self.s_conv else 0.0
        raw = float(a[1])
        ph = raw * self.P_FC if raw >= 0 else raw * self.P_EL
        if ph > 0 and soh2 <= self.s_res:
            ph = 0.0  # the reserve gate, as the rule applies it
        if self.s_conv:  # the capability circle, q committed first
            cap = max(0.0, self.s_conv ** 2 - q ** 2) ** 0.5
            ph = float(np.clip(ph, -min(self.P_EL, cap), min(self.P_FC, cap)))
        return pb, ph, q

    def step(self, a):
        """One hour. Returns obs, reward, done, info; info carries the constraint cost."""
        t = self.t
        pb, ph, q = self.project(a)

        band = None
        if self.shield:
            lo, hi = self._band(t, pb, q)
            if lo > hi and self.s_conv:
                q2, b2 = self._reopen(t, pb, q)
                if b2 is not None:
                    q, (lo, hi) = q2, b2
                    self.reopened += 1
            band = (lo, hi)
        ph = self.dsp._min_load(ph, band)
        if self.s_conv:
            room = max(0.0, self.s_conv ** 2 - ph ** 2) ** 0.5
            q = float(np.clip(q, -room, room))
        self.q_log[t] = q

        soh2_was = self.env.hfc.soh2
        self.env.step(t, pb * 1e6, 0.0, ph * 1e6)
        L = self.env.log
        D = L["P_def"][t] / 1e6
        C = L["P_curt"][t] / 1e6
        slack = self._slack(t, pb, ph, q)
        viol = self._viol(t, pb, ph, q)
        self.cost_hours += viol > 0.0
        self.guard_hours += slack > 0.0

        kb = self.lam_b * self.E_B * self.A_B
        cost = (self.DT_H * D + self.lam_c * self.DT_H * C
                + (kb + self.eps * self.DT_H) * max(pb, 0.0)
                + (-kb + self.eps * self.DT_H) * max(-pb, 0.0)
                + self.eps * self.DT_H * abs(ph)
                + self.rho * ((pb - self.pb_prev) ** 2 + (ph - self.ph_prev) ** 2)
                + (soh2_was - self.env.hfc.soh2) * M2.E_HD)
        if self.voltage_cost:
            cost += self.lam_v * slack

        self.pb_prev, self.ph_prev = pb, ph
        self.t = t + 1
        done = self.t >= self.N
        if done:
            cost += self.lam_term * max(0.0, self.s_res - self.env.hfc.soh2)
        obs = self._obs(min(self.t, self.N - 1), pb, ph)
        return obs, -cost, done, {"cost": viol, "slack": slack,
                                  "pb": pb, "ph": ph, "q": q, "D": D, "C": C}

    def trace(self):
        L = self.env.log
        return dict(P_load=self.env.P_load.copy(), P_res=self.env.P_res.copy(),
                    P_pv=self.env.P_pv.copy(), P_wind=self.env.P_wind.copy(),
                    load_scale=self.env.load_scale.copy(),
                    cmd_b=L["cmd_b"].copy(), cmd_h=L["cmd_h"].copy(),
                    act_b=L["act_b"].copy(), act_h=L["act_h"].copy(),
                    qh=self.q_log.copy())

    def metrics(self, exact=True):
        """Cost and reliability indicators, with voltage compliance from the nonlinear DistFlow model."""
        volt = M2.voltage_study_q(self.env, self.q_log if self.s_conv else None)
        k = IND.five(self.env, volt, self.soh2_0)
        k.update(year=self.year, hours=self.N, q_reopened=self.reopened,
                 viol_linear_pct=100.0 * self.cost_hours / self.N,
                 guard_hours_pct=100.0 * self.guard_hours / self.N,
                 shield=self.shield, obs_forecast=self.obs_forecast,
                 voltage_cost=self.voltage_cost)
        if exact:
            tr = self.trace()
            _dir = os.environ.get("DRL_TRACE_DIR")
            if _dir:
                try:
                    os.makedirs(_dir, exist_ok=True)
                    import numpy as _np
                    _tag = os.environ.get("DRL_TRACE_TAG", "eval")
                    _np.savez_compressed(os.path.join(_dir, "%s.npz" % _tag), **tr)
                except Exception as _exc:  # noqa: BLE001
                    print("  trace not saved (%s: %s)" % (type(_exc).__name__, _exc))
            ex = NP.solve_distflow(tr)
            v = ex["v"]
            bad = ~np.all((v[:, 1:] >= 0.95) & (v[:, 1:] <= 1.05), axis=1)
            k["kappa_exact_pct"] = float(100.0 * (1.0 - bad.mean()))
            k["violating_hours"] = int(bad.sum())
            k["v_min_exact"] = float(v[:, 1:].min())
            k["v_max_exact"] = float(v[:, 1:].max())
            k["loss_MWh"] = float(ex["loss_p"].sum())
            lin_lo, lin_hi = self._linear_envelope()
            k["lin_minus_exact_lo_mpu"] = float(1000.0 * np.max(v[:, 1:].min(1) - lin_lo))
            k["lin_minus_exact_hi_mpu"] = float(1000.0 * np.max(lin_hi - v[:, 1:].max(1)))
            self._series = {
                "v_min_exact": v[:, 1:].min(1).astype(np.float32),
                "v_max_exact": v[:, 1:].max(1).astype(np.float32),
                "v_min_linear": lin_lo.astype(np.float32),
                "v_max_linear": lin_hi.astype(np.float32),
                "loss_MW": ex["loss_p"].sum(1).astype(np.float32),
                "deficit_MW": np.asarray(self.env.log["P_def"], float)[:self.N] / 1e6,
                "curtail_MW": np.asarray(self.env.log["P_curt"], float)[:self.N] / 1e6,
            }
        return IND.clean(k)

    def _linear_envelope(self):
        """Per hour, the lowest and highest bus voltage the linearised model saw."""
        pb = np.asarray(self.env.log["act_b"], float)[:self.N] / 1e6
        ph = np.asarray(self.env.log["act_h"], float)[:self.N] / 1e6
        q = self.q_log[:self.N]
        lo = self.BLO[:self.N] + np.outer(pb, self.GB) + np.outer(q, self.GQ) \
            + np.outer(ph, self.GH)
        hi = self.BHI[:self.N] + np.outer(pb, self.GB) + np.outer(q, self.GQ) \
            + np.outer(ph, self.GH)
        return (np.sqrt(np.clip(lo, 0.0, None)).min(1),
                np.sqrt(np.clip(hi, 0.0, None)).max(1))

    def series(self):
        """The hourly series the last `metrics(exact=True)` kept, for B6's paired intervals."""
        return getattr(self, "_series", None)


def rollout(plant, policy, exact=True):
    """Drive a plant for one year with a policy mapping obs to an action in [-1, 1]^3."""
    o = plant.reset()
    R = 0.0
    for _ in range(plant.N):
        a = policy(o)
        o, r, done, _ = plant.step(a)
        R += r
        if done:
            break
    k = plant.metrics(exact=exact)
    k["return"] = R
    return k


