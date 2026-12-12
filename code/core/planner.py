"""Day-ahead planner: the convex SOCP of the paper, built with scipy.sparse and solved with Clarabel."""
import numpy as np
import scipy.sparse as sp

import clarabel


import weather as W

m = W.m

_B, _H = m.BESSParams(), m.HFCParams()
DT_H = 1.0
P_B = _B.P_max / 1e6  # 1.2 MW
P_FC, P_EL = _H.P_FC_max / 1e6, _H.P_elec_max / 1e6  # 1.0 MW each
SOC_MIN, SOC_MAX = _B.SoC_min, _B.SoC_max
E_B = m.BESS().v_oc(0.6) * _B.C_rated * 3600 / 3.6e9  # MWh per unit SoC at SoC 0.6
KG_USABLE = (_H.P_max_bar - _H.P_min_bar) * 1e5 * _H.V_tank * _H.M_H2 / (_H.R_gas * _H.T)
E_HD = _H.eta_FC * _H.LHV_H2 * KG_USABLE / 3.6e9  # MWh returned by a full tank
E_HC = _H.HHV_H2 * KG_USABLE / _H.eta_elec / 3.6e9  # MWh needed to fill it
A_B = _B.eta_c * DT_H / E_B
A_HD, A_HC = DT_H / E_HD, DT_H / E_HC

FEEDER = m.Feeder(m.CAPACITORS_MVAR)
PU = 1e6 / m.S_BASE_W  # MW -> per unit
I_PV, I_W = m.LAYOUT["PV"] - 1, m.LAYOUT["WIND"] - 1
I_B, I_H = m.LAYOUT["BESS"] - 1, m.LAYOUT["HFC"] - 1
V_MARGIN = 1e-3
V_LO, V_HI = (0.95 + V_MARGIN) ** 2, (1.05 - V_MARGIN) ** 2
MON = np.arange(1, 33)  # buses 2..33, as voltage_study scores them


def _voltage_groups():
    """Collapse the 32 monitored buses into groups with identical control sensitivity."""
    cb = np.round(2 * FEEDER.R[I_B, MON] * PU, 9)
    ch = np.round(2 * FEEDER.R[I_H, MON] * PU, 9)
    xh = np.round(2 * FEEDER.X[I_H, MON] * PU, 9)  # reactive sensitivity, same path sums
    groups = {}
    for k in range(len(MON)):
        groups.setdefault((cb[k], ch[k], xh[k]), []).append(k)
    gb = np.array([k[0] for k in groups])
    gh = np.array([k[1] for k in groups])
    gq = np.array([k[2] for k in groups])
    members = [np.array(v) for v in groups.values()]
    return gb, gh, gq, members


GB, GH, GQ, GMEM = _voltage_groups()
NG = len(GB)

NV = 6
BD, BC, HD, HC, DEF, CUR = range(NV)


def v_base(load_mw, pv_mw, wind_mw):
    """The part of V^2 the controller cannot change, per group and hour."""
    s = np.clip(np.asarray(load_mw) * 1e6 / m.FEEDER_NOMINAL_W, 0.1, 3.0)
    p = (np.outer(np.asarray(pv_mw), FEEDER.R[I_PV, MON])
         + np.outer(np.asarray(wind_mw), FEEDER.R[I_W, MON])) * PU
    base = (1.0 - 2.0 * np.outer(s, FEEDER.base_drop[MON])
            + 2.0 * FEEDER.cap_rise[MON] + 2.0 * p)  # (H, 32)
    blo = np.stack([base[:, g].min(1) for g in GMEM], axis=1)
    bhi = np.stack([base[:, g].max(1) for g in GMEM], axis=1)
    return blo, bhi


def ph_band(load_mw, pv_mw, wind_mw, pb, q=0.0, cap=None):
    """The hydrogen power range that keeps every monitored bus inside the band, this hour."""
    blo, bhi = v_base(np.atleast_1d(load_mw), np.atleast_1d(pv_mw), np.atleast_1d(wind_mw))
    lo_fixed = blo[0] + GB * pb + GQ * q
    hi_fixed = bhi[0] + GB * pb + GQ * q
    lo = float(np.max((V_LO - lo_fixed) / GH))  # P_H at least this, per group
    hi = float(np.min((V_HI - hi_fixed) / GH))  # P_H at most this
    lo_lim = -P_EL if cap is None else max(-P_EL, -float(cap))
    hi_lim = P_FC if cap is None else min(P_FC, float(cap))
    return max(lo, lo_lim), min(hi, hi_lim)


class MPC2:
    """Reserve-aware MPC with move suppression, a soft voltage band and a terminal tank row."""

    def __init__(self, horizon=48, lam_c=0.10, lam_b=0.5, eps=0.01, s_res=0.3,
                 a_lo=1.5, a_hi=0.5, rho=0.01, lam_v=1.0, lam_term=50.0, tol=1e-7,
                 s_conv=None):
        """s_conv is the apparent power rating of the hydrogen converter, in MVA."""
        H = horizon
        self.H = H
        self.s_conv = s_conv
        nx = NV * H
        self.iz = nx  # terminal hydrogen value
        self.iv = nx + 1  # 2H voltage slacks
        self.it = nx + 1 + 2 * H  # terminal tank slack
        self.iq = self.it + 1  # H reactive powers, if enabled
        n = self.iq + (H if s_conv else 0)
        self.n, self.nx = n, nx
        self.par = dict(horizon=H, lam_c=lam_c, lam_b=lam_b, eps=eps, s_res=s_res,
                        a_lo=a_lo, a_hi=a_hi, rho=rho, lam_v=lam_v, lam_term=lam_term)

        c = np.zeros(n)
        for k in range(H):
            b = NV * k
            c[b + DEF] = DT_H
            c[b + CUR] = lam_c * DT_H
            c[b + BD] = lam_b * E_B * A_B + eps * DT_H
            c[b + BC] = -lam_b * E_B * A_B + eps * DT_H
            c[b + HD] = eps * DT_H
            c[b + HC] = eps * DT_H
        c[self.iz] = -E_HD
        c[self.iv:self.iv + 2 * H] = lam_v
        c[self.it] = lam_term
        self.c = c

        lo, hi = np.zeros(n), np.zeros(n)
        for k in range(H):
            b = NV * k
            hi[b + BD] = hi[b + BC] = P_B
            hi[b + HD], hi[b + HC] = P_FC, P_EL
            hi[b + DEF] = hi[b + CUR] = np.inf
        lo[self.iz], hi[self.iz] = -np.inf, np.inf
        hi[self.iv:] = np.inf  # slacks are non-negative and unbounded
        if s_conv:  # reactive power is free in sign, the cone bounds it
            lo[self.iq:self.iq + H] = -np.inf
        self.lo, self.hi = lo, hi

        Aeq = np.zeros((H, n))
        for k in range(H):
            b = NV * k
            Aeq[k, [b + BD, b + HD, b + DEF]] = 1.0
            Aeq[k, [b + BC, b + HC, b + CUR]] = -1.0
        self.Aeq = sp.csc_matrix(Aeq)
        self.n_eq = H

        rows = []
        soc_dn = np.zeros(n)
        h2_dn = np.zeros(n)
        for k in range(H):
            b = NV * k
            soc_dn[b + BD], soc_dn[b + BC] = A_B, -A_B
            h2_dn[b + HD], h2_dn[b + HC] = A_HD, -A_HC
            rows += [soc_dn.copy(), -soc_dn, h2_dn.copy(), -h2_dn]
        self.n_state = len(rows)

        for a in (a_lo, a_hi):  # concave terminal value of the tank
            r = a * h2_dn.copy()
            r[self.iz] = 1.0
            rows.append(r)
        self.n_z = 2

        for k in range(H):
            b = NV * k
            for g in range(NG):
                lo_r = np.zeros(n)  # -(V^2) - s_lo <= -V_LO + base
                lo_r[b + BD], lo_r[b + BC] = -GB[g], GB[g]
                lo_r[b + HD], lo_r[b + HC] = -GH[g], GH[g]
                lo_r[self.iv + 2 * k] = -1.0
                hi_r = np.zeros(n)  #  (V^2) - s_hi <=  V_HI - base
                hi_r[b + BD], hi_r[b + BC] = GB[g], -GB[g]
                hi_r[b + HD], hi_r[b + HC] = GH[g], -GH[g]
                hi_r[self.iv + 2 * k + 1] = -1.0
                if s_conv:  # reactive injection raises V^2 by GQ per Mvar
                    lo_r[self.iq + k] = -GQ[g]
                    hi_r[self.iq + k] = GQ[g]
                rows += [lo_r, hi_r]
        self.n_volt = 2 * NG * H

        r = h2_dn.copy()  # S_H >= s_term - s_term_slack
        r[self.it] = -1.0
        rows.append(r)
        self.n_term = 1

        Aub = np.asarray(rows)
        self.Aub = sp.csc_matrix(Aub)
        self.n_ub = Aub.shape[0]

        Mb = np.zeros((H, n))
        Mh = np.zeros((H, n))
        for k in range(H):
            b = NV * k
            Mb[k, b + BD], Mb[k, b + BC] = 1.0, -1.0
            Mh[k, b + HD], Mh[k, b + HC] = 1.0, -1.0
        D1 = np.eye(H) - np.eye(H, k=-1)
        self.Db, self.Dh = D1 @ Mb, D1 @ Mh
        P = 2.0 * rho * (self.Db.T @ self.Db + self.Dh.T @ self.Dh)
        P += 1e-9 * np.eye(n)  # a whisper of curvature for the cone solver
        self.P = sp.csc_matrix(np.triu(P))
        self.rho = rho

        i_lo = np.where(np.isfinite(lo))[0]
        i_hi = np.where(np.isfinite(hi))[0]
        self.i_lo, self.i_hi = i_lo, i_hi
        I = sp.identity(n, format="csr")
        blocks = [self.Aeq, self.Aub, -I[i_lo], I[i_hi]]
        self.b_lo, self.b_hi = -lo[i_lo], hi[i_hi]
        self.cones = [clarabel.ZeroConeT(self.n_eq),
                      clarabel.NonnegativeConeT(self.n_ub + len(i_lo) + len(i_hi))]

        if s_conv:
            soc = np.zeros((3 * H, n))
            for k in range(H):
                b = NV * k
                soc[3 * k + 1, b + HD], soc[3 * k + 1, b + HC] = -1.0, 1.0
                soc[3 * k + 2, self.iq + k] = -1.0
            blocks.append(sp.csc_matrix(soc))
            self.b_soc = np.tile([s_conv, 0.0, 0.0], H)
            self.cones += [clarabel.SecondOrderConeT(3) for _ in range(H)]
        else:
            self.b_soc = np.zeros(0)
        self.A = sp.vstack(blocks, format="csc")
        self.settings = clarabel.DefaultSettings()
        self.settings.verbose = False
        self.settings.tol_gap_abs = tol
        self.settings.tol_gap_rel = tol
        self.settings.tol_feas = tol

    def v_base(self, load_mw, pv_mw, wind_mw):
        """The part of V^2 the controller cannot change, per group and hour."""
        return v_base(load_mw, pv_mw, wind_mw)

    def _b(self, soc, soh2, load_mw, res_mw, blo, bhi, s_term):
        H = self.H
        p = self.par
        b = [soc - SOC_MIN, SOC_MAX - soc, soh2, 1.0 - soh2] * H
        b += [p["a_lo"] * soh2, p["a_hi"] * soh2 + (p["a_lo"] - p["a_hi"]) * p["s_res"]]
        volt = np.empty(2 * NG * H)
        volt[0::2] = (blo - V_LO).ravel()  # -(V^2 - base) - s_lo <= base - V_LO
        volt[1::2] = (V_HI - bhi).ravel()  #  (V^2 - base) - s_hi <= V_HI - base
        b = np.concatenate([np.asarray(b), volt,
                            [soh2 - (s_term if s_term is not None else -1e3)]])
        return b

    def solve(self, soc, soh2, load_mw, res_mw, pv_mw=None, wind_mw=None,
              p_prev_b=0.0, p_prev_h=0.0, s_term=None):
        """One planning problem. Returns the first hour (Pd_B, Pc_B, Pd_H, Pc_H, D, C) in MW."""
        beq = np.asarray(load_mw) - np.asarray(res_mw)
        if pv_mw is None:  # split the renewable forecast if not given
            pv_mw = np.zeros(self.H)
            wind_mw = np.asarray(res_mw)
        blo, bhi = self.v_base(load_mw, pv_mw, wind_mw)
        bub = self._b(soc, soh2, load_mw, res_mw, blo, bhi, s_term)
        b = np.concatenate([beq, bub, self.b_lo, self.b_hi, self.b_soc])

        q = self.c.copy()
        if self.rho:
            d0 = np.zeros(self.H)
            d0[0] = p_prev_b
            q -= 2.0 * self.rho * (self.Db.T @ d0)
            d0 = np.zeros(self.H)
            d0[0] = p_prev_h
            q -= 2.0 * self.rho * (self.Dh.T @ d0)

        sol = clarabel.DefaultSolver(self.P, q, self.A, b, self.cones, self.settings).solve()
        if str(sol.status) not in ("SolverStatus.Solved", "Solved",
                                   "AlmostSolved", "SolverStatus.AlmostSolved"):
            self.q_applied = 0.0
            return None
        x = np.asarray(sol.x)
        self.q_applied = float(x[self.iq]) if self.s_conv else 0.0
        return np.maximum(x[:NV], 0.0)


def voltage_study_q(env, qh_mvar=None, chunk=50000):
    """The plant's voltage study, with the hydrogen converter's reactive injection included."""
    f, N = env.feeder, env.N
    if qh_mvar is None:
        return m.voltage_study(env, chunk)
    qh = np.asarray(qh_mvar, dtype=float)
    vmin = np.full(33, np.inf)
    vmax = np.full(33, -np.inf)
    vsum = np.zeros(33)
    ok = np.zeros(N, bool)
    v_lo = np.zeros(N, np.float32)
    v_hi = np.zeros(N, np.float32)
    for a in range(0, N, chunk):
        sl = slice(a, min(a + chunk, N))
        n = len(range(*sl.indices(N)))
        q = np.zeros((n, 33))
        q[:, I_H] = qh[sl] * PU
        v2 = f.v_squared(env.injections(sl), env.load_scale[sl]) + 2.0 * (q @ f.X)
        v = np.sqrt(np.clip(v2, 0, None))
        vb = v[:, 1:]
        vmin = np.minimum(vmin, v.min(0))
        vmax = np.maximum(vmax, v.max(0))
        vsum += v.sum(0)
        ok[sl] = np.all((vb >= 0.95) & (vb <= 1.05), axis=1)
        v_lo[sl] = vb.min(1)
        v_hi[sl] = vb.max(1)
    return {"vmin": vmin, "vmax": vmax, "vmean": vsum / N, "ok": ok,
            "compliance_pct": 100 * ok.mean(), "v_lo": v_lo, "v_hi": v_hi}
