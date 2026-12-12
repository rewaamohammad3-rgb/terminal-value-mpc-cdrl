"""Plant model: PV, wind, battery, hydrogen unit and the 33-bus feeder, simulated hour by hour."""
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

try:  # fast AR(1) filtering when SciPy is present
    from scipy.signal import lfilter as _lfilter
except Exception:  # pragma: no cover
    _lfilter = None

J_PER_MWH = 3.6e9
V_BASE_KV = 12.66
S_BASE_W = 10e6  # 10 MVA base
FEEDER_NOMINAL_W = 3.715e6  # Baran and Wu total feeder load


BRANCH_DATA = np.array([
    [0, 1, 0.0922, 0.0470, 100, 60], [1, 2, 0.4930, 0.2511, 90, 40],
    [2, 3, 0.3660, 0.1864, 120, 80], [3, 4, 0.3811, 0.1941, 60, 30],
    [4, 5, 0.8190, 0.7070, 60, 20], [5, 6, 0.1872, 0.6188, 200, 100],
    [6, 7, 0.7114, 0.2351, 200, 100], [7, 8, 1.0300, 0.7400, 60, 20],
    [8, 9, 1.0440, 0.7400, 60, 20], [9, 10, 0.1966, 0.0650, 45, 30],
    [10, 11, 0.3744, 0.1238, 60, 35], [11, 12, 1.4680, 1.1550, 60, 35],
    [12, 13, 0.5416, 0.7129, 120, 80], [13, 14, 0.5910, 0.5260, 60, 10],
    [14, 15, 0.7463, 0.5450, 60, 20], [15, 16, 1.2890, 1.7210, 60, 20],
    [16, 17, 0.7320, 0.5740, 90, 40],
    [1, 18, 0.1640, 0.1565, 90, 40], [18, 19, 1.5042, 1.3554, 90, 40],
    [19, 20, 0.4095, 0.4784, 90, 40], [20, 21, 0.7089, 0.9373, 90, 40],
    [2, 22, 0.4512, 0.3083, 90, 50], [22, 23, 0.8980, 0.7091, 420, 200],
    [23, 24, 0.8960, 0.7011, 420, 200],
    [5, 25, 0.2030, 0.1034, 60, 25], [25, 26, 0.2842, 0.1447, 60, 25],
    [26, 27, 1.0590, 0.9337, 60, 20], [27, 28, 0.8042, 0.7006, 120, 70],
    [28, 29, 0.5075, 0.2585, 200, 600], [29, 30, 0.9744, 0.9630, 150, 70],
    [30, 31, 0.3105, 0.3619, 210, 100], [31, 32, 0.3410, 0.5302, 60, 40],
], dtype=float)

LAYOUT = {"BESS": 22, "PV": 33, "SC": 33, "WIND": 25, "HFC": 18}
CAPACITORS_MVAR = {18: 0.4, 33: 0.6}


class Feeder:
    """Linearised DistFlow on the radial 33-bus feeder, in closed form."""

    N_BUS = 33

    def __init__(self, capacitors=None):
        b = BRANCH_DATA
        self.fr = b[:, 0].astype(int)
        self.to = b[:, 1].astype(int)
        z_base = (V_BASE_KV * 1e3) ** 2 / S_BASE_W
        self.r = b[:, 2] / z_base
        self.x = b[:, 3] / z_base
        self.P0 = np.zeros(self.N_BUS)
        self.Q0 = np.zeros(self.N_BUS)
        self.P0[self.to] = b[:, 4] * 1e3 / S_BASE_W
        self.Q0[self.to] = b[:, 5] * 1e3 / S_BASE_W
        parent = {t: k for k, t in enumerate(self.to)}
        self.path = []
        for bus in range(self.N_BUS):
            p, node = [], bus
            while node in parent:
                k = parent[node]
                p.append(k)
                node = self.fr[k]
            self.path.append(set(p))
        self.R = np.zeros((self.N_BUS, self.N_BUS))
        self.X = np.zeros((self.N_BUS, self.N_BUS))
        for i in range(self.N_BUS):
            for j in range(self.N_BUS):
                common = list(self.path[i] & self.path[j])
                if common:
                    self.R[i, j] = self.r[common].sum()
                    self.X[i, j] = self.x[common].sum()
        self.base_drop = self.R @ self.P0 + self.X @ self.Q0
        self.q_cap = np.zeros(self.N_BUS)
        for bus, mvar in (capacitors or {}).items():
            self.q_cap[bus - 1] = mvar * 1e6 / S_BASE_W
        self.cap_rise = self.X @ self.q_cap

    def v_squared(self, p_inj_pu, load_scale):
        """p_inj_pu: (T, 33) active generation/storage injection; load_scale: (T,)."""
        s = np.asarray(load_scale, dtype=float).reshape(-1, 1)
        return (1.0 - 2.0 * s * self.base_drop + 2.0 * (p_inj_pu @ self.R)
                + 2.0 * self.cap_rise)

    def sweep_v_squared(self, p_inj_pu, load_scale):
        """Reference backward-forward sweep for one snapshot (self-test only)."""
        p = p_inj_pu - load_scale * self.P0
        q = self.q_cap - load_scale * self.Q0
        n_br = len(self.fr)
        P_br, Q_br = np.zeros(n_br), np.zeros(n_br)
        for k in range(n_br):
            down = [bus for bus in range(self.N_BUS) if k in self.path[bus]]
            P_br[k] = -p[down].sum()
            Q_br[k] = -q[down].sum()
        v2 = np.ones(self.N_BUS)
        for bus in sorted(range(self.N_BUS), key=lambda b_: len(self.path[b_])):
            for k in range(n_br):
                if self.to[k] == bus:
                    v2[bus] = v2[self.fr[k]] - 2.0 * (self.r[k] * P_br[k] + self.x[k] * Q_br[k])
        return v2, P_br

    def sensitivity_mpu_per_mw(self):
        """Voltage rise at bus i per MW injected at bus i (self-sensitivity)."""
        return np.diag(self.R) * 1e3 * (1e6 / S_BASE_W)


@dataclass
class BESSParams:
    C_rated: float = 8000.0  # Ah (about 9.6 MWh)
    V_nom: float = 1200.0  # V
    R0: float = 0.005
    R1: float = 0.002
    C1: float = 20000.0  # tau1 = 40 s
    R2: float = 0.003
    C2: float = 80000.0  # tau2 = 240 s
    eta_c: float = 0.98
    SoC_min: float = 0.20
    SoC_max: float = 0.90
    P_max: float = 1200e3  # W converter rating
    N_cyc: int = 3000
    ocv_coeff: tuple = (1050.0, 200.0, -250.0, 375.0, -200.0, 75.0)


class BESS:
    """Second-order Thevenin battery, exact zero-order-hold RC update."""

    def __init__(self, p=None, soc0=0.6):
        self.p = p or BESSParams()
        self.soc, self.vc1, self.vc2, self.dod = soc0, 0.0, 0.0, 0.0

    @property
    def soh(self):
        return max(0.0, 1.0 - self.dod / (2 * self.p.N_cyc * 0.8))

    def v_oc(self, soc):
        c = self.p.ocv_coeff
        return c[0] + soc * (c[1] + soc * (c[2] + soc * (c[3] + soc * (c[4] + soc * c[5]))))

    def step(self, P_cmd, dt):
        p = self.p
        voc = self.v_oc(self.soc)
        i = P_cmd / voc
        i_dch = p.eta_c * p.C_rated * (self.soc - p.SoC_min) * 3600.0 / dt
        i_chg = -p.eta_c * p.C_rated * (p.SoC_max - self.soc) * 3600.0 / dt
        i = min(max(i, i_chg), i_dch)
        i_rat = p.P_max / voc
        i = min(max(i, -i_rat), i_rat)
        e1, e2 = math.exp(-dt / (p.R1 * p.C1)), math.exp(-dt / (p.R2 * p.C2))
        self.vc1 = min(max(i * p.R1 + (self.vc1 - i * p.R1) * e1, -p.V_nom), p.V_nom)
        self.vc2 = min(max(i * p.R2 + (self.vc2 - i * p.R2) * e2, -p.V_nom), p.V_nom)
        v_term = voc - i * p.R0 - self.vc1 - self.vc2
        dsoc = -(p.eta_c * i) / (p.C_rated * 3600.0) * dt
        self.soc = min(max(self.soc + dsoc, p.SoC_min), p.SoC_max)
        self.dod += abs(dsoc)
        return v_term * i


@dataclass
class SCModule:
    """Maxwell BMOD0063 P125 ultracapacitor module (Maxwell product matrix,"""
    name: str = "Maxwell BMOD0063 P125"
    v_rated: float = 125.0  # V
    capacitance: float = 63.0  # F
    esr_dc: float = 0.018  # ohm
    i_leak: float = 0.010  # A
    i_cont: float = 140.0  # A rms, continuous (dT = 15 C)
    e_stored_wh: float = 140.0  # Wh
    mass_kg: float = 61.0


@dataclass
class SCParams:
    """Supercapacitor bank built from real modules."""
    module: SCModule = field(default_factory=SCModule)
    n_series: int = 6  # 6 x 125 V = 750 V string
    n_parallel: int = 12  # 12 strings
    p_conv: float = 1.2e6  # W, DC/DC converter rating
    soe_min: float = 0.25  # voltage kept above V_max / 2
    soe_max: float = 1.00

    @property
    def n_modules(self):
        return self.n_series * self.n_parallel

    @property
    def v_max(self):
        return self.n_series * self.module.v_rated

    @property
    def capacitance(self):
        return self.module.capacitance * self.n_parallel / self.n_series

    @property
    def esr(self):
        return self.module.esr_dc * self.n_series / self.n_parallel

    @property
    def i_max(self):
        return self.module.i_cont * self.n_parallel

    @property
    def r_leak(self):
        return (self.module.v_rated / self.module.i_leak) * self.n_series / self.n_parallel

    @property
    def e_max_j(self):
        return 0.5 * self.capacitance * self.v_max ** 2

    @property
    def e_usable_j(self):
        return self.e_max_j * (self.soe_max - self.soe_min)

    @property
    def full_power_seconds(self):
        return self.e_usable_j / self.p_conv

    @property
    def mass_kg(self):
        return self.n_modules * self.module.mass_kg


class Supercapacitor:
    """Series-RC bank with current limit, converter limit and self-discharge."""

    def __init__(self, p=None, soe0=0.6):
        self.p = p or SCParams()
        self.v = self.p.v_max * math.sqrt(soe0)
        self.loss_esr_j = 0.0
        self.loss_leak_j = 0.0
        self._v_lo = self.p.v_max * math.sqrt(self.p.soe_min)
        self._v_hi = self.p.v_max * math.sqrt(self.p.soe_max)
        self._tau_leak = self.p.r_leak * self.p.capacitance

    @property
    def soe(self):
        return (self.v / self.p.v_max) ** 2

    def limits(self, dt):
        """Largest discharge and charge power (W, terminal) over the next step."""
        p, v, r, c = self.p, self.v, self.p.esr, self.p.capacitance
        i_d = min(p.i_max, max(0.0, (v - self._v_lo) * c / dt))
        i_c = min(p.i_max, max(0.0, (self._v_hi - v) * c / dt))
        return min(p.p_conv, v * i_d - i_d * i_d * r), min(p.p_conv, v * i_c + i_c * i_c * r)

    def step(self, P_cmd, dt):
        p_d, p_c = self.limits(dt)
        P = min(max(P_cmd, -p_c), p_d)
        v, r, c = self.v, self.p.esr, self.p.capacitance
        i = (v - math.sqrt(max(v * v - 4.0 * r * P, 0.0))) / (2.0 * r)
        v_new = v - i * dt / c
        v_leak = v_new * math.exp(-dt / self._tau_leak)
        self.loss_esr_j += i * i * r * dt
        self.loss_leak_j += 0.5 * c * (v_new * v_new - v_leak * v_leak)
        self.v = min(max(v_leak, 0.0), self._v_hi)
        return (v - i * r) * i


@dataclass
class HFCParams:
    eta_elec: float = 0.75
    eta_FC: float = 0.60
    HHV_H2: float = 141.8e6  # J/kg
    LHV_H2: float = 120.0e6  # J/kg
    V_tank: float = 500.0  # m3
    P_max_bar: float = 350.0
    P_min_bar: float = 5.0
    T: float = 298.0
    M_H2: float = 2.016e-3
    R_gas: float = 8.314
    P_elec_max: float = 1000e3
    P_FC_max: float = 1000e3


class Hydrogen:
    """Electrolyser, isothermal ideal-gas tank and fuel cell."""

    def __init__(self, p=None, soh2_0=0.5):
        self.p = p or HFCParams()
        self.bar = self.p.P_min_bar + soh2_0 * (self.p.P_max_bar - self.p.P_min_bar)
        self._kg_per_bar = 1e5 * self.p.V_tank * self.p.M_H2 / (self.p.R_gas * self.p.T)

    @property
    def soh2(self):
        return (self.bar - self.p.P_min_bar) / (self.p.P_max_bar - self.p.P_min_bar)

    def step(self, P_cmd, dt):
        p = self.p
        if P_cmd >= 0.0:
            m_out = min(P_cmd, p.P_FC_max) / (p.eta_FC * p.LHV_H2)
            m_out = min(m_out, max(0.0, self.bar - p.P_min_bar) * self._kg_per_bar / dt)
            self.bar -= m_out * dt / self._kg_per_bar
            p_act = m_out * p.eta_FC * p.LHV_H2
        else:
            m_in = p.eta_elec * min(-P_cmd, p.P_elec_max) / p.HHV_H2
            m_in = min(m_in, max(0.0, p.P_max_bar - self.bar) * self._kg_per_bar / dt)
            self.bar += m_in * dt / self._kg_per_bar
            p_act = -m_in * p.HHV_H2 / p.eta_elec
        self.bar = min(max(self.bar, p.P_min_bar), p.P_max_bar)
        return p_act


@dataclass
class GridParams:
    H: float = 5.0
    D: float = 0.05
    f0: float = 50.0
    f_band: float = 0.5


class Frequency:
    """Swing equation with load damping, exact zero-order-hold step."""

    def __init__(self, p=None):
        self.p = p or GridParams()
        self.w0 = 2 * math.pi * self.p.f0
        self.dw = 0.0

    def step(self, p_m_pu, p_e_pu, dt):
        a = self.w0 / (2 * self.p.H)
        b = a * self.p.D
        e = math.exp(-b * dt)
        self.dw = (a * (p_m_pu - p_e_pu) / b) * (1 - e) + self.dw * e
        self.dw = min(max(self.dw, -0.02 * self.w0), 0.02 * self.w0)
        return self.dw / (2 * math.pi)


@dataclass
class PVParams:
    eta_PV: float = 0.18
    A_PV: float = 12000.0  # m2 (2.16 MWp)
    beta_T: float = 0.004
    T_ref: float = 25.0


@dataclass
class WindParams:
    P_rated: float = 3500e3
    v_ci: float = 3.0
    v_r: float = 12.0
    v_co: float = 25.0
    v_restart: float = 20.0  # restart speed after a storm cut-out


def _ar1(rng, n, tau_steps, sigma):
    phi = math.exp(-1.0 / tau_steps)
    e = rng.normal(0.0, sigma * math.sqrt(1 - phi * phi), n)
    if _lfilter is not None:
        return _lfilter([1.0], [1.0, -phi], e)
    x = np.empty(n)
    acc = 0.0
    for i in range(n):
        acc = phi * acc + e[i]
        x[i] = acc
    return x


def generate_profiles(seed=42, dt_min=1, days=365):
    rng = np.random.default_rng(seed)
    n = days * 1440
    t = np.arange(n)
    h = (t / 60.0) % 24.0
    d = t // 1440
    n_h = days * 24

    e_h = np.interp(t / 60.0, np.arange(n_h + 1), rng.normal(0, 0.05, n_h + 1))
    e_m = _ar1(rng, n, 10.0, 0.01)
    P_load = 2e6 * (1 + 0.3 * np.sin(2 * np.pi * (h - 6) / 24)
                    + 0.15 * np.sin(2 * np.pi * d / 365) + e_h + e_m)
    P_load = np.clip(P_load, 0.5e6, 3.5e6)

    sunrise = 6 + 2 * np.sin(2 * np.pi * d / 365)
    sunset = 18 + 2 * np.sin(2 * np.pi * d / 365)
    day = (h > sunrise) & (h < sunset)
    G_cs = np.where(day, 900.0 * np.sin(np.pi * np.clip((h - sunrise) / (sunset - sunrise), 0, 1)), 0.0)
    sky = rng.choice(3, size=days, p=[0.45, 0.35, 0.20])  # clear, broken, overcast
    k = np.ones(n)
    state, depth = 0, 0.4
    u_state = rng.random(n)
    depths = rng.uniform(0.25, 0.55, n)
    for i in range(n):  # two-state cloud process
        s = sky[i // 1440]
        if s == 1:
            if state == 0 and u_state[i] < 1 / 15:
                state, depth = 1, depths[i]
            elif state == 1 and u_state[i] < 1 / 8:
                state = 0
            k[i] = depth if state else 1.0
        elif s == 2:
            k[i] = 0.35
        else:
            state = 0
    k = np.convolve(k, np.ones(3) / 3, mode="same")  # cloud edges take minutes
    k *= 1 + _ar1(rng, n, 30.0, 0.03)
    G = np.clip(G_cs * k + day * rng.normal(0, 5, n), 0, 1100)
    T_amb = 20 + 8 * np.sin(2 * np.pi * d / 365) + 5 * np.sin(2 * np.pi * h / 24) + _ar1(rng, n, 60.0, 1.0)
    T_cell = T_amb + 0.03 * G
    pv = PVParams()
    P_pv = np.clip(pv.eta_PV * pv.A_PV * G * (1 - pv.beta_T * (T_cell - pv.T_ref)), 0, None)

    hr = np.arange(n_h + 1) % 24
    v_h = rng.weibull(2.0, n_h + 1) * 8.0 * (1 + 0.3 * np.sin(2 * np.pi * (hr - 14) / 24))
    v = np.clip(np.interp(t / 60.0, np.arange(n_h + 1), v_h) * (1 + 0.10 * _ar1(rng, n, 5.0, 1.0)), 0, 30)
    w = WindParams()
    on = np.ones(n, dtype=bool)  # storm cut-out with hysteresis: a turbine
    tripped = False  # that trips above v_co restarts below v_restart
    for i in range(n):
        if tripped and v[i] < w.v_restart:
            tripped = False
        elif not tripped and v[i] > w.v_co:
            tripped = True
        on[i] = not tripped
    P_wind = on * np.where((v >= w.v_ci) & (v < w.v_r),
                           w.P_rated * (v ** 3 - w.v_ci ** 3) / (w.v_r ** 3 - w.v_ci ** 3),
                           np.where(v >= w.v_r, w.P_rated, 0.0))

    df = pd.DataFrame({"P_load_W": P_load, "P_pv_W": P_pv, "P_wind_W": P_wind,
                       "G_irr": G, "v_wind": v})
    if dt_min > 1:
        df = df.groupby(np.arange(n) // dt_min).mean()
    df["P_res_W"] = df["P_pv_W"] + df["P_wind_W"]
    step_h = dt_min / 60.0
    df["hour"] = (np.arange(len(df)) * step_h) % 24
    df["day"] = (np.arange(len(df)) * step_h // 24).astype(int)
    return df.reset_index(drop=True)


LOG_FIELDS = ("cmd_b", "cmd_s", "cmd_h", "act_b", "act_s", "act_h", "req_s", "soc", "soe",
              "soh2", "P_def", "P_curt", "df", "v_ctrl")


class THESSEnv:
    def __init__(self, prof, dt_s, feeder, layout=LAYOUT, bess_p=None, sc_p=None,
                 hfc_p=None, grid_p=None, soc0=0.6, soe0=0.6, soh2_0=0.5):
        self.prof = prof
        self.dt = float(dt_s)
        self.feeder = feeder
        self.layout = dict(layout)
        self.P_load = prof["P_load_W"].to_numpy(float)
        self.P_pv = prof["P_pv_W"].to_numpy(float)
        self.P_wind = prof["P_wind_W"].to_numpy(float)
        self.P_res = self.P_pv + self.P_wind
        self.N = len(prof)
        self.load_scale = np.clip(self.P_load / FEEDER_NOMINAL_W, 0.1, 3.0)
        self.params = (bess_p, sc_p, hfc_p, grid_p)
        self.init = (soc0, soe0, soh2_0)
        self.ib, self.ipv, self.isc, self.iw, self.ih = (
            self.layout[k] - 1 for k in ("BESS", "PV", "SC", "WIND", "HFC"))
        self.ictrl = self.ib  # the battery bus is measured
        row = feeder.R[self.ictrl]
        self._rc = (row[self.ib], row[self.isc], row[self.ipv], row[self.iw], row[self.ih])
        self._vc0 = 1.0 - 2.0 * self.load_scale * feeder.base_drop[self.ictrl] + 2.0 * feeder.cap_rise[self.ictrl]
        self.reset()

    def reset(self):
        bp, sp, hp, gp = self.params
        soc0, soe0, soh2_0 = self.init
        self.bess = BESS(bp, soc0)
        self.sc = Supercapacitor(sp, soe0)
        self.hfc = Hydrogen(hp, soh2_0)
        self.freq = Frequency(gp)
        self.log = {f: np.zeros(self.N) for f in LOG_FIELDS}
        self.sc_request = None
        rb, rs, rpv, rw, rh = self._rc
        self.v_ctrl = math.sqrt(max(self._vc0[0] + 2.0 * (rpv * self.P_pv[0] + rw * self.P_wind[0]) / S_BASE_W, 0.0))

    def step(self, k, pb, ps, ph):
        dt = self.dt
        ab = self.bess.step(pb, dt)
        a_s = self.sc.step(ps, dt)
        ah = self.hfc.step(ph, dt)
        pl = self.P_load[k]
        pgen = ab + a_s + ah + self.P_res[k]
        pnet = pgen - pl
        df = self.freq.step(pgen / S_BASE_W, pl / S_BASE_W, dt)
        L = self.log
        L["cmd_b"][k], L["cmd_s"][k], L["cmd_h"][k] = pb, ps, ph
        L["act_b"][k], L["act_s"][k], L["act_h"][k] = ab, a_s, ah
        L["req_s"][k] = ps if self.sc_request is None else self.sc_request
        self.sc_request = None
        L["soc"][k], L["soe"][k], L["soh2"][k] = self.bess.soc, self.sc.soe, self.hfc.soh2
        L["P_def"][k] = -pnet if pnet < 0 else 0.0
        L["P_curt"][k] = pnet if pnet > 0 else 0.0
        L["df"][k] = df
        rb, rs, rpv, rw, rh = self._rc
        v2 = self._vc0[k] + 2.0 * (rb * ab + rs * a_s + rpv * self.P_pv[k]
                                   + rw * self.P_wind[k] + rh * ah) / S_BASE_W
        self.v_ctrl = math.sqrt(v2) if v2 > 0 else 0.0
        L["v_ctrl"][k] = self.v_ctrl

    def injections(self, sl):
        """(T, 33) generation/storage injection in pu for the slice sl."""
        L = self.log
        n = len(range(*sl.indices(self.N)))
        p = np.zeros((n, Feeder.N_BUS))
        parts = ((self.ib, L["act_b"][sl]), (self.isc, L["act_s"][sl]),
                 (self.ipv, self.P_pv[sl]), (self.iw, self.P_wind[sl]), (self.ih, L["act_h"][sl]))
        for bus, val in parts:
            p[:, bus] += val / S_BASE_W
        return p


def voltage_study(env, chunk=50000):
    """Per-bus min/mean/max and band compliance over the whole run."""
    f, N = env.feeder, env.N
    vmin = np.full(33, np.inf); vmax = np.full(33, -np.inf); vsum = np.zeros(33)
    ok = np.zeros(N, bool); v_lo = np.zeros(N, np.float32); v_hi = np.zeros(N, np.float32)
    for a in range(0, N, chunk):
        sl = slice(a, min(a + chunk, N))
        v = np.sqrt(np.clip(f.v_squared(env.injections(sl), env.load_scale[sl]), 0, None))
        vb = v[:, 1:]
        vmin = np.minimum(vmin, v.min(0)); vmax = np.maximum(vmax, v.max(0)); vsum += v.sum(0)
        ok[sl] = np.all((vb >= 0.95) & (vb <= 1.05), axis=1)
        v_lo[sl] = vb.min(1); v_hi[sl] = vb.max(1)
    return {"vmin": vmin, "vmax": vmax, "vmean": vsum / N, "ok": ok,
            "compliance_pct": 100 * ok.mean(), "v_lo": v_lo, "v_hi": v_hi}


def kpis(env, volt=None):
    L, dt = env.log, env.dt
    mwh = lambda x: float(np.sum(x) * dt / J_PER_MWH)
    out = {
        "load_MWh": mwh(env.P_load), "pv_MWh": mwh(env.P_pv), "wind_MWh": mwh(env.P_wind),
        "deficit_pct": 100 * L["P_def"].sum() / env.P_load.sum(),
        "curtailment_pct": 100 * L["P_curt"].sum() / env.P_load.sum(),
        "SoC_final": L["soc"][-1], "SoE_final": L["soe"][-1], "SoH2_final": L["soh2"][-1],
        "SoH_bess_final": env.bess.soh,
        "df_mean_Hz": float(np.abs(L["df"]).mean()),
        "df_in_band_pct": float(100 * np.mean(np.abs(L["df"]) <= GridParams().f_band)),
    }
    for dev, c, a in (("BESS", "cmd_b", "act_b"), ("SC", "cmd_s", "act_s"), ("H2", "cmd_h", "act_h")):
        cmd, act = mwh(np.abs(L[c])), mwh(np.abs(L[a]))
        out[dev + "_cmd_MWh"], out[dev + "_act_MWh"] = cmd, act
        out[dev + "_refused_pct"] = 100 * (cmd - act) / cmd if cmd > 0 else 0.0
    req = mwh(np.abs(L["req_s"]))
    out["SC_request_MWh"] = req
    out["SC_request_served_pct"] = 100 * out["SC_act_MWh"] / req if req > 0 else 100.0
    p = env.sc.p
    out["SC_at_limit_pct"] = float(100 * np.mean((L["soe"] <= p.soe_min + 0.01) | (L["soe"] >= p.soe_max - 0.01)))
    out["SC_cycles"] = out["SC_act_MWh"] / (2 * env.sc.p.e_usable_j / J_PER_MWH)
    out["SC_loss_MWh"] = (env.sc.loss_esr_j + env.sc.loss_leak_j) / J_PER_MWH
    out["FC_out_MWh"] = mwh(np.clip(L["act_h"], 0, None))
    out["EL_in_MWh"] = mwh(np.clip(-L["act_h"], 0, None))
    e_sto = mwh(L["act_b"] + L["act_s"] + L["act_h"])
    out["closure_MWh"] = (mwh(env.P_res) + e_sto) - out["load_MWh"] + mwh(L["P_def"]) - mwh(L["P_curt"])
    if volt is not None:
        out.update(V_compliance_pct=volt["compliance_pct"],
                   V_min_pu=float(volt["vmin"][1:].min()), V_max_pu=float(volt["vmax"][1:].max()))
    return out
