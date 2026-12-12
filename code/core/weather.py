"""Hourly PV, wind and demand for one calendar year at the Hurghada site, from the PVGIS weather file."""
import os

import numpy as np

import plant_model as m

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "..", "data", "weather"))
CSV = os.path.join(DATA, "pvgis_hurghada_2005_2023.csv")
CACHE = os.path.join(DATA, "cache")

LAT, LON = 27.180, 33.800
UTC_OFFSET = 2  # Egypt standard time, no DST applied
TILT, AZIMUTH = 30, 0

A_PV = 10160.0  # m2, 1.83 MWp
P_RATED = 3.0e6  # W
HUB_H, REF_H, ALPHA = 100.0, 10.0, 0.14  # power-law extrapolation of the wind speed

YEARS = list(range(2005, 2024))
TRAIN_YEARS = list(range(2005, 2017))
VAL_YEARS = [2017, 2018]
TEST_YEARS = [2019, 2020, 2021, 2022, 2023]


def _read_csv():
    if not os.path.exists(CSV):
        raise FileNotFoundError("PVGIS file missing: %s" % CSV)
    stamp, vals = [], []
    with open(CSV, encoding="utf-8", errors="replace") as f:
        for r in f:
            if len(r) > 13 and r[:8].isdigit() and r[8] == ":":
                stamp.append(r[:13])
                vals.append([float(x) for x in r.split(",")[1:7]])
    a = np.asarray(vals, dtype=float)
    G = a[:, 0] + a[:, 1] + a[:, 2]  # beam + diffuse + reflected, on the tilted plane
    T2m, WS10 = a[:, 4], a[:, 5]
    G = np.roll(G, UTC_OFFSET)
    T2m = np.roll(T2m, UTC_OFFSET)
    WS10 = np.roll(WS10, UTC_OFFSET)
    year = np.array([int(s[:4]) for s in stamp])
    return year, G, T2m, WS10


def _pv_power(G, T2m, a_pv=A_PV):
    """PV output from irradiance and air temperature, for the base array area."""
    p = m.PVParams(A_PV=a_pv)
    T_cell = T2m + 0.03 * G
    return np.clip(p.eta_PV * p.A_PV * G * (1 - p.beta_T * (T_cell - p.T_ref)), 0.0, None)


def _wind_power(ws10, alpha=ALPHA, p_rated=P_RATED):
    """Turbine output from the 10 m wind speed, with storm cut-out and restart."""
    w = m.WindParams(P_rated=p_rated)
    v = ws10 * (HUB_H / REF_H) ** alpha
    on, tripped = np.ones(len(v), dtype=bool), False
    for i in range(len(v)):  # a turbine that trips above v_co restarts below
        if tripped and v[i] < w.v_restart:
            tripped = False
        elif not tripped and v[i] > w.v_co:
            tripped = True
        on[i] = not tripped
    P = np.where((v >= w.v_ci) & (v < w.v_r),
                 w.P_rated * (v ** 3 - w.v_ci ** 3) / (w.v_r ** 3 - w.v_ci ** 3),
                 np.where(v >= w.v_r, w.P_rated, 0.0))
    return on * P, v


def _load_power(year, n_hours):
    """The demand channel, hourly, one seed per calendar year."""
    days = int(np.ceil(n_hours / 24))
    df = m.generate_profiles(seed=year, dt_min=60, days=days)
    return df["P_load_W"].to_numpy()[:n_hours]


def build(year):
    """Hourly profiles of one calendar year, in W, for the base plant. Cached as cache/real_<year>.npz."""
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, "real_%d.npz" % year)
    if not os.path.exists(p):
        yr, G, T2m, WS10 = _read_csv()
        s = yr == year
        if not s.any():
            raise ValueError("year %d is not in the PVGIS file" % year)
        G, T2m, WS10 = G[s], T2m[s], WS10[s]
        pv = _pv_power(G, T2m)
        wind, v100 = _wind_power(WS10)
        load = _load_power(year, len(G))
        np.savez_compressed(p, load=load, pv=pv, wind=wind, G=G, T2m=T2m, v100=v100)
    z = np.load(p)
    return {k: z[k] for k in ("load", "pv", "wind", "G", "T2m", "v100")}


def profile_frame(year):
    """The DataFrame the plant environment expects, for one real calendar year."""
    import pandas as pd
    y = build(year)
    df = pd.DataFrame({"P_load_W": y["load"], "P_pv_W": y["pv"], "P_wind_W": y["wind"]})
    df["P_res_W"] = df["P_pv_W"] + df["P_wind_W"]
    df["hour"] = np.arange(len(df)) % 24
    df["day"] = np.arange(len(df)) // 24
    return df
