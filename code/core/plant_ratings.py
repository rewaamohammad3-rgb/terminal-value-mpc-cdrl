"""PV and wind ratings of the studied plant, and the matching forecast scales."""
import sys

import numpy as np

GEN_SCALE = 1.5


import weather as W

BASE_A_PV = float(W.A_PV)
BASE_P_RATED = float(W.P_RATED)


def apply(scale=GEN_SCALE):
    """Raise both generators by `scale`. The equal-mix case of `apply_split`."""
    return apply_split(scale, scale)


def apply_split(pv_scale, wind_scale):
    """Raise PV and wind independently. Idempotent at the same pair, refuses a different one."""
    cur = getattr(W, "PLANT_SCALES", None)
    if cur is not None:
        if abs(cur[0] - pv_scale) > 1e-12 or abs(cur[1] - wind_scale) > 1e-12:
            raise RuntimeError("generation is already scaled by PV %.4f and wind %.4f, "
                               "refusing to apply %.4f and %.4f"
                               % (cur[0], cur[1], pv_scale, wind_scale))
        return stamp()

    orig_build = W.build

    def build_scaled(year):
        d = orig_build(year)
        out = dict(d)
        out["pv"] = d["pv"] * pv_scale
        out["wind"] = d["wind"] * wind_scale
        return out

    W.build = build_scaled
    W._build_unscaled = orig_build
    W.A_PV = BASE_A_PV * pv_scale
    W.P_RATED = BASE_P_RATED * wind_scale
    W.PLANT_SCALES = (float(pv_scale), float(wind_scale))
    W.PLANT_GEN_SCALE = float(pv_scale) if pv_scale == wind_scale else float("nan")

    sync_forecast_scales()
    return stamp()


def sync_forecast_scales():
    want = {"pv": 0.18 * W.A_PV * 1000.0, "wind": W.P_RATED}
    touched = []
    for name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        sc = getattr(mod, "SCALE", None)
        if isinstance(sc, dict) and "pv" in sc and "wind" in sc:
            if abs(sc["pv"] - want["pv"]) > 1e-6 or abs(sc["wind"] - want["wind"]) > 1e-6:
                sc["pv"], sc["wind"] = want["pv"], want["wind"]
                touched.append(name + ".SCALE")
        vs = getattr(mod, "VARS", None)
        if getattr(mod, "SC", None) is not None and isinstance(sc, dict) and vs is not None:
            mod.SC = np.array([sc[v] for v in vs], dtype=np.float32)
            touched.append(name + ".SC")
    return touched


def stamp():
    """Provenance to write into every result file this plant produces."""
    pv, wd = getattr(W, "PLANT_SCALES", (1.0, 1.0))
    return {"plant": "B", "pv_scale": float(pv), "wind_scale": float(wd),
            "gen_scale": float(pv) if pv == wd else None,
            "A_PV_m2": float(W.A_PV), "P_RATED_W": float(W.P_RATED),
            "base_A_PV_m2": BASE_A_PV, "base_P_RATED_W": BASE_P_RATED}


def check():
    """Every cached normalisation must track the plant, or forecasts are silently renormalised."""
    want = {"pv": 0.18 * W.A_PV * 1000.0, "wind": W.P_RATED}
    bad = []
    for name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        sc = getattr(mod, "SCALE", None)
        if isinstance(sc, dict) and "pv" in sc and "wind" in sc:
            if abs(sc["pv"] - want["pv"]) > 1e-6 or abs(sc["wind"] - want["wind"]) > 1e-6:
                bad.append("%s.SCALE pv=%.1f wind=%.1f" % (name, sc["pv"], sc["wind"]))
        vs, arr = getattr(mod, "VARS", None), getattr(mod, "SC", None)
        if arr is not None and isinstance(sc, dict) and vs is not None:
            exp = np.array([sc[v] for v in vs], dtype=np.float32)
            if np.abs(np.asarray(arr, np.float64) - exp).max() > 1e-6:
                bad.append("%s.SC" % name)
    if bad:
        raise RuntimeError("the plant was scaled but these normalisations were not, so every "
                           "forecast through them is renormalised: %s" % "; ".join(bad))
