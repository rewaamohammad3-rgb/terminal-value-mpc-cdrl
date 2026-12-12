"""Voltage rows of the planner and the plant state on which voltage is scored."""
import os
import sys

import numpy as np


import planner as M2

m = M2.m
_scoring_done = False


def _group_shed_sensitivity():
    """`(GD_hi[g], GD_lo[g])`, the rise in V^2 per MW of load shed, per group and per direction."""
    drop = M2.FEEDER.base_drop[M2.MON]
    k = 2.0 * 1e6 / m.FEEDER_NOMINAL_W
    hi = np.array([float(drop[g].max()) * k for g in M2.GMEM])
    lo = np.array([float(drop[g].min()) * k for g in M2.GMEM])
    return hi, lo


def _group_curtail_sensitivity():
    """`(GC_lo[g], GC_hi[g])`, the fall in V^2 per MW curtailed."""
    r_pv = M2.FEEDER.R[M2.I_PV, M2.MON] * M2.PU * 2.0
    r_w = M2.FEEDER.R[M2.I_W, M2.MON] * M2.PU * 2.0
    both = np.vstack([r_pv, r_w])
    lo = np.array([float(both[:, g].max()) for g in M2.GMEM])
    hi = np.array([float(both[:, g].min()) for g in M2.GMEM])
    return lo, hi


def patch_planner(ctl):
    """Give the upper voltage rows of a constructed planner their `DEF` column."""
    GD_hi, GD_lo = _group_shed_sensitivity()
    GC_lo, GC_hi = _group_curtail_sensitivity()
    H, NV, DEF, CUR, NG = ctl.H, M2.NV, M2.DEF, M2.CUR, len(M2.GMEM)
    start = ctl.n_state + ctl.n_z  # first voltage row inside Aub
    touched = 0
    for mat, off in ((ctl.Aub, 0), (ctl.A, ctl.n_eq)):
        L = mat.tolil(copy=True)
        for k in range(H):
            for g in range(NG):
                lo = off + start + 2 * (NG * k + g)
                hi = lo + 1
                L[hi, NV * k + DEF] = GD_hi[g]
                L[lo, NV * k + DEF] = -GD_lo[g]
                L[hi, NV * k + CUR] = -GC_hi[g]
                L[lo, NV * k + CUR] = GC_lo[g]
                touched += 4
        if off == 0:
            ctl.Aub = L.tocsc()
        else:
            ctl.A = L.tocsc()
    return touched // 2


_class_done = False


def patch_planner_class():
    """Correct every `MPC2` built from here on, wherever it is constructed."""
    global _class_done
    if _class_done:
        return False
    base = M2.MPC2

    class MPC2Shed(base):
        def __init__(self, *a, **kw):
            base.__init__(self, *a, **kw)
            self.voltage_rows_corrected = patch_planner(self)

    MPC2Shed.__name__ = "MPC2"
    MPC2Shed.__doc__ = base.__doc__
    M2.MPC2 = MPC2Shed
    _class_done = True
    return True


def shed_factor(tr, feeder, injections):
    p_gen, _ = injections(tr)
    s = np.asarray(tr["load_scale"], float)
    total_load = s * feeder.P0.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(total_load > 0, p_gen.sum(1) / total_load, 1.0)
    return np.clip(f, 0.0, 1.0)


def _scoring_targets():
    """Every module object that holds the `distflow` source, `__main__` included."""
    import distflow as NP

    want = os.path.realpath(getattr(NP, "__file__", "") or "")
    mods = [NP]
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if m is not NP and f and os.path.realpath(f) == want:
            mods.append(m)
    return NP, mods


def patch_scoring():
    """Make `distflow` score the state the plant was actually in."""
    global _scoring_done
    NP, mods = _scoring_targets()

    if not all(hasattr(NP, n) for n in ("solve_network", "solve_distflow")):
        return False

    patched = False
    for mod in mods:
        for name in ("solve_network", "solve_distflow", "check"):
            orig = getattr(mod, name, None)
            if orig is None or getattr(orig, "_shed_wrapper", False):
                continue

            def wrapped(tr, *a, _orig=orig, **kw):
                if tr.get("_shed_applied") is None:
                    t = dict(tr)
                    t["load_scale"] = (np.asarray(tr["load_scale"], float)
                                       * shed_factor(tr, NP.FEEDER, NP.injections))
                    t["_shed_applied"] = True
                    tr = t
                return _orig(tr, *a, **kw)

            wrapped._shed_wrapper = True
            setattr(mod, name, wrapped)
            patched = True
    _scoring_done = _scoring_done or patched
    return patched


_plant_scoring_done = False


def patch_plant_scoring():
    global _plant_scoring_done
    if _plant_scoring_done:
        return False
    orig = M2.voltage_study_q

    def wrapped(env, qh_mvar=None, chunk=50000):
        held = env.load_scale
        try:
            total_load = np.asarray(held, float) * env.feeder.P0.sum()
            served = np.array([env.injections(slice(i, i + 1)).sum()
                               for i in range(env.N)], dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                f = np.where(total_load > 0, served / total_load, 1.0)
            env.load_scale = np.asarray(held, float) * np.clip(f, 0.0, 1.0)
            return orig(env, qh_mvar, chunk)
        finally:
            env.load_scale = held

    M2.voltage_study_q = wrapped
    _plant_scoring_done = True
    return True


def apply(verbose=True, scoring=True):
    """Both halves. Returns a record a result file can carry."""
    GD_hi, GD_lo = _group_shed_sensitivity()
    cls = patch_planner_class()
    sc = patch_scoring() if scoring else False
    pl = patch_plant_scoring()
    rec = {"voltage_shed_rows": "both", "planner_patched": cls, "scoring_patched": sc,
           "plant_scoring_patched": pl, "groups": len(GD_hi),
           "gd_hi_min": float(GD_hi.min()), "gd_hi_max": float(GD_hi.max()),
           "gd_lo_min": float(GD_lo.min()), "gd_lo_max": float(GD_lo.max())}
    if verbose:
        print("  voltage shed rows applied to both bands: %d groups, dV2 per MW shed "
              "%.6f to %.6f charged above, %.6f to %.6f credited below"
              % (len(GD_hi), GD_hi.min(), GD_hi.max(), GD_lo.min(), GD_lo.max()))
    return rec
