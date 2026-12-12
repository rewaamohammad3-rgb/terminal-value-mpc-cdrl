"""Battery charge and discharge efficiencies in the plant and the planner."""
import settings

import planner as M2

m = M2.m
ETA_C = m.BESSParams().eta_c
ETA_D = ETA_C
ROUND_TRIP = ETA_C * ETA_D

DISCHARGE_SCALE = 1.0 / ROUND_TRIP

_plant_done = False


def patch_plant():
    """Replace `BESS.step` with one that discharges at `1 / eta_d` instead of at `eta_c`."""
    global _plant_done
    if _plant_done:
        return False
    import math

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
        k = (1.0 / ETA_D) if i > 0.0 else p.eta_c
        dsoc = -(k * i) / (p.C_rated * 3600.0) * dt
        self.soc = min(max(self.soc + dsoc, p.SoC_min), p.SoC_max)
        self.dod += abs(dsoc)
        return v_term * i

    m.BESS.step = step
    _plant_done = True
    return True


def measure_round_trip(soc0=0.55, p_mw=0.5):
    def d(p_w):
        b = m.BESS(soc0=soc0)
        b.step(p_w, 3600.0)
        return b.soc - soc0
    up, dn = d(-p_mw * 1e6), d(+p_mw * 1e6)
    return float(up / abs(dn))


def patch_planner(ctl):
    """Correct a constructed `MPC2` so that discharging costs the store `1 / eta_d`."""
    H, NV, BD = ctl.H, M2.NV, M2.BD
    cols = [NV * j + BD for j in range(H)]
    touched = 0
    for mat, off in ((ctl.Aub, 0), (ctl.A, ctl.n_eq)):
        L = mat.tolil(copy=True)
        for k in range(H):
            for r in (off + 4 * k, off + 4 * k + 1):
                for c in cols:
                    v = L[r, c]
                    if v != 0.0:
                        L[r, c] = v * DISCHARGE_SCALE
                        touched += 1
        if off == 0:
            ctl.Aub = L.tocsc()
        else:
            ctl.A = L.tocsc()
    touched //= 2  # the same entries, counted in both copies
    lam_b = ctl.par["lam_b"]
    for k in range(H):
        ctl.c[NV * k + BD] += lam_b * M2.E_B * M2.A_B * (DISCHARGE_SCALE - 1.0)
    return touched


_class_done = False


def patch_planner_class():
    """Correct every `MPC2` built from here on, wherever it is constructed."""
    global _class_done
    if _class_done:
        return False
    base = M2.MPC2

    class MPC2Corrected(base):
        def __init__(self, *a, **kw):
            base.__init__(self, *a, **kw)
            self.battery_rows_corrected = patch_planner(self)

    MPC2Corrected.__name__ = "MPC2"
    MPC2Corrected.__doc__ = base.__doc__
    M2.MPC2 = MPC2Corrected
    _class_done = True
    return True


def _apply_plant():
    """Apply the plant ratings first, so the round trip is measured on the studied plant."""
    import settings
    if getattr(settings, "PLANT_RATINGS", False):
        return settings.apply_plant()
    return {"plant": "A", "gen_scale": 1.0}


def apply(verbose=True, voltage=True, bound=True, curtail=True):
    """Battery losses in plant and planner, plus the voltage rows, bounds and curtailment options."""
    _apply_plant()
    before = measure_round_trip()
    plant = patch_plant()
    cls = patch_planner_class()
    after = measure_round_trip()
    rec = {"eta_c": ETA_C, "eta_d": ETA_D, "round_trip_target": ROUND_TRIP,
           "round_trip_before": before, "round_trip_after": after,
           "discharge_scale": DISCHARGE_SCALE,
           "plant_patched": plant, "planner_patched": cls}
    if verbose:
        print("  battery round trip %.4f -> %.4f (target %.4f), planner discharge x %.6f"
              % (before, after, ROUND_TRIP, DISCHARGE_SCALE))
    if voltage:
        import voltage_rows
        rec["voltage"] = voltage_rows.apply(verbose=verbose)
    if bound:
        import planner_bounds
        rec["bound"] = bool(planner_bounds.apply(verbose=verbose))
    if curtail:
        import curtailment
        rec["curtail"] = int(curtailment.apply(verbose=verbose))
    return rec
