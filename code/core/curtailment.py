"""Curtailed renewable power is removed before the network is scored."""
import numpy as np


_APPLIED = [False]
_ORIGINAL = [None]


def delivered(tr):
    pv = np.asarray(tr["P_pv"], float)
    wd = np.asarray(tr["P_wind"], float)
    res = np.asarray(tr["P_res"], float)
    load = np.asarray(tr["P_load"], float)
    ab = np.asarray(tr["act_b"], float)
    ah = np.asarray(tr["act_h"], float)
    avail = pv + wd
    w = np.minimum(np.clip(res + ab + ah - load, 0.0, None), avail)
    share = np.divide(pv, avail, out=np.zeros_like(pv), where=avail > 0)
    return pv - w * share, wd - w * (1.0 - share), w


def apply(verbose=True):
    """Subtract the curtailed part before any scorer sees the renewable injection."""
    if _APPLIED[0]:
        if verbose:
            print("curtailment: already applied")
        return 0

    import voltage_rows
    NP, mods = voltage_rows._scoring_targets()
    base = getattr(NP, "injections", None)
    if getattr(base, "_curtail_wrapper", False):
        _APPLIED[0] = True
        _ORIGINAL[0] = base._curtail_original
        if verbose:
            print("curtailment: already applied by another copy of this module")
        return 0
    if base is None:
        if verbose:
            print("curtailment: distflow is still importing, deferred")
        return 0

    def injections(tr):
        p, q = base(tr)
        pv, wd, _ = delivered(tr)
        p = np.array(p, dtype=float, copy=True)
        p[:, NP.I_PV] = pv / 1e6 * NP.PU
        p[:, NP.I_W] = wd / 1e6 * NP.PU
        return p, q

    injections.__doc__ = base.__doc__
    injections._curtail_wrapper = True
    injections._curtail_original = base
    _ORIGINAL[0] = base
    n = 0
    for m in mods:
        if getattr(m, "injections", None) is not None:
            m.injections = injections
            n += 1
    _APPLIED[0] = True
    if verbose:
        print("curtailment: curtailed renewable power removed from the scored injection, "
              "%d module(s)" % n)
    return n
