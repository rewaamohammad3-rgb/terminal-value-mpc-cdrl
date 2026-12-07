import numpy as np

H_DAY = 24


def import_prices(cfg):
    p = np.asarray(getattr(cfg, "PRICE_IMPORT_24"), float)
    if p.shape != (24,):
        raise SystemExit("PRICE_IMPORT_24 must have 24 values (hour 0..23)")
    return p


def rel_import(cfg):
    return import_prices(cfg) / float(cfg.PRICE_REF)


def rel_export(cfg):
    return float(cfg.PRICE_EXPORT) / float(cfg.PRICE_REF)


def enabled(cfg):
    return bool(getattr(cfg, "GRID_CONNECTED", False))


def apply_prices(ctl, M2, cfg):
    """Write the tariff into a planner's linear cost (plans always start at 00:00)."""
    if not enabled(cfg):
        return ctl
    ri, re = rel_import(cfg), rel_export(cfg)
    if ri.min() <= re:
        raise SystemExit("every import price must exceed the export price")
    for k in range(ctl.H):
        b = M2.NV * k
        ctl.c[b + M2.DEF] = ri[k % H_DAY] * M2.DT_H
        ctl.c[b + M2.CUR] = -re * M2.DT_H
    return ctl


def _econ(cfg, imp_mw, exp_mw, load_mw, soh2_0, soh2_end, E_HD, hour0=0):
    n = len(imp_mw)
    pi = import_prices(cfg)[(np.arange(n) + hour0) % H_DAY]
    pe, pr = float(cfg.PRICE_EXPORT), float(cfg.PRICE_REF)
    imp_cost = float(np.sum(pi * imp_mw))
    exp_rev = float(np.sum(pe * exp_mw))
    h2 = (soh2_0 - soh2_end) * E_HD * pr               # hydrogen drawn from the tank, at pi_ref
    grid_only = float(np.sum(pi * load_mw))            # what buying the whole load would cost
    cost = imp_cost - exp_rev
    corr = cost + h2
    load = float(np.sum(load_mw))
    return {"cost_k": cost / 1e3, "cost_corr_k": corr / 1e3,
            "cost_ratio_pct": 100.0 * corr / grid_only,
            "grid_only_cost_k": grid_only / 1e3,
            "import_MWh": float(np.sum(imp_mw)), "export_MWh": float(np.sum(exp_mw)),
            "import_cost_k": imp_cost / 1e3, "export_rev_k": exp_rev / 1e3,
            "h2_correction_k": h2 / 1e3,
            "self_sufficiency_pct": 100.0 * (1.0 - float(np.sum(imp_mw)) / load),
            "peak_import_MW": float(np.max(imp_mw)) if n else 0.0}


def econ_env(cfg, env, soh2_0, M2):
    """Indicators on the planning (lossless) balance of a simulated plant env."""
    L = env.log
    n = env.N
    return _econ(cfg, np.asarray(L["P_def"][:n]) / 1e6, np.asarray(L["P_curt"][:n]) / 1e6,
                 env.P_load[:n] / 1e6, soh2_0, float(L["soh2"][n - 1]), M2.E_HD)


def econ_exact(cfg, ex, tr, M2, soh2_0=0.5):
    """Indicators on the exact network: the substation power P_slack includes the losses."""
    ps = np.asarray(ex["P_slack"], float)
    out = _econ(cfg, np.clip(ps, 0, None), np.clip(-ps, 0, None),
                np.asarray(tr["P_load"], float) / 1e6, soh2_0, float(np.asarray(tr["soh2"])[-1]),
                M2.E_HD)
    return {k + "_exact": v for k, v in out.items()}


def wrap_indicators(IND, cfg, M2):
    """IND.five gains the economic indicators (planning balance), so every caller has them."""
    if getattr(IND.five, "_grid", False):
        return
    orig = IND.five

    def five(env, volt, soh2_0=0.5):
        k = orig(env, volt, soh2_0)
        k.update(econ_env(cfg, env, soh2_0, M2))
        return k
    five._grid = True
    IND.five = five


def patch_drl_reward(E, cfg):
    """drl_env.Plant.step charged unserved energy at 1 and curtailment at lam_c (planner weights)."""
    if getattr(E.Plant.step, "_grid", False):
        return
    orig = E.Plant.step
    ri, re = rel_import(cfg), rel_export(cfg)

    def step(self, a):
        t = self.t
        obs, r, done, info = orig(self, a)
        D, C = info["D"], info["C"]
        old = self.DT_H * D + self.lam_c * self.DT_H * C
        new = (ri[t % H_DAY] * D - re * C) * self.DT_H
        return obs, r + old - new, done, info
    step._grid = True
    E.Plant.step = step


def day_reward(cfg, env, sl, dh2_mwh):
    t = np.arange(sl.start, sl.stop)
    imp = np.asarray(env.log["P_def"][sl]) / 1e6
    exp = np.asarray(env.log["P_curt"][sl]) / 1e6
    c = float(np.sum(rel_import(cfg)[t % H_DAY] * imp) - rel_export(cfg) * np.sum(exp))
    return -c + dh2_mwh, c
