"""Annual indicators computed from the simulation log."""
import numpy as np

import planner as M2

m = M2.m
J_PER_MWH = 3.6e9


class NoSC:
    """There is no supercapacitor in this system."""

    soe = 0.0
    loss_esr_j = 0.0
    loss_leak_j = 0.0

    def step(self, p_cmd, dt):
        return 0.0


def five(env, volt, soh2_0=0.5):
    """The five indicators, plus the quantities needed to read them."""
    L = env.log
    dt = env.dt
    mwh = lambda x: float(np.sum(x) * dt / J_PER_MWH)  # noqa: E731

    load = mwh(env.P_load)
    pv, wind = mwh(env.P_pv), mwh(env.P_wind)
    cmd_b, act_b = mwh(np.abs(L["cmd_b"])), mwh(np.abs(L["act_b"]))
    cmd_h, act_h = mwh(np.abs(L["cmd_h"])), mwh(np.abs(L["act_h"]))

    out = {
        "D_L_pct": 100.0 * L["P_def"].sum() / env.P_load.sum(),
        "C_curt_pct": 100.0 * L["P_curt"].sum() / env.P_load.sum(),
        "delta_B_pct": 100.0 * act_b / cmd_b if cmd_b > 0 else 100.0,
        "delta_H_pct": 100.0 * act_h / cmd_h if cmd_h > 0 else 100.0,
        "R_T": float(L["soh2"][-1]),
        "kappa_V_pct": volt["compliance_pct"],
    }

    released = (soh2_0 - out["R_T"]) * M2.E_HD
    e_sto = mwh(L["act_b"] + L["act_h"])
    out.update(
        soh2_0=soh2_0, released_MWh=released,
        D_L_corrected_pct=out["D_L_pct"] + 100.0 * released / load,
        load_MWh=load, pv_MWh=pv, wind_MWh=wind,
        renewable_share_pct=100.0 * (pv + wind) / load,
        SoC_final=float(L["soc"][-1]), SoH_bess_final=float(env.bess.soh),
        FC_out_MWh=mwh(np.clip(L["act_h"], 0, None)),
        EL_in_MWh=mwh(np.clip(-L["act_h"], 0, None)),
        BESS_cmd_MWh=cmd_b, H2_cmd_MWh=cmd_h,
        bess_out_MWh=mwh(np.clip(L["act_b"], 0, None)),
        bess_in_MWh=mwh(np.clip(-L["act_b"], 0, None)),
        deficit_MWh=mwh(L["P_def"]), curtailed_MWh=mwh(L["P_curt"]),
        closure_MWh=(mwh(env.P_res) + e_sto) - load + mwh(L["P_def"]) - mwh(L["P_curt"]),
        V_min_pu=float(volt["vmin"][1:].min()), V_max_pu=float(volt["vmax"][1:].max()),
        df_mean_Hz=float(np.abs(L["df"]).mean()),
        df_in_band_pct=100.0 * float(np.mean(np.abs(L["df"]) <= m.GridParams().f_band)),
        tank_MWh_out=M2.E_HD, roundtrip=M2.E_HD / M2.E_HC,
    )

    cb, ch = L["cmd_b"] / 1e6, L["cmd_h"] / 1e6
    run = ch != 0.0
    out.update(
        fc_hours_pct=100.0 * float(np.mean(ch > 0)),
        el_hours_pct=100.0 * float(np.mean(ch < 0)),
        h2_mean_when_running_MW=float(np.abs(ch[run]).mean()) if run.any() else 0.0,
        h2_min_when_running_MW=float(np.abs(ch[run]).min()) if run.any() else 0.0,
        b_at_limit_pct=100.0 * float(np.mean(np.abs(cb) > 0.99 * M2.P_B)),
        swing_b_MW=float(np.mean(np.abs(np.diff(cb)))),
        swing_h_MW=float(np.mean(np.abs(np.diff(ch)))),
    )
    return out


def clean(d):
    out = {}
    for a, b in d.items():
        if isinstance(b, (np.floating, np.integer, np.bool_)):
            b = b.item()
        if isinstance(b, (int, float, str, bool, list)) or b is None:
            out[a] = b
    return out
