# -*- coding: utf-8 -*-
"""Perfect-foresight bound on the test years.

Reads the configuration of runs/main; writes runs/main/analysis/pf_<year>.json.

For every test year it computes:

  A. The whole-year bound. One second-order cone program over all hours of the year, with the
     realized demand, PV and wind known in advance. It has the planner's model: hourly balance,
     battery with the corrected charge / discharge efficiencies, tank, converter capability cone,
     the linearized voltage rows of the 21 bus groups, and the planning guard band. Its objective
     is the tank-corrected cost itself (TOU import minus export revenue, plus the tank drawdown
     at the reference price), so no terminal values or multipliers are involved. The hydrogen
     minimum load is relaxed, as in the planner. Storage may charge only from renewable surplus
     (import <= max(load - renewables, 0)), the rule the real-time layer enforces, and export is
     at most the renewable output, as in the planner. This is a lower bound on the planning
     (lossless) balance.

  B. The bound executed. Each day at 00:00 a 24-hour problem with the same model and perfect
     foresight is solved from the plant's actual state, with the end-of-day battery and tank
     levels of plan A as soft targets. The schedule goes through the unchanged real-time layer
     and plant (minimum load, voltage band, no charging from the grid), and the year is scored on
     the nonlinear DistFlow model exactly like the MPC (P_slack with losses, econ_exact).

  C. The day-ahead MPC of the paper (same terminal values, w = 1) with perfect 24-hour forecasts,
     scored the same way. C - B is what the 24-hour horizon with fixed terminal values loses
     even when the weather is known; MPC - C is what the forecast error costs.

  V. Validation: the MPC with its own forecasts through this script's loop and scorer, which
     must reproduce the saved MPC result (option --validate).

usage:  python -B perfect_foresight.py [years ...] [--validate]
"""
import io
import json
import os
import sys
import time

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import numpy as np                                    # noqa: E402
import scipy.sparse as sp                             # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths                                          # noqa: E402

CODE, RUN, OUT = paths.CODE, paths.MAIN, paths.OUT
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(CODE, "lib"))
sys.path.insert(0, CODE)
os.chdir(CODE)
import core                                           # noqa: E402

cfg = core.load_config(os.path.join(RUN, "config_used.py"))
B = core.bootstrap(cfg, RUN)
M2, S3, IND, NP, m, W = B["M2"], B["S3"], B["IND"], B["NP"], B["m"], B["W"]
import dayahead as DA                                 # noqa: E402
import tariff4 as G4                                  # noqa: E402
import battery_losses as BF                               # noqa: E402
import clarabel                                       # noqa: E402
sys.path.insert(0, os.path.join(CODE, "mpc_drl_targets"))
import targets_drl as TD                              # noqa: E402
import datetime                                       # noqa: E402
B["cfg"] = cfg
A_FIX = [2.0 / 3.0, 2.0 / 3.0]                         # w = 3^(2/3) = 2.08, the selected fixed pair
A_SEAS = [[2 / 3, 2 / 3], [-1 / 3, 1.0], [-1 / 3, 1.0], [2 / 3, 2 / 3]]   # DJF, MAM, JJA, SON
_S6 = os.path.join(RUN, "baselines", "S6_summary.json")
if os.path.exists(_S6):
    _st = json.load(io.open(_S6, encoding="utf-8"))["settings"]
    A_FIX = [float(np.log(_st["best_fixed"]["w_H"]) / np.log(3)), float(np.log(_st["best_fixed"]["w_B"]) / np.log(3))]
    A_SEAS = [[float(np.log(_st["seasonal"][s_]["w_H"]) / np.log(3)), float(np.log(_st["seasonal"][s_]["w_B"]) / np.log(3))]
              for s_ in ("Dec-Feb", "Mar-May", "Jun-Aug", "Sep-Nov")]

H_DAY = 24
PIMP = G4.import_prices(cfg)
PEXP, PREF = float(cfg.PRICE_EXPORT), float(cfg.PRICE_REF)
S_CONV = float(cfg.S_CONV_MVA)
SOH2_0 = 0.5
A_BC = M2.A_B                                         # SoC gained per MW charged for one hour
A_BD = M2.A_B * BF.DISCHARGE_SCALE                    # SoC lost per MW discharged (corrected)
LAM_V = 1000.0                                        # voltage slack, reference-MWh per V^2 unit
EPS = 1e-4                                            # tie-breaker on device throughput
W_TGT_H, W_TGT_B = 3.0 * M2.E_HD, 3.0 * M2.E_B        # day targets, above any marginal value

# per-hour variable layout
NK = 11
BD, BC, HD, HC, DEF, CUR, SLO, SHI, Q, SOC, SH = range(NK)


def build(L, pv, wd, soc0, sh0, targets=None, tank_end=0.0):
    """The planning model over len(L) hours. targets=None: year objective; else (soc*, sh*).

    tank_end: lower bound on the tank level after the last hour (year objective only)."""
    H = len(L)
    R = pv + wd
    nh = NK * H
    n = nh + (4 if targets is not None else 0)
    idx = lambda k, v: NK * k + v                     # noqa: E731
    k = np.arange(H)

    # objective, in MWh at the reference price
    c = np.zeros(n)
    c[idx(k, DEF)] = PIMP[k % H_DAY] / PREF
    c[idx(k, CUR)] = -PEXP / PREF
    for v in (BD, BC, HD, HC):
        c[idx(k, v)] = EPS
    c[idx(k, SLO)] = c[idx(k, SHI)] = LAM_V
    if targets is None:
        c[idx(H - 1, SH)] = -M2.E_HD                  # tank left at the end, at pi_ref
    else:
        c[nh:nh + 2] = W_TGT_B
        c[nh + 2:nh + 4] = W_TGT_H

    # bounds
    lo, hi = np.zeros(n), np.full(n, np.inf)
    hi[idx(k, BD)] = hi[idx(k, BC)] = M2.P_B
    hi[idx(k, HD)], hi[idx(k, HC)] = M2.P_FC, M2.P_EL
    hi[idx(k, DEF)] = np.maximum(L - R, 0.0)          # no charging from the grid
    hi[idx(k, CUR)] = np.maximum(R - L, 0.0)
    lo[idx(k, Q)] = -np.inf
    lo[idx(k, SOC)], hi[idx(k, SOC)] = M2.SOC_MIN, M2.SOC_MAX
    lo[idx(k, SH)], hi[idx(k, SH)] = 0.0, 1.0
    if targets is None:
        lo[idx(H - 1, SH)] = tank_end

    # equalities: balance, battery, tank (and the two targets)
    r, cc, vv, beq = [], [], [], []

    def add(rows, cols, vals):
        r.append(np.asarray(rows))
        cc.append(np.asarray(cols))
        vv.append(np.broadcast_to(np.asarray(vals, float), np.shape(rows)).copy())
    for v, s in ((BD, 1), (BC, -1), (HD, 1), (HC, -1), (DEF, 1), (CUR, -1)):
        add(k, idx(k, v), s)
    beq.append(L - R)
    o = H
    add(o + k, idx(k, SOC), 1.0)
    add(o + k[1:], idx(k[1:] - 1, SOC), -1.0)
    add(o + k, idx(k, BD), A_BD)
    add(o + k, idx(k, BC), -A_BC)
    rhs = np.zeros(H)
    rhs[0] = soc0
    beq.append(rhs)
    o = 2 * H
    add(o + k, idx(k, SH), 1.0)
    add(o + k[1:], idx(k[1:] - 1, SH), -1.0)
    add(o + k, idx(k, HD), M2.A_HD)
    add(o + k, idx(k, HC), -M2.A_HC)
    rhs = np.zeros(H)
    rhs[0] = sh0
    beq.append(rhs)
    neq = 3 * H
    if targets is not None:                           # SoC_end - tp + tn = soc*,  same for tank
        add([neq, neq, neq], [idx(H - 1, SOC), nh, nh + 1], [1.0, -1.0, 1.0])
        add([neq + 1] * 3, [idx(H - 1, SH), nh + 2, nh + 3], [1.0, -1.0, 1.0])
        beq.append(np.asarray(targets, float))
        neq += 2
    Aeq = sp.csc_matrix((np.concatenate(vv), (np.concatenate(r), np.concatenate(cc))), shape=(neq, n))
    beq = np.concatenate(beq)

    # voltage rows: per hour, per group, lower and upper
    blo, bhi = M2.v_base(L, pv, wd)                   # (H, NG)
    NG = M2.NG
    kk = np.repeat(k, NG)
    gg = np.tile(np.arange(NG), H)
    r, cc, vv = [], [], []
    rl = 2 * (kk * NG + gg)                           # lower row, upper row = rl + 1
    for v, coef in ((BD, M2.GB), (BC, -M2.GB), (HD, M2.GH), (HC, -M2.GH), (Q, M2.GQ)):
        add(rl, idx(kk, v), -coef[gg])
        add(rl + 1, idx(kk, v), coef[gg])
    add(rl, idx(kk, SLO), -1.0)
    add(rl + 1, idx(kk, SHI), -1.0)
    nv = 2 * NG * H
    Av = sp.csc_matrix((np.concatenate(vv), (np.concatenate(r), np.concatenate(cc))), shape=(nv, n))
    bv = np.empty(nv)
    bv[0::2] = (blo - M2.V_LO).ravel()
    bv[1::2] = (M2.V_HI - bhi).ravel()

    # variable bounds as rows
    I = sp.identity(n, format="csr")
    il, ih = np.where(np.isfinite(lo))[0], np.where(np.isfinite(hi))[0]

    # converter capability: (s_conv, P_H, Q_H) in the second-order cone, one per hour
    r, cc, vv = [], [], []
    add(3 * k + 1, idx(k, HD), -1.0)
    add(3 * k + 1, idx(k, HC), 1.0)
    add(3 * k + 2, idx(k, Q), -1.0)
    Asoc = sp.csc_matrix((np.concatenate(vv), (np.concatenate(r), np.concatenate(cc))), shape=(3 * H, n))
    bsoc = np.tile([S_CONV, 0.0, 0.0], H)

    Ag = sp.csc_matrix((np.ones(2 * H), (np.concatenate([k, k]), np.concatenate([idx(k, BC), idx(k, HC)]))),
                       shape=(H, n))
    bg = np.maximum(R - L, 0.0)

    A = sp.vstack([Aeq, Av, Ag, -I[il], I[ih], Asoc], format="csc")
    bb = np.concatenate([beq, bv, bg, -lo[il], hi[ih], bsoc])
    cones = [clarabel.ZeroConeT(neq), clarabel.NonnegativeConeT(nv + H + len(il) + len(ih))]
    cones += [clarabel.SecondOrderConeT(3)] * H
    P = sp.csc_matrix((n, n))
    return P, c, A, bb, cones


def solve(L, pv, wd, soc0, sh0, targets=None, tol=1e-8, tank_end=0.0):
    P, c, A, bb, cones = build(L, pv, wd, soc0, sh0, targets, tank_end)
    st = clarabel.DefaultSettings()
    st.verbose = False
    st.tol_gap_abs = st.tol_gap_rel = st.tol_feas = tol
    st.max_iter = 400
    sol = clarabel.DefaultSolver(P, c, A, bb, cones, st).solve()
    status = str(sol.status)
    if "Solved" not in status:
        return None, status
    x = np.asarray(sol.x).copy()
    H = len(L)
    return x[:NK * H].reshape(H, NK), status


# ───────────────────────────────────────────────────────────── one year
def year_data(year):
    bess = S3.set_bess(B["c_rated"], float(cfg.BESS_P_MW) * 1e6)
    env = m.THESSEnv(W.profile_frame(year), 3600.0, m.Feeder(m.CAPACITORS_MVAR), bess_p=bess,
                     hfc_p=m.HFCParams(), soh2_0=SOH2_0)
    env.reset()
    L, pv, wd = env.P_load / 1e6, env.P_pv / 1e6, env.P_wind / 1e6
    assert np.allclose(env.P_res / 1e6, pv + wd)
    return L, pv, wd, float(env.bess.soc), env.N


def econ_plan(L, imp, exp_, sh_end):
    n = len(L)
    pi = PIMP[np.arange(n) % H_DAY]
    cost = float(np.sum(pi * imp) - PEXP * np.sum(exp_))
    corr = cost + PREF * M2.E_HD * (SOH2_0 - sh_end)
    go = float(np.sum(pi * L))
    return {"cost_k": cost / 1e3, "cost_corr_k": corr / 1e3, "cost_ratio_pct": 100 * corr / go,
            "grid_only_cost_k": go / 1e3, "import_MWh": float(np.sum(imp)),
            "export_MWh": float(np.sum(exp_)), "soh2_end": float(sh_end)}


def truth_forecasts(L, pv, wd):
    a = np.stack([L, pv, wd], axis=1) * 1e6           # W, as the saved forecasts
    n = len(a)
    pad = np.concatenate([a, np.tile(a[-H_DAY:], (2, 1))], axis=0)
    return np.stack([pad[t:t + H_DAY] for t in range(n)], axis=0)


def closed_loop(year, forecasts=None, planner=None):
    """dayahead.run_mpc_year with the given forecasts / daily planner, scored like stage_mpc."""
    cap = {}
    orig_vs, orig_fc, orig_plan = M2.voltage_study_q, B["forecasts"], DA.plan_day

    def capture(env, qh_mvar=None, chunk=50000):
        Lg, n = env.log, env.N
        cap.update(P_load=env.P_load.copy(), P_res=env.P_res.copy(), P_pv=env.P_pv.copy(),
                   P_wind=env.P_wind.copy(), load_scale=env.load_scale.copy(),
                   cmd_b=Lg["cmd_b"][:n].copy(), cmd_h=Lg["cmd_h"][:n].copy(),
                   act_b=Lg["act_b"][:n].copy(), act_h=Lg["act_h"][:n].copy(),
                   qh=(np.zeros(n) if qh_mvar is None else np.asarray(qh_mvar, float)))
        for key in ("soc", "soh2", "P_def", "P_curt"):
            if key in Lg:
                cap[key] = np.asarray(Lg[key][:n], float).copy()
        return orig_vs(env, qh_mvar, chunk)

    M2.voltage_study_q = capture
    S3.M2.voltage_study_q = capture
    if forecasts is not None:
        B["forecasts"] = lambda y: forecasts
    if planner is not None:
        DA.plan_day = planner
    try:
        extra = {}
        k = IND.clean(DA.run_mpc_year(B, cfg, year, capture=extra))
    finally:
        M2.voltage_study_q = orig_vs
        S3.M2.voltage_study_q = orig_vs
        B["forecasts"] = orig_fc
        DA.plan_day = orig_plan
    cap["schedule"] = extra["schedule"]
    ex = NP.solve_distflow(cap)
    vm = ex["v"][:, 1:]
    bad = (vm > 1.05).any(1) | (vm < 0.95).any(1)
    k.update(kappa_exact_pct=100.0 * (1.0 - bad.mean()), loss_MWh=float(ex["loss_p"].sum()),
             v_min_exact=float(vm.min()), v_max_exact=float(vm.max()))
    k.update(G4.econ_exact(cfg, ex, cap, M2))
    return k, cap


def guided_planner(L, pv, wd, plan):
    """Daily 24 h perfect-foresight plan from the actual state, aimed at plan A's day ends."""
    state = {"d": 0, "soft": 0}

    def plan_day(b, ctl, soc, soh2, Fday, pb_prev, ph_prev, s_term):
        d = state["d"]
        state["d"] += 1
        s = slice(H_DAY * d, H_DAY * (d + 1))
        e = min(H_DAY * (d + 1), len(L)) - 1
        x, status = solve(L[s], pv[s], wd[s], soc, soh2, targets=(plan[e, SOC], plan[e, SH]))
        if x is None:
            return None
        pb = x[:, BD] - x[:, BC]
        ph = x[:, HD] - x[:, HC]
        return pb, ph, x[:, Q].copy()
    return plan_day, state


def season(year, day):
    """0 = Dec-Feb, 1 = Mar-May, 2 = Jun-Aug, 3 = Sep-Nov, as in the baseline runs (extra_runs._season)."""
    mo = (datetime.date(year, 1, 1) + datetime.timedelta(days=int(day))).month
    return (mo % 12) // 3


def mult_run(year, kind, truth=None):
    """The optimized fixed / seasonal multipliers on the baseline plant (targets_drl.TargetsYear),
    with the LSTM forecasts (truth=None, reproduces the saved baseline) or perfect forecasts."""
    pl = TD.TargetsYear(B, cfg, year)
    if truth is not None:
        pl._F = truth / 1e6
    if kind == "fixed":
        pol = lambda o: np.asarray(A_FIX)                                       # noqa: E731
    else:
        pol = lambda o: np.asarray(A_SEAS[season(year, pl.t // H_DAY)])    # noqa: E731
    _, k = TD.run_year(pl, pol)
    k, _ = TD.score(B, pl.capture(), k)
    return k


def pick(k):
    keys = ("cost_corr_k_exact", "cost_ratio_pct_exact", "cost_ratio_pct", "import_MWh_exact",
            "export_MWh_exact", "kappa_exact_pct", "loss_MWh", "infeasible", "SoC_final",
            "v_min_exact", "v_max_exact")
    out = {kk: k[kk] for kk in keys if kk in k}
    out["soh2_end"] = None
    return out


def run_year(year, validate=False):
    t0 = time.time()
    L, pv, wd, soc0, N = year_data(year)
    res = {"year": year, "hours": int(N), "soc0": soc0, "soh2_0": SOH2_0}

    # A. whole-year bound; main: tank back to its starting level (every MPC in the paper is pulled
    # back to it by the terminal target), A_free: the tank may end anywhere (C^corr charges it)
    for name, tank_end in (("A_bound_plan_free_tank", 0.0), ("A_bound_plan", SOH2_0)):
        t1 = time.time()
        x, status = solve(L, pv, wd, soc0, SOH2_0, tank_end=tank_end)
        if x is None:
            raise SystemExit("year %d: bound not solved (%s)" % (year, status))
        A = econ_plan(L, x[:, DEF], x[:, CUR], x[-1, SH])
        hnet = x[:, HD] - x[:, HC]
        A.update(status=status, tank_end_min=tank_end, soc_end=float(x[-1, SOC]),
                 volt_slack_sum=float(x[:, SLO].sum() + x[:, SHI].sum()),
                 hours_with_slack=int(np.sum((x[:, SLO] + x[:, SHI]) > 1e-6)),
                 FC_out_MWh=float(x[:, HD].sum()), EL_in_MWh=float(x[:, HC].sum()),
                 bess_out_MWh=float(x[:, BD].sum()), bess_in_MWh=float(x[:, BC].sum()),
                 h2_sub_min_hours=int(np.sum((np.abs(hnet) > 1e-4) & (np.abs(hnet) < 0.15 * M2.P_FC))),
                 minutes=(time.time() - t1) / 60)
        res[name] = A
        print("%d %s (planning balance): ratio %.3f %%, corrected cost %.1f k, tank end %.3f, "
              "slack hours %d, %.1f min" % (year, name, A["cost_ratio_pct"], A["cost_corr_k"],
                                             A["soh2_end"], A["hours_with_slack"], A["minutes"]),
              flush=True)
    np.savez_compressed(os.path.join(OUT, "pf_plan_%d.npz" % year), x=x.astype(np.float32),
                        layout=np.array("BD BC HD HC DEF CUR SLO SHI Q SOC SH"))

    truth = truth_forecasts(L, pv, wd)
    # B. bound executed through the real-time layer and plant, nonlinear DistFlow scoring
    t1 = time.time()
    plan_fn, st = guided_planner(L, pv, wd, x)
    kB, capB = closed_loop(year, forecasts=truth, planner=plan_fn)
    res["B_bound_executed"] = dict(pick(kB), soh2_end=float(capB["soh2"][-1]),
                                   minutes=(time.time() - t1) / 60)
    print("%d B bound executed: ratio %.3f %% (planning balance %.3f %%), kappa %.2f %%, "
          "%.1f min" % (year, kB["cost_ratio_pct_exact"], kB["cost_ratio_pct"],
                        kB["kappa_exact_pct"], (time.time() - t1) / 60), flush=True)

    # C. paper MPC, perfect 24 h forecasts
    kC, capC = closed_loop(year, forecasts=truth)
    res["C_mpc_perfect_forecast"] = dict(pick(kC), soh2_end=float(capC["soh2"][-1]))
    print("%d C MPC perfect 24 h forecast: ratio %.3f %% (planning balance %.3f %%)"
          % (year, kC["cost_ratio_pct_exact"], kC["cost_ratio_pct"]), flush=True)
    # D. optimized fixed and seasonal multipliers, perfect 24 h forecasts
    for kind in ("fixed", "seasonal"):
        kD = mult_run(year, kind, truth)
        res["D_%s_perfect_forecast" % kind] = pick(kD)
        print("%d D %s multipliers, perfect 24 h forecast: ratio %.3f %%"
              % (year, kind, kD["cost_ratio_pct_exact"]), flush=True)

    with io.open(os.path.join(RUN, "mpc", "kpi_%d.json" % year), encoding="utf-8") as fh:
        ks = json.load(fh)
    res["MPC_saved"] = {"cost_ratio_pct_exact": ks["cost_ratio_pct_exact"],
                           "cost_ratio_pct": ks["cost_ratio_pct"],
                           "cost_corr_k_exact": ks["cost_corr_k_exact"]}
    if validate:
        kV, _ = closed_loop(year)
        res["V_validation"] = {"cost_ratio_pct_exact": kV["cost_ratio_pct_exact"],
                               "saved": ks["cost_ratio_pct_exact"],
                               "abs_diff": abs(kV["cost_ratio_pct_exact"] - ks["cost_ratio_pct_exact"])}
        print("%d V validation: this loop %.4f %%, saved run %.4f %%"
              % (year, kV["cost_ratio_pct_exact"], ks["cost_ratio_pct_exact"]), flush=True)
        for kind in ("fixed", "seasonal"):
            kV = mult_run(year, kind)
            res["V_validation_%s" % kind] = kV["cost_ratio_pct_exact"]
            print("%d V validation %s multipliers, LSTM forecasts: %.4f %%"
                  % (year, kind, kV["cost_ratio_pct_exact"]), flush=True)
    res["minutes"] = (time.time() - t0) / 60
    core.dump_json(res, os.path.join(OUT, "pf_%d.json" % year))
    return res


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    years = [int(a) for a in args] or list(range(2019, 2024))
    for y in years:
        run_year(y, validate=("--validate" in sys.argv))
