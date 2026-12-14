import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "lib"))
import core       # noqa: E402
import dayahead   # noqa: E402

TRAIN_YEARS = list(range(2005, 2017))
VAL_YEARS = [2017, 2018]
H = 24
W_RANGE = 3.0                       # w = W_RANGE ** a, a in [-1, 1]
REWARD_SCALE = 0.1                  # MWh -> reward units (advantages are normalised anyway)
VIOL_LO, VIOL_HI = 0.95, 1.05
SEL_KEY = "cost_ratio_pct"


def _boot(res_dir):
    cfg = core.load_config(os.path.join(res_dir, "config_used.py"))
    b = core.bootstrap(cfg, res_dir)
    b["cfg"] = cfg
    return cfg, b


class TargetsYear(object):
    """dayahead.run_mpc_year, one day per step, with the MPC's storage values set per day."""

    OBS_DIM = 17

    def __init__(self, b, cfg, year, hours=None):
        self.b, self.cfg, self.year, self.hours = b, cfg, year, hours
        M2 = b["M2"]
        self.s_conv, self.s_res, self.soh2_0 = float(cfg.S_CONV_MVA), float(getattr(cfg, "S_RES", 0.3)), 0.5
        self.fc_min = self.el_min = 0.15
        self.no_shed = bool(getattr(cfg, "RT_NO_SHED_CHARGING", True))
        self.df = b["W"].profile_frame(year)
        if hours:
            self.df = self.df.iloc[:int(hours)].reset_index(drop=True)
        self.ctl = dayahead.new_controller(b, cfg)
        self.c0 = self.ctl.c.copy()
        nv = M2.NV
        k = np.arange(self.ctl.H) * nv
        self.i_bd, self.i_bc = k + M2.BD, k + M2.BC
        self.eps = float(self.ctl.par["eps"]) * M2.DT_H
        self.lam_b = float(self.ctl.par["lam_b"])
        self.b_unit = M2.E_B * M2.A_B                              # battery value per MW-hour
        self.E_HD = M2.E_HD
        self.P_scale = max(float(cfg.PV_MWP) + float(cfg.WIND_MW), 1.0)
        self._F = None
        self.anchor = (1.0, 1.0)

    def set_values(self, a):
        """a in [-1, 1]^2 -> the MPC's cost vector for the coming day."""
        a = np.clip(np.asarray(a, float).ravel(), -1.0, 1.0)
        w_h = self.anchor[0] * W_RANGE ** a[0]
        w_b = self.anchor[1] * W_RANGE ** a[1]
        c = self.c0.copy()
        c[self.ctl.iz] = self.c0[self.ctl.iz] * w_h
        lb = self.lam_b * w_b
        c[self.i_bd] = lb * self.b_unit + self.eps
        c[self.i_bc] = -lb * self.b_unit + self.eps
        if w_h == 1.0 and w_b == 1.0:
            c = self.c0.copy()                                   # bit-for-bit the plain MPC
        self.ctl.c = c
        return w_h, w_b

    def reset(self):
        b, cfg = self.b, self.cfg
        m, M2, S3, IND = b["m"], b["M2"], b["S3"], b["IND"]
        from dispatch import Dispatch
        bess = S3.set_bess(b["c_rated"], float(cfg.BESS_P_MW) * 1e6)
        env = m.THESSEnv(self.df, 3600.0, m.Feeder(m.CAPACITORS_MVAR), bess_p=bess,
                         hfc_p=m.HFCParams(), soh2_0=self.soh2_0)
        env.reset()
        env.sc = IND.NoSC()
        self.env = env
        self.N = env.N
        if self._F is None:
            self._F = b["forecasts"](self.year)[:self.N] / 1e6     # (N, 24, 3) MW
        self.F = self._F
        self.L_true, self.R_true = env.P_load / 1e6, env.P_res / 1e6
        self.ctl.c = self.c0.copy()
        self.dsp = Dispatch(s_res=self.s_res, fc_min=self.fc_min, el_min=self.el_min, min_run_h=2)
        self.pb_prev = self.ph_prev = 0.0
        self.q_log = np.zeros(self.N)
        self.sched = np.zeros((self.N, 3))
        self.values = np.ones((int(np.ceil(self.N / float(H))), 2))
        self.t, self.fails, self.reopened, self.solves = 0, 0, 0, 0
        return self.obs()

    def obs(self):
        t = min(self.t, self.N - 1)
        env = self.env
        doy = t // H + 1                                           # the year starts on 1 January
        ang = 2.0 * np.pi * (float(doy) - 1.0) / 365.25
        Fd = self.F[t, :H]
        L, R = Fd[:, 0], Fd[:, 1] + Fd[:, 2]
        sc = self.P_scale

        def past(n):
            a = max(0, t - n)
            if t <= a:
                return 0.0, 0.0
            net = self.R_true[a:t] - self.L_true[a:t]
            return float(np.clip(net, 0, None).mean()) / sc, float(np.clip(-net, 0, None).mean()) / sc

        s7, d7 = past(24 * 7)
        s30, d30 = past(24 * 30)
        return np.array([
            (env.bess.soc - 0.55) / 0.35,
            (env.hfc.soh2 - 0.5) / 0.25,
            (env.hfc.soh2 - self.s_res) / 0.25,
            np.sin(ang), np.cos(ang),
            L.mean() / sc, Fd[:, 1].mean() / sc, Fd[:, 2].mean() / sc,
            np.clip(L - R, 0, None).mean() / sc, np.clip(R - L, 0, None).mean() / sc,
            s7, d7, s30, d30,
            1.0 - t / float(self.N),
            self.pb_prev / 1.0, self.ph_prev / 1.0,
        ], np.float32)

    def step(self, a):
        """One day: the MPC plans with this day's values, then the real-time layer runs 24 h."""
        b, cfg = self.b, self.cfg
        M2, S3 = b["M2"], b["S3"]
        from controller import terminal_target
        env, N, t0 = self.env, self.N, self.t
        w_h, w_b = self.set_values(a)
        self.values[t0 // H] = (w_h, w_b)
        s_term = terminal_target(t0, N, H, self.soh2_0, self.s_res)
        plan = dayahead.plan_day(b, self.ctl, env.bess.soc, env.hfc.soh2, self.F[t0, :H],
                                 self.pb_prev, self.ph_prev, s_term)
        self.solves += 1
        if plan is None:
            self.fails += 1
        Fday = self.F[t0, :H]
        s_h0 = env.hfc.soh2
        t_end = min(t0 + H, N)
        for t in range(t0, t_end):
            k = t - t0
            if plan is None:
                pb = ph = qh = 0.0
            else:
                pb, ph = plan[0][k], plan[1][k]
                qh = float(np.clip(plan[2][k], -self.s_conv, self.s_conv))
            self.sched[t] = (pb, ph, qh)
            e = (self.L_true[t] - self.R_true[t]) - (Fday[k, 0] - Fday[k, 1] - Fday[k, 2])
            band = S3.VBand(self.L_true[t], env.P_pv[t] / 1e6, env.P_wind[t] / 1e6, qh,
                            self.s_conv, p_min_fc=self.fc_min * M2.P_FC,
                            p_min_el=self.el_min * M2.P_EL)
            pb, ph = self.dsp(env, pb, ph, e, band)
            if self.no_shed:
                pb, ph = dayahead.no_shed_charging(pb, ph, self.L_true[t], self.R_true[t],
                                                   self.el_min * M2.P_EL)
            self.reopened += band.reopened
            self.pb_prev, self.ph_prev = pb, ph
            room = max(0.0, self.s_conv ** 2 - ph ** 2) ** 0.5 if self.s_conv else 0.0
            self.q_log[t] = float(np.clip(band.q, -room, room)) if self.s_conv else 0.0
            env.step(t, pb * 1e6, 0.0, ph * 1e6)
        self.t = t_end
        sl = slice(t0, t_end)
        def_mwh = float(env.log["P_def"][sl].sum()) / 1e6
        dh2 = (env.hfc.soh2 - s_h0) * self.E_HD
        import tariff4 as G4
        if G4.enabled(cfg):
            r0, _ = G4.day_reward(cfg, env, sl, dh2)
            r = REWARD_SCALE * r0
        else:
            r = REWARD_SCALE * (-def_mwh + dh2)
        cost = self._day_violation(sl)
        done = self.t >= N
        return self.obs(), r, done, {"cost": cost, "deficit_MWh": def_mwh, "dH2_MWh": dh2}

    def _day_violation(self, sl):
        """Share of the day's hours with any monitored bus outside 0.95-1.05 pu (voltage_study_q)."""
        M2, env = self.b["M2"], self.env
        f = env.feeder
        n = sl.stop - sl.start
        q = np.zeros((n, 33))
        q[:, M2.I_H] = self.q_log[sl] * M2.PU
        v2 = f.v_squared(env.injections(sl), env.load_scale[sl]) + 2.0 * (q @ f.X)
        v = np.sqrt(np.clip(v2, 0, None))[:, 1:]
        ok = np.all((v >= VIOL_LO) & (v <= VIOL_HI), axis=1)
        return float(1.0 - ok.mean())

    def capture(self):
        env, L, n = self.env, self.env.log, self.N
        cap = dict(P_load=env.P_load.copy(), P_res=env.P_res.copy(), P_pv=env.P_pv.copy(),
                   P_wind=env.P_wind.copy(), load_scale=env.load_scale.copy(),
                   cmd_b=L["cmd_b"][:n].copy(), cmd_h=L["cmd_h"][:n].copy(),
                   act_b=L["act_b"][:n].copy(), act_h=L["act_h"][:n].copy(),
                   qh=self.q_log.copy(), schedule=self.sched.copy())
        for key in ("soc", "soh2", "P_def", "P_curt"):
            if key in L:
                cap[key] = np.asarray(L[key][:n], float).copy()
        return cap

    def kpis(self):
        b = self.b
        M2, IND = b["M2"], b["IND"]
        volt = M2.voltage_study_q(self.env, self.q_log if self.s_conv else None)
        k = IND.five(self.env, volt, self.soh2_0)
        k.update(year=self.year, mode="day_ahead", horizon=H, hours=self.N,
                 infeasible=self.fails, day_solves=self.solves, q_reopened=self.reopened)
        return IND.clean(k)


def score(b, cap, k):
    """Exact DistFlow scoring, as stage_mpc does for the MPC rows."""
    NP = b["NP"]
    ex = NP.solve_distflow(cap)
    lin = NP.solve_network(cap)
    v = ex["v"]
    vm = v[:, 1:]
    over = (vm > VIOL_HI).any(1)
    under = (vm < VIOL_LO).any(1)
    bad = over | under
    net = dict(v_exact=v.astype(np.float32), v_linear=lin["v"].astype(np.float32),
               P_br=ex["P_br"].astype(np.float32), Q_br=ex["Q_br"].astype(np.float32),
               loss_p=ex["loss_p"].astype(np.float32), P_slack=ex["P_slack"].astype(np.float32),
               Q_slack=ex["Q_slack"].astype(np.float32))
    k.update(kappa_exact_pct=100.0 * (1.0 - bad.mean()),
             kappa_linear_pct=100.0 * float(np.mean(np.all(
                 (lin["v"][:, 1:] >= VIOL_LO) & (lin["v"][:, 1:] <= VIOL_HI), axis=1))),
             violating_hours=int(bad.sum()), over_hours=int(over.sum()),
             under_hours=int(under.sum()),
             v_min_exact=float(vm.min()), v_max_exact=float(vm.max()),
             loss_MWh=float(ex["loss_p"].sum()))
    import tariff4 as G4
    cfg = b.get("cfg")
    if cfg is not None and G4.enabled(cfg):
        k.update(G4.econ_exact(cfg, ex, cap, b["M2"]))
    return k, net


def run_year(pl, policy):
    """One full year with policy(obs) -> action; returns (sum of rewards, kpis)."""
    o, done, R = pl.reset(), False, 0.0
    while not done:
        o, r, done, _ = pl.step(policy(o))
        R += r
    return R, pl.kpis()


def stage_train(res_dir, algo, seed, episodes=None, hours=None, check=False):
    import torch
    cfg, b = _boot(res_dir)
    import agents as AG
    AG.COST_LIMIT = float(getattr(cfg, "DRL_COST_LIMIT", AG.COST_LIMIT))
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    out = os.path.join(res_dir, "drl")
    os.makedirs(os.path.join(out, "traces"), exist_ok=True)
    os.makedirs(os.path.join(res_dir, "values"), exist_ok=True)

    def log(msg):
        print(msg, flush=True)

    plants = {}
    anchor = tuple(float(x) for x in getattr(cfg, "TARGETS_ANCHOR_W", (1.0, 1.0)))
    log("anchor (agent's zero action): w_H = %.4f, w_B = %.4f" % anchor)

    def plant(y):
        if y not in plants:
            plants[y] = TargetsYear(b, cfg, y, hours=hours)
            plants[y].anchor = anchor
        return plants[y]

    obs_dim, act_dim = TargetsYear.OBS_DIM, 2
    kw = {"init_log_std": float(getattr(cfg, "TARGETS_DRL_LOG_STD", -1.0))}
    if algo == "cpo" and hasattr(cfg, "TARGETS_DRL_DELTA"):
        kw["delta"] = float(cfg.TARGETS_DRL_DELTA)
    if algo != "cpo" and hasattr(cfg, "TARGETS_DRL_LR"):
        kw["lr"] = float(cfg.TARGETS_DRL_LR)
    kw["gamma"] = float(getattr(cfg, "TARGETS_DRL_GAMMA", 0.99))
    agent = AG.make(algo, obs_dim, act_dim, seed=seed, zero_init=True, **kw)

    def greedy(o):
        return agent.act(o, greedy=True)[0]

    def validate():
        """Validation cost ratio and share of hours outside the band (planning model), 2017-2018."""
        ds, cs = [], []
        for y in VAL_YEARS:
            pl = plant(y)
            o, done, C, nd = pl.reset(), False, 0.0, 0
            while not done:
                o, _, done, info = pl.step(greedy(o))
                C += info["cost"]
                nd += 1
            ds.append(pl.kpis()[SEL_KEY])
            cs.append(C / nd)
        return float(np.mean(ds)), float(np.mean(cs))

    # "constrained": keep the cheapest checkpoint whose validation share is within the cost limit
    # (if none is, the one with the lowest share); "cost": the cheapest checkpoint (default)
    select = str(getattr(cfg, "TARGETS_SELECT", "cost"))
    d_lim = float(AG.COST_LIMIT)

    def better(vd, vc, best):
        if select != "constrained":
            return vd < best["score"]
        ok, ok_b = vc <= d_lim, best["share"] <= d_lim
        if ok != ok_b:
            return ok
        return vd < best["score"] if ok else vc < best["share"]

    t0 = time.time()
    vd, vc = validate()
    best = {"score": vd, "share": vc, "state": agent.state(), "ep": 0}
    hist = [{"ep": 0, "val_score": vd, "val_share": vc, "phase": "MPC (zero action: anchor values)"}]
    log("  selection: %s (cost limit %.4f)" % (select, d_lim))
    log("  ep   0  (MPC at the anchor values, zero action)  val cost ratio %.3f %%  share %.4f" % (vd, vc))

    n_ep = int(episodes or getattr(cfg, "TARGETS_DRL_EPISODES", 60))
    every = int(getattr(cfg, "DRL_EVAL_EVERY", 5))
    buf = AG.Rollout(400, obs_dim, act_dim)
    order = list(TRAIN_YEARS)
    rng = np.random.default_rng(seed)
    for ep in range(1, n_ep + 1):
        if (ep - 1) % len(order) == 0:
            rng.shuffle(order)
        pl = plant(order[(ep - 1) % len(order)])
        o, done, R, C, W = pl.reset(), False, 0.0, 0.0, []
        while not done:
            a, lp, v, vc = agent.act(o)
            o2, r, done, info = pl.step(a)
            buf.push(o, a, lp, r, info["cost"], v, vc, done)
            R += r
            C += info["cost"]
            W.append(a)
            o = o2
        agent.update(buf)
        W = np.asarray(W)
        h = {"ep": ep, "year": pl.year, "train_return": R, "train_cost": C,
             "mult": float(getattr(agent, "mult", 0.0)),
             "train_score": pl.kpis()[SEL_KEY],
             "w_H_mean": float(np.mean(W_RANGE ** W[:, 0])),
             "w_B_mean": float(np.mean(W_RANGE ** W[:, 1]))}
        if ep % every == 0 or ep == n_ep:
            vd, vc = validate()
            h["val_score"], h["val_share"] = vd, vc
            if better(vd, vc, best):
                best = {"score": vd, "share": vc, "state": agent.state(), "ep": ep}
            log("  ep %3d  train %d  cost ratio %.3f %%  w_H %.2f  w_B %.2f  |  val cost ratio %.3f %%"
                "  share %.4f  (best %.3f @ ep %d)  %.0f min"
                % (ep, pl.year, h["train_score"], h["w_H_mean"], h["w_B_mean"], vd, vc,
                   best["score"], best["ep"], (time.time() - t0) / 60))
        hist.append(h)
    agent.load(best["state"])
    torch.save(best["state"], os.path.join(out, "agent_mpcdrl_s%d.pt" % seed))
    core.dump_json(hist, os.path.join(out, "history_mpcdrl_train_s%d.json" % seed))
    log("training done: best validation %.3f %% at episode %d (episode 0 = plain MPC %.3f %%)"
        % (best["score"], best["ep"], hist[0]["val_score"]))

    # held-out years: the trained agent, and the plain MPC through the same code as a check
    main_mpc = os.path.join(res_dir, "mpc")
    for y in cfg.DRL_TEST_YEARS:
        pl = TargetsYear(b, cfg, y, hours=hours)
        pl.anchor = anchor
        res = {}
        for tag, pol in (("mpccheck", lambda o: np.zeros(2)), ("mpcdrl", greedy)):
            if tag == "mpccheck" and not check:
                continue
            _, k = run_year(pl, pol)
            cap = pl.capture()
            k, net = score(b, cap, k)
            k.update(algo=tag, test_year=y, seed=seed, best_episode=best["ep"],
                     val_score_pct=best["score"], episodes=n_ep, base_algo=algo,
                     minutes=(time.time() - t0) / 60, plant=core.plant_summary(b))
            if tag == "mpcdrl":
                np.savez_compressed(os.path.join(out, "traces", "mpcdrl_%d_s%d.npz" % (y, seed)), **cap)
                np.savez_compressed(os.path.join(out, "network_mpcdrl_%d_s%d.npz" % (y, seed)), **net)
                core.dump_json(k, os.path.join(out, "result_mpcdrl_%d_s%d.json" % (y, seed)))
                np.savez_compressed(os.path.join(res_dir, "values", "values_%d_s%d.npz" % (y, seed)),
                                    w=pl.values, soh2=cap["soh2"], soc=cap["soc"])
            else:
                core.dump_json(k, os.path.join(res_dir, "values", "mpccheck_%d.json" % y))
            res[tag] = k
        ref = os.path.join(main_mpc, "kpi_%d.json" % y)
        ref_d = core.read_json(ref).get(SEL_KEY, float("nan")) if os.path.exists(ref) else float("nan")
        chk = res.get("mpccheck", {}).get(SEL_KEY, float("nan"))
        log("TEST %d s%d: anchored MPC (zero action) %.3f %% (plain MPC, main run %.3f %%) -> MPC-CPO %.3f %%, "
            "compliance %.2f %%" % (y, seed, chk, ref_d, res["mpcdrl"][SEL_KEY],
                                    res["mpcdrl"]["kappa_exact_pct"]))
    log("done in %.0f min" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    a = sys.argv
    ep = int(a[a.index("--episodes") + 1]) if "--episodes" in a else None
    hrs = int(a[a.index("--hours") + 1]) if "--hours" in a else None
    if a[1] == "train":
        stage_train(a[2], a[3], int(a[4]), episodes=ep, hours=hrs, check="--check" in a)
    else:
        raise SystemExit(__doc__)
