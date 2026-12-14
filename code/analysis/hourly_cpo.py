# -*- coding: utf-8 -*-
"""Hourly sequential CPO baseline: one action (battery, hydrogen, reactive power) every hour from the
measured state and the latest forecast, instead of a 24 h schedule at 00:00.

The setting follows Case 1 as far as an hourly policy allows:
  - the same plant, forecasts, voltage shield and minimum loads (drl_env.Plant), and the rule that
    storage never charges while energy is imported;
  - the reward of Eq. (hourlyreward): the hour's net grid cost at the tariff plus the hydrogen drawn
    from the tank at E_HD, scaled by kappa = 0.1; the cost is 1 in an hour with a bus outside
    0.95-1.05 pu on the planning model;
  - a warm start by behaviour cloning of the MPC's applied hourly actions on 2013-2016, then CPO
    fine-tuning on 2005-2016 with gamma = 0.99 per day (0.99^(1/24) per hour);
  - checkpoints validated on chi_plan over 2017-2018 every 10 episodes; the clone (episode 0) is not
    a candidate, as for the Case 1 policies;
  - the selected policy scored on 2019-2023 on the nonlinear DistFlow model.

usage:  python -B hourly_cpo.py demos
        python -B hourly_cpo.py train SEED [--episodes N]
        python -B hourly_cpo.py report
writes runs/main/hourly/
"""
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CODE = os.path.dirname(HERE)
for _p in (CODE, os.path.join(CODE, "lib"), os.path.join(CODE, "core"), os.path.join(CODE, "mpc_drl_targets")):
    sys.path.insert(0, _p)
import targets_drl as TD                              # noqa: E402

RUN = os.path.join(os.path.dirname(HERE), "runs", "main")
OUT = os.path.join(RUN, "hourly")
DEMO_YEARS = [2013, 2014, 2015, 2016]
TRAIN = list(range(2005, 2017))
VAL = [2017, 2018]
TEST = list(range(2019, 2024))
KAPPA = 0.1
GAMMA = 0.99 ** (1.0 / 24.0)
EVERY = 10
EPISODES = 100
LOG_STD = -2.3
DELTA = 0.002

cfg, b = TD._boot(RUN)
import drl_env as E                                   # noqa: E402  (patched by the bootstrap)
import agents as AG                                   # noqa: E402
import core                                           # noqa: E402
import dayahead                                       # noqa: E402
import tariff4 as G4                                  # noqa: E402

E.PROD_DATA = b["forecast_dir"]
core.set_defaults(E.Plant.__init__, s_conv=float(cfg.S_CONV_MVA), horizon=24)
AG.COST_LIMIT = float(getattr(cfg, "DRL_COST_LIMIT", AG.COST_LIMIT))
M2 = b["M2"]
RI, RE = G4.rel_import(cfg), G4.rel_export(cfg)


class Hourly(E.Plant):
    """drl_env.Plant with the Case 1 reward and the no-charging-while-importing rule."""

    def project(self, a):
        pb, ph, q = super(Hourly, self).project(a)
        t = min(self.t, self.N - 1)
        pb, ph = dayahead.no_shed_charging(pb, ph, self.L[t], self.PV[t] + self.WD[t],
                                           self.el_min * self.P_EL)
        return pb, ph, q

    def step(self, a):
        t = self.t
        s0 = self.env.hfc.soh2
        obs, _, done, info = super(Hourly, self).step(a)
        grid = (RI[t % 24] * info["D"] - RE * info["C"]) * self.DT_H
        r = KAPPA * (-grid + M2.E_HD * (self.env.hfc.soh2 - s0))
        return obs, r, done, info

    def capture(self):
        cap = self.trace()
        for key in ("soh2", "P_def", "P_curt", "soc"):
            if key in self.env.log:
                cap[key] = np.asarray(self.env.log[key][:self.N], float).copy()
        return cap


def to_action(pl, pb, ph, q):
    a_h = ph / pl.P_FC if ph >= 0 else ph / pl.P_EL
    return np.clip([pb / pl.P_B, a_h, q / pl.s_conv], -0.995, 0.995)


def make_demos():
    """The MPC's applied hourly actions on the demo years, replayed through the hourly plant."""
    os.makedirs(OUT, exist_ok=True)
    for y in DEMO_YEARS:
        path = os.path.join(OUT, "demo_%d.npz" % y)
        if os.path.exists(path):
            continue
        t0 = time.time()
        mp = TD.TargetsYear(b, cfg, y)
        TD.run_year(mp, lambda o: np.zeros(2))
        cap = mp.capture()
        pb_mpc, ph_mpc = cap["act_b"] / 1e6, cap["act_h"] / 1e6
        q_mpc = cap["qh"]
        pl = Hourly(year=y)
        o = pl.reset()
        X, A, R, C = [], [], [], []
        for t in range(pl.N):
            a = to_action(pl, pb_mpc[t], ph_mpc[t], q_mpc[t])
            X.append(o)
            A.append(a)
            o, r, done, info = pl.step(a)
            R.append(r)
            C.append(info["cost"])
            if done:
                break
        k = pl.metrics(exact=False)
        print("demo %d: MPC chi_plan %.3f %%, replayed hourly %.3f %% (%.1f min)"
              % (y, mp.kpis()["cost_ratio_pct"], k["cost_ratio_pct"], (time.time() - t0) / 60), flush=True)
        np.savez_compressed(path, obs=np.asarray(X, np.float32), act=np.asarray(A, np.float32),
                            reward=np.asarray(R, np.float32), cost=np.asarray(C, np.float32),
                            mpc_pct=mp.kpis()["cost_ratio_pct"], replay_pct=k["cost_ratio_pct"])


def clone(agent, log, epochs=60):
    import torch
    X, Y, G, GC = [], [], [], []
    for y in DEMO_YEARS:
        d = np.load(os.path.join(OUT, "demo_%d.npz" % y))
        X.append(d["obs"])
        Y.append(d["act"])
        g, gc = np.zeros(len(d["reward"])), np.zeros(len(d["reward"]))
        run = runc = 0.0
        for i in range(len(g) - 1, -1, -1):
            run = d["reward"][i] + agent.gamma * run
            runc = d["cost"][i] + agent.gamma * runc
            g[i], gc[i] = run, runc
        G.append(g)
        GC.append(gc)
    X = torch.as_tensor(np.concatenate(X), dtype=torch.float32)
    Y = torch.as_tensor(np.concatenate(Y), dtype=torch.float32)
    tg = [torch.as_tensor(np.concatenate(z), dtype=torch.float32).unsqueeze(1) for z in (G, GC)]
    nets = [agent.v] + ([agent.vc] if getattr(agent, "vc", None) is not None else [])
    opt = torch.optim.Adam(agent.actor.mu.parameters(), lr=1e-3)
    optv = [torch.optim.Adam(n.parameters(), lr=1e-3) for n in nets]
    gen = torch.Generator().manual_seed(0)
    n = len(X)
    for ep in range(epochs):
        perm = torch.randperm(n, generator=gen)
        tot = 0.0
        for i in range(0, n, 256):
            j = perm[i:i + 256]
            loss = ((torch.tanh(agent.actor.mu(X[j])) - Y[j]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(j)
            for net, t_, o in zip(nets, tg, optv):
                lv = ((net(X[j]) - t_[j]) ** 2).mean()
                o.zero_grad()
                lv.backward()
                o.step()
        if ep % 10 == 0 or ep == epochs - 1:
            log("  BC epoch %3d  action MSE %.4f" % (ep, tot / n))
    with torch.no_grad():
        agent.actor.log_std.fill_(LOG_STD)
    agent._refresh()


def rollout(pl, agent):
    o, done, C, n = pl.reset(), False, 0.0, 0
    while not done:
        o, _, done, info = pl.step(agent.act(o, greedy=True)[0])
        C += info["cost"]
        n += 1
    return pl.metrics(exact=False), C / n


def train(seed, episodes):
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    out = os.path.join(OUT, "s%d" % seed)
    os.makedirs(out, exist_ok=True)

    def log(msg):
        print(msg, flush=True)

    plants = {}

    def plant(y):
        if y not in plants:
            plants[y] = Hourly(year=y)
        return plants[y]

    obs_dim = plant(VAL[0]).obs_dim
    agent = AG.make("cpo", obs_dim, E.ACT_DIM, seed=seed, delta=DELTA, gamma=GAMMA)
    clone(agent, log)

    def validate():
        ks = [rollout(plant(y), agent) for y in VAL]
        return float(np.mean([k[0]["cost_ratio_pct"] for k in ks])), float(np.mean([k[1] for k in ks]))

    t0 = time.time()
    vd, vc = validate()
    hist = [{"ep": 0, "val_score": vd, "val_share": vc, "phase": "MPC clone (hourly)"}]
    log("  ep   0  (hourly MPC clone)  val chi_plan %.3f %%  share %.4f  %.0f min" % (vd, vc, (time.time() - t0) / 60))
    best = {"score": np.inf, "state": agent.state(), "ep": 0}
    clone_state = agent.state()
    buf = AG.Rollout(8784, obs_dim, E.ACT_DIM)
    order = list(TRAIN)
    rng = np.random.default_rng(seed)
    for ep in range(1, episodes + 1):
        if (ep - 1) % len(order) == 0:
            rng.shuffle(order)
        pl = plant(order[(ep - 1) % len(order)])
        o, done, R, C = pl.reset(), False, 0.0, 0.0
        while not done:
            a, lp, v, vcv = agent.act(o)
            o2, r, done, info = pl.step(a)
            buf.push(o, a, lp, r, info["cost"], v, vcv, done)
            R += r
            C += info["cost"]
            o = o2
        agent.update(buf)
        h = {"ep": ep, "year": pl.year, "train_return": R, "train_cost": C / pl.N,
             "mult": float(getattr(agent, "mult", 0.0))}
        if ep % EVERY == 0 or ep == episodes:
            vd, vc = validate()
            h["val_score"], h["val_share"] = vd, vc
            if vd < best["score"]:
                best = {"score": vd, "state": agent.state(), "ep": ep}
            log("  ep %3d  train %d  return %.1f  |  val chi_plan %.3f %%  share %.4f  (best %.3f @ ep %d)  %.0f min"
                % (ep, pl.year, R, vd, vc, best["score"], best["ep"], (time.time() - t0) / 60))
        hist.append(h)
    torch.save(best["state"], os.path.join(out, "agent.pt"))
    core.dump_json(hist, os.path.join(out, "history.json"))

    import stats_case2 as S
    res = {}
    for tag, st in (("cpo", best["state"]), ("clone", clone_state)):
        agent.load(st)
        days = []
        for y in TEST:
            pl = Hourly(year=y)
            k, share = rollout(pl, agent)
            cap = pl.capture()
            k, net = TD.score(b, cap, k)
            d = S.daily(net["P_slack"], cap["soh2"], S.E_HD)
            days.append(d)
            res.setdefault(tag, {})[str(y)] = {kk: k[kk] for kk in ("cost_ratio_pct", "cost_ratio_pct_exact",
                                                                    "kappa_exact_pct", "violating_hours")}
            log("TEST %s %d s%d: chi %.3f %% (MPC %.3f %%), kappa %.2f %%"
                % (tag, y, seed, k["cost_ratio_pct_exact"], S.kpi(y)["cost_ratio_pct_exact"], k["kappa_exact_pct"]))
        np.save(os.path.join(out, "days_%s.npy" % tag), np.concatenate(days))
    res["best_ep"] = best["ep"]
    res["minutes"] = (time.time() - t0) / 60
    core.dump_json(res, os.path.join(out, "result.json"))


def retest(seed):
    """Re-score the saved policies of one seed and keep every annual indicator (result_full.json).
    The clone is rebuilt with the same seed; chi must match result.json."""
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    out = os.path.join(OUT, "s%d" % seed)
    old = json.load(io.open(os.path.join(out, "result.json"), encoding="utf-8"))
    agent = AG.make("cpo", Hourly(year=VAL[0]).obs_dim, E.ACT_DIM, seed=seed, delta=DELTA, gamma=GAMMA)
    clone(agent, lambda m: None)
    states = {"clone": agent.state(), "cpo": torch.load(os.path.join(out, "agent.pt"))}
    res = {}
    for tag in ("cpo", "clone"):
        agent.load(states[tag])
        for y in TEST:
            pl = Hourly(year=y)
            k, _ = rollout(pl, agent)
            k, net = TD.score(b, pl.capture(), k)
            ref = old[tag][str(y)]["cost_ratio_pct_exact"]
            assert abs(k["cost_ratio_pct_exact"] - ref) < 1e-3, (tag, y, k["cost_ratio_pct_exact"], ref)
            res.setdefault(tag, {})[str(y)] = {kk: v for kk, v in k.items() if isinstance(v, (int, float))}
        print("retest s%d %s ok" % (seed, tag), flush=True)
    core.dump_json(res, os.path.join(out, "result_full.json"))


def report():
    import stats_case2 as S
    mpc = {y: S.kpi(y)["cost_ratio_pct_exact"] for y in TEST}
    grid = float(np.mean([S.kpi(y)["grid_only_cost_k_exact"] for y in TEST]))
    pp = 365.0 / (grid / 100.0)
    base = S.series_mpc()
    rows = {}
    for tag in ("clone", "cpo"):
        seeds = sorted(int(d[1:]) for d in os.listdir(OUT) if d.startswith("s")
                       and os.path.exists(os.path.join(OUT, d, "result.json")))
        if not seeds:
            continue
        rs = [json.load(io.open(os.path.join(OUT, "s%d" % s, "result.json"), encoding="utf-8")) for s in seeds]
        per = [np.mean([r[tag][str(y)]["cost_ratio_pct_exact"] for y in TEST]) for r in rs]
        dd = np.mean([np.load(os.path.join(OUT, "s%d" % s, "days_%s.npy" % tag)) for s in seeds], axis=0) - base
        rows[tag] = {"seeds": seeds, "chi_mean": float(np.mean(per)), "chi_std": float(np.std(per)),
                     "delta_pp": float(np.mean(per) - np.mean(list(mpc.values()))),
                     "ci7": [float(x * pp) for x in S.ci_block(dd, 7)],
                     "kappa_min": float(min(r[tag][str(y)]["kappa_exact_pct"] for r in rs for y in TEST)),
                     "best_ep": [r["best_ep"] for r in rs]}
    core.dump_json(rows, os.path.join(OUT, "hourly_report.json"))
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "demos":
        make_demos()
    elif cmd == "train":
        n = int(sys.argv[sys.argv.index("--episodes") + 1]) if "--episodes" in sys.argv else EPISODES
        train(int(sys.argv[2]), n)
    elif cmd == "retest":
        retest(int(sys.argv[2]))
    elif cmd == "report":
        report()
