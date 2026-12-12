"""Training and evaluation loop for the direct-scheduling agents."""
import os
import time

import numpy as np
import torch


import agents as AG
import drl_env as E

YEARS = E.YEARS
EPISODES = {"on": 250, "off": 40}
EVAL_EVERY = {"on": 10, "off": 2}


TRAIN_YEARS = tuple(range(2005, 2017))
VAL_YEARS = (2017, 2018)


def split(test):
    """The forecaster's own split, so the agents and the forecaster see the same years."""
    assert test not in TRAIN_YEARS and test not in VAL_YEARS, (
        "test year %s is inside the training or validation span" % test)
    return list(TRAIN_YEARS), list(VAL_YEARS)


def tag(shield, obs_forecast, voltage_cost, residual=False):
    """Short run name for a switch combination; the default setting is called base."""
    base = "base" if (shield and obs_forecast and voltage_cost) else "".join(
        ("S" if shield else "s", "F" if obs_forecast else "f",
         "V" if voltage_cost else "v"))
    return ("R" + base) if residual else base


def plant(year, **kw):
    return E.Plant(year=year, **kw)


def greedy_score(agent, pl, exact=True):
    return E.rollout(pl, lambda o: agent.act(o, greedy=True)[0], exact=exact)


def run(algo, test, seed, shield=True, obs_forecast=True, voltage_cost=True,
        episodes=None, quiet=False, residual=False, res_scale=1.0, **hyper):
    torch.set_num_threads(1)
    np.random.seed(seed)
    t0 = time.time()
    family = "on" if algo in AG.ON_POLICY else "off"
    episodes = episodes or EPISODES[family]
    every = EVAL_EVERY[family]
    tr_years, val_years = split(test)
    kw = dict(shield=shield, obs_forecast=obs_forecast, voltage_cost=voltage_cost,
              residual=residual, res_scale=res_scale)

    tr = [plant(y, **kw) for y in tr_years]
    pvs = [plant(y, **kw) for y in val_years]
    pt = plant(test, **kw)
    obs_dim = tr[0].obs_dim
    agent = AG.make(algo, obs_dim, E.ACT_DIM, seed=seed,
                    **dict(hyper, zero_init=bool(residual)))
    buf = AG.Rollout(max(p.N for p in tr), obs_dim, E.ACT_DIM) if family == "on" else None

    best = {"score": np.inf, "state": agent.state(), "ep": 0}
    hist = []
    steps = 0
    for ep in range(1, episodes + 1):
        pl = tr[ep % len(tr)]
        o = pl.reset()
        R = C = 0.0
        for _ in range(pl.N):
            a, lp, v, vc = agent.act(o)
            o2, r, done, info = pl.step(a)
            if family == "on":
                buf.push(o, a, lp, r, info["cost"], v, vc, done)
            else:
                agent.observe(o, a, r, o2, done, cost=info["cost"])
            R += r
            steps += 1
            C += info["cost"]
            o = o2
            if done:
                break
        if family == "on":
            agent.update(buf)
        hist.append({"ep": ep, "year": pl.year, "train_return": R,
                     "train_cost": C / pl.N,
                     "mult": getattr(agent, "mult", 0.0)})
        if ep % every == 0 or ep == episodes:
            ks = [greedy_score(agent, p, exact=False) for p in pvs]
            k = {"return": float(np.mean([x["return"] for x in ks])),
                 "D_L_corrected_pct": float(np.mean([x["D_L_corrected_pct"] for x in ks]))}
            hist[-1]["val_return"] = k["return"]
            hist[-1]["val_deficit"] = k["D_L_corrected_pct"]
            if k["D_L_corrected_pct"] < best["score"]:
                best = {"score": k["D_L_corrected_pct"], "state": agent.state(), "ep": ep}
            if not quiet:
                print("    ep %3d  train %+10.1f  val %+10.1f  val deficit %7.3f %%  lam %.3f"
                      % (ep, R, k["return"], k["D_L_corrected_pct"],
                         getattr(agent, "mult", 0.0)), flush=True)

    agent.load(best["state"])
    out = greedy_score(agent, pt, exact=True)
    _trace_dir = os.environ.pop("DRL_TRACE_DIR", None)
    try:
        vals = [greedy_score(agent, p, exact=True) for p in pvs]
    finally:
        if _trace_dir is not None:
            os.environ["DRL_TRACE_DIR"] = _trace_dir
    val = {"D_L_corrected_pct": float(np.mean([v["D_L_corrected_pct"] for v in vals]))}
    out.update(algo=algo, test_year=test, seed=seed,
               tag=tag(shield, obs_forecast, voltage_cost, residual),
               train_years=tr_years, val_year=val_years, residual=bool(residual),
               episodes=episodes,
               env_steps=steps, family=family,
               best_episode=best["ep"], val_deficit_pct=val["D_L_corrected_pct"],
               multiplier=getattr(agent, "mult", 0.0),
               minutes=(time.time() - t0) / 60.0)
    return out, hist
