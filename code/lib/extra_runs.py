import datetime
import io
import json
import os
import sys
import time

import numpy as np

LIB = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(LIB)
TARGETS = os.path.join(CODE, "mpc_drl_targets")
for _p in (LIB, TARGETS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

H = 24
EVENING_PEAK_H = 19          # S7: the daily demand peak moved from 12:00 to 19:00 local
_W = {}                      # per-process state: cfg, b, TD


def _init(run_dir):
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    sys.dont_write_bytecode = True
    import targets_drl as TD
    cfg, b = TD._boot(run_dir)
    _W.update(run_dir=run_dir, cfg=cfg, b=b, TD=TD)


def _season(year, day):
    """0 = Dec-Feb, 1 = Mar-May, 2 = Jun-Aug, 3 = Sep-Nov (meteorological seasons)."""
    mo = (datetime.date(year, 1, 1) + datetime.timedelta(days=int(day))).month
    return (mo % 12) // 3


def _plant(task):
    """The TargetsYear for one task: the standard plant, a 48 h planner, or another demand."""
    TD, b, cfg = _W["TD"], _W["b"], _W["cfg"]
    y = int(task["year"])
    horizon = int(task.get("horizon", H))
    demand = task.get("demand", "base")
    slopes = task.get("slopes")

    class Plant(TD.TargetsYear):
        def __init__(self):
            super(Plant, self).__init__(b, cfg, y)
            if horizon != H or slopes is not None:
                import dayahead
                self.ctl = dayahead.new_controller(b, cfg, horizon=horizon, slopes=slopes)
                self.c0 = self.ctl.c.copy()
                k = np.arange(self.ctl.H) * b["M2"].NV
                self.i_bd, self.i_bc = k + b["M2"].BD, k + b["M2"].BC
            if demand != "base":
                n = len(self.df)
                L = self.df["P_load_W"].to_numpy(float)
                F = np.array(b["forecasts"](y)[:n], dtype=float)        # (n, 24, 3) W
                hour_t = (np.arange(n)[:, None] + np.arange(H)[None, :]) % H   # target hour
                if demand.startswith("scale"):                 # "scale0.8", "scale1.2"
                    s = float(demand[5:])
                    L2, F[:, :, 0] = L * s, F[:, :, 0] * s
                elif demand == "evening":
                    def d(hh):
                        return 2e6 * 0.3 * (np.sin(2 * np.pi * (hh - (EVENING_PEAK_H - 6)) / 24)
                                            - np.sin(2 * np.pi * (hh - 6) / 24))
                    L2 = np.clip(L + d(np.arange(n) % H), 0.5e6, 3.5e6)
                    F[:, :, 0] = np.clip(F[:, :, 0] + d(hour_t), 0.5e6, 3.5e6)
                else:
                    raise ValueError("unknown demand variant %r" % demand)
                self.df = self.df.copy()
                self.df["P_load_W"] = L2
                self._F = F / 1e6

        def step(self, a):
            if self.ctl.H == H:
                return super(Plant, self).step(a)
            # 48 h planner: hours 25-48 repeat the 00:00 forecast of hours 1-24 (no look-ahead
            # beyond what the 24 h forecaster issues); only the first 24 h are committed.
            import dayahead
            from controller import terminal_target
            orig, t0, me = dayahead.plan_day, self.t, self

            def plan_long(b_, ctl, soc, soh2, Fday, pbp, php, s_term):
                f = np.concatenate([me.F[t0, :H]] * (ctl.H // H), axis=0)
                s_long = terminal_target(t0, me.N, ctl.H, me.soh2_0, me.s_res)
                return orig(b_, ctl, soc, soh2, f, pbp, php, s_long)
            dayahead.plan_day = plan_long
            try:
                return super(Plant, self).step(a)
            finally:
                dayahead.plan_day = orig

    return Plant()


def _policy(task, pl):
    kind = task["policy"]
    if kind == "fixed":
        a = np.asarray(task["a"], float)
        return lambda o: a
    if kind == "seasonal":
        A = np.asarray(task["a"], float).reshape(4, 2)
        return lambda o: A[_season(pl.year, pl.t // H)]
    if kind == "fixed_w":
        return lambda o: np.zeros(2)
    if kind == "mpcdrl":
        import torch
        import agents as AG
        cfg, s = _W["cfg"], int(task["seed"])
        kw = {"init_log_std": float(getattr(cfg, "TARGETS_DRL_LOG_STD", -1.0)),
              "gamma": float(getattr(cfg, "TARGETS_DRL_GAMMA", 0.99))}
        torch.set_num_threads(1)
        ag = AG.make(str(getattr(cfg, "TARGETS_DRL_ALGO", "cpo")).lower(), _W["TD"].TargetsYear.OBS_DIM,
                     2, seed=s, zero_init=True, **kw)
        ag.load(torch.load(os.path.join(_W["run_dir"], "drl", "agent_mpcdrl_s%d.pt" % s),
                           weights_only=False))
        return lambda o: ag.act(o, greedy=True)[0]
    raise ValueError(kind)


def load_shape(P_load_W):
    """Peak demand (MW) and the hour of the mean daily peak, for the tables."""
    p = np.asarray(P_load_W, float) / 1e6
    n = len(p) // H * H
    return {"load_peak_MW": float(p.max()),
            "load_peak_hour": int(np.argmax(p[:n].reshape(-1, H).mean(0)))}


def run_task(task):
    """One year."""
    t0 = time.time()
    TD, b = _W["TD"], _W["b"]
    pl = _plant(task)
    if task["policy"] == "mpcdrl":
        pl.anchor = tuple(float(x) for x in getattr(_W["cfg"], "TARGETS_ANCHOR_W", (1.0, 1.0)))
    if task["policy"] == "fixed_w":
        pl.anchor = tuple(float(x) for x in task["w"])
    _, k = TD.run_year(pl, _policy(task, pl))
    if task.get("exact"):
        k, _net = TD.score(b, pl.capture(), k)
    k.update(load_shape(pl.env.P_load))
    k.update(task=task, horizon=int(pl.ctl.H), w_mean=[float(np.mean(pl.values[:, 0])),
                                                       float(np.mean(pl.values[:, 1]))],
             wall_minutes=(time.time() - t0) / 60.0)
    return k


def key_of(task):
    return json.dumps(task, sort_keys=True)


def _cache_path(cache_dir, task):
    import hashlib
    return os.path.join(cache_dir, hashlib.sha1(key_of(task).encode()).hexdigest()[:16] + ".json")


def run_all(run_dir, cache_dir, tasks, workers, log=print):
    """Run the tasks not yet cached; return {key_of(task): kpis} for all of them."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    os.makedirs(cache_dir, exist_ok=True)
    out, todo = {}, []
    for t in tasks:
        p = _cache_path(cache_dir, t)
        if os.path.exists(p):
            with io.open(p, encoding="utf-8") as fh:
                out[key_of(t)] = json.load(fh)
        else:
            todo.append(t)
    if todo:
        log("  %d run(s) to do, %d cached, %d workers" % (len(todo), len(tasks) - len(todo), workers))
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(run_dir,)) as ex:
            futs = {ex.submit(run_task, t): t for t in todo}
            for i, f in enumerate(as_completed(futs), 1):
                t = futs[f]
                k = f.result()
                import core
                core.dump_json(k, _cache_path(cache_dir, t))
                with io.open(_cache_path(cache_dir, t), encoding="utf-8") as fh:
                    out[key_of(t)] = json.load(fh)
                if i % max(1, len(todo) // 10) == 0 or i == len(todo):
                    log("  %d/%d done (%.1f min)" % (i, len(todo), (time.time() - t0) / 60))
    return out


def logger(path):
    try:                                    # the Windows console is cp1252 by default (Δ, κ)
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:                       # noqa: BLE001
        pass

    def log(msg):
        line = "%s  %s" % (time.strftime("%H:%M:%S"), msg)
        print(line, flush=True)
        with io.open(path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    return log
