# -*- coding: utf-8 -*-
"""MPC-CPO's training loop with FP-PPO and FOCOPS in place of CPO.

Same MPC, seeds 0-4, 60 episodes and checkpoint selection (chi_plan on 2017-2018, every 5 episodes)
for every algorithm; each uses its library defaults. CPO is read from runs/main, FP-PPO and FOCOPS
from runs/mpc_fpppo and runs/mpc_focops (configs/mpc_fpppo.py, configs/mpc_focops.py).
Writes runs/main/analysis/algos.md.
"""
import io
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths     # noqa: E402

CODE = paths.CODE
RUN = paths.MAIN
YEARS = [2019, 2020, 2021, 2022, 2023]
SEEDS = [0, 1, 2, 3, 4]

sys.path.insert(0, os.path.join(CODE, "lib"))
sys.path.insert(0, CODE)
os.chdir(CODE)
import core      # noqa: E402
import daily     # noqa: E402

cfg = core.load_config(os.path.join(RUN, "config_used.py"))
B = core.bootstrap(cfg, RUN)
E_HD = float(B["M2"].E_HD)


def js(p):
    return json.load(io.open(p, encoding="utf-8"))


def chi(run, y, s=None):
    if s is None:
        return js(os.path.join(run, "mpc", "kpi_%d.json" % y))["cost_ratio_pct_exact"]
    return js(os.path.join(run, "drl", "result_mpcdrl_%d_s%d.json" % (y, s)))["cost_ratio_pct_exact"]


def series(run, s=None):
    out = []
    for y in YEARS:
        if s is None:
            net = np.load(os.path.join(run, "mpc", "network_%d.npz" % y))
            tr = np.load(os.path.join(run, "mpc", "trace_%d.npz" % y))
        else:
            tag = "mpcdrl_%d_s%d" % (y, s)
            net = np.load(os.path.join(run, "drl", "network_%s.npz" % tag))
            tr = np.load(os.path.join(run, "drl", "traces", "%s.npz" % tag))
        out.append(daily.daily_corr_k(cfg, net["P_slack"], tr["soh2"], E_HD))
    return np.concatenate(out)


def boot_ci(d, block=7, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(d)
    starts = np.arange(n - block + 1)
    nb = int(np.ceil(n / block))
    m = np.empty(n_boot)
    for b in range(n_boot):
        idx = (rng.choice(starts, nb)[:, None] + np.arange(block)).ravel()[:n]
        m[b] = d[idx].mean()
    return np.percentile(m, [2.5, 97.5])


def sign_p(w, n):
    k = min(w, n - w)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


g = float(np.mean([js(os.path.join(RUN, "mpc", "kpi_%d.json" % y))["grid_only_cost_k_exact"] for y in YEARS]))
PP = 365.0 / (g / 100.0)
mpc_d = series(RUN)
mpc_c = {y: chi(RUN, y) for y in YEARS}
mpc_mean = float(np.mean(list(mpc_c.values())))


def summary(run, label):
    rows = {}
    for s in SEEDS:
        r0 = js(os.path.join(run, "drl", "result_mpcdrl_2019_s%d.json" % s))
        c = {y: chi(run, y, s) for y in YEARS}
        rows[s] = {"chi": c, "mean": float(np.mean(list(c.values()))), "val": r0["val_score_pct"],
                   "ep": r0["best_episode"], "episodes": r0["episodes"], "minutes": r0["minutes"]}
    sel = min(SEEDS, key=lambda s: rows[s]["val"])
    dd = {s: series(run, s) - mpc_d for s in SEEDS}
    mean_d = np.mean([dd[s] for s in SEEDS], 0)
    lo, hi = boot_ci(mean_d)
    lo_s, hi_s = boot_ci(dd[sel])
    diffs = [rows[s]["chi"][y] - mpc_c[y] for s in SEEDS for y in YEARS]
    better = sum(d < -1e-4 for d in diffs)
    dearer = sum(d > 1e-4 for d in diffs)
    return {"label": label, "rows": rows, "sel": sel,
            "mean": float(np.mean([rows[s]["mean"] for s in SEEDS])),
            "std": float(np.std([rows[s]["mean"] for s in SEEDS], ddof=1)),
            "d_mean": float(mean_d.mean() * PP), "ci_mean": [lo * PP, hi * PP],
            "d_sel": float(dd[sel].mean() * PP), "ci_sel": [lo_s * PP, hi_s * PP],
            "sel_years_cheaper": sum(rows[sel]["chi"][y] < mpc_c[y] for y in YEARS),
            "days_sel": (int((dd[sel] < -1e-6).sum()), int((np.abs(dd[sel]) <= 1e-6).sum()), int((dd[sel] > 1e-6).sum())),
            "better": better, "dearer": dearer, "equal": len(diffs) - better - dearer,
            "sign_p": sign_p(better, better + dearer) if better + dearer else 1.0}


RUNS = [("CPO", RUN), ("FP-PPO", paths.run("mpc_fpppo")), ("FOCOPS", paths.run("mpc_focops"))]
R = [summary(r, n) for n, r in RUNS]
names = [x["label"] for x in R]

L = ["# MPC-CPO loop with another CDRL algorithm", "",
     "Same MPC, seeds (0-4), 60 episodes and checkpoint selection (chi_plan on 2017-2018, every 5",
     "episodes); only the algorithm that sets the two terminal values differs.",
     "Each algorithm uses its library defaults (CPO: trust region 0.01; FP-PPO: lr 3e-4; FOCOPS: lr 1e-4).",
     "Test: chi on the nonlinear DistFlow model, 2019-2023.", "", "MPC: %.3f %%" % mpc_mean, "",
     "## Summary", "", "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(R)]


def row(label, f):
    L.append("| %s | " % label + " | ".join(f(x) for x in R) + " |")


row("Validation, five-seed mean chi_plan (%)", lambda x: "%.3f" % np.mean([r["val"] for r in x["rows"].values()]))
row("Validation, best seed chi_plan (%)", lambda x: "%.3f" % min(r["val"] for r in x["rows"].values()))
row("Five-seed mean chi (%)", lambda x: "%.3f" % x["mean"])
row("Seed std (pp)", lambda x: "%.3f" % x["std"])
row("Mean vs MPC (pp), 95% CI", lambda x: "%+.3f [%+.3f, %+.3f]" % (x["d_mean"], x["ci_mean"][0], x["ci_mean"][1]))
row("Seed-years better / dearer / equal", lambda x: "%d / %d / %d (p = %.2f)" % (x["better"], x["dearer"], x["equal"], x["sign_p"]))
row("Validation-selected seed", lambda x: "seed %d (episode %d)" % (x["sel"], x["rows"][x["sel"]]["ep"]))
row("Selected seed: test chi (%)", lambda x: "%.3f" % x["rows"][x["sel"]]["mean"])
row("Selected seed vs MPC (pp), 95% CI", lambda x: "%+.3f [%+.3f, %+.3f]" % (x["d_sel"], x["ci_sel"][0], x["ci_sel"][1]))
row("Selected seed: test years cheaper than MPC", lambda x: "%d of 5" % x["sel_years_cheaper"])
row("Training time per seed (min)", lambda x: "%.1f-%.1f" % (min(r["minutes"] for r in x["rows"].values()), max(r["minutes"] for r in x["rows"].values())))
L += ["", "## Per seed: kept episode, validation chi_plan, test chi", "",
      "| Seed | " + " | ".join(names) + " |", "|---|" + "---|" * len(R)]
for s in SEEDS:
    L.append("| %d | " % s + " | ".join("ep %d, %.3f, %.3f" % (x["rows"][s]["ep"], x["rows"][s]["val"], x["rows"][s]["mean"]) for x in R) + " |")
mean_series = {n: np.mean([series(r, s) for s in SEEDS], 0) for n, r in RUNS}
L += ["", "## Differences between the algorithms (five-seed means, paired days)", "",
      "| Comparison | Mean (pp) | 95% CI (pp) |", "|---|---|---|"]
for a, b in (("FP-PPO", "CPO"), ("FOCOPS", "CPO"), ("FOCOPS", "FP-PPO")):
    d = mean_series[a] - mean_series[b]
    lo, hi = boot_ci(d)
    L.append("| %s - %s | %+.3f | [%+.3f, %+.3f] |" % (a, b, d.mean() * PP, lo * PP, hi * PP))
txt = "\n".join(L) + "\n"
os.makedirs(paths.OUT, exist_ok=True)
io.open(os.path.join(paths.OUT, "algos.md"), "w", encoding="utf-8").write(txt)
print(txt)
