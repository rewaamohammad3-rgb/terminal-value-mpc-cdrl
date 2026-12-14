# -*- coding: utf-8 -*-
"""Stressed feeder (demand x1.4): undervoltage on the nonlinear DistFlow model, test years 2019-2023.
(a) duration curve of the lowest bus voltage per hour (lowest hours of the year);
(b) hours per year with a bus below 0.95 pu, by hour of the day.

usage:  python -B stress_figure.py      (after stress_compare.py)
writes runs/main/figures/stress_voltage.{pdf,png}
"""
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import paths                                             # noqa: E402
import S5_figures as S                                   # noqa: E402  (style and helpers)
import matplotlib.pyplot as plt                          # noqa: E402
from matplotlib.lines import Line2D                      # noqa: E402

YEARS = range(2019, 2024)
NLOW = 400


def vmin(runs, run, tag):
    out = []
    for y in YEARS:
        if tag is None:
            p = os.path.join(runs, run, "mpc", "network_%d.npz" % y)
        else:
            p = os.path.join(runs, run, "drl", "network_%s_%d_s%d.npz" % (tag[0], y, tag[1]))
        out.append(np.load(p)["v_exact"][:, 1:].min(1))
    return out


def main():
    runs = paths.RUNS
    st = json.load(io.open(os.path.join(runs, "main", "analysis", "stress.json"), encoding="utf-8"))
    sel_ca = st["MPC-CPO (CPO, d_C = 0.01, constraint-aware selection)"]["sel"]
    sel_c = st["MPC-CPO (CPO)"]["sel"]
    series = [("MPC", S.BLUE, "-", vmin(runs, "stress1.4", None)),
              ("CPO, direct schedule (seed 0)", S.AQUA, "-.", vmin(runs, "stress1.4", ("cpo", 0))),
              ("MPC-CPO, cost selection (seed %d)" % sel_c, S.RED, "-", vmin(runs, "stress1.4", ("mpcdrl", sel_c))),
              ("MPC-CPO, $d_C=0.01$, constraint-aware (seed %d)" % sel_ca, S.VIOLET, "--",
               vmin(runs, "stress1.4_d01_cs", ("mpcdrl", sel_ca)))]
    fig, (a, b) = plt.subplots(1, 2, figsize=(S.COL2, 2.5))
    for name, col, ls, vs in series:
        low = np.sort(np.concatenate([np.sort(v)[:NLOW] for v in vs]).reshape(len(vs), NLOW), axis=1).mean(0)
        a.plot(np.arange(1, NLOW + 1), low, ls, color=col, lw=1.2, label=name)
        bad = np.zeros(24)
        for v in vs:
            h = np.arange(len(v)) % 24
            bad += np.bincount(h[v < 0.95], minlength=24)
        bad /= len(vs)
        b.step(np.arange(25) - 0.5, np.r_[bad, bad[-1]], where="post", color=col, ls=ls, lw=1.2)
    a.axhline(0.95, color=S.INK, lw=0.8, ls=":")
    a.text(NLOW * 0.98, 0.9505, "0.95 pu", ha="right", va="bottom", fontsize=7, color=S.INK)
    a.set_xlabel("hours of the year, lowest first (mean over 2019-2023)")
    a.set_ylabel("lowest bus voltage (pu)")
    S.panel(a, "a", "Duration curve of the lowest bus voltage")
    b.set_xlabel("hour of day")
    b.set_ylabel("hours below 0.95 pu per year")
    b.set_xticks([0, 6, 12, 18, 23])
    S.panel(b, "b", "Undervoltage hours by hour of day")
    fig.tight_layout(w_pad=1.2)
    S.fig_legend_below(fig, handles=[Line2D([], [], color=c, ls=ls, lw=1.3, label=n) for n, c, ls, _ in series],
                       ncol=2, columnspacing=1.2)
    S.save(fig, paths.FIG, "stress_voltage")
    for name, _, _, vs in series:
        print("%-50s  %.1f h/yr below 0.95, mean of lowest hour %.4f pu"
              % (name, np.mean([(v < 0.95).sum() for v in vs]), np.mean([v.min() for v in vs])))


if __name__ == "__main__":
    main()
