# -*- coding: utf-8 -*-
"""Stressed feeder (demand x1.4): cost against undervoltage, fixed terminal values against learned ones.
(a) validation years 2017-2018, planning model: all fixed settings of stress_static.py, their lower
    frontier, and the checkpoints kept by the constraint-aware selection (d_C = 0.01);
(b) test years 2019-2023, nonlinear DistFlow model: the frontier settings of (a), the MPC-CPO seeds and
    the other methods of Table 8.

usage:  python -B stress_frontier_figure.py      (after stress_frontier.py)
writes runs/main/figures/stress_frontier.{pdf,png}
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

GREY = "#b9b8b3"


def main():
    d = json.load(io.open(os.path.join(paths.OUT, "stress_frontier.json"), encoding="utf-8"))
    val, front, test = d["validation"], d["front"], d["test"]
    sel01, selc = d["selected"]["0.01"], d["selected"]["cost"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(S.COL2, 2.9))

    # (a) validation
    for res_, mk in ((0.3, "o"), (0.4, "s"), (0.5, "^")):
        pts = np.array([v for k, v in val.items() if k.endswith("%s)" % res_)])
        a.scatter(100 * pts[:, 1], pts[:, 0], s=9, marker=mk, facecolor="none", edgecolor=GREY, lw=0.6, zorder=1)
    fr = np.array([val[k] for k in front])
    a.step(100 * fr[:, 1], fr[:, 0], where="post", color=S.INK2, lw=0.9, zorder=2)
    a.scatter(100 * fr[:, 1], fr[:, 0], s=12, color=S.INK2, zorder=3)
    sd = d["mpccpo_cs_d01_seeds"]
    a.scatter([100 * x["val_share"] for x in sd.values()], [x["val_chi_plan"] for x in sd.values()],
              s=22, marker="D", color=S.VIOLET, zorder=4)
    a.scatter([100 * d["mpc"]["val_share"]], [d["mpc"]["val_chi_plan"]], s=30, color=S.BLUE, zorder=4)
    for k, col in ((sel01, S.GREEN), (selc, S.ORANGE)):
        a.scatter([100 * val[k][1]], [val[k][0]], s=46, facecolor="none", edgecolor=col, lw=1.4, zorder=5)
    for lim in (1.0, 2.0):
        a.axvline(lim, color=S.INK, lw=0.7, ls=":")
        a.text(lim + 0.03, a.get_ylim()[1], "$d_C=%.2f$" % (lim / 100), fontsize=6.5, color=S.INK, va="top", ha="left")
    a.set_xlabel("voltage cost on the planning model (% of hours)")
    a.set_ylabel(r"$\chi_{plan}$, 2017-2018 (%)")
    S.panel(a, "a", "Validation years, planning model")

    # (b) test
    ft = np.array([[test[k]["viol_h"], test[k]["chi"]] for k in front])
    o = np.argsort(ft[:, 0])
    b.plot(ft[o, 0], ft[o, 1], "-", color=S.INK2, lw=0.9, zorder=2)
    b.scatter(ft[:, 0], ft[:, 1], s=12, color=S.INK2, zorder=3)
    b.scatter([x["viol_h"] for x in sd.values()], [x["chi"] for x in sd.values()], s=22, marker="D", color=S.VIOLET, zorder=4)
    m = d["means"]
    ca = m["MPC-CPO (CPO, d_C = 0.01, constraint-aware selection)"]
    b.scatter([ca["viol_h"]], [ca["chi"]], s=60, marker="D", facecolor="none", edgecolor=S.VIOLET, lw=1.2, zorder=4)
    b.scatter([d["mpc"]["viol_h"]], [d["mpc"]["chi"]], s=30, color=S.BLUE, zorder=4)
    b.scatter([m["MPC-CPO (CPO)"]["viol_h"]], [m["MPC-CPO (CPO)"]["chi"]], s=24, marker="v", color=S.RED, zorder=4)
    c1 = [m[k] for k in ("MPC clone", "FP-PPO", "FOCOPS", "CPO")]
    b.scatter([x["viol_h"] for x in c1], [x["chi"] for x in c1], s=18, marker="x", color=S.AQUA, lw=1.0, zorder=4)
    for k, col in ((sel01, S.GREEN), (selc, S.ORANGE)):
        b.scatter([test[k]["viol_h"]], [test[k]["chi"]], s=46, facecolor="none", edgecolor=col, lw=1.4, zorder=5)
    b.set_xlabel("hours per year with a bus below 0.95 pu")
    b.set_ylabel(r"$\chi$, 2019-2023 (%)")
    S.panel(b, "b", "Test years, nonlinear DistFlow")
    fig.tight_layout(w_pad=1.2)
    h = [Line2D([], [], ls="none", marker="o", mfc="none", mec=GREY, label="fixed values (o / s / ^: $s_{res}$ 0.3 / 0.4 / 0.5)"),
         Line2D([], [], color=S.INK2, marker="o", ms=3.5, lw=0.9, label="lower frontier of the fixed values on validation"),
         Line2D([], [], ls="none", marker="o", mfc="none", mec=S.ORANGE, mew=1.4, ms=7, label="fixed, selected on cost"),
         Line2D([], [], ls="none", marker="o", mfc="none", mec=S.GREEN, mew=1.4, ms=7, label="fixed, selected with $d_C=0.01$"),
         Line2D([], [], ls="none", marker="D", color=S.VIOLET, ms=4.5, label="MPC-CPO, $d_C=0.01$, constraint-aware (seeds; open: mean)"),
         Line2D([], [], ls="none", marker="o", color=S.BLUE, ms=5, label="MPC"),
         Line2D([], [], ls="none", marker="v", color=S.RED, ms=5, label="MPC-CPO, selected on cost (mean)"),
         Line2D([], [], ls="none", marker="x", color=S.AQUA, ms=5, label="Case 1 direct-scheduling policies (means)")]
    S.fig_legend_below(fig, handles=h, ncol=2, columnspacing=1.2)
    S.save(fig, paths.FIG, "stress_frontier")


if __name__ == "__main__":
    main()
