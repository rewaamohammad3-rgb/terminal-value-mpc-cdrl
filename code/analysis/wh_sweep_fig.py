# -*- coding: utf-8 -*-
"""Validation cost ratio of the MPC with a fixed hydrogen multiplier w_H (and fixed w_B), against the
terminal value of hydrogen above the reserve, with the tariff prices marked.

Needs the sweep cache of `sweep.py wh W_B`. Writes runs/main/figures/wh_sweep.{pdf,png}.

usage: python -B wh_sweep_fig.py W_B
"""
import io
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
import numpy as np                                       # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths                                             # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
C_FC, C_LEARN = "#9c9c9c", "#257de0"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8.5, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})


def wh_sweep(w_b):
    c = json.load(io.open(os.path.join(paths.OUT, "sweep", "cache.json"), encoding="utf-8"))
    pts = {}
    for k, r in c.items():
        if k.count("_") != 2 or "seas" in k:
            continue
        y, wh, wb = k.split("_")
        if abs(float(wb) - w_b) < 1e-6 and int(y) in (2017, 2018):
            pts.setdefault(float(wh), []).append((r["cost_ratio_pct"], r["cost_ratio_pct_exact"]))
    ws = sorted(w for w in pts if len(pts[w]) == 2)
    plan = [np.mean([p[0] for p in pts[w]]) for w in ws]
    exact = [np.mean([p[1] for p in pts[w]]) for w in ws]
    v = [45.0 * w for w in ws]                           # per MWh of fuel-cell output, above the reserve
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    ax.set_xscale("log")
    for x, name in ((30, "export"), (50, "off-peak"), (90, "shoulder"), (150, "peak")):
        ax.axvline(x, color=INK2, lw=0.8, ls=":", zorder=0)
        ax.text(x, 1.0, "%s\n%d" % (name, x), transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                color=INK2, fontsize=7)
    ax.plot(v, exact, color=C_LEARN, lw=2, marker="o", ms=4, label=r"nonlinear DistFlow, $\chi$")
    ax.plot(v, plan, color=C_FC, lw=2, marker="o", ms=4, label=r"planning balance, $\chi_{plan}$")
    i1 = ws.index(1.0)
    ax.annotate("MPC\n($w_H=1$)", (v[i1], exact[i1]), xytext=(53, exact[i1] - 0.5), textcoords="data",
                ha="left", va="center", fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_xticks([15, 30, 50, 90, 150, 300])
    ax.set_xticklabels(["15", "30", "50", "90", "150", "300"])
    ax.minorticks_off()
    ax.set_xlabel(r"Terminal value of hydrogen above the reserve, $45\,w_H$ (cu/MWh of fuel-cell output, log scale)")
    ax.set_ylabel(r"$\chi$ (%), validation 2017-2018")
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, loc="center right", bbox_to_anchor=(1.0, 0.4))
    os.makedirs(paths.FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(paths.FIG, "wh_sweep." + ext), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return list(zip(ws, plan, exact))


if __name__ == "__main__":
    for r in wh_sweep(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0):
        print("w_H %.3f  planning %.3f  DistFlow %.3f" % r)
