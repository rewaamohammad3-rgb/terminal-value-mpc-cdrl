# -*- coding: utf-8 -*-
"""Gap figure: the rows of the gap table (gap_table.py), sorted from the most expensive to the bound,
drawn as dots with stems from the MPC value,
plus the 7-day horizon runs (horizon_runs.py).
Writes runs/main/figures/gap_bars.{pdf,png}.
"""
import io
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
import numpy as np                                       # noqa: E402
from matplotlib.patches import Patch                     # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths                                             # noqa: E402

FIG = paths.FIG
YEARS = [2019, 2020, 2021, 2022, 2023]
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
C_FC, C_LEARN, C_PERF = "#9c9c9c", "#257de0", "#f47230"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8.5, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})


def horizon_mean(name):
    return float(np.mean([json.load(io.open(os.path.join(paths.MAIN, "horizon", "%s_%d.json" % (name, y)),
                                            encoding="utf-8"))["cost_ratio_pct_exact"] for y in YEARS]))


def main():
    s = json.load(io.open(os.path.join(paths.OUT, "gap_table.json"), encoding="utf-8"))["rows"]
    rows = []
    for k, r in s.items():
        lab, mean, kind = r["label"], r["mean"], "fc"
        if k in ("cpo", "cpo_rep"):
            kind = "learn"
        if k.startswith(("B_", "C_", "D_")):
            kind = "perf"
        rows.append((lab, mean, kind))
    rows.append(("MPC, 7-day horizon (24~h forecast repeated)", horizon_mean("h168_repeat"), "fc"))
    sl = os.path.join(paths.OUT, "slopes_sweep.json")
    if os.path.exists(sl):
        r = json.load(io.open(sl, encoding="utf-8"))
        rows.append(("Separate hydrogen slopes (%.0f / %.0f cu/MWh, $w_B=%.2f$)" % (r["best"]["v_lo"], r["best"]["v_hi"], r["best"]["w_B"]),
                     r["test_mean_pct"], "fc"))
    rows.append(("MPC, 7-day horizon, perfect forecasts", horizon_mean("h168_perfect"), "perf"))
    rows.sort(key=lambda r: -r[1])
    col = [{"fc": C_FC, "learn": C_LEARN, "perf": C_PERF}[r[2]] for r in rows]
    fig, ax = plt.subplots(figsize=(6.6, 0.32 * len(rows) + 0.8))
    y = np.arange(len(rows))
    mpc = s["mpc"]["mean"]
    ax.axvline(mpc, color=INK2, lw=0.9, ls="--", zorder=1)
    ax.text(mpc, -0.9, "MPC", ha="center", va="bottom", color=INK2, fontsize=7.5)
    for i, r in enumerate(rows):
        ax.plot([mpc, r[1]], [i, i], color=col[i], lw=1.2, zorder=2, solid_capstyle="butt")
        ax.scatter([r[1]], [i], s=34, color=col[i], zorder=3, edgecolor="white", linewidth=0.8)
        ax.text(max(r[1], mpc) + 0.06, i, "%.2f" % r[1], va="center", ha="left", color=INK, fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0].replace("~", " ") for r in rows], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(min(r[1] for r in rows) - 0.3, max(r[1] for r in rows) + 0.45)
    ax.set_xlabel("Corrected cost ratio $\\chi$ (%), mean 2019–2023, nonlinear DistFlow")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(handles=[Patch(color=C_FC, label="00:00 LSTM forecasts"),
                       Patch(color=C_LEARN, label="LSTM forecasts, learned daily values"),
                       Patch(color=C_PERF, label="perfect information")],
              loc="upper left", title="dot: method; line: difference from MPC", title_fontsize=7, frameon=False, fontsize=7.5)
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, "gap_bars." + ext), dpi=300, bbox_inches="tight")
    plt.close(fig)
    for r in rows:
        print("%-50s %.3f" % (r[0], r[1]))


if __name__ == "__main__":
    main()
