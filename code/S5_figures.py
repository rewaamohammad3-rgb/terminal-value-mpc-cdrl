# -*- coding: utf-8 -*-
"""
S5  Every paper figure and table from a finished run.       python S5_figures.py [RUN_NAME]

Reads runs/<RUN_NAME>/ (default: RUN_NAME in config.py) and writes

  runs/<RUN_NAME>/Results/figures/   PNG (300 dpi) + PDF, IEEE column widths
  runs/<RUN_NAME>/Results/tables/    CSV + Markdown + LaTeX rows for each table
  runs/<RUN_NAME>/Results/numbers.json   every number quoted in the text, in one place

Needs only numpy, matplotlib and (optional) scipy. It does not import the pipeline, so it can be
re-run at any time without touching the results.

Conventions
  * Headline indicator: corrected operating cost on the EXACT network (substation power, losses
    included), and the cost ratio = that cost / the cost of buying the whole load from the grid.
  * MPC-CPO: tables give the mean (and std) over all seeds. Single-trajectory figures use the seed
    with the best VALIDATION score (2017-2018), so no test data is used to pick it.
  * Operation-day figures use OP_DATE below (change it freely).
"""
import datetime
import glob
import importlib.util
import io
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import matplotlib.ticker                                             # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D                                  # noqa: E402
from matplotlib.patches import Patch                                 # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OP_DATE = datetime.date(2020, 5, 23)          # day of the 24 h operation / voltage / flow figures
VOLT_HOURS = [3, 9, 13, 20]                   # hours of the feeder voltage profiles

# ───────────────────────────────────────────────────────────── style
COL1, COL2 = 3.5, 7.16
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.6,
    "axes.unicode_minus": True, "axes.formatter.use_mathtext": True,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e4e3df", "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.2,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "axes.titlelocation": "left"})
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8984"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
METHODS = ["mpc", "il", "fpppo", "pdppo", "focops", "cpo", "mpcdrl"]
DRL4 = ["fpppo", "pdppo", "focops", "cpo"]
NAME = {"mpc": "MPC", "il": "MPC clone", "fpppo": "FP-PPO", "pdppo": "PD-PPO", "focops": "FOCOPS",
        "cpo": "CPO", "mpcdrl": "MPC-CPO"}
COLOR = {"mpc": BLUE, "il": ORANGE, "fpppo": YELLOW, "pdppo": MAGENTA, "focops": VIOLET, "cpo": AQUA,
         "mpcdrl": RED}
LS = {"mpc": "-", "il": "--", "fpppo": "-", "pdppo": "--", "focops": ":", "cpo": "-.", "mpcdrl": "-"}
SRC = {"pv": YELLOW, "wind": AQUA, "bess": BLUE, "fc": VIOLET, "el": "#9d93e8", "grid": ORANGE,
       "export": "#b9b8b2"}
DIV = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f4f3f0", "#e34948"])
SECTIONS = [(18.5, 22.5, 25.5), ((9.5, "trunk"), (20.5, "L1"), (24, "L2"), (29.5, "L3"))]


def panel(ax, letter, text=""):
    ax.set_title("(%s) %s" % (letter, text), loc="left", fontsize=8, pad=3)


# ───────────────────────────────────────────────────────────── data
class Run(object):
    def __init__(self, run_dir):
        self.d = run_dir
        spec = importlib.util.spec_from_file_location("cfg_used", os.path.join(run_dir, "config_used.py"))
        self.cfg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.cfg)
        self.years = list(self.cfg.MPC_YEARS)
        self.pi = np.asarray(self.cfg.PRICE_IMPORT_24, float)
        self.pe, self.pr = float(self.cfg.PRICE_EXPORT), float(self.cfg.PRICE_REF)
        self.seeds = sorted({int(os.path.basename(p).split("_s")[-1][:-5])
                             for p in glob.glob(os.path.join(run_dir, "drl", "result_mpcdrl_*_s*.json"))})
        self._c = {}
        # MPC-CPO seed shown in single-trajectory figures: best validation score (no test data)
        val = {}
        for s in self.seeds:
            k = self.kpi("mpcdrl", self.years[0], s)
            if k:
                val[s] = k.get("val_score_pct", np.inf)
        self.rep = min(val, key=val.get) if val else 0

    def _p(self, *a):
        return os.path.join(self.d, *a)

    def kpi(self, m, y, s=0):
        p = self._p("mpc", "kpi_%d.json" % y) if m == "mpc" else self._p("drl", "result_%s_%d_s%d.json" % (m, y, s))
        if not os.path.exists(p):
            return None
        with io.open(p, encoding="utf-8") as fh:
            return json.load(fh)

    def trace(self, m, y, s=None):
        s = self.rep if (m == "mpcdrl" and s is None) else (s or 0)
        key = ("t", m, y, s)
        if key not in self._c:
            p = self._p("mpc", "trace_%d.npz" % y) if m == "mpc" else self._p("drl", "traces", "%s_%d_s%d.npz" % (m, y, s))
            self._c[key] = dict(np.load(p)) if os.path.exists(p) else None
        return self._c[key]

    def network(self, m, y, s=None):
        s = self.rep if (m == "mpcdrl" and s is None) else (s or 0)
        key = ("n", m, y, s)
        if key not in self._c:
            p = self._p("mpc", "network_%d.npz" % y) if m == "mpc" else self._p("drl", "network_%s_%d_s%d.npz" % (m, y, s))
            self._c[key] = dict(np.load(p)) if os.path.exists(p) else None
        return self._c[key]

    def history(self, m, y=None, s=0):
        p = (self._p("drl", "history_mpcdrl_train_s%d.json" % s) if m == "mpcdrl"
             else self._p("drl", "history_%s_%d_s%d.json" % (m, y, s)))
        if not os.path.exists(p):
            return None
        with io.open(p, encoding="utf-8") as fh:
            return json.load(fh)

    def values(self, y, s):
        p = self._p("values", "values_%d_s%d.npz" % (y, s))
        return dict(np.load(p)) if os.path.exists(p) else None

    def forecast(self, y):
        p = self._p("forecasts", "forecast_residual_%d.npy" % y)
        return np.load(p) / 1e6 if os.path.exists(p) else None

    # per-method KPI with seeds: list of dicts per seed, each {year: kpi}
    def kpis(self, m):
        seeds = self.seeds if m == "mpcdrl" else (sorted({int(os.path.basename(q).split("_s")[-1][:-5]) for q in
                                                          glob.glob(self._p("drl", "result_%s_*_s*.json" % m))}) or [0])
        out = []
        for s in seeds:
            ks = {y: self.kpi(m, y, s) for y in self.years}
            if all(ks.values()):
                out.append(ks)
        return out

    def hourly_cost(self, m, y, s=None):
        """Hourly net grid cost (currency) on the exact network if available, else planning balance."""
        n = self.network(m, y, s)
        t = self.trace(m, y, s)
        if n is not None:
            ps = np.asarray(n["P_slack"], float)
            imp, exp = np.clip(ps, 0, None), np.clip(-ps, 0, None)
        else:
            imp, exp = t["P_def"] / 1e6, t["P_curt"] / 1e6
        h = np.arange(len(imp)) % 24
        return self.pi[h] * imp - self.pe * exp


def daily(x):
    n = len(x) // 24
    return np.asarray(x[:n * 24]).reshape(n, 24).sum(1)


# ───────────────────────────────────────────────────────────── tables
def write_table(out, name, header, rows, caption, digits=None):
    os.makedirs(out, exist_ok=True)

    def fmt(v, j):
        if isinstance(v, (float, np.floating)):
            d = digits[j] if digits else 3
            return ("%." + str(d) + "f") % v if np.isfinite(v) else "-"
        return str(v)
    with io.open(os.path.join(out, name + ".csv"), "w", encoding="utf-8") as fh:
        fh.write(",".join(header) + "\n")
        for r in rows:
            fh.write(",".join(str(x) for x in r) + "\n")
    with io.open(os.path.join(out, name + ".md"), "w", encoding="utf-8") as fh:
        fh.write(caption + "\n\n| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
        for r in rows:
            fh.write("| " + " | ".join(fmt(v, j) for j, v in enumerate(r)) + " |\n")
    with io.open(os.path.join(out, name + ".tex"), "w", encoding="utf-8") as fh:
        fh.write("%% %s\n%% %s\n" % (caption, " & ".join(header)))
        for r in rows:
            fh.write(" & ".join(fmt(v, j).replace("%", r"\%").replace("±", r"$\pm$")
                                for j, v in enumerate(r)) + r" \\" + "\n")


def mean_std(R, m, key, transform=None):
    """Five-year mean per seed, then mean and std over seeds."""
    per = []
    for ks in R.kpis(m):
        v = [ks[y].get(key, np.nan) for y in R.years]
        per.append(np.mean(v) if transform is None else transform(ks))
    return (float(np.mean(per)), float(np.std(per)) if len(per) > 1 else 0.0) if per else (np.nan, 0.0)


def tables(R, out, nums):
    c = R.cfg
    # T1 plant and tariff
    rows = [("PV", "%.2f MWp at bus %d" % (c.PV_MWP, c.LAYOUT["PV"])),
            ("Wind", "%.2f MW at bus %d" % (c.WIND_MW, c.LAYOUT["WIND"])),
            ("Battery", "%.2f MW / %.2f MWh usable at bus %d" % (c.BESS_P_MW, c.BESS_USABLE_MWH, c.LAYOUT["BESS"])),
            ("Electrolyzer / fuel cell", "%.2f / %.2f MW at bus %d" % (c.EL_MW, c.FC_MW, c.LAYOUT["HFC"])),
            ("Hydrogen tank", "%.0f m3 (5-350 bar)" % c.TANK_M3),
            ("Converter", "%.2f MVA" % c.S_CONV_MVA),
            ("Capacitors", ", ".join("%.1f Mvar at bus %d" % (q, b) for b, q in c.CAPACITORS_MVAR.items())),
            ("Grid connection", "bus 1 (substation), import and export"),
            ("Import price", ", ".join("%g (%02d-%02d h)" % (p, a, b) for p, a, b in _tou_blocks(R.pi))),
            ("Export price", "%g per MWh" % R.pe), ("Reference price", "%g per MWh" % R.pr),
            ("Guard band", "%.3f pu" % c.GUARD_BAND_PU),
            ("Years", "train 2005-2016, validate 2017-2018, test %d-%d" % (R.years[0], R.years[-1]))]
    write_table(out, "T1_plant_tariff", ["Item", "Value"], rows, "Plant, grid connection and tariff")

    # T2 main table
    keys = [("cost_corr_k_exact", 1), ("cost_ratio_pct_exact", 3), ("import_MWh_exact", 0),
            ("export_MWh_exact", 0), ("self_sufficiency_pct_exact", 2), ("kappa_exact_pct", 3),
            ("v_min_exact", 3), ("v_max_exact", 3), ("loss_MWh", 0)]
    mpc_ratio = mean_std(R, "mpc", "cost_ratio_pct_exact")[0]
    mpc_cost = mean_std(R, "mpc", "cost_corr_k_exact")[0]
    rows, nums["main"] = [], {}
    for m in METHODS:
        if not R.kpis(m):
            continue
        r = [NAME[m], len(R.kpis(m))]
        rec = {}
        for k, d in keys:
            mu, sd = mean_std(R, m, k)
            rec[k] = mu
            rec[k + "_std"] = sd
            r.append(("%." + str(d) + "f") % mu + (" ± " + ("%." + str(d) + "f") % sd if sd > 0 else ""))
        dr = rec["cost_ratio_pct_exact"] - mpc_ratio
        dc = rec["cost_corr_k_exact"] - mpc_cost
        rec.update(d_ratio_pp=dr, d_cost_k=dc)
        r.insert(4, "---" if m == "mpc" else "%+.3f" % dr)
        r.insert(5, "---" if m == "mpc" else "%+.1f" % dc)
        rows.append(r)
        nums["main"][m] = rec
    write_table(out, "T2_main_results",
                ["Method", "seeds", "cost (k/yr)", "cost ratio (%)", "Δ ratio vs MPC (pp)",
                 "Δ cost vs MPC (k/yr)", "import (MWh/yr)", "export (MWh/yr)", "self-sufficiency (%)",
                 "κ_V exact (%)", "V_min (pu)", "V_max (pu)", "losses (MWh/yr)"], rows,
                "Five-year means, test years %d-%d, exact network. Cost = corrected operating cost."
                % (R.years[0], R.years[-1]))

    # T3 cost ratio per year
    rows = []
    for m in METHODS:
        ks = R.kpis(m)
        if not ks:
            continue
        v = [np.mean([k[y]["cost_ratio_pct_exact"] for k in ks]) for y in R.years]
        rows.append([NAME[m]] + ["%.3f" % x for x in v] + ["%.3f" % np.mean(v)])
    write_table(out, "T3_cost_ratio_per_year", ["Method"] + [str(y) for y in R.years] + ["mean"], rows,
                "Corrected cost ratio (%) per test year, exact network (MPC-CPO: mean over seeds)")

    # T4 Case 2 per year
    rows, nums["case2_years"] = [], {}
    for y in R.years:
        m0 = R.kpi("mpc", y)["cost_ratio_pct_exact"]
        v = [R.kpi("mpcdrl", y, s)["cost_ratio_pct_exact"] for s in R.seeds if R.kpi("mpcdrl", y, s)]
        if not v:
            continue
        c0 = R.kpi("mpc", y)["cost_corr_k_exact"]
        dc = np.mean([R.kpi("mpcdrl", y, s)["cost_corr_k_exact"] - c0 for s in R.seeds])
        better = sum(x < m0 - 1e-6 for x in v)
        rows.append([y, "%.3f" % m0, "%.3f" % np.mean(v), "%.3f" % np.std(v), "%.3f" % min(v),
                     "%+.3f" % (np.mean(v) - m0), "%+.2f" % dc, "%d/%d" % (better, len(v))])
        nums["case2_years"][y] = dict(mpc=m0, mean=float(np.mean(v)), std=float(np.std(v)),
                                      best=float(min(v)), d_pp=float(np.mean(v) - m0), d_k=float(dc),
                                      better=int(better), n=len(v))
    write_table(out, "T4_case2_per_year", ["Year", "MPC (%)", "MPC-CPO mean (%)", "std", "best seed (%)",
                                           "Δ mean (pp)", "Δ cost (k)", "seeds better"], rows,
                "Case study 2: corrected cost ratio per test year, exact network")

    # T5 seeds of Case 2
    rows, nums["case2_seeds"] = [], {}
    for s in R.seeds:
        k0 = R.kpi("mpcdrl", R.years[0], s)
        v = np.mean([R.kpi("mpcdrl", y, s)["cost_ratio_pct_exact"] for y in R.years])
        h = R.history("mpcdrl", s=s)
        rows.append([s, k0["best_episode"], "%.3f" % h[0]["val_score"], "%.3f" % k0["val_score_pct"],
                     "%.3f" % v, "%+.3f" % (v - mpc_ratio), "yes" if s == R.rep else ""])
        nums["case2_seeds"][s] = dict(best_ep=k0["best_episode"], val=k0["val_score_pct"], test=float(v))
    write_table(out, "T5_case2_seeds", ["seed", "kept episode", "validation, MPC (%)", "validation, kept (%)",
                                        "test mean (%)", "Δ vs MPC (pp)", "shown in figures"], rows,
                "Case study 2 per seed (episode 0 = plain MPC; validation 2017-2018)")

    # T6 energy and cost breakdown
    ek = [("load_MWh", 0), ("pv_MWh", 0), ("wind_MWh", 0), ("import_MWh_exact", 0), ("export_MWh_exact", 0),
          ("bess_out_MWh", 0), ("bess_in_MWh", 0), ("EL_in_MWh", 0), ("FC_out_MWh", 0), ("loss_MWh", 0),
          ("import_cost_k_exact", 1), ("export_rev_k_exact", 1), ("h2_correction_k_exact", 1),
          ("cost_corr_k_exact", 1), ("el_hours_pct", 2), ("fc_hours_pct", 2)]
    lab = ["demand (MWh)", "PV (MWh)", "wind (MWh)", "grid import (MWh)", "grid export (MWh)",
           "battery discharge (MWh)", "battery charge (MWh)", "electrolyzer input (MWh)",
           "fuel-cell output (MWh)", "network losses (MWh)", "import cost (k)", "export revenue (k)",
           "hydrogen correction (k)", "corrected cost (k)", "electrolyzer running hours (%)",
           "fuel-cell running hours (%)"]
    ms = [m for m in METHODS if R.kpis(m)]
    rows, nums["energy"] = [], {}
    for (k, d), l in zip(ek, lab):
        r = [l]
        for m in ms:
            mu = mean_std(R, m, k)[0]
            r.append(("%." + str(d) + "f") % mu)
            nums["energy"].setdefault(m, {})[k] = mu
        rows.append(r)
    # derived: self-consumption of renewables, battery cycles
    r1, r2 = ["renewable self-consumption (%)"], ["battery full cycles per year"]
    for m in ms:
        e = nums["energy"][m]
        sc = 100 * (1 - e["export_MWh_exact"] / (e["pv_MWh"] + e["wind_MWh"]))
        r1.append("%.2f" % sc)
        r2.append("%.1f" % (e["bess_out_MWh"] / float(c.BESS_USABLE_MWH)))
        e["self_consumption_pct"] = sc
    rows += [r1, r2]
    write_table(out, "T6_energy_cost_breakdown", ["per year (5-year mean)"] + [NAME[m] for m in ms], rows,
                "Annual energy and cost breakdown, exact network (MPC-CPO: mean over seeds)")

    # T7 daily paired comparison against MPC (exact network)
    rows, nums["daily"] = [], {}
    for m in [x for x in METHODS if x != "mpc"]:
        if not R.kpis(m):
            continue
        dd = np.concatenate([daily(R.hourly_cost(m, y)) - daily(R.hourly_cost("mpc", y)) for y in R.years])
        b, w = int((dd < -1.0).sum()), int((dd > 1.0).sum())
        rows.append([NAME[m] + (" (seed %d)" % R.rep if m == "mpcdrl" else ""), len(dd), b, len(dd) - b - w, w,
                     "%+.1f" % (dd.sum() / 1e3), "%.0f" % dd.min(), "%.0f" % dd.max()])
        nums["daily"][m] = dict(better=b, worse=w, equal=len(dd) - b - w, cum_k=float(dd.sum() / 1e3),
                                best=float(dd.min()), worst=float(dd.max()))
    write_table(out, "T7_daily_paired", ["Method", "days", "cheaper than MPC", "equal (±1)", "dearer",
                                         "cumulative Δ (k)", "best day Δ", "worst day Δ"], rows,
                "Day-by-day net grid cost against the MPC over the test years (exact network, "
                "without the hydrogen correction)")

    # T8 voltage
    vk = [("kappa_exact_pct", 3), ("violating_hours", 0), ("over_hours", 0), ("under_hours", 0),
          ("v_min_exact", 4), ("v_max_exact", 4), ("kappa_linear_pct", 3)]
    rows = []
    for m in ms:
        r = [NAME[m]]
        for k, d in vk:
            r.append(("%." + str(d) + "f") % mean_std(R, m, k)[0])
        rows.append(r)
    write_table(out, "T8_voltage", ["Method", "κ_V exact (%)", "violating h/yr", "over h/yr", "under h/yr",
                                    "V_min (pu)", "V_max (pu)", "κ_V planning model (%)"], rows,
                "Voltage on the exact network, five-year means")


def _tou_blocks(pi):
    out, a = [], 0
    for h in range(1, 25):
        if h == 24 or pi[h] != pi[a]:
            out.append((pi[a], a, h))
            a = h
    return out


# ───────────────────────────────────────────────────────────── figures
def legend_below(ax, **kw):
    """Put this panel's legend under the panel, below its x label (placed by save())."""
    ax._below = kw


def fig_legend_below(fig, **kw):
    """One legend for the whole figure, under every panel (placed by save())."""
    fig._below = kw


def _place_legends(fig, pad=3):
    from matplotlib.transforms import offset_copy
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax in fig.axes:
        kw = getattr(ax, "_below", None)
        if kw is None:
            continue
        y0 = ax.bbox.y0
        for art in (ax.xaxis.label, ax.xaxis):
            try:
                bb = art.get_window_extent(r) if art is ax.xaxis.label else art.get_tightbbox(r)
            except Exception:                                          # noqa: BLE001
                bb = None
            if bb is not None and bb.height > 0:
                y0 = min(y0, bb.y0)
        dy = (ax.bbox.y0 - y0) * 72.0 / fig.dpi + pad
        tr = offset_copy(ax.transAxes, fig=fig, y=-dy, units="points")
        kw = dict(kw)
        kw.setdefault("fontsize", 6.2)
        kw.setdefault("frameon", False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), bbox_transform=tr, **kw)
    kw = getattr(fig, "_below", None)
    if kw is not None:
        fig.canvas.draw()
        y0 = min(ax.get_tightbbox(r).y0 for ax in fig.axes if ax.get_visible())
        kw = dict(kw)
        kw.setdefault("fontsize", 6.3)
        kw.setdefault("frameon", False)
        fig.legend(loc="upper center", bbox_to_anchor=(0.5, (y0 - pad * fig.dpi / 72.0) / fig.bbox.height), **kw)


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    _place_legends(fig)
    fig.savefig(os.path.join(out, name + ".pdf"))
    fig.savefig(os.path.join(out, name + ".png"))
    plt.close(fig)
    print("  figure", name)


def fig_cost_years(R, out):
    fig, (b, z) = plt.subplots(1, 2, figsize=(COL2, 2.5), gridspec_kw=dict(width_ratios=[1.15, 1]))
    rows = [m for m in METHODS if m != "mpc" and R.kpis(m)][::-1]
    for i, m in enumerate(rows):
        ks = R.kpis(m)
        d = np.array([np.mean([k[y]["cost_ratio_pct_exact"] for k in ks]) - R.kpi("mpc", y)["cost_ratio_pct_exact"]
                      for y in R.years])
        b.plot([0, d.mean()], [i, i], color=COLOR[m], lw=5, alpha=0.35, solid_capstyle="butt")
        b.scatter(d, np.full(len(d), i) + np.linspace(-0.18, 0.18, len(d)), s=9, color=COLOR[m], zorder=3, lw=0)
        b.text(max(d.max(), 0) + 0.03, i, "%+.3f" % d.mean(), fontsize=7, color=INK2, va="center")
    b.axvline(0, color=INK, lw=0.8)
    b.set_yticks(range(len(rows)))
    b.set_yticklabels([NAME[m] + (" (%d seeds)" % len(R.kpis(m))) for m in rows])
    b.grid(axis="y", visible=False)
    b.set_xlabel("Δ cost ratio against MPC (pp)")
    lo, hi = b.get_xlim()
    b.set_xlim(lo, hi + 0.2)
    panel(b, "a", "All methods: bar = 5-year mean, dots = years")
    legend_below(b, handles=[Patch(facecolor=MUTED, alpha=0.35, lw=0, label="five-year mean (mean over seeds)"),
                             Line2D([], [], ls="", marker="o", ms=3.5, color=MUTED, label="one test year")],
                 ncol=2, columnspacing=0.8, handletextpad=0.3, fontsize=7)
    cmap = plt.get_cmap("tab10")
    for yi, y in enumerate(R.years):
        c0 = R.kpi("mpc", y)["cost_ratio_pct_exact"]
        d = [R.kpi("mpcdrl", y, s_)["cost_ratio_pct_exact"] - c0 for s_ in R.seeds]
        z.plot([0, np.mean(d)], [yi, yi], color=RED, lw=5, alpha=0.3, solid_capstyle="butt")
        for k_, s_ in enumerate(R.seeds):
            z.scatter(d[k_], yi + (k_ - (len(R.seeds) - 1) / 2) * 0.05, s=14 if s_ == R.rep else 8,
                      marker="D" if s_ == R.rep else "o", color=cmap(k_ % 10), lw=0, zorder=3)
    dm = [np.mean([np.mean([R.kpi("mpcdrl", y, s_)["cost_ratio_pct_exact"] for y in R.years])
                   - np.mean([R.kpi("mpc", y)["cost_ratio_pct_exact"] for y in R.years])]) for s_ in R.seeds]
    yi = len(R.years)
    z.plot([0, np.mean(dm)], [yi, yi], color=RED, lw=5, alpha=0.5, solid_capstyle="butt")
    for k_, s_ in enumerate(R.seeds):
        z.scatter(dm[k_], yi + (k_ - (len(R.seeds) - 1) / 2) * 0.05, s=14 if s_ == R.rep else 8,
                  marker="D" if s_ == R.rep else "o", color=cmap(k_ % 10), lw=0, zorder=3)
    z.text(0.02, yi, "%+.3f" % np.mean(dm), fontsize=7, color=INK2, va="center")
    z.axvline(0, color=INK, lw=0.8)
    z.set_yticks(range(len(R.years) + 1))
    z.set_yticklabels([str(y) for y in R.years] + ["2019-2023"])
    z.grid(axis="y", visible=False)
    z.set_xlim(-0.16, 0.16)
    z.set_xlabel("Δ cost ratio against MPC (pp)")
    panel(z, "b", "Zoom: MPC-CPO, %d seeds" % len(R.seeds))
    hh = [Line2D([], [], ls="", marker="o", ms=3.5, color=cmap(k_ % 10), label="seed %d" % s_) if s_ != R.rep else
          Line2D([], [], ls="", marker="D", ms=4, color=cmap(k_ % 10), label="seed %d (selected)" % s_)
          for k_, s_ in enumerate(R.seeds)]
    legend_below(z, handles=hh, ncol=4, columnspacing=0.6, handletextpad=0.1, fontsize=6.5)
    fig.tight_layout(w_pad=1.2)
    save(fig, out, "F01_cost_per_year")


def fig_cost_breakdown(R, out):
    ms = [m for m in METHODS if R.kpis(m)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL2, 2.3))
    x = np.arange(len(ms))
    imp = [mean_std(R, m, "import_cost_k_exact")[0] for m in ms]
    exp = [mean_std(R, m, "export_rev_k_exact")[0] for m in ms]
    h2 = [mean_std(R, m, "h2_correction_k_exact")[0] for m in ms]
    net = [mean_std(R, m, "cost_corr_k_exact")[0] for m in ms]
    a.bar(x, imp, color=SRC["grid"], width=0.6, label="import cost")
    a.bar(x, [-e for e in exp], color=SRC["export"], width=0.6, label="export revenue")
    a.bar(x, h2, bottom=[i if h >= 0 else 0 for i, h in zip(imp, h2)], color=VIOLET, width=0.6,
          label="hydrogen correction")
    a.scatter(x, net, color=INK, s=14, zorder=4, label="corrected cost")
    a.axhline(0, color=INK, lw=0.6)
    a.set_xticks(x)
    a.set_xticklabels([NAME[m] for m in ms], rotation=30, ha="right")
    a.set_ylabel("k per year (5-year mean)")
    legend_below(a, ncol=2)
    a.set_ylim(min(-max(exp) * 1.3, -10), max(imp) * 1.1)
    panel(a, "a", "Annual cost components")
    keys = [("import_MWh_exact", "import", SRC["grid"]), ("export_MWh_exact", "export", SRC["export"]),
            ("EL_in_MWh", "electrolyzer in", SRC["el"]), ("FC_out_MWh", "fuel cell out", SRC["fc"]),
            ("bess_out_MWh", "battery out", SRC["bess"])]
    w = 0.15
    for j, (k, l, col) in enumerate(keys):
        b.bar(x + (j - 2) * w, [mean_std(R, m, k)[0] for m in ms], width=w, color=col, label=l)
    b.set_xticks(x)
    b.set_xticklabels([NAME[m] for m in ms], rotation=30, ha="right")
    b.set_ylabel("MWh per year (5-year mean)")
    legend_below(b, ncol=3)
    b.set_ylim(0, max(mean_std(R, m, "import_MWh_exact")[0] for m in ms) * 1.1)
    panel(b, "b", "Annual energy exchanged and stored")
    fig.tight_layout(w_pad=1.0)
    save(fig, out, "F02_cost_energy_breakdown")


def _c1_hist(run_dir, m, y, s_):
    p = os.path.join(run_dir, "drl", "history_%s_%d_s%d.json" % (m, y, s_))
    if not os.path.exists(p):
        return None
    with io.open(p, encoding="utf-8") as fh:
        return json.load(fh)


def fig_case1_training(R, out):
    # mean and min-max band; (b) training return with the training-year effect removed.
    y = R.years[0]
    seeds = sorted({int(os.path.basename(q).split("_s")[-1][:-5]) for q in
                    glob.glob(os.path.join(R.d, "drl", "history_fpppo_%d_s*.json" % y))})
    H = {m: [h for h in (_c1_hist(R.d, m, y, s_) for s_ in seeds) if h] for m in DRL4}
    H = {m: h for m, h in H.items() if h}
    if not H:
        return
    ent0 = os.path.join(os.path.dirname(R.d), "ppo_ent0")
    He = [h for h in (_c1_hist(ent0, "fpppo", y, s_) for s_ in range(10)) if h]
    # training-year effect: mean return of each training year over every run and episode
    allr = {}
    for hs in list(H.values()) + [He]:
        for h in hs:
            for x in h[1:]:
                allr.setdefault(x["year"], []).append(x["train_return"])
    ym = {k: np.mean(v) for k, v in allr.items()}
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL2, 2.9))
    k = 25
    mk = {"pdppo": dict(marker="o", ms=3.0, mfc="white", markevery=6)}
    def curves(hs):
        ep = [x["ep"] for x in hs[0] if "val_score" in x]
        V = np.array([[x["val_score"] for x in h if "val_score" in x] for h in hs])
        A = np.array([[x["train_return"] - ym[x["year"]] for x in h[1:]] for h in hs])
        A = np.array([np.convolve(r, np.ones(k) / k, "valid") for r in A])
        return ep, V, A
    for m, hs in H.items():
        ep, V, A = curves(hs)
        a.fill_between(ep, V.min(0), V.max(0), color=COLOR[m], alpha=0.12, lw=0)
        a.plot(ep, V.mean(0), LS[m], color=COLOR[m], lw=1.4, **mk.get(m, {}))
        x = np.arange(k, k + A.shape[1])
        b.fill_between(x, A.min(0), A.max(0), color=COLOR[m], alpha=0.12, lw=0)
        b.plot(x, A.mean(0), LS[m], color=COLOR[m], lw=1.4, **mk.get(m, {}))
    if He:
        ep, V, A = curves(He)
        a.plot(ep, V.mean(0), color=INK2, lw=1.0, ls=(0, (1, 1)))
        b.plot(np.arange(k, k + A.shape[1]), A.mean(0), color=INK2, lw=1.0, ls=(0, (1, 1)))
    h0 = list(H.values())[0][0][0]["val_score"]
    a.axhline(h0, color=MUTED, ls="--", lw=1.0)
    a.axhline(R.kpi("mpc", y)["val_score_pct"] if R.kpi("mpc", y) and "val_score_pct" in R.kpi("mpc", y) else np.nan,
              color=COLOR["mpc"], lw=0.8)
    a.set_xlabel("episode (one training year each)")
    a.set_ylabel(r"validation cost ratio $\chi_{plan}$ (%)")
    panel(a, "a", "Validation, 2017-2018 (mean and range over %d seeds)" % len(seeds))
    b.axhline(0, color=INK, lw=0.6)
    b.set_xlabel("episode")
    b.set_ylabel("training return minus year mean (%d-ep. mean)" % k)
    panel(b, "b", "Training return, training-year effect removed")
    fig.tight_layout(w_pad=1.6)
    hh = []
    for m in H:
        kw = {"marker": "o", "ms": 3.0, "mfc": "white"} if m == "pdppo" else {}
        lab = NAME[m] + (" (= FP-PPO)" if m == "pdppo" else "")
        hh.append(Line2D([], [], color=COLOR[m], ls=LS[m], lw=1.4, label=lab, **kw))
    if He:
        hh.append(Line2D([], [], color=INK2, ls=(0, (1, 1)), lw=1.0, label="FP-PPO, no entropy bonus (%d seeds)" % len(He)))
    hh.append(Line2D([], [], color=MUTED, ls="--", lw=1.0, label="MPC clone (episode 0)"))
    fig_legend_below(fig, handles=hh, ncol=3, columnspacing=1.2, fontsize=7.5)
    save(fig, out, "F03_case1_training")


LONG_RUN = os.path.join(HERE, "runs", "mpccpo_100ep", "drl")


def fig_case2_training(R, out):
    # 100-episode continuation of seeds 0-4.
    if not R.seeds:
        return
    from matplotlib.markers import MarkerStyle  # noqa: F401
    fig, (a, c, b) = plt.subplots(1, 3, figsize=(COL2, 2.6), gridspec_kw=dict(width_ratios=[1.1, 1, 0.9]))
    cmap = plt.get_cmap("tab10")
    marks = "osD^vP*Xph"
    v0 = R.history("mpcdrl", s=R.seeds[0])[0]["val_score"]
    curves = []
    for i, s_ in enumerate(R.seeds):
        h = R.history("mpcdrl", s=s_)
        ep = [x["ep"] for x in h if "val_score" in x]
        vs = [x["val_score"] for x in h if "val_score" in x]
        curves.append(vs)
        col = cmap(i % 10)
        a.plot(ep, vs, color=col, lw=0.8, marker=marks[i % 10], ms=2.3, alpha=0.9)
        jj = int(np.argmin(vs))
        a.scatter([ep[jj]], [vs[jj]], s=34, facecolor="none", edgecolor=col, lw=1.0, zorder=4)
        if s_ == R.rep:
            b.plot(range(1, len(h)), [x.get("w_H_mean", 1) for x in h[1:]], color=ORANGE, lw=1.0, label=r"mean $w_H$")
            b.plot(range(1, len(h)), [x.get("w_B_mean", 1) for x in h[1:]], color=BLUE, lw=1.0, label=r"mean $w_B$")
    a.axhline(v0, color=INK, ls="--", lw=1.0)
    a.set_xlabel("episode")
    a.set_ylabel(r"validation $\chi_{plan}$, 2017-2018 (%)")
    panel(a, "a", "Each seed; circles = kept checkpoint")
    C = np.array(curves) - v0
    ep = [x["ep"] for x in R.history("mpcdrl", s=R.seeds[0]) if "val_score" in x]
    n = C.shape[0]
    half = 2.262 * C.std(0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros(C.shape[1])
    c.fill_between(ep, C.mean(0) - half, C.mean(0) + half, color=RED, alpha=0.2, lw=0)
    c.plot(ep, C.mean(0), color=RED, lw=1.4, label="%d seeds, 60 episodes" % n)
    L = []
    for s_ in range(5):
        p = os.path.join(LONG_RUN, "history_mpcdrl_train_s%d.json" % s_)
        if os.path.exists(p):
            with io.open(p, encoding="utf-8") as fh:
                hh_ = json.load(fh)
            L.append([x["val_score"] for x in hh_ if "val_score" in x])
    if L and len({len(x) for x in L}) == 1:
        L = np.array(L) - v0
        epl = np.arange(0, 5 * L.shape[1], 5)
        hl = 2.776 * L.std(0, ddof=1) / np.sqrt(len(L))
        c.fill_between(epl, L.mean(0) - hl, L.mean(0) + hl, color=MUTED, alpha=0.18, lw=0)
        c.plot(epl, L.mean(0), color=INK2, lw=1.0, ls="--", label="seeds 0-4, 100 episodes")
    c.axhline(0, color=INK, lw=0.6)
    c.set_xlabel("episode")
    c.set_ylabel("Δ validation $\\chi_{plan}$ against MPC (pp)")
    legend_below(c, ncol=1, fontsize=7)
    panel(c, "b", "Mean over seeds, 95% band")
    b.axhline(1.0, color=INK, lw=0.6)
    b.set_xlabel("episode")
    b.set_ylabel("mean multiplier over the training year")
    legend_below(b, ncol=2)
    panel(b, "c", "Multipliers explored (seed %d)" % R.rep)
    fig.tight_layout(w_pad=0.9)
    hh = [Line2D([], [], color=cmap(i % 10), marker=marks[i % 10], ms=3, lw=0.8, label="seed %d" % s_)
          for i, s_ in enumerate(R.seeds)] + [Line2D([], [], color=INK, ls="--", lw=1.0, label="MPC (episode 0)")]
    fig_legend_below(fig, handles=hh, ncol=6, columnspacing=0.8, handletextpad=0.3, fontsize=7)
    save(fig, out, "F04_case2_training")


def fig_case2_values(R, out):
    y = int(getattr(R.cfg, "PLOT_YEAR", R.years[0]))
    moved = [s for s in R.seeds if R.kpi("mpcdrl", y, s) and R.kpi("mpcdrl", y, s)["best_episode"] > 0]
    if not moved:
        return
    W = np.stack([R.values(y, s)["w"] for s in moved])
    days = np.arange(1, W.shape[1] + 1)
    fig, axs = plt.subplots(3, 1, figsize=(COL1, 3.9), sharex=True)
    for ax, j, sym, col in ((axs[0], 0, "w_H", ORANGE), (axs[1], 1, "w_B", BLUE)):
        ax.axhline(1.0, color=INK, lw=0.8, ls="--")
        ax.fill_between(days, W[:, :, j].min(0), W[:, :, j].max(0), color=col, alpha=0.18, lw=0)
        med = np.median(W[:, :, j], 0)
        sm = np.convolve(np.pad(med, 3, mode="edge"), np.ones(7) / 7, "valid")
        ax.plot(days, sm, color=col, lw=1.0, alpha=0.7)
        wr = R.values(y, R.rep)["w"][:, j]
        ax.plot(days, np.convolve(np.pad(wr, 3, mode="edge"), np.ones(7) / 7, "valid"), color=INK, lw=1.1)
        ax.set_ylabel("$%s$" % sym)
    panel(axs[0], "a", "Hydrogen value multiplier (%d seeds that moved)" % len(moved))
    panel(axs[1], "b", "Battery value multiplier")
    tm, td = R.trace("mpc", y)["soh2"], R.trace("mpcdrl", y)["soh2"]
    axs[2].plot(days, daily(tm)[:len(days)] / 24 * 100, color=COLOR["mpc"], lw=1.0, label="MPC")
    axs[2].plot(days, daily(td)[:len(days)] / 24 * 100, color=COLOR["mpcdrl"], lw=1.0, ls="--",
                label="MPC-CPO (seed %d)" % R.rep)
    axs[2].axhline(30, color=MUTED, lw=0.6, ls=":")
    axs[2].set_ylabel("tank level (%)")
    panel(axs[2], "c", "Daily mean hydrogen tank level")
    mt = [datetime.date(y, mo, 1).timetuple().tm_yday for mo in range(1, 13)]
    axs[2].set_xticks(mt)
    axs[2].set_xticklabels([datetime.date(y, mo, 1).strftime("%b")[0] for mo in range(1, 13)])
    axs[2].set_xlim(1, days[-1])
    axs[2].set_xlabel(str(y))
    fig.tight_layout(h_pad=0.4)
    hh = [Line2D([], [], color=INK, lw=0.8, ls="--", label="MPC constant ($w=1$)"),
          Patch(facecolor=MUTED, alpha=0.3, lw=0, label="range over seeds"),
          Line2D([], [], color=MUTED, lw=1.0, label="median, 7-day mean"),
          Line2D([], [], color=INK, lw=1.1, label="seed %d, 7-day mean" % R.rep),
          Line2D([], [], color=COLOR["mpc"], lw=1.0, label="MPC tank"),
          Line2D([], [], color=COLOR["mpcdrl"], lw=1.0, ls="--", label="MPC-CPO tank (seed %d)" % R.rep),
          Line2D([], [], color=MUTED, lw=0.6, ls=":", label="reserve")]
    fig_legend_below(fig, handles=hh, ncol=2, columnspacing=0.9, fontsize=7)
    save(fig, out, "F05_case2_learned_values")


def fig_case2_years(R, out):
    if not R.seeds:
        return
    fig, ax = plt.subplots(figsize=(COL1, 2.2))
    cmap = plt.get_cmap("Reds")
    for i, y in enumerate(R.years):
        c0 = R.kpi("mpc", y)
        d = [R.kpi("mpcdrl", y, s)["cost_ratio_pct_exact"] - c0["cost_ratio_pct_exact"] for s in R.seeds]
        dk = np.mean([R.kpi("mpcdrl", y, s)["cost_corr_k_exact"] - c0["cost_corr_k_exact"] for s in R.seeds])
        ax.bar(i, np.mean(d), color=RED, alpha=0.35, width=0.6)
        for j, s in enumerate(R.seeds):
            ax.scatter(i + (j - (len(R.seeds) - 1) / 2) * 0.08, d[j], s=11, lw=0, zorder=3,
                       color=cmap(0.35 + 0.6 * j / max(1, len(R.seeds) - 1)), label=("seed %d" % s) if i == 0 else None)
        ax.text(i, 1.0, "%+.1f k" % dk, ha="center", va="bottom", fontsize=6.2, color=INK2,
                transform=matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes))
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(R.years)))
    ax.set_xticklabels(R.years)
    ax.set_ylabel("Δ cost ratio against MPC (pp)")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, max(hi, 0.03))
    ax.set_xlabel("test year")
    hh = ax.get_legend_handles_labels()[0] + [Patch(facecolor=RED, alpha=0.35, lw=0, label="mean over seeds")]
    legend_below(ax, handles=hh, ncol=6, handletextpad=0.2, columnspacing=0.6, fontsize=5.9)
    fig.tight_layout()
    save(fig, out, "F06_case2_per_year")


def daily_corr(R, m, y, s_=None):
    """Daily tank-corrected cost (cu): net grid cost on the exact network plus the hydrogen drawn
    from the tank that day at the reference price; the days sum to C^corr."""
    c = daily(R.hourly_cost(m, y, s_))
    sh = np.asarray(R.trace(m, y, s_)["soh2"], float)
    e_hd = R.kpi("mpc", y)["plant"]["tank_return_MWh"]
    nd = len(c)
    start = np.r_[0.5, sh[23:24 * nd - 1:24]]
    end = sh[23:24 * nd:24]
    return c + R.pr * e_hd * (start[:nd] - end[:nd])


def fig_daily(R, out):
    ms = [m for m in METHODS if m != "mpc" and R.kpis(m)]
    fig, (a, z) = plt.subplots(1, 2, figsize=(COL2 * 0.72, 2.5))
    base = {y: daily_corr(R, "mpc", y) for y in R.years}
    for i, m in enumerate(ms[::-1]):
        dd = np.concatenate([daily_corr(R, m, y) - base[y] for y in R.years])
        bt, wr = int((dd < -1).sum()), int((dd > 1).sum())
        n = float(len(dd))
        eq = len(dd) - bt - wr
        a.barh(i, bt / n * 100, color=AQUA, height=0.62)
        a.barh(i, eq / n * 100, left=bt / n * 100, color="#d9d8d3", height=0.62)
        a.barh(i, wr / n * 100, left=(bt + eq) / n * 100, color=ORANGE, height=0.62)
        a.text(bt / n * 50, i, "%d" % bt, ha="center", va="center", fontsize=6.5, color="white")
        a.text((bt + eq + wr / 2) / n * 100, i, "%d" % wr, ha="center", va="center", fontsize=6.5, color="white")
    a.set_yticks(range(len(ms)))
    a.set_yticklabels([NAME[m] + (" (s%d)" % R.rep if m == "mpcdrl" else "") for m in ms[::-1]])
    a.set_xlim(0, 100)
    a.set_xlabel("share of the %d test days (%%)" % len(dd))
    a.grid(axis="y", visible=False)
    legend_below(a, handles=[Patch(color=AQUA, label="cheaper"), Patch(color="#d9d8d3", label="equal"),
                      Patch(color=ORANGE, label="more expensive")], ncol=3, fontsize=7)
    panel(a, "a", "Days against MPC (\u00b11 cu)")
    for s_ in R.seeds:
        dd = np.concatenate([daily_corr(R, "mpcdrl", y, s_) - base[y] for y in R.years])
        cum = np.concatenate([[0], np.cumsum(dd)]) / 1e3
        z.plot(np.arange(len(cum)) / 365.25 + R.years[0], cum, color=RED if s_ == R.rep else MUTED,
               lw=1.3 if s_ == R.rep else 0.6, alpha=1 if s_ == R.rep else 0.8, zorder=3 if s_ == R.rep else 2)
    z.axhline(0, color=INK, lw=0.8)
    z.set_xlabel("test period")
    z.set_ylabel("cumulative difference (k cu)")
    z.set_xticks(R.years)
    z.tick_params(axis="x", labelrotation=45)
    legend_below(z, handles=[Line2D([], [], color=RED, lw=1.3, label="seed %d (selected)" % R.rep),
                             Line2D([], [], color=MUTED, lw=0.6, label="other seeds")], ncol=2, fontsize=7)
    panel(z, "b", "MPC-CPO, %d seeds" % len(R.seeds))
    fig.tight_layout(w_pad=0.8)
    save(fig, out, "F07_daily_paired")


def fig_operation(R, out):
    y = OP_DATE.year
    if y not in R.years:
        return
    D0 = (OP_DATE - datetime.date(y, 1, 1)).days * 24
    sl = slice(D0, D0 + 24)
    H = np.arange(24)
    t = R.trace("mpc", y)
    L, pv, wd = t["P_load"][sl] / 1e6, t["P_pv"][sl] / 1e6, t["P_wind"][sl] / 1e6
    F = R.forecast(y)
    fig = plt.figure(figsize=(COL2, 5.6))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.25, 2.0], hspace=0.62)
    top = outer[0].subgridspec(1, 2, wspace=0.42)
    lower = outer[1].subgridspec(2, 2, hspace=0.45, wspace=0.42)
    a = fig.add_subplot(top[0, 0])
    a.plot(H, L, color=INK, label="demand")
    a.plot(H, pv, color=SRC["pv"], label="PV")
    a.plot(H, wd, color=SRC["wind"], label="wind")
    if F is not None:
        f = F[D0, :24]
        for j, col in ((0, INK), (1, SRC["pv"]), (2, SRC["wind"])):
            a.plot(H, f[:, j], color=col, ls=":", lw=1.0)
        a.plot([], [], color=MUTED, ls=":", lw=1.0, label="00:00 forecast")
    a2 = a.twinx()
    a2.step(np.r_[H, 24] - 0.5, np.r_[R.pi, R.pi[-1]], where="post", color=MUTED, lw=0.8)
    a2.set_ylabel("import price (cu/MWh)", color=MUTED, fontsize=7)
    a2.grid(False)
    a2.spines["right"].set_visible(True)
    a.set_ylabel("MW")
    a2.plot([], [], color=MUTED, lw=0.8, label="import price")
    hh = a.get_legend_handles_labels()[0] + [Line2D([], [], color=MUTED, lw=0.8, label="import price (right)")]
    a.set_xlabel("hour of %s" % OP_DATE.strftime("%d %B %Y"))
    legend_below(a, handles=hh, ncol=3, columnspacing=0.8)
    panel(a, "a", "Realized (solid), forecast (dotted), price (grey)")
    b = fig.add_subplot(top[0, 1])
    n = R.network("mpc", y)
    ab, ah = t["act_b"][sl] / 1e6, t["act_h"][sl] / 1e6
    if n is not None:
        ps = n["P_slack"][sl]
        loss = n["loss_p"][sl].sum(1)
    else:
        ps = (t["P_def"][sl] - t["P_curt"][sl]) / 1e6
        loss = np.zeros(24)
    imp, exp = np.clip(ps, 0, None), np.clip(-ps, 0, None)
    pos = [(pv, SRC["pv"], "PV"), (wd, SRC["wind"], "wind"), (np.maximum(ab, 0), SRC["bess"], "battery discharge"),
           (np.maximum(ah, 0), SRC["fc"], "fuel cell"), (imp, SRC["grid"], "grid import")]
    neg = [(-np.minimum(ab, 0), "#8db6ea", "battery charge"), (-np.minimum(ah, 0), SRC["el"], "electrolyzer"),
           (exp, SRC["export"], "grid export"), (loss, "#5a5a5a", "losses")]
    bot = np.zeros(24)
    for v, c, l in pos:
        b.bar(H, v, bottom=bot, color=c, width=0.86, label=l, lw=0)
        bot += v
    nb = np.zeros(24)
    for v, c, l in neg:
        b.bar(H, -v, bottom=-nb, color=c, width=0.86, label=l, lw=0)
        nb += v
    b.step(np.r_[H, 24] - 0.5, np.r_[L, L[-1]], where="post", color=INK, lw=0.9)
    b.axhline(0, color=INK, lw=0.6)
    b.set_ylabel("MW")
    b.plot([], [], color=INK, lw=0.9, label="demand")
    b.set_xlabel("hour of %s" % OP_DATE.strftime("%d %B %Y"))
    legend_below(b, ncol=5, fontsize=5.8, columnspacing=0.7)
    panel(b, "b", "MPC energy balance: sources (+), sinks (-), demand (line)")
    axes = [fig.add_subplot(lower[0, 0]), fig.add_subplot(lower[0, 1]), fig.add_subplot(lower[1, 0]), fig.add_subplot(lower[1, 1])]
    ms = [m for m in ("mpc", "cpo", "mpcdrl") if R.trace(m, y) is not None]
    for m in ms:
        T = R.trace(m, y)
        axes[0].step(H, T["act_b"][sl] / 1e6, LS[m], where="mid", color=COLOR[m], lw=1.0)
        axes[1].step(H, T["act_h"][sl] / 1e6, LS[m], where="mid", color=COLOR[m], lw=1.0)
        axes[2].plot(H, T["soc"][sl], LS[m], color=COLOR[m], lw=1.0)
        axes[3].plot(H, T["soh2"][sl] * 100, LS[m], color=COLOR[m], lw=1.0)
    for ax in axes[:2]:
        ax.axhline(0, color=INK, lw=0.6)
        ax.set_ylabel("MW")
    axes[2].set_ylabel("SoC")
    axes[3].set_ylabel("tank level (%)")
    panel(axes[0], "c", "Battery power (+ discharge)")
    panel(axes[1], "d", "Hydrogen unit (+ fuel cell, - electrolyzer)")
    panel(axes[2], "e", "Battery state of charge")
    panel(axes[3], "f", "Hydrogen tank level")
    for ax in [a, b] + axes:
        ax.set_xlim(-0.6, 23.6)
        ax.set_xticks(range(0, 24, 3))
    for ax in axes[2:]:
        ax.set_xlabel("hour of %s" % OP_DATE.strftime("%d %B %Y"))
    fig_legend_below(fig, handles=[Line2D([], [], color=COLOR[m], ls=LS[m], lw=1.3,
                                          label=NAME[m] + (" (Case 1, seed 0)" if m == "cpo" else
                                                           " (seed %d)" % R.rep if m == "mpcdrl" else ""))
                                   for m in ms], ncol=3, columnspacing=1.2)
    save(fig, out, "F08_operation_day")


def fig_hourly(R, out):
    y = int(getattr(R.cfg, "PLOT_YEAR", R.years[0]))
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 2.2))
    direct = [m for m in ("il",) + tuple(DRL4) if R.trace(m, y) is not None]
    prof = {}
    for m in METHODS:
        t = R.trace(m, y)
        if t is None:
            continue
        n = R.network(m, y)
        h = np.arange(len(t["act_b"])) % 24
        ps = n["P_slack"] if n is not None else (t["P_def"] - t["P_curt"]) / 1e6
        prof[m] = [np.array([np.mean(x[h == i]) for i in range(24)]) for x in (ps, t["act_b"] / 1e6, t["act_h"] / 1e6)]
    lines = [("mpc", BLUE, "-", "MPC"), ("mpcdrl", RED, "-", "MPC-CPO")]
    if direct:
        prof["direct"] = [np.mean([prof[m][j] for m in direct], axis=0) for j in range(3)]
        lines.append(("direct", ORANGE, "--", "MPC clone and Case 1 (mean of %d)" % len(direct)))
    for m, col, ls, lab in lines:
        if m in prof:
            for ax, x in zip(axs, prof[m]):
                ax.plot(range(24), x, ls, color=col, lw=1.1, label=lab)
    a2 = axs[0].twinx()
    a2.step(np.r_[np.arange(24), 24] - 0.5, np.r_[R.pi, R.pi[-1]], where="post", color=MUTED, lw=0.8)
    a2.set_ylabel("import price (cu/MWh)", color=MUTED, fontsize=7)
    a2.tick_params(axis="y", labelsize=6.5, colors=MUTED)
    a2.grid(False)
    a2.spines["right"].set_visible(True)
    for ax, (l, t_) in zip(axs, (("a", "Substation power (+ import)"), ("b", "Battery (+ discharge)"),
                                 ("c", "Hydrogen (+ fuel cell)"))):
        ax.axhline(0, color=INK, lw=0.5)
        ax.set_xlabel("hour of day")
        ax.set_xticks([0, 6, 12, 18, 23])
        panel(ax, l, t_)
    axs[0].set_ylabel("MW, mean over %d" % y)
    fig.tight_layout(w_pad=2.2)
    fig_legend_below(fig, handles=[Line2D([], [], color=c, ls=ls, lw=1.3, label=lab) for _, c, ls, lab in lines]
                     + [Line2D([], [], color=MUTED, lw=0.8, label="import price, (a) right axis")], ncol=4,
                     columnspacing=1.2)
    save(fig, out, "F09_hourly_profiles")


def fig_voltage(R, out):
    y = OP_DATE.year
    n = R.network("mpc", y)
    if n is None:
        return
    D0 = (OP_DATE - datetime.date(y, 1, 1)).days * 24
    V = n["v_exact"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(COL2, 2.5), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    im = a.imshow(V[D0:D0 + 24].T, aspect="auto", origin="lower", cmap=DIV, norm=TwoSlopeNorm(1.0, 0.95, 1.05),
                  extent=[-0.5, 23.5, 0.5, 33.5], interpolation="nearest")
    a.set_yticks([1, 18, 22, 25, 33])
    for yb in SECTIONS[0]:
        a.axhline(yb, color="white", lw=0.6)
    a.set_xlabel("hour")
    a.set_ylabel("bus")
    a.grid(False)
    cb = fig.colorbar(im, ax=a, fraction=0.06, pad=0.02)
    cb.set_label("V (pu)", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    panel(a, "a", "MPC, %s, nonlinear DistFlow" % OP_DATE.strftime("%d %b"))
    x = np.arange(1, 34)
    segs = [np.arange(1, 34)]
    for hh, col in zip(VOLT_HOURS, ["#123a6b", AQUA, YELLOW, RED]):
        for k_, sg in enumerate(segs):
            b.plot(sg, V[D0 + hh][sg - 1], color=col, lw=1.0, marker="o", ms=1.8,
                   label="%02d:00" % hh if k_ == 0 else None)
    ms = [m for m in ("mpc", "cpo", "mpcdrl") if R.network(m, y) is not None]
    for m in ms:
        Vm = R.network(m, y)["v_exact"]
        for k_, sg in enumerate(segs):
            c.plot(sg, Vm.min(0)[sg - 1], LS[m], color=COLOR[m], lw=0.9, marker="o", ms=1.4,
                   label=NAME[m] if k_ == 0 else None)
            c.plot(sg, Vm.max(0)[sg - 1], LS[m], color=COLOR[m], lw=0.9, marker="o", ms=1.4)
    allv = np.concatenate([R.network(m, y)["v_exact"].ravel() for m in ms])
    lo, hi = min(0.925, allv.min() - 0.02), max(1.06, allv.max() + 0.005)
    for ax in (b, c):
        for lim in (0.95, 1.05):
            ax.axhline(lim, color=RED, lw=0.8, ls="--")
        for xb in SECTIONS[0]:
            ax.axvline(xb, color=MUTED, lw=0.5, ls=":")
        for xc, lab in SECTIONS[1]:
            ax.text(xc, 1.01, lab, ha="center", va="bottom", fontsize=6.0, color=INK2,
                    transform=ax.get_xaxis_transform(), clip_on=False)
        ax.set_xticks([1, 6, 12, 18, 22, 25, 33])
        ax.set_xlim(0.5, 33.5)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("bus")
    b.set_ylabel("V (pu)")
    b.plot([], [], color=RED, lw=0.8, ls="--", label="limits")
    legend_below(b, ncol=3, columnspacing=0.7, fontsize=6.0)
    panel(b, "b", "Profiles along the feeder, MPC")
    legend_below(c, ncol=3, columnspacing=0.7, fontsize=6.0)
    panel(c, "c", "%d min-max envelope, %d h" % (y, len(V)))
    for ax in (a, b, c):
        ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=8, pad=11)
    fig.tight_layout(w_pad=0.9)
    save(fig, out, "F10_voltage")


def fig_voltage_duration(R, out):
    y = int(getattr(R.cfg, "PLOT_YEAR", R.years[0]))
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL2, 2.2))
    for m in METHODS:
        n = R.network(m, y)
        if n is None:
            continue
        v = n["v_exact"][:, 1:]
        pct = np.linspace(0, 100, len(v))
        a.plot(pct, np.sort(v.max(1))[::-1], LS[m], color=COLOR[m], lw=1.0, label=NAME[m])
        b.plot(pct, np.sort(v.min(1)), LS[m], color=COLOR[m], lw=1.0, label=NAME[m])
    a.axhline(1.05, color=RED, ls="--", lw=0.8)
    b.axhline(0.95, color=RED, ls="--", lw=0.8)
    a.set_ylabel("highest bus voltage (pu)")
    b.set_ylabel("lowest bus voltage (pu)")
    for ax in (a, b):
        ax.set_xlabel("share of hours of %d (%%)" % y)
    panel(a, "a", "Duration curve of the highest voltage")
    panel(b, "b", "Duration curve of the lowest voltage")
    fig.tight_layout(w_pad=1.0)
    fig_legend_below(fig, handles=[Line2D([], [], color=COLOR[m], ls=LS[m], lw=1.3, label=NAME[m]) for m in METHODS]
                     + [Line2D([], [], color=RED, ls="--", lw=0.8, label="limit")], ncol=7, columnspacing=1.0)
    save(fig, out, "F11_voltage_duration")


def fig_power(R, out):
    y = OP_DATE.year
    n, t = R.network("mpc", y), R.trace("mpc", y)
    if n is None:
        return
    D0 = (OP_DATE - datetime.date(y, 1, 1)).days * 24
    P, Q = n["P_br"][D0:D0 + 24], n["Q_br"][D0:D0 + 24]
    S = float(R.cfg.S_CONV_MVA)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(COL2, 2.4), gridspec_kw=dict(width_ratios=[1, 1, 0.95]))
    for ax, X, lab, let, tt in ((a, P, "P (MW)", "a", "Branch active power, MPC"),
                                (b, Q, "Q (Mvar)", "b", "Branch reactive power, MPC")):
        lim = np.abs(X).max()
        im = ax.imshow(X.T, aspect="auto", origin="lower", cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim),
                       extent=[-0.5, 23.5, 1.5, 33.5], interpolation="nearest")
        ax.set_yticks([2, 18, 22, 25, 33])
        ax.set_xlabel("hour")
        ax.set_ylabel("receiving bus of branch")
        ax.grid(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.06, pad=0.02,
                          format=matplotlib.ticker.FuncFormatter(lambda v, _: "$%.1f$" % v if abs(v) > 1e-9 else "$0$"))
        cb.set_label(lab + ", + toward load", fontsize=7.5)
        cb.ax.tick_params(labelsize=7)
        panel(ax, let, tt)
    ph, qh = t["act_h"] / 1e6, t["qh"]
    th = np.linspace(0, 2 * np.pi, 200)
    c.plot(S * np.cos(th), S * np.sin(th), color=INK, lw=0.8, label=r"limit $S_{conv}$")
    c.scatter(ph, qh, s=1.2, color=BLUE, alpha=0.25, lw=0, rasterized=True, label=str(y))
    c.scatter(ph[D0:D0 + 24], qh[D0:D0 + 24], s=8, color=RED, lw=0, zorder=3, label=OP_DATE.strftime("%d %b"))
    c.set_aspect("equal")
    c.set_xlim(-1.15 * S, 1.15 * S)
    c.set_ylim(-1.15 * S, 1.15 * S)
    c.set_xlabel(r"$p_H$ (MW, + fuel cell)")
    c.set_ylabel(r"$q_H$ (Mvar)")
    hh = [Line2D([], [], color=INK, lw=0.8, label=r"limit $S_{conv}$"),
          Line2D([], [], ls="", marker="o", ms=2.5, color=BLUE, alpha=0.6, label=str(y)),
          Line2D([], [], ls="", marker="o", ms=3.0, color=RED, label=OP_DATE.strftime("%d %b"))]
    legend_below(c, handles=hh, ncol=3, handletextpad=0.3, columnspacing=0.7)
    panel(c, "c", "Converter operating points, %d" % y)
    fig.tight_layout(w_pad=0.6)
    save(fig, out, "F12_power_flows")


def fig_substation(R, out):
    y = int(getattr(R.cfg, "PLOT_YEAR", R.years[0]))
    n = R.network("mpc", y)
    if n is None:
        return
    D0 = (OP_DATE - datetime.date(OP_DATE.year, 1, 1)).days * 24
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(COL2, 2.2))
    for m in METHODS:
        nm = R.network(m, y)
        if nm is None:
            continue
        ps = nm["P_slack"]
        a.plot(np.linspace(0, 100, len(ps)), np.sort(ps)[::-1], LS[m], color=COLOR[m], lw=1.0, label=NAME[m])
        if OP_DATE.year == y:
            b.step(range(24), ps[D0:D0 + 24], LS[m], where="mid", color=COLOR[m], lw=1.0)
    a.axhline(0, color=INK, lw=0.6)
    a.set_xlabel("share of hours (%)")
    a.set_ylabel("substation power (MW, + import)")
    panel(a, "a", "Duration curve, %d" % y)
    b.axhline(0, color=INK, lw=0.6)
    b.set_xlabel("hour of %s" % OP_DATE.strftime("%d %b"))
    b.set_ylabel("MW")
    b.set_xticks(range(0, 24, 3))
    panel(b, "b", "Substation power on the day")
    loss = n["loss_p"].sum(0)
    c.bar(np.arange(2, 34), loss, color=BLUE, width=0.7)
    c.set_xlabel("receiving bus of branch")
    c.set_ylabel("losses (MWh / yr)")
    c.set_xticks([2, 6, 12, 18, 22, 25, 33])
    panel(c, "c", "Branch losses, MPC, %d" % y)
    fig.tight_layout(w_pad=0.6)
    fig_legend_below(fig, handles=[Line2D([], [], color=COLOR[m], ls=LS[m], lw=1.3, label=NAME[m]) for m in METHODS],
                     ncol=6, columnspacing=1.0, title="(a)-(b)", title_fontsize=6.3)
    save(fig, out, "F13_substation_losses")


def fig_monthly(R, out):
    y = int(getattr(R.cfg, "PLOT_YEAR", R.years[0]))
    t = R.trace("mpc", y)
    n = R.network("mpc", y)
    days = [(datetime.date(y, mo, 1) - datetime.date(y, 1, 1)).days * 24 for mo in range(1, 13)] + [len(t["P_load"])]
    ps = n["P_slack"] if n is not None else (t["P_def"] - t["P_curt"]) / 1e6
    ser = {"PV": t["P_pv"] / 1e6, "wind": t["P_wind"] / 1e6, "battery out": np.clip(t["act_b"], 0, None) / 1e6,
           "fuel cell": np.clip(t["act_h"], 0, None) / 1e6, "grid import": np.clip(ps, 0, None)}
    neg = {"battery in": np.clip(-t["act_b"], 0, None) / 1e6, "electrolyzer": np.clip(-t["act_h"], 0, None) / 1e6,
           "grid export": np.clip(-ps, 0, None)}
    cols = {"PV": SRC["pv"], "wind": SRC["wind"], "battery out": SRC["bess"], "fuel cell": SRC["fc"],
            "grid import": SRC["grid"], "battery in": "#8db6ea", "electrolyzer": SRC["el"], "grid export": SRC["export"]}
    M = np.arange(1, 13)
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL2, 2.4), gridspec_kw=dict(width_ratios=[1.4, 1]))
    bot = np.zeros(12)
    for k, v in ser.items():
        e = np.array([v[days[i]:days[i + 1]].sum() for i in range(12)])
        a.bar(M, e, bottom=bot, color=cols[k], width=0.8, label=k, lw=0)
        bot += e
    nb = np.zeros(12)
    for k, v in neg.items():
        e = np.array([v[days[i]:days[i + 1]].sum() for i in range(12)])
        a.bar(M, -e, bottom=-nb, color=cols[k], width=0.8, label=k, lw=0)
        nb += e
    ld = np.array([t["P_load"][days[i]:days[i + 1]].sum() / 1e6 for i in range(12)])
    a.plot(M, ld, color=INK, marker="o", ms=2.5, lw=1.0, label="demand")
    a.axhline(0, color=INK, lw=0.6)
    a.set_xticks(M)
    a.set_xticklabels([datetime.date(y, mo, 1).strftime("%b")[0] for mo in M])
    a.set_ylabel("MWh per month")
    a.set_xlabel("month of %d" % y)
    legend_below(a, ncol=5, fontsize=5.8, columnspacing=0.7)
    panel(a, "a", "MPC monthly energy balance, %d" % y)
    for m in METHODS:
        T = R.trace(m, y)
        if T is None:
            continue
        b.plot(np.arange(len(T["soh2"])) / 24.0, T["soh2"] * 100, LS[m], color=COLOR[m], lw=0.9, label=NAME[m])
    b.axhline(30, color=MUTED, lw=0.6, ls=":")
    b.set_xlabel("day of %d" % y)
    b.set_ylabel("tank level (%)")
    b.plot([], [], color=MUTED, lw=0.6, ls=":", label="reserve")
    legend_below(b, ncol=3, fontsize=5.8, columnspacing=0.7)
    panel(b, "b", "Hydrogen tank over the year")
    fig.tight_layout(w_pad=1.0)
    save(fig, out, "F14_monthly_tank")


def fig_sizing(R, out):
    p = os.path.join(R.d, "sizing_screen.csv")
    if not os.path.exists(p):
        return
    rows = np.genfromtxt(p, delimiter=",", names=True)
    c = R.cfg
    fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.3), sharey=True)
    for ax, wb in zip(axs, (25, 24)):
        for pb, mk in zip((33, 30, 26, 19, 3), ("o", "s", "^", "v", "D")):
            sel = (rows["pv_bus"] == pb) & (rows["wind_bus"] == wb)
            ax.scatter(rows["res_pct"][sel], rows["over_pct"][sel], s=14, marker=mk, label="PV at bus %d" % pb, alpha=0.8)
        me = (rows["pv_bus"] == c.LAYOUT["PV"]) & (rows["wind_bus"] == c.LAYOUT["WIND"]) & \
             (np.isclose(rows["pv_MWp"], c.PV_MWP)) & (np.isclose(rows["wind_MW"], c.WIND_MW))
        if c.LAYOUT["WIND"] == wb and me.any():
            ax.scatter(rows["res_pct"][me], rows["over_pct"][me], s=90, facecolor="none", edgecolor=RED, lw=1.4,
                       label="chosen plant", zorder=5)
        ax.set_xlabel("renewable energy / demand (%)")
        panel(ax, "a" if wb == 25 else "b", "Wind at bus %d" % wb)
    axs[0].set_ylabel("hours above 1.05 pu, no control (%)")
    fig.tight_layout(w_pad=0.8)
    hh, ll = axs[1].get_legend_handles_labels()
    fig_legend_below(fig, handles=hh, ncol=6, columnspacing=1.0)
    save(fig, out, "F15_sizing_screen")


# ───────────────────────────────────────────────────────────── main
def fig_value_concept(R, out):
    """Terminal value of stored hydrogen and one week of daily multipliers (best-validation seed)."""
    E_HD, a_lo, a_hi, s_res = 280.73, 1.5, 0.5, 0.3
    S = np.linspace(0, 1, 301)
    VH = E_HD * np.minimum(a_lo * S, a_hi * S + (a_lo - a_hi) * s_res)
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL2, 2.4), gridspec_kw=dict(width_ratios=[1, 1.35]))
    a.fill_between(S * 100, VH / 3, VH * 3, color=RED, alpha=0.12, lw=0, label=r"range $w_H\in[1/3,\,3]$")
    for w, ls, lab in ((3, "--", r"$w_H=3$"), (1, "-", r"$w_H=1$ (MPC)"), (1 / 3, ":", r"$w_H=1/3$")):
        a.plot(S * 100, w * VH, ls, color=RED if w != 1 else BLUE, lw=1.3, label=lab)
    a.axvline(s_res * 100, color=INK2, lw=0.8, ls="-.", label=r"reserve $s_{res}$")
    a.set_xlabel(r"end-of-day tank level $S_{H,K}$ (%)")
    a.set_ylabel(r"terminal value $w_H V_H$ (MWh-equivalent)")
    a.set_xlim(0, 100)
    a.set_ylim(0, 720)
    legend_below(a, ncol=3, columnspacing=0.8)
    panel(a, "a", "Terminal value of stored hydrogen")
    y = OP_DATE.year
    v = R.values(y, R.rep)
    if v is not None:
        w = v["w"]
        d0 = (OP_DATE - datetime.date(y, 1, 1)).days - 2
        nd = 7
        days = np.arange(nd)
        for j, col, lab in ((0, RED, r"$w_H$ (hydrogen)"), (1, BLUE, r"$w_B$ (battery)")):
            yy = w[d0:d0 + nd, j]
            b.step(np.r_[days, nd] * 24, np.r_[yy, yy[-1]], where="post", color=col, lw=1.4, label=lab)
            b.plot(days * 24, yy, "o", color=col, ms=3.0)
        b.axhline(1.0, color=INK, lw=0.8, ls="--", label="MPC constants ($w=1$)")
        for k in range(nd + 1):
            b.axvline(k * 24, color=MUTED, lw=0.5, ls=":")
        b.set_xticks(np.arange(0, nd * 24 + 1, 24))
        b.set_xticklabels([(datetime.date(y, 1, 1) + datetime.timedelta(days=int(d0 + k))).strftime("%d %b")
                           for k in range(nd + 1)])
        b.set_xlim(0, nd * 24)
        lo, hi = float(w[d0:d0 + nd].min()), float(w[d0:d0 + nd].max())
        b.set_ylim(min(0.95, lo - 0.08), max(1.05, hi + 0.08))
        b.set_xlabel("day of %d (one action per day at 00:00; MPC horizon $k=1,\\dots,24$ h)" % y)
        b.set_ylabel("value multiplier")
        legend_below(b, ncol=3, columnspacing=1.0)
        panel(b, "b", "Daily actions of the CDRL agent (seed %d)" % R.rep)
    fig.tight_layout(w_pad=1.2)
    save(fig, out, "F00_value_concept")


# figures used by the manuscript, under the names main.tex includes
def main():
    if len(sys.argv) > 1:
        run = sys.argv[1]
    else:
        spec = importlib.util.spec_from_file_location("cfg", os.path.join(HERE, "config.py"))
        cfg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cfg)
        run = cfg.RUN_NAME
    run_dir = run if os.path.isdir(run) else os.path.join(HERE, "runs", run)
    R = Run(run_dir)
    res = os.path.join(run_dir, "Results")
    figs, tabs = os.path.join(res, "figures"), os.path.join(res, "tables")
    print("run %s, test years %s, MPC-CPO seeds %s (figures use seed %d, best on validation)"
          % (os.path.basename(run_dir), R.years, R.seeds, R.rep))
    nums = {"run": os.path.basename(run_dir), "years": R.years, "seeds": R.seeds, "rep_seed": R.rep,
            "op_date": str(OP_DATE)}
    tables(R, tabs, nums)
    print("  tables T1-T8")
    for f in (fig_value_concept, fig_cost_years, fig_cost_breakdown, fig_case1_training, fig_case2_training, fig_case2_values,
              fig_case2_years, fig_daily, fig_operation, fig_hourly, fig_voltage, fig_voltage_duration,
              fig_power, fig_substation, fig_monthly, fig_sizing):
        try:
            f(R, figs)
        except Exception as e:                                       # noqa: BLE001
            print("  SKIPPED %s: %s" % (f.__name__, e))
    with io.open(os.path.join(res, "numbers.json"), "w", encoding="utf-8") as fh:
        json.dump(nums, fh, indent=1, default=float)
    print("\nmain table (five-year means, exact network):")
    for m, r in nums["main"].items():
        print("  %-8s cost %7.1f k  ratio %7.3f %%  d %+7.3f pp  SS %6.2f %%  kappa %7.3f %%"
              % (NAME[m], r["cost_corr_k_exact"], r["cost_ratio_pct_exact"], r["d_ratio_pp"],
                 r["self_sufficiency_pct_exact"], r["kappa_exact_pct"]))
    print("\nwritten to %s" % res)


if __name__ == "__main__":
    main()
