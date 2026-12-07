import glob
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
import core  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

METHODS = [("mpc", "MPC"), ("il", "MPC clone"), ("fpppo", "FP-PPO"), ("pdppo", "PD-PPO"),
           ("focops", "FOCOPS"), ("cpo", "CPO"), ("mpcdrl", "MPC-CPO")]
NAME = dict(METHODS)
COLOR = {"mpc": "#2166ac", "il": "#eb6834", "fpppo": "#c5a100", "pdppo": "#c51b7d", "focops": "#6a3d9a",
         "cpo": "#1b9e9e", "mpcdrl": "#d6301d"}
KEYS = [("cost_corr_k_exact", "cost (k)", 1), ("cost_ratio_pct_exact", "cost ratio (%)", 3),
        ("import_MWh_exact", "import (MWh)", 0), ("export_MWh_exact", "export (MWh)", 0),
        ("self_sufficiency_pct_exact", "self-suff. (%)", 2), ("kappa_exact_pct", "kappa_V (%)", 3),
        ("v_min_exact", "Vmin (pu)", 3), ("v_max_exact", "Vmax (pu)", 3),
        ("loss_MWh", "losses (MWh)", 0), ("EL_in_MWh", "EL in (MWh)", 0),
        ("FC_out_MWh", "FC out (MWh)", 0), ("bess_out_MWh", "BESS out (MWh)", 0)]
plt.rcParams.update({"font.family": "serif", "font.size": 9, "savefig.dpi": 200,
                     "savefig.bbox": "tight", "axes.grid": True, "grid.alpha": 0.3})


def load(run_dir, years):
    rows = []
    for y in years:
        p = os.path.join(run_dir, "mpc", "kpi_%d.json" % y)
        if os.path.exists(p):
            rows.append(dict(core.read_json(p), method="mpc", year=y, seed=0))
    for p in glob.glob(os.path.join(run_dir, "drl", "result_*_*_s*.json")):
        k = core.read_json(p)
        f = os.path.basename(p)[len("result_"):-5].split("_")
        algo, y, s = f[0], int(f[1]), int(f[2][1:])
        if algo in NAME and y in years:
            rows.append(dict(k, method=algo, year=y, seed=s))
    return rows


def table(rows, years):
    """Five-year mean per method (and per seed for MPC-CPO: mean and std over seeds)."""
    out = []
    mpc = {r["year"]: r for r in rows if r["method"] == "mpc"}
    for key, name in METHODS:
        rs = [r for r in rows if r["method"] == key]
        if not rs:
            continue
        seeds = sorted({r["seed"] for r in rs})
        per_seed = []
        for s in seeds:
            ys = {r["year"]: r for r in rs if r["seed"] == s}
            if all(y in ys for y in years):
                per_seed.append(ys)
        if not per_seed:
            continue
        row = {"method": name, "key": key, "seeds": len(per_seed)}
        for k, _, _ in KEYS:
            vals = [np.mean([ys[y].get(k, np.nan) for y in years]) for ys in per_seed]
            row[k] = float(np.mean(vals))
            row[k + "_std"] = float(np.std(vals)) if len(vals) > 1 else 0.0
        if mpc and all(y in mpc for y in years):
            d = [np.mean([ys[y]["cost_ratio_pct_exact"] - mpc[y]["cost_ratio_pct_exact"]
                          for y in years]) for ys in per_seed]
            dk = [np.mean([ys[y]["cost_corr_k_exact"] - mpc[y]["cost_corr_k_exact"]
                           for y in years]) for ys in per_seed]
            row["d_ratio_pp"], row["d_cost_k"] = float(np.mean(d)), float(np.mean(dk))
        out.append(row)
    return out


def write_tables(res, summ, rows, years):
    cols = ["method", "seeds", "d_cost_k", "d_ratio_pp"] + [k for k, _, _ in KEYS]
    heads = ["Method", "seeds", "dCost vs MPC (k/yr)", "dRatio (pp)"] + [n for _, n, _ in KEYS]
    with io.open(os.path.join(res, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("Five-year means over the test years %s (exact network). Cost = corrected "
                 "operating cost per year; ratio = cost / cost of buying the whole load.\n\n"
                 % years)
        fh.write("| " + " | ".join(heads) + " |\n|" + "---|" * len(heads) + "\n")
        for r in summ:
            cells = []
            for c, (k) in zip(cols, cols):
                v = r.get(c, "")
                if isinstance(v, float):
                    dig = dict((kk, d) for kk, _, d in KEYS).get(c, 3)
                    s = ("%." + str(dig) + "f") % v
                    if r["seeds"] > 1 and (c + "_std") in r and r[c + "_std"] > 0:
                        s += " ± " + ("%." + str(dig) + "f") % r[c + "_std"]
                    cells.append(s)
                else:
                    cells.append(str(v))
            fh.write("| " + " | ".join(cells) + " |\n")
    tex_cols = ["cost_corr_k_exact", "cost_ratio_pct_exact", "d_ratio_pp", "import_MWh_exact",
                "export_MWh_exact", "self_sufficiency_pct_exact", "kappa_exact_pct",
                "v_min_exact", "v_max_exact", "loss_MWh"]
    dig = {"cost_corr_k_exact": 1, "cost_ratio_pct_exact": 3, "d_ratio_pp": 3,
           "import_MWh_exact": 0, "export_MWh_exact": 0, "self_sufficiency_pct_exact": 2,
           "kappa_exact_pct": 3, "v_min_exact": 3, "v_max_exact": 3, "loss_MWh": 0}
    with io.open(os.path.join(res, "summary.tex"), "w", encoding="utf-8") as fh:
        fh.write("% Method & cost (k/yr) & cost ratio (%) & Delta vs MPC (pp) & import (MWh) & "
                 "export (MWh) & self-sufficiency (%) & kappa_V (%) & Vmin & Vmax & losses (MWh)\n")
        for r in summ:
            cells = [r["method"]]
            for c in tex_cols:
                v = r.get(c)
                if v is None or (c == "d_ratio_pp" and r["key"] == "mpc"):
                    cells.append("---")
                else:
                    s = ("%." + str(dig[c]) + "f") % v
                    cells.append(("$%+." + str(dig[c]) + "f$") % v if c == "d_ratio_pp" else s)
            fh.write(" & ".join(cells) + " \\\\\n")
    # Case 2 per year
    mpc = {r["year"]: r for r in rows if r["method"] == "mpc"}
    c2 = [r for r in rows if r["method"] == "mpcdrl"]
    if c2 and mpc:
        md = ["| Year | MPC | MPC-CPO mean | std | best seed | Δ mean (pp) | seeds better |",
              "|---|---|---|---|---|---|---|"]
        tex = []
        for y in years:
            v = [r["cost_ratio_pct_exact"] for r in c2 if r["year"] == y]
            if not v or y not in mpc:
                continue
            m0 = mpc[y]["cost_ratio_pct_exact"]
            better = sum(1 for x in v if x < m0 - 1e-6)
            line = (y, m0, np.mean(v), np.std(v), min(v), np.mean(v) - m0, better, len(v))
            md.append("| %d | %.3f | %.3f | %.3f | %.3f | %+.3f | %d/%d |" % line)
            tex.append("%d & %.3f & %.3f & %.3f & %.3f & $%+.3f$ & %d/%d \\\\" % line)
        with io.open(os.path.join(res, "case2_years.md"), "w", encoding="utf-8") as fh:
            fh.write("Corrected cost ratio (%, exact network), lower is better.\n\n" + "\n".join(md) + "\n")
        with io.open(os.path.join(res, "case2_years.tex"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(tex) + "\n")


def save(fig, res, name, cfg):
    for f in getattr(cfg, "FIG_FORMATS", ["png"]):
        fig.savefig(os.path.join(res, "%s.%s" % (name, f)))
    plt.close(fig)


def fig_years(rows, years, res, cfg):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    mpc = {r["year"]: r["cost_ratio_pct_exact"] for r in rows if r["method"] == "mpc"}
    for i, (key, name) in enumerate(METHODS):
        rs = [r for r in rows if r["method"] == key]
        if not rs:
            continue
        ym = [np.mean([r["cost_ratio_pct_exact"] for r in rs if r["year"] == y] or [np.nan])
              for y in years]
        ax[0].plot(years, ym, marker="o", ms=3, color=COLOR[key], label=name,
                   ls=["-", "--", "-", "--", ":", "-.", "-"][i], lw=1.2)
        if key != "mpc" and mpc:
            d = [m - mpc.get(y, np.nan) for m, y in zip(ym, years)]
            ax[1].barh(i, np.nanmean(d), color=COLOR[key], alpha=0.35, height=0.6)
            ax[1].plot(d, [i] * len(d), "o", color=COLOR[key], ms=3)
    ax[0].set_xticks(years)
    ax[0].set_ylabel("cost ratio (% of grid-only cost)")
    ax[0].legend(fontsize=7, ncol=2)
    ax[0].set_title("(a) corrected cost ratio per test year", fontsize=9)
    ax[1].axvline(0, color="0.3", lw=0.8)
    ax[1].set_yticks(range(len(METHODS)))
    ax[1].set_yticklabels([n for _, n in METHODS])
    ax[1].set_xlabel("change against the MPC (pp)")
    ax[1].set_title("(b) bar = mean, dots = years", fontsize=9)
    save(fig, res, "fig_cost_years", cfg)


def fig_training(run_dir, res, cfg):
    hs = sorted(glob.glob(os.path.join(run_dir, "drl", "history_*_*_s*.json")))
    case1 = {}
    for p in hs:
        f = os.path.basename(p)[len("history_"):-5].split("_")
        if f[0] in ("fpppo", "pdppo", "focops", "cpo") and f[0] not in case1:
            case1[f[0]] = core.read_json(p)
    if case1:
        fig, ax = plt.subplots(figsize=(4.2, 2.8))
        for k, h in case1.items():
            e = [x["ep"] for x in h if "val_score" in x]
            v = [x["val_score"] for x in h if "val_score" in x]
            ax.plot(e, v, color=COLOR[k], label=NAME[k], lw=1.1)
        ax.set_xlabel("episode (one training year)")
        ax.set_ylabel("validation cost ratio, 2017-2018 (%)")
        ax.legend(fontsize=7)
        save(fig, res, "fig_case1_training", cfg)
    c2 = sorted(glob.glob(os.path.join(run_dir, "drl", "history_mpcdrl_train_s*.json")))
    if c2:
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
        for p in c2:
            s = int(p[-6:-5]) if p[-6:-5].isdigit() else 0
            h = core.read_json(p)
            e = [x["ep"] for x in h if "val_score" in x]
            v = [x["val_score"] for x in h if "val_score" in x]
            ax[0].plot(e, v, "-o", ms=2.5, lw=1, label="seed %d" % s)
            ew = [x["ep"] for x in h if "w_H_mean" in x]
            if s == 0:
                ax[1].plot(ew, [x["w_H_mean"] for x in h if "w_H_mean" in x], label="mean $w_H$")
                ax[1].plot(ew, [x["w_B_mean"] for x in h if "w_B_mean" in x], label="mean $w_B$")
        h0 = core.read_json(c2[0])
        ax[0].axhline(h0[0]["val_score"], color=COLOR["mpc"], ls="--", lw=1, label="MPC")
        ax[0].set_xlabel("episode")
        ax[0].set_ylabel("validation cost ratio (%)")
        ax[0].legend(fontsize=7)
        ax[1].axhline(1, color="0.3", lw=0.8, ls="--")
        ax[1].set_xlabel("episode")
        ax[1].set_ylabel("multiplier (seed 0)")
        ax[1].legend(fontsize=7)
        save(fig, res, "fig_case2_training", cfg)


def trace_for(run_dir, key, y):
    if key == "mpc":
        p = os.path.join(run_dir, "mpc", "trace_%d.npz" % y)
        n = os.path.join(run_dir, "mpc", "network_%d.npz" % y)
    elif key == "mpcdrl":
        p = os.path.join(run_dir, "drl", "traces", "mpcdrl_%d_s0.npz" % y)
        n = os.path.join(run_dir, "drl", "network_mpcdrl_%d_s0.npz" % y)
    else:
        p = os.path.join(run_dir, "drl", "traces", "%s_%d_s0.npz" % (key, y))
        n = os.path.join(run_dir, "drl", "network_%s_%d_s0.npz" % (key, y))
    if os.path.exists(p) and os.path.exists(n):
        return dict(np.load(p)), dict(np.load(n))
    return None, None


def fig_year(run_dir, res, cfg):
    y = int(getattr(cfg, "PLOT_YEAR", 2020))
    got = {k: trace_for(run_dir, k, y) for k, _ in METHODS}
    got = {k: v for k, v in got.items() if v[0] is not None}
    if not got:
        return
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6))
    for k, (tr, net) in got.items():
        h = np.arange(len(net["P_slack"])) % 24
        ps = np.asarray(net["P_slack"], float)
        ax[0].plot(range(24), [ps[h == i].mean() for i in range(24)], color=COLOR[k], label=NAME[k], lw=1.1)
        ab = np.asarray(tr["act_b"], float) / 1e6
        ah = np.asarray(tr["act_h"], float) / 1e6
        ax[1].plot(range(24), [ab[h == i].mean() for i in range(24)], color=COLOR[k], lw=1.1)
        ax[2].plot(range(24), [ah[h == i].mean() for i in range(24)], color=COLOR[k], lw=1.1)
    pr = np.asarray(cfg.PRICE_IMPORT_24, float)
    a2 = ax[0].twinx()
    a2.step(range(24), pr, where="post", color="0.5", lw=0.8)
    a2.set_ylabel("import price", color="0.5")
    a2.grid(False)
    ax[0].set_title("(a) substation power (+ import)", fontsize=8)
    ax[1].set_title("(b) battery (+ discharge)", fontsize=8)
    ax[2].set_title("(c) hydrogen (+ fuel cell)", fontsize=8)
    for a in ax:
        a.set_xlabel("hour of day")
        a.set_xticks([0, 6, 12, 18, 23])
    ax[0].set_ylabel("MW, mean over %d" % y)
    ax[0].legend(fontsize=6, loc="lower left")
    fig.tight_layout()
    save(fig, res, "fig_hourly_%d" % y, cfg)

    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    for k, (tr, net) in got.items():
        v = np.asarray(net["v_exact"], float)
        ax.plot(range(1, 34), v.min(0), color=COLOR[k], lw=1, label=NAME[k])
        ax.plot(range(1, 34), v.max(0), color=COLOR[k], lw=1)
    ax.axhline(0.95, color="k", ls="--", lw=0.8)
    ax.axhline(1.05, color="k", ls="--", lw=0.8)
    ax.set_xlabel("bus")
    ax.set_ylabel("V (pu), min and max over %d" % y)
    ax.legend(fontsize=6, ncol=3)
    save(fig, res, "fig_voltage_%d" % y, cfg)


def main():
    cfg = core.load_config(os.path.join(HERE, "config.py"))
    run_dir = os.path.join(HERE, "runs", cfg.RUN_NAME)
    res = os.path.join(run_dir, "results")
    os.makedirs(res, exist_ok=True)
    years = list(cfg.MPC_YEARS)
    rows = load(run_dir, years)
    if not rows:
        raise SystemExit("no results in %s yet - run S1 first" % run_dir)
    keys = ["method", "year", "seed"] + [k for k, _, _ in KEYS] + [
        "cost_ratio_pct", "import_MWh", "export_MWh", "R_T", "h2_correction_k_exact",
        "grid_only_cost_k_exact", "violating_hours", "best_episode"]
    with io.open(os.path.join(res, "per_year.csv"), "w", encoding="utf-8") as fh:
        fh.write(",".join(keys) + "\n")
        for r in sorted(rows, key=lambda r: ([k for k, _ in METHODS].index(r["method"]),
                                             r["year"], r["seed"])):
            fh.write(",".join(str(r.get(k, "")) for k in keys) + "\n")
    summ = table(rows, years)
    write_tables(res, summ, rows, years)
    fig_years(rows, years, res, cfg)
    fig_training(run_dir, res, cfg)
    fig_year(run_dir, res, cfg)
    print("Five-year means (exact network), test years %s" % years)
    print("%-9s %5s %10s %10s %10s %9s %9s %8s %9s" % ("method", "seeds", "cost k", "ratio %",
                                                      "d pp", "import", "export", "SS %", "kappa %"))
    for r in summ:
        print("%-9s %5d %10.1f %10.3f %10s %9.0f %9.0f %8.2f %9.3f"
              % (r["method"], r["seeds"], r["cost_corr_k_exact"], r["cost_ratio_pct_exact"],
                 ("%+.3f" % r["d_ratio_pp"]) if "d_ratio_pp" in r and r["key"] != "mpc" else "---",
                 r["import_MWh_exact"], r["export_MWh_exact"], r["self_sufficiency_pct_exact"],
                 r["kappa_exact_pct"]))
    print("\ntables and figures: %s" % res)


if __name__ == "__main__":
    main()
