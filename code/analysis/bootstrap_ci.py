"""Paired daily cost differences against the MPC, with moving-block bootstrap CIs.

python analysis/bootstrap_ci.py [run_dir] [--out DIR]      (default: runs/<RUN_NAME>, DIR = run_dir/stats)
"""
import io
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "lib"))
sys.path.insert(0, HERE)
import core   # noqa: E402
import daily  # noqa: E402

YEARS = [2019, 2020, 2021, 2022, 2023]
METHODS = [("MPC clone", "il"), ("FP-PPO", "fpppo"), ("PD-PPO", "pdppo"),
           ("FOCOPS", "focops"), ("CPO", "cpo"), ("MPC-CPO", "mpcdrl")]


def block_bootstrap_ci(d, block=7, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(d)
    starts = np.arange(n - block + 1)
    nb = int(np.ceil(n / block))
    means = np.empty(n_boot)
    for b in range(n_boot):
        idx = (rng.choice(starts, nb)[:, None] + np.arange(block)).ravel()[:n]
        means[b] = d[idx].mean()
    return np.percentile(means, [2.5, 97.5])


def sign_test(wins, n):
    k = min(wins, n - wins)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def read_json(path):
    with io.open(path, encoding="utf-8") as fh:
        return json.load(fh)


def main():
    args = sys.argv[1:]
    out = None
    if "--out" in args:
        i = args.index("--out")
        out = args[i + 1]
        del args[i:i + 2]
    cfg = core.load_config(os.path.join(ROOT, "config.py"))
    run = args[0] if args else os.path.join(ROOT, "runs", cfg.RUN_NAME)
    cfg = core.load_config(os.path.join(run, "config_used.py"))
    e_hd = float(core.bootstrap(cfg, run)["M2"].E_HD)

    def days(net, trace):
        return daily.daily_corr_k(cfg, np.load(net)["P_slack"], np.load(trace)["soh2"], e_hd)

    def series(algo=None, seed=None):
        out = []
        for y in YEARS:
            if algo is None:
                d = os.path.join(run, "mpc")
                out.append(days(os.path.join(d, "network_%d.npz" % y), os.path.join(d, "trace_%d.npz" % y)))
            else:
                tag = "%s_%d_s%d" % (algo, y, seed)
                d = os.path.join(run, "drl")
                out.append(days(os.path.join(d, "network_%s.npz" % tag), os.path.join(d, "traces", tag + ".npz")))
        return np.concatenate(out)

    def chi(algo, y, seed):
        return read_json(os.path.join(run, "drl", "result_%s_%d_s%d.json" % (algo, y, seed)))["cost_ratio_pct_exact"]

    grid_only = np.mean([read_json(os.path.join(run, "mpc", "kpi_%d.json" % y))["grid_only_cost_k_exact"]
                         for y in YEARS])
    pp = 365.0 / (grid_only / 100.0)
    mpc = series()
    mpc_chi = {y: read_json(os.path.join(run, "mpc", "kpi_%d.json" % y))["cost_ratio_pct_exact"] for y in YEARS}

    rows = []
    for name, algo in METHODS:
        seeds = [s for s in range(10) if os.path.exists(
            os.path.join(run, "drl", "result_%s_%d_s%d.json" % (algo, YEARS[0], s)))]
        if not seeds:
            continue
        groups = [("%s (mean of %d seeds)" % (name, len(seeds)), seeds)]
        if algo == "mpcdrl":
            best = min(seeds, key=lambda s: read_json(os.path.join(
                run, "drl", "result_mpcdrl_%d_s%d.json" % (YEARS[0], s)))["val_score_pct"])
            groups.append(("%s (seed %d, selected on validation)" % (name, best), [best]))
        for label, ss in groups:
            d = np.mean([series(algo, s) for s in ss], 0) - mpc
            lo, hi = block_bootstrap_ci(d)
            diffs = [chi(algo, y, s) - mpc_chi[y] for s in ss for y in YEARS]
            better = sum(x < -1e-4 for x in diffs)
            dearer = sum(x > 1e-4 for x in diffs)
            rows.append((label, d.mean() * pp, lo * pp, hi * pp, better, dearer, len(diffs) - better - dearer,
                         sign_test(better, better + dearer) if better + dearer else 1.0))

    lines = ["Corrected cost ratio against the MPC on the test years %d-%d (%d paired days), pp of the "
             "grid-only cost. CI: 7-day moving-block bootstrap, 10,000 resamples." % (YEARS[0], YEARS[-1], len(mpc)),
             "",
             "| Method | Mean (pp) | 95 % CI (pp) | Seed-years better / dearer / equal | Sign test p |",
             "|---|---|---|---|---|"]
    for r in rows:
        lines.append("| %s | %+.3f | [%+.3f, %+.3f] | %d / %d / %d | %.2f |" % r)
    text = "\n".join(lines) + "\n"
    print(text)
    out = out or os.path.join(run, "stats")
    os.makedirs(out, exist_ok=True)
    with io.open(os.path.join(out, "bootstrap_ci.md"), "w", encoding="utf-8") as fh:
        fh.write(text)


if __name__ == "__main__":
    main()
