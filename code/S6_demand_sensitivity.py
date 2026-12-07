import argparse
import io
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
import core        # noqa: E402
import extra_runs as X   # noqa: E402

PROFILES = [("evening", "evening peak (19:00)"), ("scale0.8", "demand -20 %"),
            ("scale1.2", "demand +20 %")]
EXACT = "cost_ratio_pct_exact"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="evening profile, 2020, seed 0 only")
    a = ap.parse_args()
    cfg = core.load_config(os.path.join(HERE, "config.py"))
    run_dir = os.path.join(HERE, "runs", cfg.RUN_NAME)
    if not os.path.exists(os.path.join(run_dir, "drl", "agent_mpcdrl_s0.pt")):
        raise SystemExit("run S1 and S3 first (no MPC-CPO policy in runs/%s/drl)" % cfg.RUN_NAME)
    out = os.path.join(run_dir, "sensitivity" + ("_quick" if a.quick else ""))
    os.makedirs(out, exist_ok=True)
    log = X.logger(os.path.join(out, "S6.log"))
    workers = a.workers or max(1, min(12, (os.cpu_count() or 4) - 2))
    years = [2020] if a.quick else list(cfg.DRL_TEST_YEARS)
    seeds = [0] if a.quick else [s for s in range(10) if os.path.exists(
        os.path.join(run_dir, "drl", "agent_mpcdrl_s%d.pt" % s))]
    profiles = PROFILES[:1] if a.quick else PROFILES
    log("Demand sensitivity, run %s, seeds %s, %d workers" % (cfg.RUN_NAME, seeds, workers))

    def t_mpc(p, y):
        return {"policy": "fixed", "a": [0.0, 0.0], "demand": p, "year": y, "exact": True}

    def t_cpo(p, y, s):
        return {"policy": "mpcdrl", "seed": s, "demand": p, "year": y, "exact": True}

    tasks = []
    for p, _ in profiles:
        for y in years:
            tasks.append(t_mpc(p, y))
            tasks += [t_cpo(p, y, s) for s in seeds]

    # base case from the main run
    base = {"mpc": {y: core.read_json(os.path.join(run_dir, "mpc", "kpi_%d.json" % y)) for y in years},
            "cpo": {(y, s): core.read_json(os.path.join(run_dir, "drl", "result_mpcdrl_%d_s%d.json"
                                                         % (y, s))) for y in years for s in seeds}}
    for y in years:                       # peak and peak hour of the base demand, from the S1 trace
        tr = np.load(os.path.join(run_dir, "mpc", "trace_%d.npz" % y))
        base["mpc"][y].update(X.load_shape(tr["P_load"]))
    rep = min(seeds, key=lambda s: base["cpo"][(years[0], s)].get("val_score_pct", np.inf))

    head = ["Demand profile", "demand (GWh/yr)", "peak (MW)", "peak hour", "MPC (%)", "MPC-CPO mean (%)",
            "Δ mean (pp)", "seed-years better", "MPC-CPO seed %d (%%)" % rep, "Δ seed %d (pp)" % rep,
            "κ_V exact min (%)"]
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    tex, summary = [], {"seeds": seeds, "rep_seed": rep, "years": years, "rows": {}}
    for p, name in [("base", "base (peak 12:00)")] + profiles:
        if p == "base":
            km = base["mpc"]
            kc = base["cpo"]
        else:
            km = {y: res[X.key_of(t_mpc(p, y))] for y in years}
            kc = {(y, s): res[X.key_of(t_cpo(p, y, s))] for y in years for s in seeds}
        m = np.array([km[y][EXACT] for y in years])
        c = np.array([[kc[(y, s)][EXACT] for s in seeds] for y in years])        # (years, seeds)
        better = int((c < m[:, None] - 1e-6).sum())
        cr = np.array([kc[(y, rep)][EXACT] for y in years])
        load = np.mean([km[y]["load_MWh"] for y in years]) / 1e3
        peak = max(km[y]["load_peak_MW"] for y in years)
        ph = int(np.median([km[y]["load_peak_hour"] for y in years]))
        kap = min([km[y]["kappa_exact_pct"] for y in years] + [kc[k]["kappa_exact_pct"] for k in kc])
        cells = [name, "%.1f" % load, "%.2f" % peak, "%02d:00" % ph, "%.3f" % m.mean(),
                 "%.3f" % c.mean(), "%+.3f" % (c.mean() - m.mean()), "%d/%d" % (better, c.size),
                 "%.3f" % cr.mean(), "%+.3f" % (cr.mean() - m.mean()), "%.2f" % kap]
        md.append("| " + " | ".join(cells) + " |")
        tex.append(" & ".join(x.replace("%", r"\%") for x in cells) + r" \\")
        summary["rows"][p] = dict(name=name, load_GWh=load, peak_MW=peak, peak_hour=ph, mpc=m.mean(), cpo_mean=c.mean(),
                                  d_mean_pp=c.mean() - m.mean(), better=better, n=int(c.size),
                                  cpo_rep=cr.mean(), d_rep_pp=cr.mean() - m.mean(), kappa_min=kap,
                                  mpc_per_year=dict(zip(years, m.tolist())),
                                  cpo_mean_per_year=dict(zip(years, c.mean(1).tolist())))
    note = ("Corrected cost ratio (%%) on the exact network, mean of test years %s. MPC-CPO: the "
            "policies trained in S3 on the base demand, not retrained. Seed %d is the one selected "
            "on validation." % (years, rep))
    with io.open(os.path.join(out, "S6_demand_sensitivity.md"), "w", encoding="utf-8") as fh:
        fh.write(note + "\n\n" + "\n".join(md) + "\n")
    with io.open(os.path.join(out, "S6_demand_sensitivity.tex"), "w", encoding="utf-8") as fh:
        fh.write("% " + note + "\n" + "\n".join(tex) + "\n")
    core.dump_json(summary, os.path.join(out, "S6_summary.json"))
    log(note)
    for l in md:
        log(l)


if __name__ == "__main__":
    main()
