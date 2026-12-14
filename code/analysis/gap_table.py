# -*- coding: utf-8 -*-
"""Gap table: every row as the corrected cost ratio chi (%) on the nonlinear DistFlow model, per
test year and as the 2019-2023 mean, with the share of the MPC-to-bound gap each row closes.

Reads the main run (MPC, MPC-CPO, S6 baselines), the sweep cache (sweep.py) and the
perfect-foresight files (perfect_foresight.py). Writes runs/main/analysis/gap_table.{json,md}.

usage: python -B gap_table.py [--anchor W_H,W_B]
"""
import io
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths                                           # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RES = paths.OUT
Y = [2019, 2020, 2021, 2022, 2023]
EX = "cost_ratio_pct_exact"


def rj(p):
    return json.load(io.open(p, encoding="utf-8"))


run_dir = paths.run


def mpc(run="main"):
    return {y: rj(os.path.join(run_dir(run), "mpc", "kpi_%d.json" % y))[EX] for y in Y}


def seeds_of(run):
    d = os.path.join(run_dir(run), "drl")
    return [s for s in range(10) if all(os.path.exists(os.path.join(d, "result_mpcdrl_%d_s%d.json" % (y, s))) for y in Y)]


def cpo(run):
    d = os.path.join(run_dir(run), "drl")
    ss = seeds_of(run)
    if not ss:
        return None
    per = {s: {y: rj(os.path.join(d, "result_mpcdrl_%d_s%d.json" % (y, s)))[EX] for y in Y} for s in ss}
    val = {s: min(h["val_score"] for h in rj(os.path.join(d, "history_mpcdrl_train_s%d.json" % s)) if "val_score" in h)
           for s in ss}
    rep = min(val, key=val.get)
    return {"seeds": ss, "per_seed": per, "val": val, "rep": rep,
            "mean": {y: float(np.mean([per[s][y] for s in ss])) for y in Y},
            "rep_row": per[rep], "seed_means": {s: float(np.mean(list(per[s].values()))) for s in ss}}


def sweep(run, wh, wb, years=Y):
    p = os.path.join(RES, "sweep", "cache.json")
    if not os.path.exists(p):
        return None
    c = rj(p)
    k = ["%d_%.6f_%.6f" % (y, wh, wb) for y in years]
    if not all(x in c for x in k):
        return None
    return {y: c[x][EX] for y, x in zip(years, k)}


def pf(key):
    out = {}
    for y in Y:
        p = os.path.join(RES, "pf_%d.json" % y)
        if not os.path.exists(p):
            return None
        r = rj(p)
        if key not in r:
            return None
        out[y] = r[key]["cost_ratio_pct_exact"] if "cost_ratio_pct_exact" in r[key] else r[key]["cost_ratio_pct"]
    return out


def main():
    a = sys.argv[1:]
    s6 = rj(os.path.join(run_dir("main"), "baselines", "S6_summary.json"))
    rows = []
    m = mpc()
    rows.append(("MPC ($w=1$)", m, "mpc"))
    c = cpo("main")
    if c:
        n = {5: "five", 10: "ten"}.get(len(c["seeds"]), str(len(c["seeds"])))
        rows.append(("MPC-CPO (%s-seed mean)" % n, c["mean"], "cpo"))
        rows.append(("MPC-CPO (seed %d, selected)" % c["rep"], c["rep_row"], "cpo_rep"))
    for name, key in (("MPC, 48~h horizon", "MPC, 48 h horizon"),
                      ("Tuned fixed ($w_H=%.2f$, $w_B=%.2f$)" % (s6["settings"]["best_fixed"]["w_H"],
                                                                 s6["settings"]["best_fixed"]["w_B"]), "MPC, optimized fixed values"),
                      ("Seasonal", "MPC, seasonal values")):
        rows.append((name, {y: s6["rows"][key]["per_year"][str(y)] for y in Y}, key))
    wv = os.path.join(RES, "water_value.json")
    if os.path.exists(wv):
        wv = rj(wv)
        rows.append(("Perfect-foresight dual heuristic ($w_H=%.2f$, $w_B=%.2f$)" % tuple(wv["w_used"]),
                     {y: wv["test_pct"][str(y)] for y in Y}, "water_value"))
    if "--anchor" in a:
        wh, wb = (float(v) for v in a[a.index("--anchor") + 1].split(","))
        w = sweep("main", wh, wb)
        if w:
            rows.append(("Wide-range fixed ($w_H=%.2f$, $w_B=%.2f$)" % (wh, wb), w, "wide"))
    for name, key in (("MPC ($w=1$), perfect 24~h forecasts", "C_mpc_perfect_forecast"),
                      ("Tuned fixed, perfect 24~h forecasts", "D_fixed_perfect_forecast"),
                      ("Seasonal, perfect 24~h forecasts", "D_seasonal_perfect_forecast"),
                      ("Perfect-foresight reference (executed)", "B_bound_executed")):
        v = pf(key)
        if v:
            rows.append((name, v, key))
    m0 = float(np.mean(list(m.values())))
    bound = next((r for r in rows if r[2] == "B_bound_executed"), None)
    room = (m0 - float(np.mean(list(bound[1].values())))) if bound else None
    md = ["| Method | " + " | ".join(map(str, Y)) + " | Mean | Δ (pp) | Room (%) |", "|---" * (len(Y) + 4) + "|"]
    out = {"rows": {}, "room_pp": room}
    for name, v, key in rows:
        mu = float(np.mean([v[y] for y in Y]))
        d = mu - m0
        rm = (-d / room * 100) if room else None
        md.append("| %s | %s | %.3f | %s | %s |" % (name, " | ".join("%.3f" % v[y] for y in Y), mu,
                                                   "---" if key == "mpc" else "%+.3f" % d,
                                                   "---" if key == "mpc" or rm is None else "%.0f" % rm))
        out["rows"][key] = {"label": name, "per_year": {str(y): v[y] for y in Y}, "mean": mu, "d_pp": d, "room_pct": rm}
    if c:
        out["cpo"] = {k: c[k] for k in ("seeds", "val", "rep", "seed_means")}
        out["cpo"]["rep_mean"] = float(np.mean(list(c["rep_row"].values())))
    plan = [rj(os.path.join(RES, "pf_%d.json" % y)) for y in Y if os.path.exists(os.path.join(RES, "pf_%d.json" % y))]
    if len(plan) == len(Y):
        out["bound_planning"] = float(np.mean([p["A_bound_plan"]["cost_ratio_pct"] for p in plan]))
        out["bound_planning_free_tank"] = float(np.mean([p["A_bound_plan_free_tank"]["cost_ratio_pct"] for p in plan]))
        out["mpc_planning"] = float(np.mean([rj(os.path.join(run_dir("main"), "mpc", "kpi_%d.json" % y))["cost_ratio_pct"] for y in Y]))
        out["bound_exec_planning"] = float(np.mean([p["B_bound_executed"]["cost_ratio_pct"] for p in plan]))
    os.makedirs(RES, exist_ok=True)
    json.dump(out, io.open(os.path.join(RES, "gap_table.json"), "w", encoding="utf-8"), indent=1)
    io.open(os.path.join(RES, "gap_table.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))
    for k in ("bound_planning", "bound_planning_free_tank", "mpc_planning", "bound_exec_planning"):
        if k in out:
            print(k, "%.3f" % out[k])
    if c:
        print("MPC-CPO seeds", {s: round(v, 3) for s, v in c["seed_means"].items()}, "rep", c["rep"])


if __name__ == "__main__":
    main()
