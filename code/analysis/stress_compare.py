# Stressed case (demand x1.4): Case 1 and MPC-CPO (CPO and unconstrained PPO) against the MPC.
# usage: python -B analysis/stress_compare.py   -> runs/main/analysis/stress.{md,json}
import io, json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
CODE = paths.CODE
sys.path[:0] = [os.path.join(CODE, "lib"), CODE]
os.chdir(CODE)
import core, daily
sys.stdout.reconfigure(encoding="utf-8")

YEARS = list(range(2019, 2024))
RUN = paths.run("stress1.4")
RUN_PPO = paths.run("stress1.4_fpppo")
cfg = core.load_config(os.path.join(RUN, "config_used.py"))
B = core.bootstrap(cfg, RUN)
E_HD = float(B["M2"].E_HD)
D_C = float(cfg.DRL_COST_LIMIT)


def js(p):
    return json.load(io.open(p, encoding="utf-8"))


def series(run, tag=None):
    out = []
    for y in YEARS:
        if tag is None:
            net = np.load(os.path.join(run, "mpc", "network_%d.npz" % y))
            tr = np.load(os.path.join(run, "mpc", "trace_%d.npz" % y))
        else:
            t = tag % y
            net = np.load(os.path.join(run, "drl", "network_%s.npz" % t))
            tr = np.load(os.path.join(run, "drl", "traces", "%s.npz" % t))
        out.append(daily.daily_corr_k(cfg, net["P_slack"], tr["soh2"], E_HD))
    return np.concatenate(out)


def boot(d, block=7, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    st = np.arange(len(d) - block + 1)
    nb = int(np.ceil(len(d) / block))
    m = np.array([d[(rng.choice(st, nb)[:, None] + np.arange(block)).ravel()[:len(d)]].mean() for _ in range(n)])
    return np.percentile(m, [2.5, 97.5])


def sign_p(w, n):
    if n == 0:
        return 1.0
    k = min(w, n - w)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


mk = {y: js(os.path.join(RUN, "mpc", "kpi_%d.json" % y)) for y in YEARS}
g = np.mean([mk[y]["grid_only_cost_k_exact"] for y in YEARS])
PP = 365.0 / (g / 100.0)
mpc_d = series(RUN)
mpc = {"chi": np.mean([mk[y]["cost_ratio_pct_exact"] for y in YEARS]),
       "kappa": np.mean([mk[y]["kappa_exact_pct"] for y in YEARS]),
       "viol_h": np.mean([mk[y]["violating_hours"] for y in YEARS]),
       "plan_viol": np.mean([100 - mk[y]["kappa_linear_pct"] for y in YEARS]),
       "vmin": np.mean([mk[y]["v_min_exact"] for y in YEARS])}


def method(run, algo, seeds, d_c=None, constrained=False):
    d_c = D_C if d_c is None else d_c
    tag = algo + "_%d_s" + "%d"
    R = {(y, s): js(os.path.join(run, "drl", "result_%s.json" % ((algo + "_%d_s%d") % (y, s))))
         for y in YEARS for s in seeds} if algo != "mpcdrl" else \
        {(y, s): js(os.path.join(run, "drl", "result_mpcdrl_%d_s%d.json" % (y, s))) for y in YEARS for s in seeds}
    chi = {s: np.mean([R[(y, s)]["cost_ratio_pct_exact"] for y in YEARS]) for s in seeds}
    dd = {s: series(run, (algo + "_%d_s" + str(s))) - mpc_d for s in seeds}
    md = np.mean([dd[s] for s in seeds], 0)
    lo, hi = boot(md)
    diffs = [R[(y, s)]["cost_ratio_pct_exact"] - mk[y]["cost_ratio_pct_exact"] for y in YEARS for s in seeds]
    bt, dr = sum(d < -1e-4 for d in diffs), sum(d > 1e-4 for d in diffs)
    out = {"chi": float(np.mean(list(chi.values()))), "std": float(np.std(list(chi.values()), ddof=1)),
           "d": float(md.mean() * PP), "ci": [float(lo * PP), float(hi * PP)],
           "better": bt, "dearer": dr, "equal": len(diffs) - bt - dr, "sign_p": sign_p(bt, bt + dr),
           "kappa": float(np.mean([R[k]["kappa_exact_pct"] for k in R])),
           "kappa_min": float(min(R[k]["kappa_exact_pct"] for k in R)),
           "viol_h": float(np.mean([R[k]["violating_hours"] for k in R])),
           "vmin": float(np.mean([R[k]["v_min_exact"] for k in R])),
           "per_seed": {int(s): float(chi[s]) for s in seeds}}
    if algo == "mpcdrl":
        val = {s: R[(YEARS[0], s)]["val_score_pct"] for s in seeds}
        share = {}
        for s in seeds:
            h = js(os.path.join(run, "drl", "history_mpcdrl_train_s%d.json" % s))
            e = [x for x in h if x["ep"] == int(R[(YEARS[0], s)]["best_episode"]) and "val_score" in x]
            share[s] = float(e[0].get("val_share", float("nan"))) if e else float("nan")
        if constrained:     # the cheapest seed whose kept checkpoint meets d_C on validation, else the lowest share
            ok = [s for s in seeds if share[s] <= d_c]
            sel = min(ok, key=lambda s: val[s]) if ok else min(seeds, key=lambda s: share[s])
        else:
            sel = min(seeds, key=lambda s: val[s])
        out["val_share"] = {int(s): v for s, v in share.items()}
        lo2, hi2 = boot(dd[sel])
        out.update(sel=int(sel), val={int(s): float(v) for s, v in val.items()},
                   ep={int(s): int(R[(YEARS[0], s)]["best_episode"]) for s in seeds},
                   d_sel=float(dd[sel].mean() * PP), ci_sel=[float(lo2 * PP), float(hi2 * PP)],
                   sel_viol_h=float(np.mean([R[(y, sel)]["violating_hours"] for y in YEARS])),
                   sel_years_cheaper=int(sum(R[(y, sel)]["cost_ratio_pct_exact"] < mk[y]["cost_ratio_pct_exact"] for y in YEARS)))
        hc = []
        for s in seeds:
            h = js(os.path.join(run, "drl", "history_mpcdrl_train_s%d.json" % s))
            hc += [e["train_cost"] / 365.0 for e in h if "train_cost" in e]
        out["train_share_mean"] = float(np.mean(hc))
        out["train_eps_above_limit"] = float(np.mean(np.array(hc) > d_c))
    else:
        hc, mult = [], []
        for y in YEARS:
            for s in seeds:
                hp = os.path.join(run, "drl", "history_%s_%d_s%d.json" % (algo, y, s))
                h = js(hp) if os.path.exists(hp) else []
                hc += [e["train_cost"] for e in h if "train_cost" in e]
                mult += [e.get("mult", 0.0) for e in h if "train_cost" in e]
        out["train_cost_mean"] = float(np.mean(hc)) if hc else float("nan")
        out["mult_max"] = float(np.max(mult)) if mult else float("nan")
    return out


res = {"mpc": mpc, "d_C": D_C}
names = [("il", "MPC clone"), ("fpppo", "FP-PPO"), ("pdppo", "PD-PPO"), ("focops", "FOCOPS"), ("cpo", "CPO")]
for a, n in names:
    res[n] = method(RUN, a, [0, 1, 2])
res["MPC-CPO (CPO)"] = method(RUN, "mpcdrl", [0, 1, 2, 3, 4])
if os.path.exists(os.path.join(RUN_PPO, "drl", "result_mpcdrl_2023_s4.json")):
    res["MPC-CPO (PPO, unconstrained)"] = method(RUN_PPO, "mpcdrl", [0, 1, 2, 3, 4])
RUN_D01 = os.path.join(CODE, "runs", "stress1.4_d01")
if os.path.exists(os.path.join(RUN_D01, "drl", "result_mpcdrl_2023_s4.json")):
    res["MPC-CPO (CPO, d_C = 0.01)"] = method(RUN_D01, "mpcdrl", [0, 1, 2, 3, 4], d_c=0.01)
for rn, nm, dc in (("stress1.4_cs", "MPC-CPO (CPO, constraint-aware selection)", D_C),
                   ("stress1.4_d01_cs", "MPC-CPO (CPO, d_C = 0.01, constraint-aware selection)", 0.01)):
    rd = os.path.join(CODE, "runs", rn)
    if os.path.exists(os.path.join(rd, "drl", "result_mpcdrl_2023_s4.json")):
        res[nm] = method(rd, "mpcdrl", [0, 1, 2, 3, 4], d_c=dc, constrained=True)

L = ["# Stressed case: demand x1.4, cost limit d_C = %.3f" % D_C, "",
     "MPC: chi %.3f %%, kappa_V %.2f %%, %.0f violating h/yr (nonlinear), planning-model share %.2f %%, mean annual V_min %.4f pu"
     % (mpc["chi"], mpc["kappa"], mpc["viol_h"], mpc["plan_viol"], mpc["vmin"]), "",
     "| Method | chi (%) | seed std | Δ (pp) | 95% CI | better/dearer/equal (p) | κ_V mean (%) | κ_V min (%) | violating h/yr | V_min (pu) | training |",
     "|---|---|---|---|---|---|---|---|---|---|---|"]
for n in [x for _, x in names] + [k for k in res if k.startswith("MPC-CPO")]:
    r = res[n]
    tr = ("share %.4f, eps>d %.0f %%" % (r["train_share_mean"], 100 * r["train_eps_above_limit"])
          if "train_share_mean" in r else "cost %.2f, max mult %.2f" % (r["train_cost_mean"], r["mult_max"]))
    L.append("| %s | %.3f | %.3f | %+.3f | [%+.3f, %+.3f] | %d/%d/%d (%.2f) | %.2f | %.2f | %.1f | %.4f | %s |"
             % (n, r["chi"], r["std"], r["d"], r["ci"][0], r["ci"][1], r["better"], r["dearer"], r["equal"],
                r["sign_p"], r["kappa"], r["kappa_min"], r["viol_h"], r["vmin"], tr))
for n in [k for k in res if k.startswith("MPC-CPO")]:
    r = res[n]
    L += ["", "%s: selected seed %d (episode %d), Δ %+.3f pp [%+.3f, %+.3f], cheaper in %d of 5 years, %.1f violating h/yr; "
          "validation %s; validation share %s; kept episodes %s" % (n, r["sel"], r["ep"][r["sel"]], r["d_sel"], r["ci_sel"][0], r["ci_sel"][1],
                                              r["sel_years_cheaper"], r["sel_viol_h"],
                                              {k: round(v, 3) for k, v in r["val"].items()},
                                              {k: round(v, 4) for k, v in r.get("val_share", {}).items()}, r["ep"])]
txt = "\n".join(L) + "\n"
os.makedirs(paths.OUT, exist_ok=True)
io.open(os.path.join(paths.OUT, "stress.md"), "w", encoding="utf-8").write(txt)
json.dump(res, io.open(os.path.join(paths.OUT, "stress.json"), "w", encoding="utf-8"), indent=1, default=float)
print(txt)
