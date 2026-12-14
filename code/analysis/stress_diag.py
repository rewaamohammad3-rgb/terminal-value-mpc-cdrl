# Stressed case: when the undervoltage hours occur and what each method does in them.
import io, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
CODE = paths.CODE
sys.stdout.reconfigure(encoding="utf-8")
YEARS = range(2019, 2024)
RUNS = {"MPC": ("stress1.4", None), "MPC clone": ("stress1.4", ("il", [0, 1, 2])),
        "CPO (direct schedule)": ("stress1.4", ("cpo", [0, 1, 2])),
        "MPC-CPO (CPO, seed 2)": ("stress1.4", ("mpcdrl", [2])),
        "MPC-CPO (PPO, seed 2)": ("stress1.4_fpppo", ("mpcdrl", [2])),
        "MPC-CPO (CPO, d_C = 0.01, five seeds)": ("stress1.4_d01", ("mpcdrl", [0, 1, 2, 3, 4])),
        "MPC-CPO (CPO, d_C = 0.01, constraint-aware, five seeds)": ("stress1.4_d01_cs", ("mpcdrl", [0, 1, 2, 3, 4]))}


def load(run, spec):
    out = []
    pairs = [(y, None) for y in YEARS] if spec is None else [(y, s) for y in YEARS for s in spec[1]]
    for y, s in pairs:
        base = os.path.join(CODE, "runs", run)
        if s is None:
            t = np.load(os.path.join(base, "mpc", "trace_%d.npz" % y))
            n = np.load(os.path.join(base, "mpc", "network_%d.npz" % y))
        else:
            tag = "%s_%d_s%d" % (spec[0], y, s)
            t = np.load(os.path.join(base, "drl", "traces", tag + ".npz"))
            n = np.load(os.path.join(base, "drl", "network_%s.npz" % tag))
        v = n["v_exact"][:, 1:]
        out.append(dict(bad=v.min(1) < 0.95, h=np.arange(len(v)) % 24, qh=t["qh"], ah=t["act_h"] / 1e6,
                        soc=t["soc"][:len(v)], tank=t["soh2"][:len(v)]))
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}, len(pairs)


res = {}
for name, (run, spec) in RUNS.items():
    if spec and not os.path.exists(os.path.join(CODE, "runs", run, "drl", "network_%s_2023_s%d.npz" % (spec[0], spec[1][-1]))):
        continue
    d, n = load(run, spec)
    b = d["bad"]
    res[name] = {"viol_h_per_yr": float(b.sum() / n),
                 "share_in_04_08_and_17_19": float(np.isin(d["h"][b], [4, 5, 6, 7, 17, 18]).mean()),
                 "tank_mean": float(d["tank"].mean()), "qh_mean": float(d["qh"].mean()),
                 "tank_in_viol": float(d["tank"][b].mean()), "qh_in_viol": float(d["qh"][b].mean()),
                 "soc_in_viol": float(d["soc"][b].mean())}
lines = ["| Method | violating h/yr | share at 04-07 h and 17-18 h | tank (all h) | tank (violating h) | SoC (violating h) | q_H (all h) | q_H (violating h) |", "|---|---|---|---|---|---|---|---|"]
for k, r in res.items():
    lines.append("| %s | %.1f | %.0f %% | %.3f | %.3f | %.3f | %.3f | %.3f |" % (k, r["viol_h_per_yr"], 100 * r["share_in_04_08_and_17_19"], r["tank_mean"], r["tank_in_viol"], r["soc_in_viol"], r["qh_mean"], r["qh_in_viol"]))
txt = "\n".join(lines) + "\n"
os.makedirs(paths.OUT, exist_ok=True)
io.open(os.path.join(paths.OUT, "stress_diag.md"), "w", encoding="utf-8").write(txt)
json.dump(res, io.open(os.path.join(paths.OUT, "stress_diag.json"), "w", encoding="utf-8"), indent=1)
print(txt)
