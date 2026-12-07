import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
import core  # noqa: E402


def main():
    extra = [a for a in sys.argv[1:]]
    cmd = [sys.executable, os.path.join(HERE, "run.py"), "--stages", "mpc"] + extra
    r = subprocess.run(cmd, cwd=HERE)
    if r.returncode:
        raise SystemExit(r.returncode)
    cfg = core.load_config(os.path.join(HERE, "config.py"))
    d = os.path.join(HERE, "runs", cfg.RUN_NAME, "mpc")
    print("\n%-6s %10s %10s %9s %9s %8s %9s %9s" % ("year", "cost k", "ratio %", "import",
                                                   "export", "SS %", "kappa %", "plan-viol"))
    viol = []
    for y in cfg.MPC_YEARS:
        p = os.path.join(d, "kpi_%d.json" % y)
        if not os.path.exists(p):
            print("%d  missing" % y)
            continue
        k = core.read_json(p)
        v = 1.0 - k["kappa_linear_pct"] / 100.0
        viol.append(v)
        print("%-6d %10.1f %10.3f %9.0f %9.0f %8.2f %9.3f %9.5f"
              % (y, k["cost_corr_k_exact"], k["cost_ratio_pct_exact"], k["import_MWh_exact"],
                 k["export_MWh_exact"], k["self_sufficiency_pct_exact"], k["kappa_exact_pct"], v))
    if viol:
        print("\nMPC share of hours outside 0.95-1.05 pu on the planning model: mean %.5f, max %.5f"
              % (sum(viol) / len(viol), max(viol)))
        print("config DRL_COST_LIMIT = %s  (allowed share for the constrained DRL agents in S2; "
              "keep it at or slightly above the MPC's own share)" % getattr(cfg, "DRL_COST_LIMIT", None))


if __name__ == "__main__":
    main()
