import argparse
import io
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
import core  # noqa: E402

RUN_KEYS = ("WORKERS", "DRL_SEEDS", "DRL_ALGOS", "DRL_ENABLE", "PLOT_YEAR", "FIG_FORMATS",
            "DRL_EPISODES", "MPC_YEARS", "DRL_TEST_YEARS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = core.load_config(os.path.join(HERE, "config.py"))
    run_dir = os.path.join(HERE, "runs", cfg.RUN_NAME)
    used = os.path.join(run_dir, "config_used.py")
    if not os.path.exists(os.path.join(run_dir, "mpc")) or not os.path.exists(used):
        raise SystemExit("run S1_mpc.py first (runs/%s/ not found)" % cfg.RUN_NAME)
    old, new = core.config_dict(core.load_config(used)), core.config_dict(cfg)
    diff = [k for k in new if not k.startswith("TARGETS_") and k not in RUN_KEYS
            and old.get(k) != new.get(k)]
    if diff:
        raise SystemExit("config.py differs from the one S1 used for runs/%s (%s).\n"
                         "Re-run S1 with a new RUN_NAME, or undo the change." % (cfg.RUN_NAME,
                                                                                ", ".join(diff)))
    # TARGETS_* settings may be tuned after S1: write them into the run's config
    with io.open(used, "a", encoding="utf-8") as fh:
        fh.write("\n# ---- Case 2 settings as used by S3 (%s)\n" % time.strftime("%Y-%m-%d %H:%M"))
        for k in sorted(new):
            if k.startswith("TARGETS_"):
                fh.write("%s = %r\n" % (k, getattr(cfg, k)))
    algo = str(getattr(cfg, "TARGETS_DRL_ALGO", "cpo")).lower()
    seeds = list(getattr(cfg, "TARGETS_DRL_SEEDS", [0]))
    workers = a.workers or int(cfg.WORKERS)
    logs = os.path.join(run_dir, "logs")
    os.makedirs(logs, exist_ok=True)
    script = os.path.join(HERE, "mpc_drl_targets", "targets_drl.py")
    jobs = []
    for s in seeds:
        done = all(os.path.exists(os.path.join(run_dir, "drl", "result_mpcdrl_%d_s%d.json" % (y, s)))
                   for y in cfg.DRL_TEST_YEARS)
        if done and not a.force:
            print("seed %d already finished (use --force to redo)" % s)
            continue
        cmd = [sys.executable, script, "train", run_dir, algo, str(s)]
        if a.episodes:
            cmd += ["--episodes", str(a.episodes)]
        if s == seeds[0]:
            cmd.append("--check")
        jobs.append((s, cmd, os.path.join(logs, "case2_s%d.log" % s)))

    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    running, failed = [], []
    t_all = time.time()
    while jobs or running:
        while jobs and len(running) < workers:
            s, cmd, lf = jobs.pop(0)
            fh = io.open(lf, "w", encoding="utf-8")
            running.append((s, subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                                cwd=os.path.dirname(script), env=env), fh, time.time()))
            print("%s  started seed %d  (log: %s)" % (time.strftime("%H:%M:%S"), s, lf), flush=True)
        time.sleep(5)
        for item in list(running):
            s, p, fh, t0 = item
            if p.poll() is None:
                continue
            fh.close()
            running.remove(item)
            with io.open(fh.name, encoding="utf-8", errors="replace") as f:
                lines = [l for l in f.read().splitlines() if l.strip()]
            if p.returncode == 0:
                print("%s  finished seed %d (%.0f min)" % (time.strftime("%H:%M:%S"), s,
                                                          (time.time() - t0) / 60), flush=True)
                for l in lines:
                    if l.startswith(("TEST", "training done")):
                        print("      " + l)
            else:
                failed.append(s)
                print("FAILED seed %d - last lines of %s:" % (s, fh.name))
                for l in lines[-8:]:
                    print("      " + l)
    print("Case 2 done in %.0f min%s" % ((time.time() - t_all) / 60,
                                         ("; failed seeds %s" % failed) if failed else ""))
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
