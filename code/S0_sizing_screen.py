import io
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
import build_tree  # noqa: E402
import core        # noqa: E402

PV_SIZES = [1.8, 2.5, 3.0, 3.5]                  # MWp
WIND_SIZES = [4.0, 5.0, 6.0]                     # MW
PV_BUSES = [33, 30, 26, 19, 3]
WIND_BUSES = [25, 24]
YEARS = [2019, 2020, 2021, 2022, 2023]


def main():
    cfg = core.load_config(os.path.join(HERE, "config.py"))
    run_dir = os.path.join(HERE, "runs", cfg.RUN_NAME)
    os.makedirs(run_dir, exist_ok=True)
    if build_tree.stale():
        build_tree.build()
    core.prepare_forecasts(run_dir, cfg, range(2005, 2024))
    b = core.bootstrap(cfg, run_dir)
    W, NP, m = b["W"], b["NP"], b["m"]
    frames = [W.profile_frame(y) for y in YEARS]
    L = np.concatenate([f["P_load_W"].to_numpy(float) for f in frames])
    PV = np.concatenate([f["P_pv_W"].to_numpy(float) for f in frames]) / float(cfg.PV_MWP)
    WD = np.concatenate([f["P_wind_W"].to_numpy(float) for f in frames]) / float(cfg.WIND_MW)
    n = len(L)
    z = np.zeros(n)
    ls = np.clip(L / m.FEEDER_NOMINAL_W, 0.1, 3.0)
    print("demand: mean %.2f MW, peak %.2f MW, %.0f MWh/yr; capacity factor PV %.3f, wind %.3f"
          % (L.mean() / 1e6, L.max() / 1e6, L.sum() / 1e6 / len(YEARS), PV.mean() / 1e6,
             WD.mean() / 1e6))
    rows = []
    hdr = "%5s %5s %5s %5s | %6s %6s %7s | %6s %6s %6s" % (
        "PVbus", "Wbus", "PV", "wind", "RES/L", "direct", "surplus", "over%", "Vmax", "Vmin")
    print(hdr)
    print("-" * len(hdr))
    i_pv0, i_w0 = NP.I_PV, NP.I_W
    for pb in PV_BUSES:
        for wb in WIND_BUSES:
            NP.I_PV, NP.I_W = pb - 1, wb - 1
            for ps in PV_SIZES:
                for ws in WIND_SIZES:
                    p, w = PV * ps, WD * ws
                    tr = dict(P_load=L, P_pv=p, P_wind=w, P_res=p + w, act_b=z, act_h=z, qh=z,
                              load_scale=ls)
                    v = NP.solve_distflow(tr)["v"][:, 1:]
                    r = dict(pv_bus=pb, wind_bus=wb, pv_MWp=ps, wind_MW=ws,
                             res_pct=100 * (p + w).sum() / L.sum(),
                             direct_pct=100 * np.minimum(p + w, L).sum() / L.sum(),
                             surplus_pct=100 * np.clip(p + w - L, 0, None).sum() / L.sum(),
                             over_pct=100 * (v > 1.05).any(1).mean(),
                             vmax=float(v.max()), vmin=float(v.min()))
                    rows.append(r)
                    mark = "  <- config" if (pb == cfg.LAYOUT["PV"] and wb == cfg.LAYOUT["WIND"]
                                             and ps == cfg.PV_MWP and ws == cfg.WIND_MW) else ""
                    print("%5d %5d %5.1f %5.1f | %6.1f %6.1f %7.1f | %6.2f %6.3f %6.3f%s"
                          % (pb, wb, ps, ws, r["res_pct"], r["direct_pct"], r["surplus_pct"],
                             r["over_pct"], r["vmax"], r["vmin"], mark))
    NP.I_PV, NP.I_W = i_pv0, i_w0
    out = os.path.join(run_dir, "sizing_screen.csv")
    with io.open(out, "w", encoding="utf-8") as fh:
        fh.write(",".join(rows[0]) + "\n")
        for r in rows:
            fh.write(",".join(str(round(v, 4)) if isinstance(v, float) else str(v)
                              for v in r.values()) + "\n")
    print("\nwritten: %s" % out)


if __name__ == "__main__":
    main()
