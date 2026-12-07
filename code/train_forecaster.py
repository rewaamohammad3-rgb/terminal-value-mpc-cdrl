import io
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
J = os.path.join(HERE, "_tree", "Journal_")
FIXCODE = os.path.join(J, "Fix", "code")
for p in (os.path.join(J, "Forecaster", "code"), J, FIXCODE):
    if p not in sys.path:
        sys.path.insert(0, p)
sys.dont_write_bytecode = True

import numpy as np                                                    # noqa: E402

import plant_b                                                        # noqa: E402
import settings                                                       # noqa: E402

# as in make_forecasts_b.py: raise the plant before the forecaster is imported, so its
# normalisation is built from the plant ratings the pipeline uses
if settings.PLANT_SPLIT is not None:
    plant_b.apply_split(*settings.PLANT_SPLIT)
else:
    plant_b.apply(settings.GEN_SCALE)

import lstm_residual as L                                             # noqa: E402
import forecast as F                                                  # noqa: E402

plant_b.sync_forecast_scales()
plant_b.check()

SEED = 0
OUT = settings.forecast_dir()
YEARS = list(range(2005, 2024))
LOG = os.path.join(HERE, "forecaster.log")


def log(msg):
    line = "%s  %s" % (time.strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    with io.open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def main():
    force = "--force" in sys.argv
    t0 = time.time()
    wpath = L.weights(SEED, L.TRIAL_DATA)
    log("Residual LSTM, seed %d; weather module %s" % (SEED, F.W.__file__))
    log("normalisation: " + ", ".join("%s %.0f W" % (k, v) for k, v in F.SCALE.items()))
    if force or not os.path.exists(wpath):
        os.makedirs(os.path.dirname(wpath), exist_ok=True)
        log("training -> %s" % wpath)
        best, hist = L.train(SEED, log=log)
        log("training done, best validation loss %.6f, %d epochs, %.1f min"
            % (best, len(hist), (time.time() - t0) / 60))
    else:
        hist = None
        log("weights exist, not retraining (use --force): %s" % wpath)

    net = L.load(SEED)
    os.makedirs(OUT, exist_ok=True)
    for y in YEARS:
        f = np.asarray(L.forecast_year(y, net), np.float32)
        np.save(os.path.join(OUT, settings.FORECAST % y), f)
    log("forecasts written for %d-%d into %s" % (YEARS[0], YEARS[-1], OUT))

    res = {"all_test": L.score(seeds=(SEED,))}
    res["test_2019_2022"] = L.score(seeds=(SEED,), years=[2019, 2020, 2021, 2022])
    res["test_2023"] = L.score(seeds=(SEED,), years=[2023])
    k = "residual LSTM s%d" % SEED
    for part, r in res.items():
        log("nRMSE %% (%s): %s" % (part, "; ".join(
            "%s demand %.2f PV %.2f wind %.2f net %.2f" % (
                name, r[name]["nRMSE_pct"]["load"], r[name]["nRMSE_pct"]["pv"],
                r[name]["nRMSE_pct"]["wind"], r[name]["nRMSE_pct"]["net"])
            for name in ("persistence", k))))
    res["history"] = hist
    res["minutes"] = (time.time() - t0) / 60
    with io.open(os.path.join(HERE, "forecaster_results.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    log("done in %.1f min" % res["minutes"])


if __name__ == "__main__":
    main()
