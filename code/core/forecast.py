"""Forecast data: scaling, training windows and the persistence and LSTM forecasts of demand, PV and wind."""
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


import weather as W

OUT = os.environ.get("STAGE3_OUT") or os.path.join(ROOT, "results")
DATA = os.environ.get("STAGE3_DATA") or os.path.join(ROOT, "data")
MODEL = os.path.join(DATA, "lstm.pt")
MODEL_RES = os.path.join(DATA, "lstm_res.pt")

LOOKBACK, H = 72, 48
VARS = ("load", "pv", "wind")
SCALE = {"load": 3.0e6,  # above the annual maximum
         "pv": 0.18 * W.A_PV * 1000.0,  # the array at standard irradiance
         "wind": W.P_RATED}
TRAIN, VAL, TEST = W.TRAIN_YEARS, W.VAL_YEARS, W.TEST_YEARS

torch.manual_seed(0)
np.random.seed(0)


def checkpoint(net, path, tries=5):
    """Save the weights, surviving a transient write failure."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    last = None
    for k in range(tries):
        try:
            torch.save(net.state_dict(), tmp)
            os.replace(tmp, path)
            return True
        except OSError as exc:
            last = exc
            time.sleep(2.0 * (k + 1))
    print("  warning: could not write %s (%s), keeping the previous checkpoint"
          % (os.path.basename(path), last))
    return False


def calendar(n):
    t = np.arange(n)
    h = 2 * np.pi * (t % 24) / 24.0
    d = 2 * np.pi * (t // 24) / 365.0
    return np.stack([np.sin(h), np.cos(h), np.sin(d), np.cos(d)], 1).astype(np.float32)


def year_array(year):
    y = W.build(year)
    x = np.stack([y[v] / SCALE[v] for v in VARS], 1).astype(np.float32)
    return x, calendar(len(x))


def windows(year):
    """Every (history, origin calendar, target) sample of one year."""
    x, cal = year_array(year)
    feat = np.concatenate([x, cal], 1)
    origins = np.arange(LOOKBACK, len(x) - H + 1)
    idx_h = origins[:, None] + np.arange(-LOOKBACK, 0)[None]
    idx_y = origins[:, None] + np.arange(H)[None]
    return feat[idx_h], cal[origins], x[idx_y]


def stack(years):
    parts = [windows(y) for y in years]
    return [torch.from_numpy(np.concatenate([p[i] for p in parts])) for i in range(3)]


class LSTMForecaster(nn.Module):
    def __init__(self, n_in=7, hidden=64, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, layers, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(nn.Linear(hidden + 4, 128), nn.ReLU(), nn.Linear(128, H * 3))

    def forward(self, hist, cal0):
        _, (h, _) = self.lstm(hist)
        return self.head(torch.cat([h[-1], cal0], 1)).view(-1, H, 3)


def train(epochs=30, patience=4, batch=512, lr=1e-3, verbose=True):
    Xtr, Ctr, Ytr = stack(TRAIN)
    Xva, Cva, Yva = stack(VAL)
    if verbose:
        print("training on %d windows from %d years, validating on %d from %d"
              % (len(Xtr), len(TRAIN), len(Xva), len(VAL)))
    net = LSTMForecaster()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    lossf = nn.MSELoss()
    n = len(Xtr)
    best, bad, hist = np.inf, 0, []
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, batch):
            j = perm[i:i + batch]
            opt.zero_grad()
            loss = lossf(net(Xtr[j], Ctr[j]), Ytr[j])
            loss.backward()
            opt.step()
            tot += loss.detach().item() * len(j)
        net.eval()
        with torch.no_grad():
            va = float(lossf(net(Xva, Cva), Yva))
        sched.step(va)
        hist.append({"epoch": ep + 1, "train": tot / n, "val": va})
        if verbose:
            print("  epoch %2d  train %.5f  val %.5f  (%.1f min)"
                  % (ep + 1, tot / n, va, (time.time() - t0) / 60), flush=True)
        if va < best - 1e-6:
            best, bad = va, 0
            checkpoint(net, MODEL)
        else:
            bad += 1
            if bad >= patience:
                if verbose:
                    print("  early stop, best validation loss %.5f" % best)
                break
    json.dump(hist, open(os.path.join(OUT, "training.json"), "w"), indent=1)
    return best, hist


def load():
    net = LSTMForecaster()
    net.load_state_dict(torch.load(MODEL, map_location="cpu"))
    net.eval()
    return net


def truth(year):
    """(N, 48, 3) the realised future at every origin, in W."""
    x, _ = year_array(year)
    n = len(x)
    pad = np.concatenate([x, np.tile(x[-24:], (H // 24 + 2, 1))])
    out = np.stack([pad[t:t + H] for t in range(n)])
    return out * np.array([SCALE[v] for v in VARS], dtype=np.float32)


def persistence(year):
    """The next 48 hours repeat the last 24."""
    x, _ = year_array(year)
    n = len(x)
    out = np.zeros((n, H, 3), dtype=np.float32)
    for t in range(n):
        last = x[max(0, t - 24):t] if t >= 24 else x[:max(t, 1)]
        tile = np.tile(last[-24:] if len(last) >= 24 else np.repeat(last[-1:], 24, 0),
                       (H // 24 + 1, 1))
        out[t] = tile[:H]
    return out * np.array([SCALE[v] for v in VARS], dtype=np.float32)


_PROF = None


def climatology():
    """The training set's mean profile by week of year and hour of day, (53, 24, 3), scaled."""
    global _PROF
    if _PROF is None:
        prof = np.zeros((53, 24, 3), dtype=np.float64)
        cnt = np.zeros((53, 24, 1))
        for y in TRAIN:
            x, _ = year_array(y)
            for t in range(len(x)):
                w = min(t // 168, 52)
                prof[w, t % 24] += x[t]
                cnt[w, t % 24] += 1
        _PROF = (prof / np.maximum(cnt, 1)).astype(np.float32)
    return _PROF


def clim_at(origins):
    """(len(origins), 48, 3) climatology over the 48 hours after each origin, scaled."""
    prof = climatology()
    k = np.asarray(origins)[:, None] + np.arange(H)[None]
    return prof[np.minimum(k // 168, 52), k % 24]


def base_at(x, origins):
    """(len(origins), 48, 3) the persistence baseline at each origin, scaled."""
    o = np.asarray(origins)
    idx = o[:, None] - 24 + (np.arange(H)[None] % 24)
    return x[np.clip(idx, 0, len(x) - 1)]


def week_mean(year):
    """The training set's mean profile for the same hour of day and week of year."""
    n = len(year_array(year)[0])
    out = clim_at(np.arange(n))
    return out * np.array([SCALE[v] for v in VARS], dtype=np.float32)


def lstm_year(year, net=None):
    """(N, 48, 3) the network's forecast at every origin of one year, in W."""
    net = net or load()
    x, cal = year_array(year)
    feat = np.concatenate([x, cal], 1)
    n = len(x)
    pad = np.concatenate([np.repeat(feat[:1], LOOKBACK, 0), feat])
    idx = np.arange(n)[:, None] + np.arange(LOOKBACK)[None]
    hist = torch.from_numpy(pad[idx])
    c0 = torch.from_numpy(cal)
    out = np.zeros((n, H, 3), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, n, 1024):
            out[i:i + 1024] = net(hist[i:i + 1024], c0[i:i + 1024]).numpy()
    return np.clip(out, 0, None) * np.array([SCALE[v] for v in VARS], dtype=np.float32)


class ResForecaster(nn.Module):
    def __init__(self, n_in=7, hidden=64, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, layers, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(nn.Linear(hidden + 4 + H * 3, 128), nn.ReLU(),
                                  nn.Linear(128, H * 3))

    def forward(self, hist, cal0, clim):
        _, (h, _) = self.lstm(hist)
        z = torch.cat([h[-1], cal0, clim.reshape(len(clim), -1)], 1)
        return self.head(z).view(-1, H, 3)


ANCHOR = np.array([0.0, 1.0, 0.0], dtype=np.float32)


def anchor_at(x, origins):
    """(len(origins), 48, 3) the baseline the network predicts against, scaled."""
    return base_at(x, origins) * ANCHOR


def load_res():
    net = ResForecaster()
    net.load_state_dict(torch.load(MODEL_RES, map_location="cpu"))
    net.eval()
    return net


def lstmres_year(year, net=None):
    """(N, 48, 3) the residual network's forecast at every origin of one year, in W."""
    net = net or load_res()
    x, cal = year_array(year)
    feat = np.concatenate([x, cal], 1)
    n = len(x)
    pad = np.concatenate([np.repeat(feat[:1], LOOKBACK, 0), feat])
    idx = np.arange(n)[:, None] + np.arange(LOOKBACK)[None]
    hist = torch.from_numpy(pad[idx])
    c0 = torch.from_numpy(cal)
    base = anchor_at(x, np.arange(n))
    clim = torch.from_numpy(clim_at(np.arange(n)))
    out = np.zeros((n, H, 3), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, n, 1024):
            sl = slice(i, i + 1024)
            out[sl] = net(hist[sl], c0[sl], clim[sl]).numpy() + base[sl]
    return np.clip(out, 0, None) * np.array([SCALE[v] for v in VARS], dtype=np.float32)


BLEND = {"load": "weekmean", "pv": "weekmean", "wind": "lstm"}

MODES = ("persistence", "weekmean", "lstm", "blend", "lstmres")


def blend(year):
    """Each channel taken from the model that forecasts it best, per BLEND."""
    out = np.zeros((len(year_array(year)[0]), H, 3), dtype=np.float32)
    for i, v in enumerate(VARS):
        out[:, :, i] = forecasts(year, BLEND[v])[:, :, i]
    return out


def forecasts(year, mode="lstm"):
    """Cached (N, 48, 3) forecast in W."""
    os.makedirs(DATA, exist_ok=True)
    p = os.path.join(DATA, "fc_%s_%d.npy" % (mode, year))
    if not os.path.exists(p):
        f = {"perfect": truth, "persistence": persistence, "weekmean": week_mean,
             "lstm": lstm_year, "blend": blend, "lstmres": lstmres_year}[mode](year)
        tmp = p + ".%d.part" % os.getpid()
        np.save(tmp, f.astype(np.float32))
        os.replace(tmp + ".npy" if not tmp.endswith(".npy") else tmp, p)
    return np.load(p)


def evaluate(years=None, modes=MODES):
    """Normalised RMSE and MAE per channel and for the net position, over the test years."""
    years = years or TEST
    out = {}
    for mode in modes:
        err = {v: {"se": 0.0, "ae": 0.0, "n": 0} for v in VARS + ("net",)}
        for y in years:
            T, F = forecasts(y, "perfect"), forecasts(y, mode)
            for i, v in enumerate(VARS):
                d = (F[:, :, i] - T[:, :, i]) / SCALE[v]
                err[v]["se"] += float((d ** 2).sum())
                err[v]["ae"] += float(np.abs(d).sum())
                err[v]["n"] += d.size
            dn = ((F[:, :, 0] - F[:, :, 1] - F[:, :, 2])
                  - (T[:, :, 0] - T[:, :, 1] - T[:, :, 2])) / SCALE["load"]
            err["net"]["se"] += float((dn ** 2).sum())
            err["net"]["ae"] += float(np.abs(dn).sum())
            err["net"]["n"] += dn.size
        out[mode] = {v: {"nRMSE_pct": 100 * (e["se"] / e["n"]) ** 0.5,
                         "nMAE_pct": 100 * e["ae"] / e["n"]} for v, e in err.items()}
    return out
