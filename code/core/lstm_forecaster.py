"""Residual LSTM forecaster: 24 h corrections to the persistence forecast of demand, PV and wind."""
import os
import time

import numpy as np
import torch
import torch.nn as nn

import forecast as F

HERE = os.path.dirname(os.path.abspath(__file__))

H = 24
LOOKBACK, VARS = F.LOOKBACK, F.VARS
SCALE = F.SCALE
TRAIN, VAL, TEST = F.TRAIN, F.VAL, F.TEST
SC = np.array([SCALE[v] for v in VARS], dtype=np.float32)

DATA = os.path.normpath(os.path.join(HERE, "..", "..", "data", "forecaster"))


def weights(seed, folder=None):
    """Path of the trained weights for one seed."""
    return os.path.join(folder or DATA, "residual_s%d.pt" % seed)


HIDDEN, LAYERS, HEAD_WIDTH = 64, 2, 92
SEEDS = (0, 1, 2)


class ResidualLSTM(nn.Module):
    """Shared recurrent trunk, one dense head per channel, every head a correction."""

    def __init__(self, n_in=7, hidden=HIDDEN, layers=LAYERS, head=HEAD_WIDTH):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, layers, batch_first=True, dropout=0.1)
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden + 4, head), nn.ReLU(), nn.Linear(head, H))
            for _ in range(3)])

    def forward(self, hist, cal0):
        """hist (N, 72, 7), cal0 (N, 4). Returns (N, 24, 3) residuals on persistence."""
        _, (h, _) = self.lstm(hist)
        trunk = torch.cat([h[-1], cal0], 1)
        return torch.stack([head(trunk) for head in self.heads], 2)


def persistence_at(x, origins):
    """(N, 24, 3) the last 24 hours of history, which at this horizon is the previous day."""
    return F.base_at(x, origins)[:, :H, :]


def week_mean_at(origins):
    """(N, 24, 3) the training years' mean for the same week of year and hour of day."""
    return F.clim_at(origins)[:, :H, :]


def windows(year):
    """(history, calendar at the origin, residual target) for every origin of a year."""
    x, cal = F.year_array(year)
    feat = np.concatenate([x, cal], 1)
    o = np.arange(LOOKBACK, len(x) - H + 1)
    hist = feat[o[:, None] + np.arange(-LOOKBACK, 0)[None]]
    tgt = x[o[:, None] + np.arange(H)[None]]
    return hist, cal[o], tgt - persistence_at(x, o)


def stack(years):
    parts = [windows(y) for y in years]
    return [torch.from_numpy(np.concatenate([p[i] for p in parts])) for i in range(3)]


def train(seed=0, epochs=30, patience=4, batch=512, lr=1e-3, log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xtr, Ctr, Rtr = stack(TRAIN)
    Xva, Cva, Rva = stack(VAL)
    net = ResidualLSTM()
    log("%d training windows, %d validation windows, %d parameters"
        % (len(Xtr), len(Xva), sum(p.numel() for p in net.parameters())))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    lossf = nn.MSELoss()
    path = weights(seed)
    n, best, bad, hist = len(Xtr), np.inf, 0, []
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, batch):
            j = perm[i:i + batch]
            opt.zero_grad()
            loss = lossf(net(Xtr[j], Ctr[j]), Rtr[j])
            loss.backward()
            opt.step()
            tot += loss.detach().item() * len(j)
        net.eval()
        with torch.no_grad():
            va = float(lossf(net(Xva, Cva), Rva))
        sched.step(va)
        hist.append({"epoch": ep + 1, "train": tot / n, "val": va})
        log("  epoch %2d  train %.6f  val %.6f  (%.1f min)"
            % (ep + 1, tot / n, va, (time.time() - t0) / 60))
        if va < best - 1e-7:
            best, bad = va, 0
            F.checkpoint(net, path)
        else:
            bad += 1
            if bad >= patience:
                log("  early stop, best validation loss %.6f" % best)
                break
    return best, hist


def load(seed=0):
    net = ResidualLSTM()
    net.load_state_dict(torch.load(weights(seed),
                                   map_location="cpu"))
    net.eval()
    return net


def forecast_year(year, net, chunk=1024):
    """(N, 24, 3) demand, PV and wind in W, for every hour of the year."""
    x, cal = F.year_array(year)
    feat = np.concatenate([x, cal], 1)
    n = len(x)
    pad = np.concatenate([np.repeat(feat[:1], LOOKBACK, 0), feat])
    hist = torch.from_numpy(pad[np.arange(n)[:, None] + np.arange(LOOKBACK)[None]])
    c0 = torch.from_numpy(cal)
    anchor = persistence_at(x, np.arange(n))
    out = np.zeros((n, H, 3), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, n, chunk):
            sl = slice(i, i + chunk)
            out[sl] = net(hist[sl], c0[sl]).numpy() + anchor[sl]
    return np.minimum(np.clip(out, 0, None) * SC, SC)


def _acc():
    return {v: [0.0, 0.0, 0] for v in VARS + ("net",)}


def _add(acc, P, T):
    for i, v in enumerate(VARS):
        d = (P[:, :, i] - T[:, :, i]) / SCALE[v]
        acc[v][0] += float((d ** 2).sum())
        acc[v][1] += float(np.abs(d).sum())
        acc[v][2] += d.size
    dn = ((P[:, :, 0] - P[:, :, 1] - P[:, :, 2])
          - (T[:, :, 0] - T[:, :, 1] - T[:, :, 2])) / SCALE["load"]
    acc["net"][0] += float((dn ** 2).sum())
    acc["net"][1] += float(np.abs(dn).sum())
    acc["net"][2] += dn.size


def _done(acc):
    return {"nRMSE_pct": {v: 100 * (a[0] / a[2]) ** 0.5 for v, a in acc.items()},
            "nMAE_pct": {v: 100 * a[1] / a[2] for v, a in acc.items()}}


def score(seeds=SEEDS, years=None):
    """The residual model, seed by seed, against the two benchmarks, at 24 hours."""
    years = years or TEST
    nets = {s: load(s) for s in seeds}
    acc = {"persistence": _acc(), "week mean": _acc()}
    acc.update({"residual LSTM s%d" % s: _acc() for s in seeds})
    for y in years:
        T = np.asarray(F.forecasts(y, "perfect")[:, :H, :], np.float64)
        x, _ = F.year_array(y)
        o = np.arange(len(x))
        _add(acc["persistence"], np.asarray(persistence_at(x, o) * SC, np.float64), T)
        _add(acc["week mean"], np.asarray(week_mean_at(o) * SC, np.float64), T)
        for s in seeds:
            _add(acc["residual LSTM s%d" % s],
                 np.asarray(forecast_year(y, nets[s]), np.float64), T)
    return {k: _done(a) for k, a in acc.items()}
