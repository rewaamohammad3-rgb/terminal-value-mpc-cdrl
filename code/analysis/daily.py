import numpy as np


def daily_corr_k(cfg, p_slack_mw, soh2, e_hd, soh2_0=0.5):
    ps = np.asarray(p_slack_mw, float)
    n = len(ps)
    pi = np.asarray(cfg.PRICE_IMPORT_24, float)[np.arange(n) % 24]
    pe, pr = float(cfg.PRICE_EXPORT), float(cfg.PRICE_REF)
    c = pi * np.clip(ps, 0, None) - pe * np.clip(-ps, 0, None)
    sh = np.asarray(soh2, float)[:n]
    nd = int(np.ceil(n / 24.0))
    out = np.empty(nd)
    for d in range(nd):
        s = slice(24 * d, min(24 * (d + 1), n))
        start = soh2_0 if d == 0 else sh[24 * d - 1]
        out[d] = c[s].sum() + pr * e_hd * (start - sh[s.stop - 1])
    return out / 1e3
