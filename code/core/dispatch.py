"""Real-time layer: turns the committed set points into applied powers, hour by hour."""
import numpy as np

import planner as M2

P_B, P_FC, P_EL = M2.P_B, M2.P_FC, M2.P_EL
SOC_MIN, SOC_MAX, E_B = M2.SOC_MIN, M2.SOC_MAX, M2.E_B
DT_H = M2.DT_H
ETA_C = M2._B.eta_c


class Dispatch:
    """Battery first, then hydrogen, then the minimum-load rule and a hold against chattering."""

    def __init__(self, s_res=0.3, fc_min=0.15, el_min=0.15, min_run_h=2):
        self.s_res = s_res
        self.fc_min = fc_min * P_FC  # MW, as a fraction of rating
        self.el_min = el_min * P_EL
        self.min_run_h = min_run_h
        self.run_left = 0  # hours the hydrogen unit must keep running
        self.run_sign = 0.0

    def reset(self):
        self.run_left, self.run_sign = 0, 0.0

    def __call__(self, env, pb, ph, e, vband=None):
        """pb, ph are the planned powers in MW, e is this hour's forecast error in MW."""
        want = pb + e
        soc = env.bess.soc
        lim_d = min(P_B, max(0.0, (soc - SOC_MIN) * E_B / (ETA_C * DT_H)))
        lim_c = min(P_B, max(0.0, (SOC_MAX - soc) * E_B / (ETA_C * DT_H)))
        pb_new = min(max(want, -lim_c), lim_d)

        left = want - pb_new  # what the battery could not take
        if left > 0 and env.hfc.soh2 > self.s_res:
            ph = min(ph + left, P_FC)
        elif left < 0:
            ph = max(ph + left, -P_EL)

        band = vband(pb_new) if vband is not None else None
        ph = self._min_load(ph, band)
        return pb_new, ph

    @staticmethod
    def _nearest_feasible(ph, lo, hi, p_min_fc, p_min_el):
        """The operable hydrogen power closest to ph that also holds the voltage band."""
        cands = [0.0]
        if hi >= p_min_fc:  # some fuel cell output is allowed
            cands.append(min(max(ph, max(lo, p_min_fc)), hi))
        if lo <= -p_min_el:  # some electrolyser draw is allowed
            cands.append(max(min(ph, min(hi, -p_min_el)), lo))
        feas = [c for c in cands if lo - 1e-9 <= c <= hi + 1e-9]
        return min(feas or cands, key=lambda c: abs(c - ph))

    def _min_load(self, ph, band=None):
        """Minimum load, and a hold on a started run. Returns the dispatched hydrogen power."""
        lim = self.fc_min if ph > 0 else self.el_min
        if lim <= 0:
            if band is not None and band[0] <= band[1]:
                ph = min(max(ph, band[0]), band[1])
            return ph
        if band is not None and band[0] <= band[1]:
            ph = self._nearest_feasible(ph, band[0], band[1], self.fc_min, self.el_min)
            if self.run_left > 0 and np.sign(ph) == self.run_sign and ph != 0.0:
                self.run_left -= 1
            elif ph != 0.0:
                self.run_left, self.run_sign = self.min_run_h - 1, np.sign(ph)
            else:
                self.run_left, self.run_sign = 0, 0.0
            return ph
        a = abs(ph)
        if self.run_left > 0 and np.sign(ph) == self.run_sign and a > 0:
            ph = np.sign(ph) * max(a, lim)
            self.run_left -= 1
            return ph
        if a < lim / 2.0:
            ph = 0.0  # not worth starting
        elif a < lim:
            ph = np.sign(ph) * lim  # start, but at the minimum operating point
        if ph != 0.0:
            self.run_left = self.min_run_h - 1
            self.run_sign = np.sign(ph)
        else:
            self.run_left, self.run_sign = 0, 0.0
        return ph
