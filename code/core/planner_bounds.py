"""Upper bounds on unserved demand and curtailment in the planner."""
import numpy as np
import scipy.sparse as sp


import planner as M2

_APPLIED = [False]
NET_BOUNDS = [False]
GROSS_CHARGE = [False]


def apply(verbose=True):
    """Wrap the current MPC2 so every horizon bounds u by the load and w by the generation."""
    if _APPLIED[0]:
        if verbose:
            print("planner_bounds: already applied")
        return M2.MPC2

    Base = M2.MPC2
    NV, DEF, CUR = M2.NV, M2.DEF, M2.CUR

    class BoundedMPC2(Base):
        """MPC2 with the two physical bounds equation (12) always implied and never imposed."""

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            H, n = self.H, self.n

            rows = np.zeros((2 * H, n))
            for k in range(H):
                rows[2 * k, NV * k + DEF] = 1.0  # u_k <= Lhat_k
                rows[2 * k + 1, NV * k + CUR] = 1.0  # w_k <= Ghat_k
            self._gross = bool(GROSS_CHARGE[0])
            if self._gross:
                g = np.zeros((H, n))
                for k in range(H):
                    g[k, NV * k + M2.BC] = 1.0
                    g[k, NV * k + M2.HC] = 1.0
                rows = np.vstack([rows, g])
            self._n_bound = rows.shape[0]

            n_soc = 3 * H if self.s_conv else 0
            soc_block = self.A[self.A.shape[0] - n_soc:] if n_soc else None

            self.Aub = sp.vstack([self.Aub, sp.csc_matrix(rows)], format="csc")
            self.n_ub = self.n_ub + self._n_bound

            I = sp.identity(n, format="csr")
            blocks = [self.Aeq, self.Aub, -I[self.i_lo], I[self.i_hi]]
            if n_soc:
                blocks.append(soc_block)
            self.A = sp.vstack(blocks, format="csc")

            import clarabel
            self.cones = [clarabel.ZeroConeT(self.n_eq),
                          clarabel.NonnegativeConeT(self.n_ub + len(self.i_lo)
                                                    + len(self.i_hi))]
            if n_soc:
                self.cones += [clarabel.SecondOrderConeT(3) for _ in range(H)]

        def _b(self, soc, soh2, load_mw, res_mw, blo, bhi, s_term):
            """The parent's inequality right-hand side, with the two forecast bounds appended."""
            bub = super()._b(soc, soh2, load_mw, res_mw, blo, bhi, s_term)
            H = self.H
            load = np.asarray(load_mw, float).ravel()
            res = np.asarray(res_mw, float).ravel()
            extra = np.empty(2 * H)
            if NET_BOUNDS[0]:
                extra[0::2] = load[:H] - res[:H]
                extra[1::2] = res[:H] - load[:H]
            else:
                extra[0::2] = load[:H]
                extra[1::2] = res[:H]
            if self._gross:
                extra = np.concatenate([extra, res[:H] - load[:H]])
            return np.concatenate([bub, np.maximum(extra, 0.0)])

    BoundedMPC2.__name__ = "BoundedMPC2"
    M2.MPC2 = BoundedMPC2
    _APPLIED[0] = True
    if verbose:
        print("planner_bounds: u_k <= Lhat_k and w_k <= Ghat_k attached to %s"
              % " -> ".join(c.__name__ for c in BoundedMPC2.__mro__[:3]))
    return BoundedMPC2
