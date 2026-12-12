"""Nonlinear DistFlow model of the 33-bus feeder: bus voltages, branch flows, losses and substation power."""
import numpy as np

import planner as M2

import settings as _ST
_ST.apply()

m = M2.m
FEEDER, PU = M2.FEEDER, M2.PU
I_PV, I_W, I_B, I_H = M2.I_PV, M2.I_W, M2.I_B, M2.I_H
S_BASE_MW = m.S_BASE_W / 1e6


def downstream_matrix():
    """(n_branch, n_bus) with a 1 where the bus lies beyond the branch."""
    n_br = len(FEEDER.fr)
    D = np.zeros((n_br, FEEDER.N_BUS))
    for bus in range(FEEDER.N_BUS):
        for k in FEEDER.path[bus]:
            D[k, bus] = 1.0
    return D


def injections(tr):
    """(T, 33) net active and reactive injection in per unit, generation positive."""
    import curtailment as _CF
    n = len(tr["P_load"])
    p = np.zeros((n, FEEDER.N_BUS))
    q = np.zeros((n, FEEDER.N_BUS))
    pv, wd, _curt = _CF.delivered(tr)
    p[:, I_B] = tr["act_b"] / 1e6 * PU
    p[:, I_PV] = np.asarray(pv, float) / 1e6 * PU
    p[:, I_W] = np.asarray(wd, float) / 1e6 * PU
    p[:, I_H] = tr["act_h"] / 1e6 * PU
    q[:, I_H] = tr["qh"] * PU
    if "act_s" in tr:  # the grid connection, in the plant's spare slot
        p[:, m.LAYOUT["SC"] - 1] += np.asarray(tr["act_s"], float) / 1e6 * PU
    return p, q


injections._curtail_wrapper = True
injections._curtail_original = injections


def solve_network(tr):
    """Voltage at every bus and power along every branch, for every hour."""
    p_gen, q_gen = injections(tr)
    s = np.asarray(tr["load_scale"], float).reshape(-1, 1)
    p_net = p_gen - s * FEEDER.P0  # generation minus load, per unit
    q_net = q_gen + FEEDER.q_cap - s * FEEDER.Q0  # capacitors are a fixed injection

    D = downstream_matrix()
    P_br = -(p_net @ D.T)  # positive away from the substation
    Q_br = -(q_net @ D.T)

    v2 = FEEDER.v_squared(p_gen, tr["load_scale"]) + 2.0 * (q_gen @ FEEDER.X)
    v = np.sqrt(np.clip(v2, 0.0, None))

    root = np.where(FEEDER.fr == 0)[0]  # the branches leaving the slack bus
    return {"v": v, "P_br": P_br * S_BASE_MW, "Q_br": Q_br * S_BASE_MW,
            "P_slack": P_br[:, root].sum(1) * S_BASE_MW,
            "Q_slack": Q_br[:, root].sum(1) * S_BASE_MW}


def branch_order():
    """Branches from the substation outwards, and which branches lie beyond each one."""
    n_br = len(FEEDER.fr)
    order = sorted(range(n_br), key=lambda k: len(FEEDER.path[FEEDER.to[k]]))
    beyond = np.zeros((n_br, n_br))  # beyond[k, j] = 1 if branch j is at or past k
    for j in range(n_br):
        for k in FEEDER.path[FEEDER.to[j]]:
            beyond[k, j] = 1.0
    return order, beyond


def solve_distflow(tr, iters=6):
    """The exact DistFlow recursion, which the linearised model drops the quadratic term from."""
    p_gen, q_gen = injections(tr)
    sc = np.asarray(tr["load_scale"], float).reshape(-1, 1)
    p_net = p_gen - sc * FEEDER.P0
    q_net = q_gen + FEEDER.q_cap - sc * FEEDER.Q0
    D = downstream_matrix()
    P0_br = -(p_net @ D.T)  # the lossless flows, the starting point
    Q0_br = -(q_net @ D.T)

    order, beyond = branch_order()
    r, x = FEEDER.r, FEEDER.x
    n = len(tr["P_load"])
    ell = np.zeros_like(P0_br)  # squared current magnitude, per unit
    v2 = np.ones((n, FEEDER.N_BUS))
    move = np.inf
    for _ in range(iters):
        P_br = P0_br + ell @ (beyond * r[None, :]).T
        Q_br = Q0_br + ell @ (beyond * x[None, :]).T
        v2 = np.ones((n, FEEDER.N_BUS))
        for k in order:  # forward, parent before child
            v2[:, FEEDER.to[k]] = (v2[:, FEEDER.fr[k]]
                                   - 2.0 * (r[k] * P_br[:, k] + x[k] * Q_br[:, k])
                                   + (r[k] ** 2 + x[k] ** 2) * ell[:, k])
        new = (P_br ** 2 + Q_br ** 2) / np.clip(v2[:, FEEDER.fr], 1e-6, None)
        move = float(np.max(np.abs(new - ell)))
        ell = new

    loss_p = ell * r[None, :] * S_BASE_MW
    loss_q = ell * x[None, :] * S_BASE_MW
    root = np.where(FEEDER.fr == 0)[0]
    return {"v": np.sqrt(np.clip(v2, 0.0, None)),
            "P_br": P_br * S_BASE_MW, "Q_br": Q_br * S_BASE_MW,
            "loss_p": loss_p, "loss_q": loss_q,
            "P_slack": P_br[:, root].sum(1) * S_BASE_MW,
            "Q_slack": Q_br[:, root].sum(1) * S_BASE_MW,
            "residual": move}


import voltage_rows as _VF
_VF.patch_scoring()
