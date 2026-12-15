"""Classical-model transient-stability simulator of the 9-bus grid (vectorised over events).

Steps per event:
 1. reconstruct the pre-fault complex bus voltages from SCADA magnitudes + branch flows (PMU fallback),
 2. derive constant-impedance loads and generator EMFs behind X'd,
 3. Kron-reduce pre/during/post-fault networks to the internal generator nodes,
 4. integrate the swing equations; unstable when two rotor angles separate > 360 deg.
"""
import json
from common import *

BR = {  # name: (from, to, R, X, B)
    'T1': (1, 4, 0.0, 0.0576, 0.0), 'T2': (2, 7, 0.0, 0.0625, 0.0), 'T3': (3, 9, 0.0, 0.0586, 0.0),
    'L4-5': (4, 5, 0.01, 0.085, 0.176), 'L4-6': (4, 6, 0.017, 0.092, 0.158), 'L5-7': (5, 7, 0.032, 0.161, 0.306),
    'L6-9': (6, 9, 0.039, 0.17, 0.358), 'L7-8': (7, 8, 0.0085, 0.072, 0.149), 'L8-9': (8, 9, 0.0119, 0.1008, 0.209),
    'L5-6': (5, 6, 0.012, 0.095, 0.18)}
H_UNIT = np.array([4.137, 0.747, 0.527])
N_FULL = np.array([4, 6, 4])
XD_FULL = np.array([0.0608, 0.1198, 0.1813])
WS = 2 * np.pi * 50


def branch_y(name, sc_on=None):
    f, t, R, X, B = BR[name]
    if name == 'L5-7' and sc_on is not None:
        X = X * np.where(sc_on, 0.55, 1.0)
    return f, t, 1.0 / (R + 1j * np.asarray(X)), B


def ybus(n, lines_on, sc_on):
    """lines_on: dict name->bool array (n,), sc_on bool array. Returns (n,9,9) complex."""
    Y = np.zeros((n, 9, 9), complex)
    for name in BR:
        f, t, y, B = branch_y(name, sc_on)
        on = lines_on[name].astype(float)
        y = y * on if np.ndim(y) else y * on
        i, j = f - 1, t - 1
        Y[:, i, i] += y + 1j * B / 2 * on
        Y[:, j, j] += y + 1j * B / 2 * on
        Y[:, i, j] -= y
        Y[:, j, i] -= y
    return Y


def solve_angle(Vi, Vj, y, B, P):
    """find th = theta_i - theta_j such that P_ij (from i) = P. Newton, vectorised."""
    g, b = y.real, y.imag
    th = np.zeros_like(Vi)
    for _ in range(30):
        # P_ij = Vi^2 g - Vi Vj (g cos th + b sin th)
        f = Vi ** 2 * g - Vi * Vj * (g * np.cos(th) + b * np.sin(th)) - P
        df = -Vi * Vj * (-g * np.sin(th) + b * np.cos(th))
        th = th - f / df
        th = np.clip(th, -1.4, 1.4)
    return th


def reconstruct(sc, pmu_pre, l56_on, sc_on):
    """sc: DataFrame (corrected SCADA). pmu_pre: (n,12) pre-fault PMU medians. returns complex V (n,9)."""
    n = len(sc)
    V = np.c_[[sc[f'V{k}'].values for k in range(1, 10)]].T.astype(float)
    # PMU fallback for magnitudes
    for b, j in [(4, 0), (7, 5), (9, 9)]:
        V[:, b - 1] = np.where(np.isnan(V[:, b - 1]), pmu_pre[:, j], V[:, b - 1])
    V = np.where(np.isnan(V), 1.02, V)
    th = np.zeros((n, 9))

    def P(c, pj=None):
        v = sc[c].values.astype(float)
        if pj is not None:
            v = np.where(np.isnan(v), pmu_pre[:, pj], v)
        return v

    def flow_angle(name, Pm):
        f, t, y, B = branch_y(name, sc_on)
        return solve_angle(V[:, f - 1], V[:, t - 1], y * np.ones(n), B, Pm)

    th[:, 3] = 0.0
    # PMU angle differences are the most direct measurement
    d74 = pmu_pre[:, 6] - pmu_pre[:, 1]
    d94 = pmu_pre[:, 10] - pmu_pre[:, 1]
    th45 = flow_angle('L4-5', P('P_L4-5', 3))
    th46 = flow_angle('L4-6', P('P_L4-6', 4))
    th[:, 4] = -th45
    th[:, 5] = -th46
    th57 = flow_angle('L5-7', P('P_L5-7'))
    t7_scada = th[:, 4] - th57
    th[:, 6] = np.where(np.isnan(d74), t7_scada, d74)
    th[:, 6] = np.where(np.isnan(th[:, 6]), 0.1, th[:, 6])
    th69 = flow_angle('L6-9', P('P_L6-9'))
    t9_scada = th[:, 5] - th69
    th[:, 8] = np.where(np.isnan(d94), t9_scada, d94)
    th[:, 8] = np.where(np.isnan(th[:, 8]), 0.08, th[:, 8])
    th78 = flow_angle('L7-8', P('P_L7-8', 8))
    th[:, 7] = th[:, 6] - np.nan_to_num(th78, nan=0.05)
    # generator buses through transformers (no load at 1,2,3): P_T = P_G
    for g, (bus, tb) in enumerate([(1, 4), (2, 7), (3, 9)]):
        name = f'T{g + 1}'
        Pg = sc[f'P_G{g + 1}'].values.astype(float)
        f, t, y, B = branch_y(name)
        tht = solve_angle(V[:, bus - 1], V[:, tb - 1], y * np.ones(n), B, np.nan_to_num(Pg, nan=0.0))
        th[:, bus - 1] = th[:, tb - 1] + tht
    Vc = V * np.exp(1j * th)
    # fill missing generator powers via injections later
    return Vc


def operating_point(Vc, lines_on, sc_on, units, units_xd=None):
    """Return loads admittance (n,9), E' (n,3), Pm (n,3), H (n,3), Xd (n,3)."""
    n = Vc.shape[0]
    Y = ybus(n, lines_on, sc_on)
    I = np.einsum('nij,nj->ni', Y, Vc)
    S = Vc * np.conj(I)  # injections
    yl = np.zeros((n, 9), complex)
    for b in [4, 5, 6, 7, 8]:  # buses 5..9 index 4..8 (only 5,6,8 have loads; 7,9 ~0)
        Sl = -S[:, b]
        yl[:, b] = np.conj(Sl) / np.abs(Vc[:, b]) ** 2
    # bus 4 injection ~0 too; ignore
    u = np.clip(units, 0.5, None)
    H = u * H_UNIT
    Xd = XD_FULL * N_FULL / (u if units_xd is None else np.clip(units_xd, 0.5, None))
    Sg = S[:, :3]
    Ig = np.conj(Sg / Vc[:, :3])
    E = Vc[:, :3] + 1j * Xd * Ig
    Pm = Sg.real
    return yl, E, Pm, H, Xd


def reduced(n, lines_on, sc_on, yl, Xd, fault=None):
    """Kron-reduced admittance to internal nodes. fault: (line_name, alpha (n,), Rf (n,)) adds a fault node.
    Returns Yred (n,3,3) and K (n,9,3) mapping E -> bus voltages."""
    nb = 9 + (1 if fault is not None else 0)
    Y = np.zeros((n, nb, nb), complex)
    Y[:, :9, :9] = ybus(n, lines_on, sc_on)
    Y[:, np.arange(9), np.arange(9)] += yl
    for g in range(3):
        Y[:, g, g] += 1.0 / (1j * Xd[:, g])
    if fault is not None:
        name, a, Rf = fault
        f, t, y, B = branch_y(name, sc_on)
        on = lines_on[name]
        i, j = f - 1, t - 1
        # remove the healthy line series part (shunts kept), add two sections through fault node
        ys = y * np.ones(n)
        Y[:, i, i] -= ys * on; Y[:, j, j] -= ys * on; Y[:, i, j] += ys * on; Y[:, j, i] += ys * on
        a = np.clip(a, 1e-3, 1 - 1e-3)
        y1 = ys / a; y2 = ys / (1 - a)
        k = 9
        Y[:, i, i] += y1; Y[:, k, k] += y1; Y[:, i, k] -= y1; Y[:, k, i] -= y1
        Y[:, j, j] += y2; Y[:, k, k] += y2; Y[:, j, k] -= y2; Y[:, k, j] -= y2
        Y[:, k, k] += 1.0 / np.maximum(Rf, 1e-4)
    Ygg = np.zeros((n, 3, 3), complex)
    Ygb = np.zeros((n, 3, nb), complex)
    for g in range(3):
        Ygg[:, g, g] = 1.0 / (1j * Xd[:, g])
        Ygb[:, g, g] = -1.0 / (1j * Xd[:, g])
    Ybg = np.transpose(Ygb, (0, 2, 1))
    K = -np.linalg.solve(Y, Ybg)  # bus voltages = K @ E
    Yred = Ygg + Ygb @ K
    return Yred, K[:, :9, :]


def pe(Yred, E):
    I = np.einsum('nij,nj->ni', Yred, E)
    return (E * np.conj(I)).real


def simulate(E0, Pm, H, Yseq, t_switch, T=3.0, dt=0.002, D=0.0):
    """Yseq: list of Yred arrays (n,3,3); t_switch: (n, len(Yseq)-1) times (s) at which to move to next stage.
    Returns max angle spread (rad) and time of exceeding 2*pi (nan if never)."""
    n = E0.shape[0]
    mag = np.abs(E0)
    d = np.angle(E0).copy()
    w = np.zeros((n, 3))
    M = 2 * H / WS
    spread_max = np.zeros(n)
    t_unst = np.full(n, np.nan)
    stages = np.stack(Yseq, 1)  # (n,S,3,3)
    t = 0.0
    nsteps = int(T / dt)
    idx = np.arange(n)

    def acc(d, w, stage):
        Yr = stages[idx, stage]
        E = mag * np.exp(1j * d)
        P = pe(Yr, E)
        return (Pm - P - D * w / WS) / M

    for s in range(nsteps):
        stage = (t_switch <= t + 1e-9).sum(1)
        a1 = acc(d, w, stage)
        d_half = d + 0.5 * dt * w; w_half = w + 0.5 * dt * a1
        a2 = acc(d_half, w_half, stage)
        d = d + dt * w_half
        w = w + dt * a2
        t += dt
        sp = d.max(1) - d.min(1)
        spread_max = np.maximum(spread_max, sp)
        newu = np.isnan(t_unst) & (sp > 2 * np.pi)
        t_unst[newu] = t
        if s % 50 == 0 and np.all(~np.isnan(t_unst) | (sp < 0)):
            break
    return spread_max, t_unst


# ------------------------------------------------------------------ WLS state estimation
FLOW_LINES = ['L4-5', 'L4-6', 'L5-7', 'L6-9', 'L7-8', 'L8-9']


def _meas(Vm, th, Y, sc_on):
    """measurement vector: V(9), Pflow(6), PG(3), QG(3), Pinj 4,7,9 (3), Qinj 4,7,9 (3), d74, d94"""
    Vc = Vm * np.exp(1j * th)
    S = Vc * np.conj(np.einsum('nij,nj->ni', Y, Vc))
    fl = []
    for name in FLOW_LINES:
        f, t, y, B = branch_y(name, sc_on)
        Vi, Vj = Vc[:, f - 1], Vc[:, t - 1]
        fl.append((Vi * np.conj(y * (Vi - Vj) + 1j * B / 2 * Vi)).real)
    return np.concatenate([Vm, np.stack(fl, 1), S[:, :3].real, S[:, :3].imag,
                           S[:, [3, 6, 8]].real, S[:, [3, 6, 8]].imag,
                           (th[:, 6] - th[:, 3])[:, None], (th[:, 8] - th[:, 3])[:, None]], 1)


def state_estimate(sc, pmu_pre, lines_on, sc_on, Vc0, iters=6):
    n = len(sc)
    Y = ybus(n, lines_on, sc_on)
    z = np.full((n, 29), np.nan)
    sig = np.ones(29)
    for k in range(9):
        z[:, k] = sc[f'V{k + 1}'].values
    sig[:9] = 0.009
    for k, name in enumerate(FLOW_LINES):
        z[:, 9 + k] = sc[f'P_{name}'].values
    sig[9:15] = 0.006
    for g in range(3):
        z[:, 15 + g] = sc[f'P_G{g + 1}'].values
        z[:, 18 + g] = sc[f'Q_G{g + 1}'].values
    sig[15:18] = 0.006; sig[18:21] = 0.02
    z[:, 21:27] = 0.0; sig[21:27] = 1e-3
    z[:, 27] = pmu_pre[:, 6] - pmu_pre[:, 1]
    z[:, 28] = pmu_pre[:, 10] - pmu_pre[:, 1]
    sig[27:29] = 0.004
    # PMU magnitudes / flows as extra measurements (more precise): blend into V4,V7,V9 and flows
    extra = np.c_[pmu_pre[:, 0], pmu_pre[:, 5], pmu_pre[:, 9], pmu_pre[:, 3], pmu_pre[:, 4], pmu_pre[:, 8]]
    ex_idx = [3, 6, 8, 9, 10, 13]
    ex_sig = np.array([0.003, 0.003, 0.003, 0.006, 0.006, 0.006])
    Z = np.concatenate([z, extra], 1)
    SIG = np.concatenate([sig, ex_sig])
    W = np.where(np.isnan(Z), 0.0, 1.0 / SIG ** 2)
    Z = np.nan_to_num(Z)

    def h(x):
        Vm = x[:, :9]
        th = np.concatenate([x[:, 9:12], np.zeros((n, 1)), x[:, 12:]], 1)
        m = _meas(Vm, th, Y, sc_on)
        return np.concatenate([m, m[:, ex_idx]], 1)

    th0 = np.angle(Vc0) - np.angle(Vc0[:, 3:4])
    x = np.concatenate([np.abs(Vc0), th0[:, :3], th0[:, 4:]], 1)
    x0 = np.array([1.02] * 9 + [0.1, 0.1, 0.1, -0.05, -0.05, 0.1, 0.05, 0.08])
    x = np.where(np.isfinite(x), x, x0)
    # weak prior keeps the problem well-posed when measurements are missing
    prior_w = np.array([1 / 0.1 ** 2] * 9 + [1 / 0.5 ** 2] * 8)
    for _ in range(iters):
        hx = h(x)
        r = Z - hx
        J = np.zeros((n, Z.shape[1], 17))
        eps = 1e-5
        for k in range(17):
            xp = x.copy(); xp[:, k] += eps
            J[:, :, k] = (h(xp) - hx) / eps
        JW = J * W[:, :, None]
        A = np.einsum('nmk,nml->nkl', JW, J) + np.diag(prior_w)[None]
        b = np.einsum('nmk,nm->nk', JW, r) + prior_w * (x0 - x) * 0.0
        x = x + np.linalg.solve(A, b[..., None])[..., 0]
    th = np.concatenate([x[:, 9:12], np.zeros((n, 1)), x[:, 12:]], 1)
    res = (Z - h(x)) * np.sqrt(W)
    return x[:, :9] * np.exp(1j * th), np.sqrt((res ** 2).mean(1))
