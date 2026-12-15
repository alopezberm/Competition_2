"""Fault-location estimation and CCT computation with the classical-model simulator."""
from phys_prep import *

ALPHAS = np.linspace(0.02, 0.98, 13)
RFS = np.array([0.0, 0.01, 0.02, 0.03, 0.04])


def subset(st, m):
    out = {}
    for k, v in st.items():
        if k == 'lines_on':
            out[k] = {a: b[m] for a, b in v.items()}
        elif isinstance(v, np.ndarray):
            out[k] = v[m]
        else:
            out[k] = v
    return out


def fault_voltages(st, line, a, Rf):
    """|V| at buses 4,7,9 right after fault inception (E' at pre-fault angles)."""
    n = len(a)
    Yf, K = reduced(n, st['lines_on'], st['sc_on'], st['yl'], st['Xd'], fault=(line, a, Rf))
    Vb = np.einsum('nij,nj->ni', K, st['E'])
    return np.abs(Vb[:, [3, 6, 8]])


def estimate_fault(st, lines, Vmeas):
    """grid search (alpha, Rf) per event minimising squared error to measured fault-on |V4|,|V7|,|V9|."""
    n = len(lines)
    best = np.full(n, np.inf); ba = np.full(n, 0.5); br = np.full(n, 0.02)
    for line in np.unique(lines):
        m = np.where(lines == line)[0]
        s = subset(st, m)
        for a in ALPHAS:
            for r in RFS:
                Vs = fault_voltages(s, line, np.full(len(m), a), np.full(len(m), r))
                e = np.nansum((Vs - Vmeas[m]) ** 2, 1)
                e[np.isnan(Vmeas[m]).all(1)] = np.inf
                upd = e < best[m]
                best[m[upd]] = e[upd]; ba[m[upd]] = a; br[m[upd]] = r
    return ba, br, best


def stage_mats(st, line, a, Rf, reclose=False):
    n = len(a)
    Ypre, _ = reduced(n, st['lines_on'], st['sc_on'], st['yl'], st['Xd'])
    Yf, _ = reduced(n, st['lines_on'], st['sc_on'], st['yl'], st['Xd'], fault=(line, a, Rf))
    lo = {k: v.copy() for k, v in st['lines_on'].items()}
    lo[line] = np.zeros(n, bool)
    Ypost, _ = reduced(n, lo, st['sc_on'], st['yl'], st['Xd'])
    return Ypre, Yf, Ypost


def run_cases(st, line, a, Rf, tc, T=2.5, D=0.0, mode='plain'):
    """tc in seconds (n,). mode: plain | reclose_ok | reclose_perm"""
    Ypre, Yf, Ypost = stage_mats(st, line, a, Rf)
    n = len(a)
    if mode == 'plain':
        seq = [Yf, Ypost]; ts = tc[:, None]
    elif mode == 'reclose_ok':
        seq = [Yf, Ypost, Ypre]; ts = np.c_[tc, tc + 0.30]
    else:
        seq = [Yf, Ypost, Yf, Ypost]; ts = np.c_[tc, tc + 0.30, tc + 0.38]
    sp, tu = simulate(st['E'], st['Pm'], st['H'], seq, ts, T=T, D=D)
    return sp, tu


def cct(st, line, a, Rf, lo=0.03, hi=1.2, iters=8, mode='plain', T=2.5, D=0.0):
    n = len(a)
    L = np.full(n, lo); Hh = np.full(n, hi)
    # check hi unstable; if stable at hi, cct = hi
    for _ in range(iters):
        mid = 0.5 * (L + Hh)
        sp, tu = run_cases(st, line, a, Rf, mid, T=T, D=D, mode=mode)
        un = ~np.isnan(tu)
        Hh = np.where(un, mid, Hh)
        L = np.where(un, L, mid)
    return 0.5 * (L + Hh)
