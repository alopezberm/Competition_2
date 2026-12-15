"""Diagnostic: measured vs simulated angle drift at the PMU buses between the 5th and 10th fault-on frames
(after the inception jump), per 10-day period, train and test. Its helpers are used by phys_h3.py and phys_h3b.py."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phys_sim import *
from build import load_feats


def drift(st, line, a, Rf, k_frames=(5, 10)):
    n = len(a)
    Ypre, Yf, Ypost = stage_mats(st, line, a, Rf)
    _, K = reduced(n, st['lines_on'], st['sc_on'], st['yl'], st['Xd'], fault=(line, a, Rf))
    mag = np.abs(st['E']); d = np.angle(st['E']).copy(); w = np.zeros((n, 3))
    M = 2 * st['H'] / WS
    dt = 0.001
    out = {}
    Vb0 = np.einsum('nij,nj->ni', K, st['E'])
    for s in range(1, max(k_frames) * 10 + 1):
        E = mag * np.exp(1j * d)
        a1 = (st['Pm'] - pe(Yf, E)) / M
        w = w + dt * a1; d = d + dt * w
        if s % 10 == 0 and s // 10 in k_frames:
            Vb = np.einsum('nij,nj->ni', K, mag * np.exp(1j * d))
            ang = np.angle(Vb / Vb0)  # change since inception
            out[s // 10] = ang[:, [3, 6, 8]]
    return out


def run(X, ev, sc, units):
    st = event_state(X, ev, sc, units)
    Vmeas = np.nanmedian(X[:, T0 + 1:T0 + 4][:, :, [0, 5, 9]], 1)
    lines = ev.faulted_line.values
    a, r, err = estimate_fault(st, lines, Vmeas)
    sim = np.full((len(ev), 3), np.nan)
    for line in np.unique(lines):
        m = np.where(lines == line)[0]
        o = drift(subset(st, m), line, a[m], r[m])
        sim[m] = o[10] - o[5]
    th = X[:, :, [1, 6, 10]]
    meas = th[:, T0 + 10] - th[:, T0 + 5]
    return sim, meas


if __name__ == '__main__':
    Xtr, Xte, t, evtr, evte, sctr, scte = load_all()
    Xtr, Xte = fix_pmu(Xtr, evtr), fix_pmu(Xte, evte)
    sctr, scte = fix_scada(sctr, evtr), fix_scada(scte, evte)
    TR, TE = load_feats()
    s1, m1 = run(Xtr, evtr, sctr, TR[TR.w == 0][['G1_units', 'G2_units', 'G3_units']].values)
    sel = evte.window_ms.values >= 100
    s2, m2 = run(Xte[sel], evte[sel].reset_index(drop=True), scte[sel].reset_index(drop=True), TE[sel][['G1_units', 'G2_units', 'G3_units']].values)
    # relative drift between buses (removes common reference rotation): bus9-bus4, bus7-bus4
    for nm, s, m, ev in [('train', s1, m1, evtr), ('test', s2, m2, evte[sel].reset_index(drop=True))]:
        df = pd.DataFrame({'per': ev.time_utc.dt.strftime('%m') + np.where(ev.time_utc.dt.day <= 10, 'a', np.where(ev.time_utc.dt.day <= 20, 'b', 'c')),
                           'r74': (m[:, 1] - m[:, 0]) / (s[:, 1] - s[:, 0]), 'r94': (m[:, 2] - m[:, 0]) / (s[:, 2] - s[:, 0]),
                           'big74': np.abs(s[:, 1] - s[:, 0]) > 0.02, 'big94': np.abs(s[:, 2] - s[:, 0]) > 0.02})
        g = df.groupby('per').apply(lambda d: pd.Series({'r74': d.r74[d.big74].median(), 'r94': d.r94[d.big94].median(), 'n': len(d)}))
        print(nm); print(g.round(3).T.to_string())
