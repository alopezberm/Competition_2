"""Diagnostic: inertia of G3 after the refurbishment (test period, November-December).
Scales G3's unit inertia from 1.0 to 0.4 and compares the measured and simulated fault-on angle drift between
bus 9 and bus 4, per 10-day period. The best match from late November gives the 0.68 factor used in preprocess.h_mult."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phys_inertia import *
import physics
Xtr, Xte, t, evtr, evte, sctr, scte = load_all()
Xte = fix_pmu(Xte, evte); scte = fix_scada(scte, evte)
TR, TE = load_feats()
per = evte.time_utc.dt.strftime('%m') + np.where(evte.time_utc.dt.day <= 10, 'a', np.where(evte.time_utc.dt.day <= 20, 'b', 'c'))
orig = physics.H_UNIT.copy()
res = {}
for k in [1.0, 0.85, 0.7, 0.6, 0.5, 0.4]:
    physics.H_UNIT[:] = orig * np.array([1, 1, k])
    import phys_prep; phys_prep.H_UNIT = physics.H_UNIT
    sel = (evte.window_ms.values >= 100) & per.isin(['11a', '11b', '11c', '12a', '12b', '12c']).values
    s, m = run(Xte[sel], evte[sel].reset_index(drop=True), scte[sel].reset_index(drop=True), TE[sel][['G1_units', 'G2_units', 'G3_units']].values)
    d = pd.DataFrame({'per': per[sel].values, 'e': np.abs((m[:, 2] - m[:, 0]) - (s[:, 2] - s[:, 0])), 'r': (m[:, 2] - m[:, 0]) / (s[:, 2] - s[:, 0]), 'big': np.abs(s[:, 2] - s[:, 0]) > 0.02})
    res[k] = d.groupby('per').apply(lambda x: pd.Series({'mae': x.e.median(), 'r': x.r[x.big].median()}))
    print(k, res[k].round(4).T.to_string(), flush=True)
physics.H_UNIT[:] = orig
