"""Diagnostic: day-by-day ratio of measured to simulated fault-on angle drift (bus 9 - bus 4), 1 November to
7 December, to date the change in G3's inertia (refurbishment completed 26 November)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phys_inertia import *
Xtr, Xte, t, evtr, evte, sctr, scte = load_all()
Xte = fix_pmu(Xte, evte); scte = fix_scada(scte, evte)
TR, TE = load_feats()
sel = (evte.window_ms.values >= 100) & (evte.time_utc >= '2026-11-01').values & (evte.time_utc < '2026-12-08').values
ev = evte[sel].reset_index(drop=True)
s, m = run(Xte[sel], ev, scte[sel].reset_index(drop=True), TE[sel][['G1_units', 'G2_units', 'G3_units']].values)
d = pd.DataFrame({'day': ev.time_utc.dt.strftime('%m-%d'), 'r': (m[:, 2] - m[:, 0]) / (s[:, 2] - s[:, 0]), 'big': np.abs(s[:, 2] - s[:, 0]) > 0.03, 'u3': TE[sel].G3_units.values})
d = d[d.big]
g = d.groupby('day').agg(r=('r', 'median'), q25=('r', lambda x: x.quantile(.25)), q75=('r', lambda x: x.quantile(.75)), n=('r', 'size'), u3=('u3', 'mean'))
print(g.round(2).to_string())
