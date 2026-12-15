"""Diagnostic: inertia scaled by the units online vs full-plant inertia: accuracy and AUC of the simulated CCT
(quarter of the training events). Scaling by the units online is better, so event_state uses it."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phys_sim import *
from build import load_feats
from sklearn.metrics import roc_auc_score
Xtr, Xte, t, evtr, evte, sctr, scte = load_all()
Xtr = fix_pmu(Xtr, evtr); sctr = fix_scada(sctr, evtr)
TR, TE = load_feats()
u = TR[TR.w == 0][['G1_units', 'G2_units', 'G3_units']].values
idx = np.arange(0, 4000, 4)
ev = evtr.iloc[idx].reset_index(drop=True); sc = sctr.iloc[idx].reset_index(drop=True); X = Xtr[idx]
Vmeas = np.nanmedian(X[:, T0 + 1:T0 + 4][:, :, [0, 5, 9]], 1)
y = ev.unstable.values; tc = ev.t_clear_s.values; lines = ev.faulted_line.values
for name, uh in [('H scaled', u[idx]), ('H full', np.tile(N_FULL, (len(idx), 1)).astype(float))]:
    st = event_state(X, ev, sc, uh)
    a, r, err = estimate_fault(st, lines, Vmeas)
    C = np.zeros(len(y))
    for line in np.unique(lines):
        m = np.where(lines == line)[0]
        C[m] = cct(subset(st, m), line, a[m], r[m], T=2.0)
    pred = tc > C
    print(name, 'acc', (pred == y).mean().round(4), 'AUC', round(roc_auc_score(y, tc - C), 4), 'cct pct', np.percentile(C, [5, 50, 95]).round(3))
