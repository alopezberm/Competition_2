"""Diagnostic: effect of the damping D (2 to 20 pu) on the simulated CCT: accuracy, AUC, false positives and
negatives (quarter of the training events). D = 5 was chosen; see also sim_fidelity.py."""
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
st = event_state(X, ev, sc, u[idx])
a, r, err = estimate_fault(st, lines, Vmeas)
for D, T in [(2, 2.0), (5, 2.0), (10, 2.0), (20, 2.0)]:
    C = np.zeros(len(y))
    for line in np.unique(lines):
        m = np.where(lines == line)[0]
        C[m] = cct(subset(st, m), line, a[m], r[m], T=T, D=D)
    pred = tc > C
    fp = ((pred == 1) & (y == 0)).sum(); fn = ((pred == 0) & (y == 1)).sum()
    print(f'D={D} T={T} acc {(pred == y).mean():.4f} AUC {roc_auc_score(y, tc - C):.4f} FP {fp} FN {fn}', flush=True)
