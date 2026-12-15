"""Diagnostic: validation of the simulator on all training events: fault-location fit error, accuracy of the
simulated outcome at the true clearing time, and AUC of t_c - CCT overall and per line. Writes cache/phys_val.npy."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phys_sim import *
from build import load_feats
from sklearn.metrics import roc_auc_score
Xtr, Xte, t, evtr, evte, sctr, scte = load_all()
Xtr = fix_pmu(Xtr, evtr); sctr = fix_scada(sctr, evtr)
TR, TE = load_feats()
u = TR[TR.w == 0][['G1_units', 'G2_units', 'G3_units']].values
st = event_state(Xtr, evtr, sctr, u)
Vmeas = np.nanmedian(Xtr[:, T0 + 1:T0 + 4][:, :, [0, 5, 9]], 1)
lines = evtr.faulted_line.values
import time; t0 = time.time()
a, r, err = estimate_fault(st, lines, Vmeas)
print('fault est time', time.time() - t0, 'err pct', np.nanpercentile(np.sqrt(err / 3), [50, 90, 99]).round(4))
print('alpha dist', np.histogram(a, bins=5)[0], 'Rf dist', pd.Series(r).value_counts().to_dict())
tc = evtr.t_clear_s.values
y = evtr.unstable.values
sim_u = np.zeros(len(y)); C = np.zeros(len(y))
t0 = time.time()
for line in np.unique(lines):
    m = np.where(lines == line)[0]
    s = subset(st, m)
    sp, tu = run_cases(s, line, a[m], r[m], tc[m])
    sim_u[m] = ~np.isnan(tu)
    C[m] = cct(s, line, a[m], r[m])
print('sim time', time.time() - t0)
print('acc', (sim_u == y).mean(), pd.crosstab(y, sim_u))
print('AUC tc-cct', roc_auc_score(y, tc - C))
for line in np.unique(lines):
    m = lines == line
    print(line, 'acc', ((sim_u == y)[m]).mean().round(3), 'auc', roc_auc_score(y[m], (tc - C)[m]).round(4))
np.save(os.path.join(CACHE, 'phys_val.npy'), np.c_[a, r, err, C, sim_u])
