"""Diagnostic: simulator speed vs accuracy (time step, horizon, bisection steps) on a quarter of the training events:
run time, AUC of t_c - CCT and accuracy at the true clearing time. Chose dt = 5 ms, 1.5 s, 7 bisection steps."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phys_sim import *
from build import load_feats
from sklearn.metrics import roc_auc_score
import time, physics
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
import phys_sim
orig = physics.simulate
for dt, T, it in [(0.002, 2.0, 8), (0.005, 1.5, 7), (0.005, 2.0, 7)]:
    def sim2(*args, T=T, dt=dt, D=0.0):
        return orig(*args, T=T, dt=dt, D=D)
    phys_sim.simulate = sim2
    t0 = time.time()
    C = np.zeros(len(y))
    for line in np.unique(lines):
        m = np.where(lines == line)[0]
        C[m] = cct(subset(st, m), line, a[m], r[m], T=T, D=5, iters=it)
    print(dt, T, it, 'time', round(time.time() - t0, 1), 'AUC', round(roc_auc_score(y, tc - C), 4), 'acc', ((tc > C) == y).mean())
