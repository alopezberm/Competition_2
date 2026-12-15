"""Diagnostic: is a plant's transient reactance X'd the full-plant value or scaled by the units online?
Compares the fault-location fit error of the fault-on voltages under both assumptions (quarter of the training
events). The full-plant value fits better, so event_state uses it."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phys_sim import *
import phys_sim
from build import load_feats
Xtr, Xte, t, evtr, evte, sctr, scte = load_all()
Xtr = fix_pmu(Xtr, evtr); sctr = fix_scada(sctr, evtr)
TR, TE = load_feats()
u = TR[TR.w == 0][['G1_units', 'G2_units', 'G3_units']].values
idx = np.arange(0, 4000, 4)
ev = evtr.iloc[idx].reset_index(drop=True); sc = sctr.iloc[idx].reset_index(drop=True); X = Xtr[idx]
Vmeas = np.nanmedian(X[:, T0 + 1:T0 + 4][:, :, [0, 5, 9]], 1)
phys_sim.RFS = np.array([0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.1])
for name, uxd in [("X'd scaled by units online", u[idx]), ("X'd full plant", N_FULL)]:
    st = event_state(X, ev, sc, u[idx], units_xd=uxd)
    a, r, err = estimate_fault(st, ev.faulted_line.values, Vmeas)
    print(name, 'err', np.nanpercentile(np.sqrt(err / 3), [50, 90]).round(4), 'Rf', pd.Series(r).value_counts().sort_index().to_dict())
