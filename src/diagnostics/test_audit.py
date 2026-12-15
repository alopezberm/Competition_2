"""Test-period audit (plan steps F and H, notebook section 12).

F. The test period has changes the CV cannot check (auto-reclose on L5-7 and L6-9, the new line L5-6, lower G3
   inertia). For every line and month we compare the mean ensemble probability with that of a physics-only model
   (1-D logistic on log t_c and log CCT, fitted on the training events) and check that their ratio in the test period
   is the same as in training.
H. Pseudo-labels: how many test events would be confidently labelled, and how many of those are unstable.

Needs the outputs of run_all.py (cache/test_pred_ensemble_cct_cleared_base.csv, cache/test_pred_04_ensemble_3models.csv).

    python src/diagnostics/test_audit.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.linear_model import LogisticRegression
from model3 import *
from ensemble import blend_members, cal_cv_mode
from predict import reclose_prob

pd.set_option('display.width', 200)
TR, TE = prep_train()
Ptr, Pte = load_phys()
_, _, _, evtr, evte, _, _ = load_all()

# physics-only model, fitted on the training events at their true clearing time
c_tr = Ptr['cct_est'] * 1000; tc_tr = evtr.t_clear_s.values * 1000; ok = ~np.isnan(c_tr)
lr = LogisticRegression(C=100).fit(np.c_[np.log(tc_tr[ok]), np.log(c_tr[ok])], evtr.unstable.values[ok])


def phys_prob(D, cct, rec=None, cct_perm=None, p_perm=0.30):
    """Integrated physics-only P(unstable): detected t_c if cleared, else the clearing-time distribution."""
    P = tc_dist(D.p_pott.values)
    P[TC_GRID[None, :] <= D.w.values[:, None]] = 0
    P /= P.sum(1, keepdims=True)
    cl = D.cleared.values > 0
    lg = np.log(TC_GRID)

    def pr(lc):
        pn = (P * lr.predict_proba(np.c_[np.tile(lg, len(D)), np.repeat(lc, len(lg))])[:, 1].reshape(len(D), -1)).sum(1)
        pc = lr.predict_proba(np.c_[np.log(np.where(cl, D.tc.values, 100.0)), lc])[:, 1]
        return np.where(cl, pc, pn)

    p = pr(np.log(cct))
    if rec is not None:
        p = (1 - p_perm * rec) * p + p_perm * rec * pr(np.log(cct_perm))
    return p


def table(D, by):
    g = D.groupby(by).agg(n=('p_ml', 'size'), ensemble=('p_ml', 'mean'), physics=('p_ph', 'mean'))
    g['ratio'] = g.ensemble / g.physics
    return g.round(3)


# training: out-of-fold ensemble of submission 06 (windows >= 50 ms)
M = ['phys_noline', 'int', 'phys_noline_small', '+cct']
oof = cal_cv_mode(TR, blend_members([np.load(os.path.join(CACHE, f'oof_{m.lstrip("+")}.npy')) for m in M], M,
                                    TR.cleared.values > 0), 'window')
TRv = TR[TR.w >= 50].copy()
TRv['p_ml'] = oof[TR.w.values >= 50]
TRv['line_name'] = np.tile(evtr.faulted_line.values, len(WINDOWS) - 1)
TRv = TRv[TRv.cct_est.notna()].copy()
TRv['p_ph'] = phys_prob(TRv, TRv.cct_est.values)

# test: the same ensemble's calibrated probabilities
T = pd.read_csv(os.path.join(CACHE, 'test_pred_ensemble_cct_cleared_base.csv'))
assert (T.event_id.values == evte.event_id.values).all()
TEv = TE.copy()
TEv['p_ml'] = T.p.values
TEv['line_name'] = evte.faulted_line.values
TEv['month'] = pd.to_datetime(evte.time_utc).dt.month.values
TEv['rec'] = reclose_prob(evte)
TEv['cct_perm'] = np.where(np.isnan(Pte['cct_est_perm']), Pte['cct_est'], Pte['cct_est_perm']) * 1000
TEv = TEv[(TEv.w >= 50) & TEv.cct_est.notna()].copy()
TEv['p_ph'] = phys_prob(TEv, TEv.cct_est.values, rec=TEv.rec.values, cct_perm=TEv.cct_perm.values)

print('F. Mean P(unstable), ensemble vs physics only, windows >= 50 ms')
print('training (out-of-fold), by line:'); print(table(TRv, 'line_name').T.to_string())
print('\ntest, by month:'); print(table(TEv, 'month').T.to_string())
print('\ntest, ratio ensemble / physics by line and month:'); print(table(TEv, ['line_name', 'month']).ratio.unstack('month').to_string())

print('\nH. Pseudo-labels')
P4 = pd.read_csv(os.path.join(CACHE, 'test_pred_04_ensemble_3models.csv'))
m = (P4.w.values >= 150) & (TE.cleared.values > 0)
conf = m & ((P4.p.values < 0.01) | (P4.p.values > 0.99))
print(f'test events cut at >= 150 ms and already cleared: {m.sum()}; confidently predicted (p < 1 % or > 99 %): '
      f'{conf.sum()}, of which unstable: {(conf & (P4.p.values > 0.99)).sum()}')
