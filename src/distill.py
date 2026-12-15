"""Distilled model for the 0 ms window.

At 0 ms no fault frame exists yet, so the 0/1 label is very noisy given the inputs: it also depends on the
fault's position/resistance and on the random clearing time. The 50 ms ensemble already sees the fault, so its
out-of-fold probability q is a much smoother target. We regress logit(q) on the 0 ms features
(knowledge distillation / learning with privileged information) and recalibrate on the true labels.

    python distill.py 05_ensemble_distilled_0ms.csv 04_ensemble_3models.csv phys_noline int phys_noline_small

Only the 0 ms decisions of the base submission are replaced (the decision rule works window by window).
"""
import sys
from ensemble import *
from model3 import prep_train, cols3, MARGINS
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

SEEDS = (0, 1, 2)
KW = dict(max_iter=300, learning_rate=0.04, min_samples_leaf=40, l2_regularization=1.0)


def w0_cols(TR):
    d0 = TR[TR.w == 0]
    return [c for c in cols3(TR, drop=('line',)) if c not in MARGINS + ['tcf'] and d0[c].notna().any()]


def fit_predict(Dtr, target, Dte, cols):
    z = [HistGradientBoostingRegressor(random_state=s, **KW).fit(Dtr[cols], target).predict(Dte[cols]) for s in SEEDS]
    return np.mean(z, 0)


def platt(z_tr, y_tr, z_te):
    return LogisticRegression(max_iter=1000).fit(z_tr[:, None], y_tr).predict_proba(z_te[:, None])[:, 1]


def main(out_name, base_sub, *members):
    TR, TE = prep_train()
    w = TR.w.values; y = TR.y.values
    pc = cal_cv_mode(TR, blend_members([np.load(os.path.join(CACHE, f'oof_{m.lstrip("+")}.npy')) for m in members],
                                       members, TR.cleared.values > 0), 'window')
    d0 = TR[w == 0].reset_index(drop=True); y0 = y[w == 0]; mon0 = d0.month.values
    q = pc[w == 50]                    # same events, same order (rows are stacked window by window)
    assert (TR.event_id.values[w == 50] == d0.event_id.values).all()
    cols = w0_cols(TR)
    # leave-one-month-out: distilled model and its calibration never see the evaluated month
    z = np.zeros(len(d0))
    for m in np.unique(mon0):
        tr = mon0 != m
        z[~tr] = fit_predict(d0[tr], L(q[tr]), d0[~tr], cols)
    p0 = np.zeros(len(d0))
    for m in np.unique(mon0):
        tr = mon0 != m
        p0[~tr] = platt(z[tr], y0[tr], z[~tr])
    p_new = pc.copy(); p_new[w == 0] = p0
    s_old = report(TR, pc, label='CV base     ')
    s_new = report(TR, p_new, label='CV distilled')
    mon = TR.month.values
    d_old, d_new = decide(pc, w), decide(p_new, w)
    better = sum(score(y[mon == m], d_new[mon == m], w[mon == m]) > score(y[mon == m], d_old[mon == m], w[mon == m])
                 for m in np.unique(mon))
    print(f'gain {s_new - s_old:+.2f} CV points, better in {better} of 9 months')
    # final model on all training events -> test events cut at 0 ms
    _, _, _, _, evte, _, _ = load_all()
    base = pd.read_csv(os.path.join(SUBMISSIONS, base_sub))
    assert (base.event_id.values == evte.event_id.values).all()
    t0 = (TE.w.values == 0)
    z_te = fit_predict(d0, L(q), TE[t0], cols)
    p_te = platt(z, y0, z_te)
    dec = base.decision.values.copy()
    dec[t0] = decide(p_te, np.zeros(t0.sum(), int))
    sub = pd.DataFrame({'event_id': evte.event_id, 'decision': dec})
    assert len(sub) == 12100 and sub.decision.isin(['stable', 'unstable', 'wait']).all()
    sub.to_csv(os.path.join(SUBMISSIONS, out_name), index=False)
    print('0 ms decisions, base:', base.decision[t0].value_counts().to_dict(), '| distilled:', pd.Series(dec[t0]).value_counts().to_dict())
    print('changed decisions at 0 ms: %.1f %%' % (100 * (dec[t0] != base.decision.values[t0]).mean()))


if __name__ == '__main__':
    main(*sys.argv[1:])
