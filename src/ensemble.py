"""Ensembles of already-trained integrated models.

Members are averaged in logit space, the average is recalibrated per window on the
out-of-fold (leave-one-month-out) predictions, and the expected-score rule decides.
Inputs: cache/oof_<member>.npy and cache/test_pred_<submission>.csv (column p_raw).

    python ensemble.py 03_ensemble_phys_nophys.csv phys_noline int
    python ensemble.py 06_x.csv phys_noline int phys_noline_small +cct   (+cct: only for cleared events)
"""
import sys
from calib import *
from scipy.special import logit, expit

# CV out-of-fold file  ->  test predictions written by predict.py / predict3.py
TEST_FILES = {'phys_noline': '01_integrated_physics.csv', 'int': '02_integrated_no_physics.csv',
              'phys_noline_s3': '01_integrated_physics.csv', 'int_s3': '02_integrated_no_physics.csv'}


def L(p):
    return logit(np.clip(p, 1e-5, 1 - 1e-5))


def blend(ps, weights=None):
    weights = np.ones(len(ps)) / len(ps) if weights is None else np.asarray(weights)
    return expit(sum(wk * L(p) for wk, p in zip(weights, ps)))


def blend_members(ps, members, cleared):
    """Logit average of the members; a member written '+name' joins the average only for events whose fault
    is already cleared (the structured CCT model of cctboost.py is better there and worse before clearing)."""
    full = blend(ps)
    base = [p for p, m in zip(ps, members) if not m.startswith('+')]
    return full if len(base) == len(ps) else np.where(cleared, full, blend(base))


def calib_design2(p, w, cl):
    """Per-window Platt scaling plus a separate slope/offset for already-cleared events."""
    z = L(p)
    cols = [z, cl * 1.0, cl * z]
    for win in WINDOWS:
        cols += [(w == win) * 1.0, (w == win) * z]
    return np.c_[tuple(cols)]


def calibrate(p_tr, w_tr, cl_tr, y_tr, p_te, w_te, cl_te, mode='window'):
    if mode == 'window':
        return apply_calib(fit_calib(p_tr, w_tr, y_tr), p_te, w_te)
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=1.0, max_iter=2000).fit(calib_design2(p_tr, w_tr, cl_tr), y_tr)
    return m.predict_proba(calib_design2(p_te, w_te, cl_te))[:, 1]


def cal_cv_mode(TR, p, mode):
    out = np.zeros(len(p)); w = TR.w.values; y = TR.y.values; cl = (TR.cleared.values > 0)
    for m in np.unique(TR.month):
        tr = TR.month.values != m
        out[~tr] = calibrate(p[tr], w[tr], cl[tr], y[tr], p[~tr], w[~tr], cl[~tr], mode)
    return out


def main(out_name, *members, mode='window'):
    TR, TE = load_feats()
    oof = blend_members([np.load(os.path.join(CACHE, f'oof_{m.lstrip("+")}.npy')) for m in members], members,
                        TR.cleared.values > 0)
    report(TR, cal_cv_mode(TR, oof, mode), label='CV ' + '+'.join(members) + ' ' + mode)
    preds = [pd.read_csv(os.path.join(CACHE, 'test_pred_' + TEST_FILES.get(m.lstrip('+'), m.lstrip('+') + '.csv')))
             for m in members]
    for d in preds[1:]:
        assert (d.event_id.values == preds[0].event_id.values).all()
    _, _, _, _, evte, _, _ = load_all()
    assert (preds[0].event_id.values == evte.event_id.values).all()
    w = evte.window_ms.values
    p_raw = blend_members([d.p_raw.values for d in preds], members, TE.cleared.values > 0)
    p = calibrate(oof, TR.w.values, TR.cleared.values > 0, TR.y.values, p_raw, w, TE.cleared.values > 0, mode)
    dec = decide(p, w)
    sub = pd.DataFrame({'event_id': evte.event_id, 'decision': dec})
    assert len(sub) == 12100 and sub.decision.isin(['stable', 'unstable', 'wait']).all()
    sub.to_csv(os.path.join(SUBMISSIONS, out_name), index=False)
    pd.DataFrame({'event_id': evte.event_id, 'p': p, 'p_raw': p_raw, 'w': w}).to_csv(
        os.path.join(CACHE, 'test_pred_' + os.path.basename(out_name)), index=False)
    print(pd.crosstab(w, dec))
    return p, dec


if __name__ == '__main__':
    args = sys.argv[1:]
    mode = 'window'
    if args and args[0].startswith('--mode='):
        mode = args.pop(0).split('=', 1)[1]
    main(args[0], *args[1:], mode=mode)
