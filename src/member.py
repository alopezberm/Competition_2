"""Extra ensemble members: the integrated physics model with other hyper-parameters.

    python member.py <variant> cv     -> cache/oof_<variant>.npy   (leave-one-month-out CV)
    python member.py <variant> test   -> cache/test_pred_<variant>.csv (final model, raw probabilities)

The two parts are independent and can run in parallel. ensemble.py combines members.
"""
import sys
from model3 import *
from predict import reclose_status, reclose_prob
from preprocess import fix_pmu

SEEDS = (0, 1, 2)
VARIANTS = {
    # shallower, more regularised trees
    'phys_noline_small': dict(drop=('line',), kw=dict(max_iter=300, learning_rate=0.08, max_leaf_nodes=15,
                                                       min_samples_leaf=100, l2_regularization=3.0)),
    # deeper trees
    'phys_noline_deep': dict(drop=('line',), kw=dict(max_iter=300, learning_rate=0.06, max_leaf_nodes=63,
                                                      min_samples_leaf=20)),
    # the model of submission 01 with its CV averaged over the same 3 seeds as the final model
    # (test predictions: cache/test_pred_01_integrated_physics.csv)
    'phys_noline_s3': dict(drop=('line',), kw=dict(max_iter=300, learning_rate=0.06), seeds_cv=SEEDS),
}


def run_cv(name):
    v = VARIANTS[name]
    TR, TE = prep_train()
    cols = cols3(TR, drop=v['drop'])
    oof = cv3(TR, cols, seeds=v.get('seeds_cv', (0,)), **v['kw'])
    np.save(os.path.join(CACHE, f'oof_{name}.npy'), oof)
    report(TR, cal_cv(TR, oof), label=name + ' cal')


def run_test(name):
    v = VARIANTS[name]
    TR, TE = prep_train()
    cols = cols3(TR, drop=v['drop'])
    models = [fit_g3(TR, cols, s, **v['kw']) for s in SEEDS]
    _, Xte, t, evtr, evte, _, _ = load_all()
    Xte = fix_pmu(Xte, evte)
    w = evte.window_ms.values
    ck = detect_clear(Xte)
    status = reclose_status(Xte, w, ck)
    rec = reclose_prob(evte)
    _, Pte = load_phys()
    perm = phys_frame_perm(Pte, w)
    D = TE.copy()
    if 'line' in cols:
        D.loc[D.line == LINES.index('L5-6'), 'line'] = np.nan
    p_raw = integrate(models, D, cols, rec=rec, status=status, phys_perm=perm)
    pd.DataFrame({'event_id': evte.event_id, 'p_raw': p_raw, 'w': w}).to_csv(
        os.path.join(CACHE, f'test_pred_{name}.csv'), index=False)


def run_cv_int_s3():
    """The no-physics model of submission 02 with its CV averaged over 3 seeds -> cache/oof_int_s3.npy
    (test predictions: cache/test_pred_02_integrated_no_physics.csv)"""
    from model2 import cv_integrated
    TR, TE = load_feats()
    TR = add_tc(TR)
    cols = feat_cols(TR, drop=('tc',))
    cols = [c for c in cols if c != 'tcf'] + ['tcf']
    oof = cv_integrated(TR, cols, seeds=SEEDS, max_iter=300, learning_rate=0.06)
    np.save(os.path.join(CACHE, 'oof_int_s3.npy'), oof)
    report(TR, cal_cv(TR, oof), label='int_s3 cal')


if __name__ == '__main__':
    name, part = sys.argv[1], sys.argv[2]
    if name == 'int_s3':
        run_cv_int_s3()
    else:
        run_cv(name) if part == 'cv' else run_test(name)
