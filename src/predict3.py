"""Final model v3: integrated clearing-time model with physics features. Writes submission."""
import sys
from model3 import *
from predict import reclose_status, reclose_prob
from preprocess import fix_pmu

SEEDS = (0, 1, 2)
KW = dict(max_iter=300, learning_rate=0.06)


def main(variant='phys_noline', out_name='01_integrated_physics.csv'):
    TR, TE = prep_train()
    cols = cols3(TR, drop=('line',)) if variant.endswith('noline') else cols3(TR)
    models = [fit_g3(TR, cols, s, **KW) for s in SEEDS]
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
    oof = np.load(os.path.join(CACHE, f'oof_{variant}.npy'))
    cal = fit_calib(oof, TR.w.values, TR.y.values)
    p = apply_calib(cal, p_raw, w)
    dec = decide(p, w)
    sub = pd.DataFrame({'event_id': evte.event_id, 'decision': dec})
    assert len(sub) == 12100 and sub.decision.isin(['stable', 'unstable', 'wait']).all()
    sub.to_csv(os.path.join(SUBMISSIONS, out_name), index=False)
    pd.DataFrame({'event_id': evte.event_id, 'p': p, 'p_raw': p_raw, 'w': w}).to_csv(
        os.path.join(CACHE, 'test_pred_' + out_name), index=False)
    print(pd.crosstab(w, dec))
    print('expected unstable share per window:', pd.Series(p).groupby(w).mean().round(3).to_dict())


if __name__ == '__main__':
    main(*sys.argv[1:])
