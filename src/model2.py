"""Clearing-time-integrated model.
g(x_w, tc) = P(unstable | features at window w, clearing time tc); monotone increasing in tc.
For events not yet cleared at w: P = sum_tc g(x_w, tc) p(tc | tc > w, scheme)."""
from model import *

TC_GRID = np.arange(60, 701, 10)


def tc_dist(p_pott, fast_pott=0.84, fast_dist=0.31):
    """returns (n, len(TC_GRID)) unconditional pmf of detected clearing time (10ms frames)."""
    g = TC_GRID
    pott_fast = ((g >= 60) & (g <= 100)) / 5.0  # 5 frames 60..100
    dist_fast = ((g >= 60) & (g <= 150)) / 10.0
    slow = ((g >= 210) & (g <= 700)) / 50.0
    pp = np.asarray(p_pott)[:, None]
    pm = pp * (fast_pott * pott_fast + (1 - fast_pott) * slow) + (1 - pp) * (fast_dist * dist_fast + (1 - fast_dist) * slow)
    return pm


def add_tc(df):
    df = df.copy()
    df['tcf'] = np.ceil(df.tc_true / 10 - 1e-9) * 10
    return df


def fit_g(TR, cols, seed=0, **kw):
    cst = [1 if c == 'tcf' else 0 for c in cols]
    m = make_model(seed, monotonic_cst=cst, **kw)
    return m.fit(TR[cols], TR.y)


def predict_integrated(models, D, cols, pm=None):
    """D: feature frame (with cleared, tc, w, p_pott). Returns P(unstable)."""
    out = np.zeros(len(D))
    cl = D.cleared.values > 0
    if cl.any():
        Dc = D.loc[cl, :].copy()
        Dc['tcf'] = Dc['tc']
        out[cl] = np.mean([m.predict_proba(Dc[cols])[:, 1] for m in models], 0)
    nc = ~cl
    if nc.any():
        Dn = D.loc[nc, :]
        if pm is None:
            pm = tc_dist(D.p_pott.values)
        P = pm[nc].copy()
        P[TC_GRID[None, :] <= Dn.w.values[:, None]] = 0
        P /= P.sum(1, keepdims=True)
        acc = np.zeros(nc.sum())
        for k, tcv in enumerate(TC_GRID):
            use = P[:, k] > 0
            if not use.any():
                continue
            Dk = Dn.loc[use].copy()
            Dk['tcf'] = tcv
            pk = np.mean([m.predict_proba(Dk[cols])[:, 1] for m in models], 0)
            acc[use] += P[use, k] * pk
        out[nc] = acc
    return out


def cv_integrated(TR, cols, seeds=(0,), **kw):
    oof = np.zeros(len(TR))
    for gv in np.unique(TR.month):
        tr = TR.month.values != gv
        models = [fit_g(TR[tr], cols, s, **kw) for s in seeds]
        oof[~tr] = predict_integrated(models, TR[~tr], cols)
    return oof


if __name__ == '__main__':
    TR, TE = load_feats()
    TR = add_tc(TR)
    cols = feat_cols(TR, drop=('tc',))
    cols = [c for c in cols if c != 'tcf'] + ['tcf']
    oof = cv_integrated(TR, cols, max_iter=300, learning_rate=0.06)
    np.save(os.path.join(CACHE, 'oof_int.npy'), oof)
    report(TR, oof, label='integrated')
    for mg in [0.1, 0.2]:
        report(TR, oof, mg, label=f'margin{mg}')
    for win in WINDOWS:
        m = TR.w == win
        print(win, 'auc %.4f' % roc_auc_score(TR.y[m], oof[m]), 'll %.4f' % log_loss(TR.y[m], np.clip(oof[m], 1e-6, 1 - 1e-6)))
