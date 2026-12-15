from build import *
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, log_loss

META = ['y', 'tc_true', 'month', 'event_id', 'time_utc', 'alarms']


def feat_cols(df, drop=()):
    return [c for c in df.columns if c not in META and c not in drop]


def make_model(seed=0, **kw):
    p = dict(max_iter=600, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=40,
             l2_regularization=1.0, categorical_features=None, random_state=seed)
    p.update(kw)
    return HistGradientBoostingClassifier(**p)


def decide(p, w, margin=0.0, prior_u=None):
    """Expected-score-maximising decision per event. p = P(unstable)."""
    p = np.asarray(p); w = np.asarray(w)
    dec = np.full(len(p), 'wait', dtype=object)
    for win in np.unique(w):
        m = w == win
        g = 1 - win / 600
        nu = p[m].sum() if prior_u is None else prior_u * m.sum()
        ns = m.sum() - nu
        eu = p[m] * g / nu - (1 - p[m]) * 2 / ns
        es = (1 - p[m]) * g / ns - p[m] * 2 / nu
        d = np.where((eu > es) & (eu > margin / m.sum()), 'unstable', np.where(es > margin / m.sum(), 'stable', 'wait'))
        dec[m] = d
    return dec


def cv_oof(TR, cols, groups=None, seeds=(0,), **kw):
    oof = np.zeros(len(TR))
    g = TR.month.values if groups is None else groups
    for gv in np.unique(g):
        tr = g != gv
        ps = []
        for s in seeds:
            m = make_model(s, **kw).fit(TR.loc[tr, cols], TR.y[tr])
            ps.append(m.predict_proba(TR.loc[~tr, cols])[:, 1])
        oof[~tr] = np.mean(ps, 0)
    return oof


def report(TR, p, margin=0.0, label=''):
    y = TR.y.values; w = TR.w.values
    dec = decide(p, w, margin)
    s = score(y, dec, w)
    per = []
    for win in WINDOWS:
        m = w == win
        per.append(score(y[m], dec[m], w[m]) * np.mean([1 - x / 600 for x in WINDOWS]) / (1 - win / 600) if True else 0)
    print(f'{label} score={s:.2f}  ll={log_loss(y, np.clip(p,1e-6,1-1e-6)):.4f}  per-window %max:', ' '.join(f'{x:.0f}' for x in per))
    return s


if __name__ == '__main__':
    TR, TE = load_feats()
    cols = feat_cols(TR)
    oof = cv_oof(TR, cols)
    np.save(os.path.join(CACHE, 'oof_base.npy'), oof)
    report(TR, oof, label='base')
    for mg in [0.05, 0.1, 0.2]:
        report(TR, oof, mg, label=f'margin{mg}')
    for win in WINDOWS:
        m = TR.w == win
        print(win, 'auc %.4f' % roc_auc_score(TR.y[m], oof[m]))
