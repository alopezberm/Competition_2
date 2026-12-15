"""How far are we from the best achievable score?  Per window, on the CV scale.

current : out-of-fold decisions of the ensemble
ceiling : the exact critical clearing time (CCT) of every event is known, the future clearing time is not
oracle  : the future clearing time is known as well (not achievable)

The "true" CCT of a training event is taken where g(x_50ms, t_c) crosses 0.5
(this reproduces the real labels for about 97 % of the events).

    python headroom.py      -> cache/headroom.csv  (about 2 minutes)
"""
from ensemble import *
from model3 import prep_train, cols3, fit_g3, set_tc, cal_cv

MEMBERS = ('phys_noline', 'int', 'phys_noline_small')
KW = dict(max_iter=300, learning_rate=0.06)
GBAR = np.mean([1 - x / 600 for x in WINDOWS])


def pct_of_max(y, dec, w):
    """score of each window as % of the points a perfect forecaster gets in that window"""
    return [score(y[w == k], dec[w == k], w[w == k]) * GBAR / (1 - k / 600) for k in WINDOWS]


def compute():
    TR, TE = prep_train()
    y = TR.y.values; w = TR.w.values
    pc = cal_cv_mode(TR, blend([np.load(os.path.join(CACHE, f'oof_{m}.npy')) for m in MEMBERS]), 'window')
    out = {'current (ensemble 04)': pct_of_max(y, decide(pc, w), w)}
    # g(x, t_c) evaluated at the true clearing time, and the implied CCT from the 50 ms features
    cols = cols3(TR, drop=('line',))
    p_true = np.zeros(len(TR)); cct = np.full(len(TR), np.nan)
    sel50 = w == 50
    for m in np.unique(TR.month):
        tr = TR.month.values != m
        g = fit_g3(TR[tr], cols, 0, **KW)
        p_true[~tr] = g.predict_proba(TR[~tr][cols])[:, 1]
        D = TR[~tr & sel50]
        curve = np.stack([g.predict_proba(set_tc(D, v)[cols])[:, 1] for v in TC_GRID], 1)
        above = curve >= 0.5
        cct[~tr & sel50] = np.where(above.any(1), TC_GRID[np.argmax(above, 1)] - 5, 9999)
    out['oracle: clearing time known'] = pct_of_max(y, decide(cal_cv(TR, p_true), w), w)
    # ceiling: CCT known exactly, clearing time random with the scheme's law
    c = cct[sel50]; tct = TR.tc_true.values[sel50]; pp = TR.p_pott.values[sel50]
    ysim = (tct > c).astype(int)
    Pm = tc_dist(pp)
    ps = []
    for k in WINDOWS:
        P = Pm.copy(); P[:, TC_GRID <= k] = 0; P /= P.sum(1, keepdims=True)
        pu = (P * (TC_GRID[None, :] > c[:, None])).sum(1)
        ps.append(np.where(tct <= k, ysim, pu))
    ww = np.repeat(WINDOWS, len(c)); yy = np.tile(ysim, len(WINDOWS)); pp_all = np.concatenate(ps)
    out['ceiling: CCT known'] = pct_of_max(yy, decide(pp_all, ww), ww)
    H = pd.DataFrame(out, index=pd.Index(WINDOWS, name='window_ms')).T.round(1)
    weight = np.array([1 - k / 600 for k in WINDOWS]) / sum(1 - k / 600 for k in WINDOWS)
    H['total CV score'] = (H[WINDOWS].values * weight).sum(1).round(1)
    H.to_csv(os.path.join(CACHE, 'headroom.csv'))
    return H


if __name__ == '__main__':
    print(compute().to_string())
