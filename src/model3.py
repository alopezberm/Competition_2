"""Clearing-time integrated model with physics (simulated CCT) features."""
from calib import *
import pickle

MARGINS = ['m_est', 'm_gmin', 'm_gmean', 'm_gmax']


def load_phys():
    with open(os.path.join(CACHE, 'phys.pkl'), 'rb') as fh:
        return pickle.load(fh)


def phys_frame(P, w):
    f = pd.DataFrame({
        'cct_est': P['cct_est'] * 1000, 'cct_gmin': np.nanmin(P['cct_grid'], 1) * 1000,
        'cct_gmean': np.nanmean(P['cct_grid'], 1) * 1000, 'cct_gmax': np.nanmax(P['cct_grid'], 1) * 1000,
        'f_alpha': P['a'], 'f_rf': P['r'], 'f_err': P['fit_err']})
    f.loc[np.asarray(w) == 0, ['cct_est', 'f_alpha', 'f_rf', 'f_err']] = np.nan
    return f


def phys_frame_perm(P, w):
    Q = dict(P)
    Q['cct_est'] = P['cct_est_perm']; Q['cct_grid'] = P['cct_grid_perm']
    return phys_frame(Q, w)


def add_phys(TR, TE):
    Ptr, Pte = load_phys()
    TR = TR.copy(); TE = TE.copy()
    nev = len(Ptr['a'])
    parts = []
    for w in WINDOWS:
        parts.append(phys_frame(Ptr, np.full(nev, w)))
    pf = pd.concat(parts, ignore_index=True)
    assert (TR.w.values == np.repeat(WINDOWS, nev)).all()
    for c in pf.columns:
        TR[c] = pf[c].values
    pte = phys_frame(Pte, TE.w.values)
    for c in pte.columns:
        TE[c] = pte[c].values
    return TR, TE


def set_tc(D, tcv, phys=None):
    D = D.copy()
    D['tcf'] = tcv
    if phys is not None:
        for c in phys.columns:
            D[c] = phys[c].values
    D['m_est'] = D.tcf - D.cct_est
    D['m_gmin'] = D.tcf - D.cct_gmin
    D['m_gmean'] = D.tcf - D.cct_gmean
    D['m_gmax'] = D.tcf - D.cct_gmax
    return D


def cols3(TR, drop=()):
    c = feat_cols(TR, drop=('tc', 'tcf') + tuple(drop))
    c = [x for x in c if x not in MARGINS]
    return c + MARGINS + ['tcf']


def fit_g3(TR, cols, seed=0, **kw):
    cst = [1 if c in MARGINS + ['tcf'] else 0 for c in cols]
    return make_model(seed, monotonic_cst=cst, **kw).fit(TR[cols], TR.y)


def gpred(models, D, cols):
    return np.mean([m.predict_proba(D[cols])[:, 1] for m in models], 0)


def integrate(models, D, cols, rec=None, status=None, phys_perm=None, p_perm=0.30):
    """P(unstable) for every row of D. rec: prob. auto-reclose active; status: 0 pending, 1 refault, 2 success."""
    n = len(D)
    rec = np.zeros(n) if rec is None else rec
    status = np.zeros(n, int) if status is None else status
    out = np.zeros(n)
    cl = D.cleared.values > 0
    if cl.any():
        Dc = D[cl]
        p0 = gpred(models, set_tc(Dc, Dc.tc.values), cols)
        r = rec[cl]; s = status[cl]
        if (r > 0).any():
            p1 = gpred(models, set_tc(Dc, Dc.tc.values, phys_perm[cl]), cols)
            mix = np.where(s == 1, p1, np.where(s == 2, p0, (1 - p_perm * r) * p0 + p_perm * r * p1))
            p0 = np.where(r > 0, mix, p0)
        out[cl] = p0
    nc = ~cl
    if nc.any():
        Dn = D[nc]
        P = tc_dist(Dn.p_pott.values)
        P[TC_GRID[None, :] <= Dn.w.values[:, None]] = 0
        P /= P.sum(1, keepdims=True)
        r = rec[nc]
        acc = np.zeros(nc.sum())
        for k, tcv in enumerate(TC_GRID):
            use = P[:, k] > 0
            if not use.any():
                continue
            Du = Dn[use]
            p0 = gpred(models, set_tc(Du, tcv), cols)
            ru = r[use]
            if (ru > 0).any():
                p1 = gpred(models, set_tc(Du, tcv, phys_perm[nc][use]), cols)
                p0 = (1 - p_perm * ru) * p0 + p_perm * ru * p1
            acc[use] += P[use, k] * p0
        out[nc] = acc
    return out


def prep_train():
    TR, TE = load_feats()
    TR, TE = add_phys(TR, TE)
    TR = add_tc(TR)
    TR = set_tc(TR, TR.tcf.values)
    return TR, TE


def cv3(TR, cols, seeds=(0,), **kw):
    oof = np.zeros(len(TR))
    for gv in np.unique(TR.month):
        tr = TR.month.values != gv
        models = [fit_g3(TR[tr], cols, s, **kw) for s in seeds]
        oof[~tr] = integrate(models, TR[~tr], cols)
    return oof


def cal_cv(TR, oof):
    pc = np.zeros(len(oof)); w = TR.w.values; y = TR.y.values
    for m in np.unique(TR.month):
        tr = TR.month.values != m
        pc[~tr] = apply_calib(fit_calib(oof[tr], w[tr], y[tr]), oof[~tr], w[~tr])
    return pc


if __name__ == '__main__':
    import sys
    TR, TE = prep_train()
    KW = dict(max_iter=300, learning_rate=0.06)
    variants = {'phys': cols3(TR), 'phys_noline': cols3(TR, drop=('line',))}
    for name, cols in variants.items():
        oof = cv3(TR, cols, **KW)
        np.save(os.path.join(CACHE, f'oof_{name}.npy'), oof)
        report(TR, oof, label=name + ' raw')
        report(TR, cal_cv(TR, oof), label=name + ' cal')
