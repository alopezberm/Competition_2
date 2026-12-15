"""Train on all training data and write the submission."""
from calib import *
from preprocess import fix_pmu, UTC

P_PERM = 0.30      # share of permanent faults (README)
DELTA = 100        # extra effective fault time (ms) caused by reclosing onto a permanent fault
SEEDS = (0, 1, 2)
MODEL_KW = dict(max_iter=300, learning_rate=0.06)


def g_eval(models, D, cols, tcv):
    Dk = D.copy()
    Dk['tcf'] = tcv
    return np.mean([m.predict_proba(Dk[cols])[:, 1] for m in models], 0)


def reclose_status(Xc, w, ck):
    """0 pending/unknown, 1 refault seen (permanent), 2 reclose passed without refault (successful)."""
    V = Xc[:, :, [0, 5, 9]]
    pre = np.nanmedian(V[:, :T0 + 1], 1)
    R = V / pre[:, None, :]
    J = np.full(R.shape, np.nan); last = np.full((R.shape[0], 3), np.nan)
    for j in range(R.shape[1]):
        J[:, j] = R[:, j] - last
        last = np.where(np.isnan(R[:, j]), last, R[:, j])
    Jd = np.nanmin(J, 2)
    st = np.zeros(len(w), int)
    for i in np.where(ck > 0)[0]:
        lastk = T0 + w[i] // 10
        seg = Jd[i, ck[i] + 20:lastk + 1]  # >=200 ms after clearing
        if np.any(seg < -0.15):
            st[i] = 1
        elif lastk >= ck[i] + 34:
            st[i] = 2
    return st


def predict_test(models, TE, cols, rec, status):
    D = TE.copy()
    D.loc[D.line == LINES.index('L5-6'), 'line'] = LINES.index('L4-6')
    out = np.zeros(len(D))
    cl = D.cleared.values > 0
    tc = D.tc.values
    if cl.any():
        Dc = D[cl]
        p0 = g_eval(models, Dc, cols, tc[cl])
        p1 = g_eval(models, Dc, cols, tc[cl] + DELTA)
        r = rec[cl]; s = status[cl]
        pm = np.where(s == 1, p1, np.where(s == 2, p0, (1 - P_PERM * r) * p0 + P_PERM * r * p1))
        pm = np.where(r > 0, pm, p0)
        out[cl] = pm
    nc = ~cl
    Dn = D[nc]
    P = tc_dist(Dn.p_pott.values)
    P[TC_GRID[None, :] <= Dn.w.values[:, None]] = 0
    P /= P.sum(1, keepdims=True)
    acc = np.zeros(nc.sum())
    r = rec[nc]
    for k, tcv in enumerate(TC_GRID):
        use = P[:, k] > 0
        if not use.any():
            continue
        Du = Dn[use]
        p0 = g_eval(models, Du, cols, tcv)
        p1 = g_eval(models, Du, cols, tcv + DELTA) if (r[use] > 0).any() else p0
        acc[use] += P[use, k] * ((1 - P_PERM * r[use]) * p0 + P_PERM * r[use] * p1)
    out[nc] = acc
    return out


def reclose_prob(evte):
    t = evte.time_utc
    rec = np.zeros(len(evte))
    rec[(evte.faulted_line.isin(['L5-7', 'L6-9']) & (t >= UTC('2026-11-01'))).values] = 1.0
    rec[((evte.faulted_line == 'L4-6') & (t >= UTC('2026-12-16'))).values] = 0.5
    return rec


def main(out_name='02_integrated_no_physics.csv'):
    TR, TE = load_feats()
    TR = add_tc(TR)
    cols = feat_cols(TR, drop=('tc',))
    cols = [c for c in cols if c != 'tcf'] + ['tcf']
    TEc = TE.copy()
    models = [fit_g(TR, cols, s, **MODEL_KW) for s in SEEDS]
    _, Xte, t, evtr, evte, _, _ = load_all()
    Xte = fix_pmu(Xte, evte)
    w = evte.window_ms.values
    ck = detect_clear(Xte)
    status = reclose_status(Xte, w, ck)
    rec = reclose_prob(evte)
    p_raw = predict_test(models, TEc, cols, rec, status)
    oof = np.load(os.path.join(CACHE, 'oof_int.npy'))
    cal = fit_calib(oof, TR.w.values, TR.y.values)
    p = apply_calib(cal, p_raw, w)
    dec = decide(p, w)
    # safety rules
    l56 = (evte.faulted_line == 'L5-6').values
    dec[l56 & (dec == 'unstable')] = 'wait'
    sub = pd.DataFrame({'event_id': evte.event_id, 'decision': dec})
    assert len(sub) == 12100 and sub.decision.isin(['stable', 'unstable', 'wait']).all()
    sub.to_csv(os.path.join(SUBMISSIONS, out_name), index=False)
    pd.DataFrame({'event_id': evte.event_id, 'p': p, 'p_raw': p_raw, 'w': w}).to_csv(os.path.join(CACHE, 'test_pred_' + out_name), index=False)
    print(pd.crosstab(w, dec))
    print('expected unstable share per window:', pd.Series(p).groupby(w).mean().round(3).to_dict())
    return p, dec


if __name__ == '__main__':
    main()
