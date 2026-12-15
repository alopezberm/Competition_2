"""Data corrections for undocumented / documented instrument problems found in the data.
All rules were derived from the (unlabelled) inputs only."""
from common import *

UTC = lambda s: pd.Timestamp(s, tz='UTC')
PMU4_CH = [0, 1, 2, 3, 4]


def fix_pmu(X, ev):
    X = X.copy()
    # PMU4 frames delayed by 4 frames (40 ms) between 1 Dec and the GPS receiver replacement on 15 Dec
    m = ((ev.time_utc >= UTC('2026-12-01')) & (ev.time_utc < UTC('2026-12-15'))).values
    if m.any():
        sub = X[m][:, :, PMU4_CH]
        sh = np.full_like(sub, np.nan)
        sh[:, :-4] = sub[:, 4:]
        tmp = X[m]
        tmp[:, :, PMU4_CH] = sh
        X[m] = tmp
    return X


def fix_scada(sc, ev):
    sc = sc.copy()
    t = ev.time_utc.values
    # L4-5 SCADA meter replaced 1 Dec: sign reversed
    m = (ev.time_utc >= UTC('2026-12-01')).values
    sc.loc[m, 'P_L4-5'] = -sc.loc[m, 'P_L4-5']
    # G2 RTU firmware 5 Nov: P_G2 frozen at 0.8517 -> rebuild from line flows (bus-7 balance)
    frozen = (sc.P_G2 - 0.8517).abs() < 1e-6
    sc.loc[frozen, 'P_G2'] = 1.022 * (sc.loc[frozen, 'P_L7-8'] - sc.loc[frozen, 'P_L5-7'])
    return sc


def impute_uc(feat_all):
    """feat_all: static feature frame for train+test (concatenated). Fix G2 hot-standby, impute NaN units."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    f = feat_all.copy()
    t = pd.to_datetime(f['time_utc'], utc=True)
    hs = (t >= UTC('2026-10-09')) & (t < UTC('2026-10-30'))
    f.loc[hs, 'G2_units'] = np.minimum(f.loc[hs, 'G2_units'], 5)
    Xc = f[[c for c in f.columns if c.startswith('sc_')] + ['load_MW', 'wind_MW', 'solar_MW', 'interchange_MW']].copy()
    Xc['hour'] = t.dt.hour.values
    for g in ['G1', 'G2', 'G3']:
        y = f[f'{g}_units']
        ok = y.notna()
        f[f'{g}_units_imp'] = (~ok).astype(float)
        if (~ok).any():
            clf = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(Xc[ok], y[ok].astype(int))
            pr = clf.predict_proba(Xc[~ok])
            f.loc[~ok, f'{g}_units'] = pr @ clf.classes_
    if True:  # G1 units 3 and 4 out from 3 Dec (winter overhaul)
        m = t >= UTC('2026-12-03')
        f.loc[m, 'G1_units'] = np.minimum(f.loc[m, 'G1_units'], 2)
    return f


def augment_pmu(X, rng, p_pmu7_out=0.08, p_pmu9_out=0.12, p_burst9=0.2, p_drop9=0.015):
    """Make training PMU look like test: whole-PMU outages and PMU9 frame-loss bursts after fault onset."""
    X = X.copy()
    n = X.shape[0]
    o7 = rng.random(n) < p_pmu7_out
    X[np.ix_(o7, np.arange(X.shape[1]), np.arange(5, 9))] = np.nan
    o9 = rng.random(n) < p_pmu9_out
    X[np.ix_(o9, np.arange(X.shape[1]), np.arange(9, 12))] = np.nan
    b = np.where(rng.random(n) < p_burst9)[0]
    L = rng.integers(1, 10, len(b))
    for i, l in zip(b, L):
        X[i, T0 + 1:T0 + 1 + l, 9:12] = np.nan
    d = rng.random((n, X.shape[1])) < p_drop9
    d[:, :T0 + 1] = False
    X[:, :, 9:12][d] = np.nan
    return X


H3_NEW_ROTOR = 0.68   # G3 inertia multiplier after refurbishment (estimated from PMU angle drift, see phys_h3*.py)


def h_mult(ev):
    m = np.ones((len(ev), 3))
    m[(ev.time_utc >= UTC('2026-11-26')).values, 2] = H3_NEW_ROTOR
    return m
