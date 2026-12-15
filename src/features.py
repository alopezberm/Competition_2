from clear_det import *

LINES = ['L4-5', 'L4-6', 'L5-7', 'L6-9', 'L7-8', 'L8-9', 'L5-6']
PLANT_H = {'G1': 4.137, 'G2': 0.747, 'G3': 0.527}
PLANT_N = {'G1': 4, 'G2': 6, 'G3': 4}


def cut(X, w_ms):
    """NaN-out every frame after the window, like the test set."""
    X = X.copy()
    last = T0 + (np.asarray(w_ms) // 10).astype(int)
    idx = np.arange(X.shape[1])[None, :]
    X[idx > last[:, None]] = np.nan
    return X


# ---------------------------------------------------------------- protection scheme HMM
def scheme_posterior(ev_all, p_fast=(0.16, 0.83), stay=0.995):
    """ev_all: DataFrame with time_utc, faulted_line, obs (1 fast, 0 slow, nan unknown).
    Returns leave-one-out posterior P(POTT) per row (own observation excluded)."""
    out = np.full(len(ev_all), np.nan)
    for line, g in ev_all.groupby('faulted_line'):
        g = g.sort_values('time_utc')
        o = g.obs.values
        n = len(o)
        T = np.array([[stay, 1 - stay], [1 - stay, stay]])
        E = np.ones((n, 2))
        pf = np.array(p_fast)
        E[o == 1] = pf
        E[o == 0] = 1 - pf
        a = np.zeros((n, 2)); apred = np.zeros((n, 2))
        prev = np.array([0.5, 0.5])
        for i in range(n):
            apred[i] = prev @ T if i else prev
            a[i] = apred[i] * E[i]; a[i] /= a[i].sum()
            prev = a[i]
        b = np.ones((n, 2))
        for i in range(n - 2, -1, -1):
            b[i] = T @ (E[i + 1] * b[i + 1]); b[i] /= b[i].sum()
        post = apred * b
        post /= post.sum(1, keepdims=True)
        out[ev_all.index.get_indexer(g.index)] = post[:, 1]
    return out


# ---------------------------------------------------------------- system tables
def system_features(ev):
    D = DATA + '/system_info/'
    hs = pd.read_csv(D + 'hourly_system.csv', parse_dates=['time_utc'])
    uc = pd.read_csv(D + 'unit_commitment.csv', parse_dates=['time_utc'])
    sc = pd.read_csv(D + 'series_compensation.csv', parse_dates=['date'])
    pl = pd.read_csv(D + 'protection_log.csv', parse_dates=['effective_from'])
    hr = ev.time_utc.dt.floor('h')
    f = pd.DataFrame(index=ev.index)
    hs = hs.set_index('time_utc')
    for c in ['load_MW', 'wind_MW', 'solar_MW', 'wind_capacity_MW', 'solar_capacity_MW', 'interchange_MW']:
        f[c] = hs[c].reindex(hr).values
    uc = uc.set_index('time_utc')
    for g in ['G1', 'G2', 'G3']:
        f[f'{g}_units'] = uc[f'{g}_units_online'].reindex(hr).values
    scs = sc.set_index('date')['L5-7_series_capacitor']
    f['seriescap'] = (scs.reindex(ev.time_utc.dt.tz_localize(None).dt.floor('D')).values == 'in service').astype(float)
    # logged reclose
    rec = []
    for r in ev.itertuples():
        s = pl[(pl.line == r.faulted_line) & (pl.effective_from.dt.tz_localize('UTC') <= r.time_utc)]
        rec.append(1.0 if len(s) and s.iloc[-1].auto_reclose == 'yes' else 0.0)
    f['reclose'] = rec
    f['l56_in'] = (ev.time_utc >= pd.Timestamp('2026-12-01', tz='UTC')).astype(float)
    return f


# ---------------------------------------------------------------- PMU helpers
def last_valid(A, upto):
    """A: (n, frames) ; return last non-nan value at index <= upto (per row upto array)."""
    n, F = A.shape
    idx = np.arange(F)[None, :]
    ok = ~np.isnan(A) & (idx <= upto[:, None])
    has = ok.any(1)
    li = np.where(has, F - 1 - np.argmax(ok[:, ::-1], axis=1), 0)
    v = A[np.arange(n), li]
    v[~has] = np.nan
    return v, np.where(has, li, -1)


def val_at(A, k, back=3):
    """value at frame k (per row), falling back up to `back` frames earlier."""
    n = A.shape[0]
    out = np.full(n, np.nan)
    for b in range(back + 1):
        kk = np.clip(k - b, 0, A.shape[1] - 1)
        v = A[np.arange(n), kk]
        fill = np.isnan(out) & (k - b >= 0)
        out[fill] = v[fill]
    return out


def pmu_features(Xc, w_ms):
    """Xc: PMU already cut at window. Returns DataFrame of features."""
    n = Xc.shape[0]
    w_ms = np.asarray(w_ms)
    lastk = T0 + (w_ms // 10).astype(int)
    f = {}
    pre = np.nanmedian(Xc[:, :T0 + 1], axis=1)
    for j, c in enumerate(CH):
        if c.startswith('theta'):
            continue
        f[f'pre_{c}'] = pre[:, j]
    th = Xc[:, :, [1, 6, 10]]
    f['pre_d74'] = pre[:, 6] - pre[:, 1]
    f['pre_d94'] = pre[:, 10] - pre[:, 1]
    f['pre_d97'] = pre[:, 10] - pre[:, 6]

    ck = detect_clear(Xc)
    cleared = ck > 0
    f['cleared'] = cleared.astype(float)
    f['tc'] = np.where(cleared, (ck - T0) * 10.0, np.nan)
    f['t_since_clear'] = np.where(cleared, w_ms - (ck - T0) * 10.0, np.nan)
    f['t_fault_on'] = np.where(cleared, (ck - T0) * 10.0, w_ms)  # elapsed fault duration known so far

    has_fault = w_ms >= 10
    # fault-on levels: median of frames T0+2..T0+4 (avoid transient first frame), fallback T0+1
    fk = np.minimum(T0 + 4, lastk)
    for j, c in [(0, 'V4'), (5, 'V7'), (9, 'V9'), (3, 'P_L4-5'), (4, 'P_L4-6'), (8, 'P_L7-8')]:
        seg = Xc[:, T0 + 1:T0 + 5, j]
        v = np.nanmedian(seg, axis=1)
        v[~has_fault] = np.nan
        if c.startswith('V'):
            f[f'flt_{c}'] = v / pre[:, j]
        else:
            f[f'flt_{c}'] = v
            f[f'flt_d{c}'] = v - pre[:, j]
    f['flt_Vmin'] = np.nanmin(np.c_[f['flt_V4'], f['flt_V7'], f['flt_V9']], axis=1)
    f['flt_Vmean'] = np.nanmean(np.c_[f['flt_V4'], f['flt_V7'], f['flt_V9']], axis=1)

    # dynamics at last available frame and at clearing
    for j, c in [(1, 'theta4'), (6, 'theta7'), (10, 'theta9')]:
        v, li = last_valid(Xc[:, :, j], lastk)
        f[f'd_{c}'] = v - pre[:, j]
    f['d74'] = f['d_theta7'] - f['d_theta4']
    f['d94'] = f['d_theta9'] - f['d_theta4']
    f['d97'] = f['d_theta9'] - f['d_theta7']
    f['spread'] = np.nanmax(np.c_[f['d74'], f['d94'], np.zeros(n)], 1) - np.nanmin(np.c_[f['d74'], f['d94'], np.zeros(n)], 1)
    for j, c in [(2, 'f4'), (7, 'f7'), (11, 'f9')]:
        A = Xc[:, :, j].copy()
        A[:, :T0 + 2] = np.nan  # skip onset transient
        v, _ = last_valid(A, lastk)
        f[f'last_{c}'] = v - 50.0
        # robust: median of last 3 frames
        seg = np.full((n, 3), np.nan)
        for b in range(3):
            kk = np.clip(lastk - b, 0, A.shape[1] - 1)
            seg[:, b] = A[np.arange(n), kk]
        f[f'lastm_{c}'] = np.nanmedian(seg, 1) - 50.0
        f[f'max_{c}'] = np.nanmax(np.where(np.arange(A.shape[1])[None] <= lastk[:, None], A, np.nan), 1) - 50.0
        f[f'min_{c}'] = np.nanmin(np.where(np.arange(A.shape[1])[None] <= lastk[:, None], A, np.nan), 1) - 50.0
    f['df74'] = f['lastm_f7'] - f['lastm_f4']
    f['df94'] = f['lastm_f9'] - f['lastm_f4']
    f['df97'] = f['lastm_f9'] - f['lastm_f7']
    # angle-difference values 50 ms earlier -> slope
    for j, c in [(1, 'theta4'), (6, 'theta7'), (10, 'theta9')]:
        v = val_at(Xc[:, :, j], lastk - 5, back=2)
        f[f'd5_{c}'] = v - pre[:, j]
    f['sl74'] = f['d74'] - (f['d5_theta7'] - f['d5_theta4'])
    f['sl94'] = f['d94'] - (f['d5_theta9'] - f['d5_theta4'])
    for c in ['theta4', 'theta7', 'theta9']:
        del f[f'd5_{c}']
    # angle-difference at clearing
    for j, c in [(1, 'theta4'), (6, 'theta7'), (10, 'theta9')]:
        v = val_at(Xc[:, :, j], np.where(cleared, ck - 1, 0), back=3)
        f[f'c_{c}'] = np.where(cleared, v - pre[:, j], np.nan)
    f['c74'] = f['c_theta7'] - f['c_theta4']
    f['c94'] = f['c_theta9'] - f['c_theta4']
    for c in ['theta4', 'theta7', 'theta9']:
        del f[f'c_{c}']
    # post clearing
    V = Xc[:, :, [0, 5, 9]] / pre[:, None, [0, 5, 9]]
    idx = np.arange(Xc.shape[1])[None]
    post = cleared[:, None] & (idx >= (ck[:, None] + 1)) & (idx <= lastk[:, None])
    Vm = np.nanmean(V, 2)
    f['post_Vmin'] = np.where(cleared, np.nanmin(np.where(post, Vm, np.nan), 1), np.nan)
    f['post_Vlast'] = np.where(cleared, last_valid(Vm, lastk)[0], np.nan)
    # second fault (reclose onto permanent fault) : big drop after clearing
    f['refault'] = np.where(cleared, (f['post_Vmin'] < 0.75).astype(float), np.nan)
    # active power last
    for j, c in [(3, 'P_L4-5'), (4, 'P_L4-6'), (8, 'P_L7-8')]:
        v, _ = last_valid(Xc[:, :, j], lastk)
        f[f'last_{c}'] = v - pre[:, j]
    f['pmu7_avail'] = (~np.isnan(Xc[:, :T0 + 1, 5]).all(1)).astype(float)
    f['pmu9_avail'] = (~np.isnan(Xc[:, :T0 + 1, 9]).all(1)).astype(float)
    return pd.DataFrame(f)


def static_features(ev, sc, sysf, p_pott):
    f = pd.DataFrame(index=ev.index)
    f['line'] = ev.faulted_line.map({l: i for i, l in enumerate(LINES)}).values
    f['alarms'] = ev.alarms_in_hour.values
    f['p_pott'] = p_pott
    for c in sc.columns[1:]:
        f['sc_' + c] = sc[c].values
    f = pd.concat([f, sysf.reset_index(drop=True).set_index(f.index)], axis=1)
    for g in ['G1', 'G2', 'G3']:
        f[f'H_{g}'] = f[f'{g}_units'] * PLANT_H[g]
        f[f'acc_{g}'] = f[f'sc_P_{g}'] / f[f'H_{g}']
    f['H_tot'] = f[['H_G1', 'H_G2', 'H_G3']].sum(1, min_count=3)
    f['net_load'] = f['load_MW'] - f['wind_MW'] - f['solar_MW']
    f['Pgen'] = f[['sc_P_G1', 'sc_P_G2', 'sc_P_G3']].sum(1)
    return f
