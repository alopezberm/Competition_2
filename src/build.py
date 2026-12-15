"""Build feature tables for train (every window) and test. Caches to cache/."""
from features import *
from preprocess import *
import pickle

AUG = True


def build():
    Xtr, Xte, t, evtr, evte, sctr, scte = load_all()
    Xtr, Xte = fix_pmu(Xtr, evtr), fix_pmu(Xte, evte)
    sctr, scte = fix_scada(sctr, evtr), fix_scada(scte, evte)
    rng = np.random.default_rng(123)
    # --- observed fast-clearing flag for the scheme HMM
    tc_tr = detect_clear(Xtr)
    obs_tr = ((tc_tr - T0) * 10 <= 100).astype(float)
    ck_te = detect_clear(Xte)
    obs_te = np.where(evte.window_ms.values >= 100, ((ck_te > 0) & ((ck_te - T0) * 10 <= 100)).astype(float), np.nan)
    allv = pd.concat([evtr[['time_utc', 'faulted_line']].assign(obs=obs_tr),
                      evte[['time_utc', 'faulted_line']].assign(obs=obs_te)], ignore_index=True)
    pp = scheme_posterior(allv)
    pp_tr, pp_te = pp[:len(evtr)], pp[len(evtr):]
    st_tr = static_features(evtr, sctr, system_features(evtr), pp_tr)
    st_te = static_features(evte, scte, system_features(evte), pp_te)
    st = pd.concat([st_tr.assign(time_utc=evtr.time_utc.values), st_te.assign(time_utc=evte.time_utc.values)], ignore_index=True)
    st = impute_uc(st).drop(columns='time_utc')
    hm = np.r_[h_mult(evtr), h_mult(evte)]
    for k, g in enumerate(['G1', 'G2', 'G3']):
        st[f'H_{g}'] = st[f'{g}_units'] * PLANT_H[g] * hm[:, k]
        st[f'acc_{g}'] = st[f'sc_P_{g}'] / st[f'H_{g}']
    st['H_tot'] = st[['H_G1', 'H_G2', 'H_G3']].sum(1)
    st_tr, st_te = st.iloc[:len(evtr)].reset_index(drop=True), st.iloc[len(evtr):].reset_index(drop=True)

    rows = []
    for w in WINDOWS:
        wa = np.full(len(evtr), w)
        F = pmu_features(cut(augment_pmu(Xtr, rng) if AUG else Xtr, wa), wa)
        F = pd.concat([st_tr.reset_index(drop=True), F], axis=1)
        F['w'] = w
        F['y'] = evtr.unstable.values
        F['tc_true'] = evtr.t_clear_s.values * 1000
        F['month'] = evtr.time_utc.dt.month.values
        F['event_id'] = evtr.event_id.values
        rows.append(F)
    TR = pd.concat(rows, ignore_index=True)
    wa = evte.window_ms.values
    TE = pd.concat([st_te.reset_index(drop=True), pmu_features(Xte, wa)], axis=1)
    TE['w'] = wa
    TE['month'] = evte.time_utc.dt.month.values
    TE['event_id'] = evte.event_id.values
    TE['time_utc'] = evte.time_utc.values
    TR['time_utc'] = np.tile(evtr.time_utc.values, len(WINDOWS))
    with open(os.path.join(CACHE, 'feats.pkl'), 'wb') as fh:
        pickle.dump((TR, TE), fh)
    return TR, TE


def load_feats():
    with open(os.path.join(CACHE, 'feats.pkl'), 'rb') as fh:
        return pickle.load(fh)


if __name__ == '__main__':
    TR, TE = build()
    print(TR.shape, TE.shape)
    print(TR.groupby('w').cleared.mean())
    print(TE.groupby('w').cleared.mean())
