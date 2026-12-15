"""Per-event physical state (operating point, network status, units) for train and test."""
from physics import *
from preprocess import fix_pmu, fix_scada, UTC, h_mult
import pickle


def event_state(X, ev, sc, units, units_xd=N_FULL):
    n = len(ev)
    pre = np.nanmedian(X[:, :T0 + 1], axis=1)
    D = DATA + '/system_info/'
    scs = pd.read_csv(D + 'series_compensation.csv', parse_dates=['date']).set_index('date')['L5-7_series_capacitor']
    sc_on = (scs.reindex(ev.time_utc.dt.tz_localize(None).dt.floor('D')).values == 'in service')
    l56 = (ev.time_utc >= UTC('2026-12-01')).values
    lines_on = {k: np.ones(n, bool) for k in BR}
    lines_on['L5-6'] = l56
    Vc0 = reconstruct(sc, pre, l56, sc_on)
    Vc, se_res = state_estimate(sc, pre, lines_on, sc_on, Vc0)
    yl, E, Pm, H, Xd = operating_point(Vc, lines_on, sc_on, units, None if units_xd is None else np.broadcast_to(units_xd, units.shape).astype(float))
    H = H * h_mult(ev)
    return dict(se_res=se_res, Vc=Vc, yl=yl, E=E, Pm=Pm, H=H, Xd=Xd, sc_on=sc_on, lines_on=lines_on, pre=pre)


if __name__ == '__main__':
    from build import load_feats
    Xtr, Xte, t, evtr, evte, sctr, scte = load_all()
    Xtr = fix_pmu(Xtr, evtr); sctr = fix_scada(sctr, evtr)
    TR, TE = load_feats()
    u = TR[TR.w == 0][['G1_units', 'G2_units', 'G3_units']].values
    st = event_state(Xtr, evtr, sctr, u)
    Vc = st['Vc']
    n = len(evtr)
    Y = ybus(n, st['lines_on'], st['sc_on'])
    S = Vc * np.conj(np.einsum('nij,nj->ni', Y, Vc))
    print('injection bus4/7/9 (should be ~0):', np.nanpercentile(np.abs(S[:, [3, 6, 8]]), [50, 90, 99], axis=0).round(3))
    for g in range(3):
        print(f'G{g+1} P sim vs scada', np.nanpercentile(S[:, g].real - sctr[f'P_G{g+1}'], [5, 50, 95]).round(3),
              ' Q', np.nanpercentile(S[:, g].imag - sctr[f'Q_G{g+1}'], [5, 50, 95]).round(3))
    # loop check: L8-9 flow
    f, t_, y, B = branch_y('L8-9')
    Vi, Vj = Vc[:, 7], Vc[:, 8]
    Pij = (Vi * np.conj(y * (Vi - Vj) + 1j * B / 2 * Vi)).real
    print('L8-9 flow sim vs scada', np.nanpercentile(Pij - sctr['P_L8-9'], [5, 50, 95]).round(3))
    print('loads (P) at 5,6,8:', np.nanmedian(-S[:, [4, 5, 7]].real, 0).round(3), ' Q', np.nanmedian(-S[:, [4, 5, 7]].imag, 0).round(3))
    print('|E|', np.nanpercentile(np.abs(st['E']), [5, 50, 95], axis=0).round(3))
