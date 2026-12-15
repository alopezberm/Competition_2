"""Compute physics (simulated critical clearing time) features for train and test events. Parallel."""
from phys_sim import *
import physics, phys_sim
from multiprocessing import Pool
import pickle, time

DT, TSIM, ITERS, DAMP = 0.005, 1.5, 7, 5.0
GRID = [(a, r) for a in (0.1, 0.5, 0.9) for r in (0.0, 0.02)]


def _sim(*args, T=TSIM, dt=DT, D=DAMP):
    return physics.simulate(*args, T=T, dt=DT, D=DAMP)


phys_sim.simulate = _sim


def job(args):
    st, line, a_est, r_est, do_perm = args
    n = len(a_est)
    out = {}
    out['cct_est'] = cct(st, line, a_est, r_est, iters=ITERS, T=TSIM, D=DAMP)
    G = []
    for a, r in GRID:
        G.append(cct(st, line, np.full(n, a), np.full(n, r), iters=ITERS, T=TSIM, D=DAMP))
    out['cct_grid'] = np.stack(G, 1)
    if do_perm:
        out['cct_est_perm'] = cct(st, line, a_est, r_est, iters=ITERS, T=TSIM, D=DAMP, mode='reclose_perm')
        Gp = []
        for a, r in GRID:
            Gp.append(cct(st, line, np.full(n, a), np.full(n, r), iters=ITERS, T=TSIM, D=DAMP, mode='reclose_perm'))
        out['cct_grid_perm'] = np.stack(Gp, 1)
    return out


def compute(X, ev, sc, units, perm_mask, chunk=250, procs=8):
    n = len(ev)
    st = event_state(X, ev, sc, units)
    Vmeas = np.nanmedian(X[:, T0 + 1:T0 + 4][:, :, [0, 5, 9]], 1)
    lines = ev.faulted_line.values
    a, r, err = estimate_fault(st, lines, Vmeas)
    tasks, index = [], []
    for line in np.unique(lines):
        m_all = np.where(lines == line)[0]
        for k in range(0, len(m_all), chunk):
            m = m_all[k:k + chunk]
            do_perm = bool(perm_mask[m].any())
            tasks.append((subset(st, m), line, a[m], r[m], do_perm))
            index.append(m)
    t0 = time.time()
    with Pool(procs) as pool:
        res = pool.map(job, tasks)
    print('sim time', round(time.time() - t0), 's', flush=True)
    out = dict(a=a, r=r, fit_err=np.sqrt(err / 3), se_res=st['se_res'],
               cct_est=np.full(n, np.nan), cct_grid=np.full((n, len(GRID)), np.nan),
               cct_est_perm=np.full(n, np.nan), cct_grid_perm=np.full((n, len(GRID)), np.nan))
    for m, rr in zip(index, res):
        for k, v in rr.items():
            out[k][m] = v
    scada_missing = sc.iloc[:, 1:].isna().all(1).values
    for k in ['cct_est', 'cct_grid', 'cct_est_perm', 'cct_grid_perm']:
        out[k][scada_missing] = np.nan
    return out


if __name__ == '__main__':
    from build import load_feats
    from predict import reclose_prob
    Xtr, Xte, t, evtr, evte, sctr, scte = load_all()
    Xtr, Xte = fix_pmu(Xtr, evtr), fix_pmu(Xte, evte)
    sctr, scte = fix_scada(sctr, evtr), fix_scada(scte, evte)
    TR, TE = load_feats()
    utr = TR[TR.w == 0][['G1_units', 'G2_units', 'G3_units']].values
    ute = TE[['G1_units', 'G2_units', 'G3_units']].values
    Ptr = compute(Xtr, evtr, sctr, utr, np.zeros(len(evtr), bool))
    Pte = compute(Xte, evte, scte, ute, reclose_prob(evte) > 0)
    # test events cut at 0 ms have no fault-on data: no fault estimate
    w0 = evte.window_ms.values == 0
    for k in ['cct_est', 'cct_est_perm']:
        Pte[k][w0] = np.nan
    with open(os.path.join(CACHE, 'phys.pkl'), 'wb') as fh:
        pickle.dump((Ptr, Pte), fh)
