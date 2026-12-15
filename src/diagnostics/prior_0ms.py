"""Physics prior for the 0 ms window (plan step E, notebook section 12).

At 0 ms nothing of the fault is seen yet. The competition's grid_model.json says the fault position is uniform along
the line and the fault resistance uniform in 0-0.04 pu, so the physics can give P(unstable) at 0 ms directly: the
CCT is simulated on a 10 x 5 grid of positions and resistances, and

    P0 = sum over t_c of P(t_c | protection scheme) * share of grid faults with CCT < t_c.

The script compares its AUC with the 6-point grid features already in the model, and adds it to the distilled 0 ms
model of distill.py (leave-one-month-out). Result: same AUC as the coarse grid, no gain.

    python src/diagnostics/prior_0ms.py     (about 15 min the first time; the grid is cached in cache/fine_grid_cct.npy)
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import Pool
from sklearn.metrics import roc_auc_score
from sim_fidelity import load_state, cct_bisect, chunks
from phys_sim import subset
from distill import *
from model2 import tc_dist, TC_GRID

A_FINE = np.arange(0.05, 1.0, 0.1)
R_FINE = np.array([0.0, 0.01, 0.02, 0.03, 0.04])
FINE = [(a, r) for a in A_FINE for r in R_FINE]
GRID_FILE = os.path.join(CACHE, 'fine_grid_cct.npy')
_S = {}


def _init(st):
    _S['st'] = st


def _job(args):
    m, line = args
    s = subset(_S['st'], m); n = len(m)
    return np.stack([cct_bisect(s, line, np.full(n, a), np.full(n, r), 5.0, iters=7) for a, r in FINE], 1)


def fine_grid():
    if os.path.exists(GRID_FILE):
        return np.load(GRID_FILE)
    st, _, evtr, ok = load_state()
    tasks = chunks(evtr.faulted_line.values, np.ones(len(evtr), bool), size=125)
    t0 = time.time()
    with Pool(8, initializer=_init, initargs=(st,)) as pool:
        res = pool.map(_job, tasks)
    G = np.full((len(evtr), len(FINE)), np.nan)
    for (m, _), r in zip(tasks, res):
        G[m] = r
    G[~ok] = np.nan
    np.save(GRID_FILE, G)
    print(f'fine grid simulated in {time.time() - t0:.0f} s')
    return G


if __name__ == '__main__':
    G = fine_grid() * 1000                                   # (events, 50) CCT in ms
    TR, TE = prep_train()
    w = TR.w.values; y = TR.y.values
    d0 = TR[w == 0].reset_index(drop=True); y0 = y[w == 0]; mon0 = d0.month.values
    F = (G[:, :, None] < TC_GRID[None, None, :]).mean(1)    # share of grid faults unstable at each clearing time
    F[np.isnan(G).all(1)] = np.nan
    g = TC_GRID
    feat = pd.DataFrame({'ph_fast_pott': F[:, (g >= 60) & (g <= 100)].mean(1), 'ph_fast_dist': F[:, (g >= 60) & (g <= 150)].mean(1),
                         'ph_slow': F[:, (g >= 210) & (g <= 700)].mean(1), 'ph_p0': (F * tc_dist(d0.p_pott.values)).sum(1),
                         'ph_cct_med': np.nanmedian(G, 1), 'ph_cct_q10': np.nanpercentile(G, 10, 1)})
    ok = feat.ph_p0.notna().values
    print('AUC at 0 ms of the physics prior:', {c: round(roc_auc_score(y0[ok], feat[c].values[ok]), 4) for c in feat.columns})
    for c in ['cct_gmin', 'cct_gmean', 'cct_gmax']:
        v = d0[c].values; m = ~np.isnan(v)
        print(f'   coarse grid feature {c}: AUC {roc_auc_score(y0[m], -v[m]):.4f}')
    M3 = ['phys_noline', 'int', 'phys_noline_small']
    q = cal_cv_mode(TR, blend([np.load(os.path.join(CACHE, f'oof_{m}.npy')) for m in M3]), 'window')[w == 50]
    print('AUC of the distillation target (50 ms ensemble) on the 0 ms labels: %.4f' % roc_auc_score(y0, q))
    for c in feat.columns:
        d0[c] = feat[c].values
    gmax = np.mean([1 - x / 600 for x in WINDOWS])
    res = {}
    for name, cols in [('distilled 0 ms model (05)', w0_cols(TR)), ('  + physics prior', w0_cols(TR) + list(feat.columns))]:
        z = np.zeros(len(d0)); p0 = np.zeros(len(d0))
        for m in np.unique(mon0):
            tr = mon0 != m; z[~tr] = fit_predict(d0[tr], L(q[tr]), d0[~tr], cols)
        for m in np.unique(mon0):
            tr = mon0 != m; p0[~tr] = platt(z[tr], y0[tr], z[~tr])
        dec = decide(p0, np.zeros(len(p0), int))
        res[name] = np.array([score(y0[mon0 == m], dec[mon0 == m], np.zeros((mon0 == m).sum(), int)) for m in np.unique(mon0)]) * gmax
        print(f'   {name:28s} 0 ms: {score(y0, dec, np.zeros(len(y0), int)) * gmax:.2f} % of max   AUC {roc_auc_score(y0, p0):.4f}')
    dd = res['  + physics prior'] - res['distilled 0 ms model (05)']
    print(f'   gain per month (% of max): {np.round(dd, 1)}, better in {(dd > 0).sum()}/9 months, '
          f'{dd.mean() / 11 / gmax:+.2f} CV points')
