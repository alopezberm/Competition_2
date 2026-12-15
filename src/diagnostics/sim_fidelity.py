"""Simulator fidelity checks (plan step E, notebook section 12).

1. Every training event is simulated at its TRUE clearing time with its fitted fault position and resistance, and the
   simulated outcome is compared with the label, for several horizons (the label uses 6 s), time steps and dampings.
2. Ranking quality of the simulated CCT for several damping models: AUC of log(t_c / CCT) and the out-of-fold log loss
   of a one-dimensional logistic model.
3. With --cv: the physics features of the training events are recomputed with damping D = 10 and the leave-one-month-
   out CV of the main physics model (phys_noline) is rerun and compared month by month with the current one (D = 5).

    python src/diagnostics/sim_fidelity.py [--cv]
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import Pool
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import cross_val_predict
import physics
from phys_sim import subset, stage_mats
from phys_prep import event_state
from preprocess import fix_pmu, fix_scada
from build import load_feats
import model3
from common import *

GRID = [(a, r) for a in (0.1, 0.5, 0.9) for r in (0.0, 0.02)]   # same grid as phys_feats.py
DAMPING = {'uniform D=2': lambda s: 2.0, 'uniform D=5 (used)': lambda s: 5.0, 'uniform D=10': lambda s: 10.0,
           'uniform D=15': lambda s: 15.0, 'uniform D=20': lambda s: 20.0, 'uniform D=30': lambda s: 30.0,
           'proportional to H, mean 5': lambda s: 5.0 * s['H'] / s['H'].mean(1, keepdims=True),
           'proportional to H, mean 10': lambda s: 10.0 * s['H'] / s['H'].mean(1, keepdims=True)}
_S = {}


def _init(st, a, r):
    _S.update(st=st, a=a, r=r)


def load_state():
    """Operating point of every training event, as phys_feats.py builds it, and its fitted fault."""
    Xtr, _, _, evtr, _, sctr, _ = load_all()
    Xtr = fix_pmu(Xtr, evtr); sctr = fix_scada(sctr, evtr)
    TR, _ = load_feats()
    st = event_state(Xtr, evtr, sctr, TR[TR.w == 0][['G1_units', 'G2_units', 'G3_units']].values)
    Ptr, _ = model3.load_phys()
    ok = ~sctr.iloc[:, 1:].isna().all(1).values          # events without SCADA have no simulation
    return st, Ptr, evtr, ok


def cct_bisect(s, line, a, r, D, iters, T=1.5, dt=0.005, lo=0.03, hi=1.2):
    _, Yf, Ypost = stage_mats(s, line, a, r)
    L = np.full(len(a), lo); H = np.full(len(a), hi)
    for _ in range(iters):
        mid = 0.5 * (L + H)
        _, tu = physics.simulate(s['E'], s['Pm'], s['H'], [Yf, Ypost], mid[:, None], T=T, dt=dt, D=D)
        un = ~np.isnan(tu)
        H = np.where(un, mid, H); L = np.where(un, L, mid)
    return 0.5 * (L + H)


def _job_rank(args):
    m, line, name = args
    s = subset(_S['st'], m)
    return cct_bisect(s, line, _S['a'][m], _S['r'][m], DAMPING[name](s), iters=8)


def _job_feats(args):
    m, line, D = args
    s = subset(_S['st'], m); n = len(m)
    est = cct_bisect(s, line, _S['a'][m], _S['r'][m], D, iters=7)
    G = np.stack([cct_bisect(s, line, np.full(n, a), np.full(n, r), D, iters=7) for a, r in GRID], 1)
    return est, G


def chunks(lines, ok, size=200):
    out = []
    for line in np.unique(lines):
        m_all = np.where((lines == line) & ok)[0]
        out += [(m_all[k:k + size], line) for k in range(0, len(m_all), size)]
    return out


def part1(st, Ptr, evtr, ok):
    print('1. Simulated outcome at the true clearing time vs label')
    y = evtr.unstable.values; tc = evtr.t_clear_s.values; lines = evtr.faulted_line.values
    for T, D, dt in [(1.5, 5.0, 0.005), (6.0, 5.0, 0.005), (6.0, 5.0, 0.002), (6.0, 0.0, 0.005), (6.0, 2.0, 0.005),
                     (6.0, 10.0, 0.005), (6.0, 20.0, 0.005)]:
        un = np.full(len(y), np.nan); tu_all = np.full(len(y), np.nan)
        for line in np.unique(lines):
            m = np.where((lines == line) & ok)[0]
            s = subset(st, m)
            _, Yf, Ypost = stage_mats(s, line, Ptr['a'][m], Ptr['r'][m])
            _, tu = physics.simulate(s['E'], s['Pm'], s['H'], [Yf, Ypost], tc[m][:, None], T=T, dt=dt, D=D)
            un[m] = ~np.isnan(tu); tu_all[m] = tu
        s_, yy = un[ok], y[ok]
        print(f'   horizon {T} s, D={D:4}, dt={dt}: agreement {np.mean(s_ == yy):.4f}   missed unstable '
              f'{((s_ == 0) & (yy == 1)).sum():3d}/{yy.sum()}   false unstable {((s_ == 1) & (yy == 0)).sum():3d}   '
              f'time of instability p50/p90/p99 {np.round(np.nanpercentile(tu_all[ok][s_ == 1], [50, 90, 99]), 2)} s', flush=True)


def part2(evtr, ok, pool):
    print('2. Ranking quality of the simulated CCT by damping model')
    y = evtr.unstable.values; tc = evtr.t_clear_s.values; lines = evtr.faulted_line.values
    tasks = chunks(lines, ok)
    for name in DAMPING:
        res = pool.map(_job_rank, [(m, line, name) for m, line in tasks])
        c = np.full(len(y), np.nan)
        for (m, _), r in zip(tasks, res):
            c[m] = r
        x = np.log(tc[ok]) - np.log(c[ok]); yy = y[ok]
        p = cross_val_predict(LogisticRegression(C=100), np.c_[x, np.log(tc[ok])], yy, cv=9, method='predict_proba')[:, 1]
        print(f'   {name:28s} AUC of log(tc/CCT) {roc_auc_score(yy, x):.4f}   1-D logistic CV log loss {log_loss(yy, p):.4f}   '
              f'agreement at tc {np.mean((tc[ok] > c[ok]) == yy):.4f}', flush=True)


def part3(evtr, ok, pool, D=10.0):
    print(f'3. phys_noline CV with physics features recomputed at D={D}')
    lines = evtr.faulted_line.values
    tasks = chunks(lines, np.ones(len(lines), bool))
    res = pool.map(_job_feats, [(m, line, D) for m, line in tasks])
    Ptr, Pte = model3.load_phys()
    P = dict(Ptr)
    P['cct_est'] = np.full(len(lines), np.nan); P['cct_grid'] = np.full((len(lines), len(GRID)), np.nan)
    for (m, _), (e, G) in zip(tasks, res):
        P['cct_est'][m] = e; P['cct_grid'][m] = G
    P['cct_est'][~ok] = np.nan; P['cct_grid'][~ok] = np.nan
    load_cached = model3.load_phys
    model3.load_phys = lambda: (P, Pte)
    TR, _ = model3.prep_train()
    model3.load_phys = load_cached
    cols = model3.cols3(TR, drop=('line',))
    oof = model3.cv3(TR, cols, max_iter=300, learning_rate=0.06)
    old = np.load(os.path.join(CACHE, 'oof_phys_noline.npy'))
    pn, po = model3.cal_cv(TR, oof), model3.cal_cv(TR, old)
    model3.report(TR, pn, label=f'   phys_noline, D={D}          ')
    model3.report(TR, po, label='   phys_noline, D=5 (current) ')
    w = TR.w.values; y = TR.y.values; mon = TR.month.values
    dn, do = model3.decide(pn, w), model3.decide(po, w)
    dd = np.array([score(y[mon == m], dn[mon == m], w[mon == m]) - score(y[mon == m], do[mon == m], w[mon == m])
                   for m in np.unique(mon)])
    print(f'   difference per month: {np.round(dd, 2)}  mean {dd.mean():+.2f} (SE {dd.std(ddof=1) / 3:.2f}), '
          f'better in {(dd > 0).sum()}/9 months')


if __name__ == '__main__':
    t0 = time.time()
    st, Ptr, evtr, ok = load_state()
    part1(st, Ptr, evtr, ok)
    with Pool(8, initializer=_init, initargs=(st, Ptr['a'], Ptr['r'])) as pool:
        part2(evtr, ok, pool)
        if '--cv' in sys.argv:
            part3(evtr, ok, pool)
    print(f'done in {time.time() - t0:.0f} s')
