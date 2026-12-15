"""Which ensemble members help? (plan steps B, C and I; notebook sections 8b and 12)

Every candidate is scored like the submissions: logit average of out-of-fold member probabilities, per-window
calibration fitted without the evaluated month, distilled 0 ms model, then month-by-month comparison with 05.

B/C need the extra OOF files of member.py (skipped if missing):
    python src/member.py phys_noline_s3 cv ; python src/member.py int_s3 cv ; python src/member.py phys_noline_deep cv
I (the structured CCT model) needs cache/oof_cct.npy from run_all.py.

    python src/diagnostics/eval_members.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from distill import *

M3 = ['phys_noline', 'int', 'phys_noline_small']
TR, TE = prep_train()
w = TR.w.values; y = TR.y.values; mon = TR.month.values; cl = TR.cleared.values > 0
d0 = TR[w == 0].reset_index(drop=True); y0 = y[w == 0]; mon0 = d0.month.values; cols0 = w0_cols(TR)
GMAX = np.mean([1 - x / 600 for x in WINDOWS])


def oof(name):
    return np.load(os.path.join(CACHE, f'oof_{name}.npy'))


def with_distill(pc):
    """0 ms probabilities replaced by the distilled model trained on this ensemble's 50 ms probability (as distill.py)."""
    q = pc[w == 50]; z = np.zeros(len(d0)); p0 = np.zeros(len(d0))
    for m in np.unique(mon0):
        tr = mon0 != m; z[~tr] = fit_predict(d0[tr], L(q[tr]), d0[~tr], cols0)
    for m in np.unique(mon0):
        tr = mon0 != m; p0[~tr] = platt(z[tr], y0[tr], z[~tr])
    out = pc.copy(); out[w == 0] = p0
    return out


def by_month(p):
    d = decide(p, w)
    return np.array([score(y[mon == m], d[mon == m], w[mon == m]) for m in np.unique(mon)])


def by_window(p):
    """per window and month, % of the maximum in that window."""
    d = decide(p, w)
    return np.array([[score(y[(mon == m) & (w == t)], d[(mon == m) & (w == t)], w[(mon == m) & (w == t)]) * GMAX / (1 - t / 600)
                      for t in WINDOWS] for m in np.unique(mon)])


def compare(label, p, ref):
    report(TR, p, label=f'{label:44s}')
    dd = by_month(p) - ref
    print(f'      vs 05: {dd.mean():+.2f} (SE {dd.std(ddof=1) / 3:.2f}), better in {(dd > 0).sum()}/9 months')


p05 = with_distill(cal_cv_mode(TR, blend([oof(m) for m in M3]), 'window'))
ref = by_month(p05)
report(TR, p05, label=f'{"05: phys_noline + int + small, distilled 0 ms":44s}')

print('\nB/C. Seed averaging and deeper trees')
extra = ['phys_noline_s3', 'int_s3', 'phys_noline_deep']
if all(os.path.exists(os.path.join(CACHE, f'oof_{m}.npy')) for m in extra):
    compare('3 seeds: noline_s3 + int_s3 + small', with_distill(cal_cv_mode(TR, blend([oof(m) for m in ['phys_noline_s3', 'int_s3', 'phys_noline_small']]), 'window')), ref)
    compare('3 seeds + deep trees', with_distill(cal_cv_mode(TR, blend([oof(m) for m in extra + ['phys_noline_small']]), 'window')), ref)
else:
    print('   skipped: run member.py for phys_noline_s3, int_s3 and phys_noline_deep first')

print('\nI. Structured CCT model (cctboost.py)')
pc = cal_cv_mode(TR, oof('cct'), 'window')
report(TR, pc, label=f'{"CCT model alone":44s}')
b3, b4 = blend([oof(m) for m in M3]), blend([oof(m) for m in M3 + ['cct']])
p04 = cal_cv_mode(TR, b3, 'window')
print('   log loss on windows >= 250 ms, ensemble 04 vs CCT model:')
for t in [250, 300, 400, 500]:
    for c, lab in [(True, 'cleared'), (False, 'not cleared')]:
        m = (w == t) & (cl == c)
        print(f'      {t} ms, {lab:11s} n={m.sum():5d}   {log_loss(y[m], np.clip(p04[m], 1e-6, 1 - 1e-6)):.4f}   '
              f'{log_loss(y[m], np.clip(pc[m], 1e-6, 1 - 1e-6)):.4f}')
p4all = cal_cv_mode(TR, b4, 'window')
G = by_window(p4all) - by_window(p04)
print('   04 + CCT model for all events, gain per window (% of max) and months better:')
print('     ', '  '.join(f'{t}: {G[:, j].mean():+.2f} ({(G[:, j] > 0).sum()}/9)' for j, t in enumerate(WINDOWS)))
compare('05 + CCT model, all events, distilled again', with_distill(p4all), ref)
print('   The 0 ms window is hypersensitive to the distillation target, so it is kept as in 05:')
for label, raw in [('06: CCT model for cleared events, 0 ms of 05', np.where(cl, b4, b3)), ('    CCT model for all events, 0 ms of 05', b4)]:
    p = cal_cv_mode(TR, raw, 'window'); p[w == 0] = p05[w == 0]
    compare(label, p, ref)
