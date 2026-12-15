"""Diagnostic: how well g(x_w, t_c) separates the outcomes once the clearing time is known.
Out-of-fold AUC and log loss per window, with g evaluated at the TRUE clearing time, on slow-clearing events
(t_c > 200 ms). Writes cache/oof_g_truetc.npy."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model2 import *
TR, TE = load_feats(); TR = add_tc(TR)
cols = feat_cols(TR, drop=('tc',)); cols = [c for c in cols if c != 'tcf'] + ['tcf']
oof = np.zeros(len(TR))
for gv in np.unique(TR.month):
    tr = TR.month.values != gv
    m = fit_g(TR[tr], cols, 0, max_iter=300, learning_rate=0.06)
    oof[~tr] = m.predict_proba(TR.loc[~tr, cols])[:, 1]
np.save(os.path.join(CACHE, 'oof_g_truetc.npy'), oof)
sl = TR.tc_true > 200
for win in WINDOWS:
    mm = (TR.w == win) & sl
    print(win, 'g with true tc (tc>200 subset) auc %.4f ll %.4f' % (roc_auc_score(TR.y[mm], oof[mm]), log_loss(TR.y[mm], np.clip(oof[mm],1e-6,1-1e-6))))
