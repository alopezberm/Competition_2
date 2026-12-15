from model2 import *
from sklearn.linear_model import LogisticRegression

def lg(p): p = np.clip(p, 1e-5, 1 - 1e-5); return np.log(p / (1 - p))

def calib_design(p, w):
    z = lg(p)
    cols = [z]
    for win in WINDOWS:
        cols += [(w == win) * 1.0, (w == win) * z]
    return np.c_[tuple(cols)]

def fit_calib(p, w, y, C=1.0):
    return LogisticRegression(C=C, max_iter=2000).fit(calib_design(p, w), y)

def apply_calib(cal, p, w):
    return cal.predict_proba(calib_design(p, w))[:, 1]

if __name__ == '__main__':
    TR, TE = load_feats(); oof = np.load(os.path.join(CACHE, 'oof_int.npy')); y = TR.y.values; w = TR.w.values
    pc = np.zeros(len(oof))
    for m in np.unique(TR.month):
        tr = TR.month.values != m
        cal = fit_calib(oof[tr], w[tr], y[tr])
        pc[~tr] = apply_calib(cal, oof[~tr], w[~tr])
    report(TR, oof, label='raw')
    report(TR, pc, label='calibrated')
    np.save(os.path.join(CACHE, 'oof_int_cal.npy'), pc)
