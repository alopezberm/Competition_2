"""Structured critical-clearing-time model: an ensemble member of a different kind.

The label only says whether the fault lasted longer than the event's critical clearing time:
y = 1  <=>  CCT < tc  (the CCT is interval-censored). Modelling log CCT as m(x) + logistic noise gives

    P(unstable | x, tc) = sigmoid(a_w * log tc + b_w + F(x))

with one slope a_w and offset b_w per observation window (the CCT uncertainty shrinks as more of the event is
seen). F(x) = linear term in the log simulated CCTs + boosted trees. The trees never see tc, so the model is
monotone and smooth in tc by construction, unlike the HGB members where tc enters every tree.

sklearn's gradient boosting has no offset term (and its weighted binning is very slow), so F is fitted with the
small histogram Newton booster below (same leaf values as XGBoost/HGB: -G/(H+lambda)).

    python cctboost.py cv     -> cache/oof_cct.npy          (leave-one-month-out CV)
    python cctboost.py test   -> cache/test_pred_cct.csv    (final model, raw probabilities)
"""
import sys, time
import scipy.sparse as sp
from concurrent.futures import ProcessPoolExecutor
from model3 import *
from scipy.special import expit
from predict import reclose_status, reclose_prob
from preprocess import fix_pmu

PHYS = ['cct_est', 'cct_gmin', 'cct_gmean', 'cct_gmax']
LT0 = np.log(200.0)
SEEDS = (0, 1, 2)
KW = dict(n_rounds=300, lr=0.06, max_depth=5, msl=40, lam=1.0)


def tree_cols(TR):
    return [c for c in cols3(TR, drop=('line',)) if c not in MARGINS + ['tcf']]


class Binner:
    """Quantile bins 0..nb-2 for values, bin nb-1 for NaN."""

    def __init__(self, nb=64):
        self.nb = nb

    def fit(self, X):
        self.thr = []
        for j in range(X.shape[1]):
            v = X[:, j]
            v = v[~np.isnan(v)]
            u = np.unique(v)
            if len(u) <= self.nb - 1:
                t = (u[:-1] + u[1:]) / 2
            else:
                t = np.unique(np.quantile(v, np.linspace(0, 1, self.nb)[1:-1]))
            self.thr.append(t)
        return self

    def transform(self, X):
        B = np.empty(X.shape, np.uint8)
        for j, t in enumerate(self.thr):
            v = X[:, j]
            b = np.searchsorted(t, v, side='right')
            b[np.isnan(v)] = self.nb - 1
            B[:, j] = b
        return B


class Tree:
    def __init__(self, feat, kbin, nanl, left, right, val, nb, depth):
        self.feat, self.kbin, self.nanl, self.left, self.right, self.val = feat, kbin, nanl, left, right, val
        self.nb, self.depth = nb, depth

    def predict(self, B):
        node = np.zeros(len(B), np.int32)
        for _ in range(self.depth):
            idx = np.nonzero(self.feat[node] >= 0)[0]
            if not len(idx):
                break
            nd = node[idx]
            b = B[idx, self.feat[nd]]
            gl = np.where(b == self.nb - 1, self.nanl[nd], b <= self.kbin[nd])
            node[idx] = np.where(gl, self.left[nd], self.right[nd])
        return self.val[node]


def onehot(B, nb):
    """sparse one-hot of the bins: row i has a 1 in column j*nb + B[i, j] for every feature j."""
    n, p = B.shape
    cols = (B.astype(np.int32) + (np.arange(p) * nb).astype(np.int32)).ravel()
    return sp.csr_matrix((np.ones(n * p), cols, np.arange(0, n * p + 1, p)), shape=(n, p * nb))


def grow_tree(B, O, g, h, rows, nb, max_depth, msl, lam, feats=None, min_gain=1e-6):
    p = B.shape[1]

    def hist(r):
        return (O[r].T @ np.c_[g[r], h[r], np.ones(len(r))]).T.reshape(3, p, nb)

    def best_split(Hs, n):
        G, H, C = Hs
        Gt, Ht = G[0].sum(), H[0].sum()
        cG, cH, cC = (np.cumsum(A[:, :nb - 1], 1)[:, :-1] for A in (G, H, C))
        mG, mH, mC = G[:, nb - 1:], H[:, nb - 1:], C[:, nb - 1:]
        parent = Gt ** 2 / (Ht + lam)
        best_gain, best = min_gain, None
        for nl in (False, True):
            LG, LH, LC = (cG + mG, cH + mH, cC + mC) if nl else (cG, cH, cC)
            RG, RH, RC = Gt - LG, Ht - LH, n - LC
            gain = LG ** 2 / (LH + lam) + RG ** 2 / (RH + lam) - parent
            ok = (LC >= msl) & (RC >= msl) & (LH > 1e-3) & (RH > 1e-3)
            if feats is not None:
                ok &= feats[:, None]
            gain = np.where(ok, gain, -np.inf)
            j = int(np.argmax(gain))
            if gain.flat[j] > best_gain:
                best_gain, best = gain.flat[j], (j // (nb - 2), j % (nb - 2), nl)
        return best

    M = 2 ** (max_depth + 1)
    feat = np.full(M, -1, np.int32); kbin = np.zeros(M, np.int32); nanl = np.zeros(M, bool)
    left = np.zeros(M, np.int32); right = np.zeros(M, np.int32); val = np.zeros(M)
    cnt = 1
    stack = [(0, rows, hist(rows), 0)]
    while stack:
        nid, r, Hs, d = stack.pop()
        val[nid] = -g[r].sum() / (h[r].sum() + lam)
        if d >= max_depth or len(r) < 2 * msl:
            continue
        s = best_split(Hs, len(r))
        if s is None:
            continue
        f, k, nl = s
        b = B[r, f]
        gl = np.where(b == nb - 1, nl, b <= k)
        rl, rr = r[gl], r[~gl]
        if d + 1 >= max_depth:            # children are leaves: no histogram needed
            Hl = Hr = None
        elif len(rl) <= len(rr):
            Hl = hist(rl); Hr = Hs - Hl
        else:
            Hr = hist(rr); Hl = Hs - Hr
        feat[nid], kbin[nid], nanl[nid], left[nid], right[nid] = f, k, nl, cnt, cnt + 1
        stack += [(cnt, rl, Hl, d + 1), (cnt + 1, rr, Hr, d + 1)]
        cnt += 2
    return Tree(feat[:cnt], kbin[:cnt], nanl[:cnt], left[:cnt], right[:cnt], val[:cnt], nb, max_depth)


class CCTBoost:
    def __init__(self, n_rounds=300, lr=0.06, max_depth=5, msl=40, lam=1.0, ridge=1.0, nb=64,
                 lin_every=10, subsample=0.8, colsample=0.8, seed=0, verbose=False):
        self.__dict__.update(locals()); del self.__dict__['self']

    def lin_design(self, D):
        """window offsets b_w + log simulated CCTs (centred, with NaN indicators)."""
        w = D.w.values
        cols = [(w == win) * 1.0 for win in WINDOWS]
        for c in PHYS:
            v = np.log(D[c].values.astype(float))
            nan = np.isnan(v)
            cols += [np.where(nan, 0.0, v - self.c0[c]), nan * 1.0]
        return np.column_stack(cols)

    @staticmethod
    def tc_design(w, tc):
        lt = np.log(tc) - LT0
        return np.column_stack([(w == win) * lt for win in WINDOWS])

    def newton(self, Z, y, o, beta, steps):
        for _ in range(steps):
            p = expit(Z @ beta + o)
            W = p * (1 - p)
            A = Z.T @ (Z * W[:, None]) + self.ridge * np.eye(Z.shape[1])
            beta = beta + np.linalg.solve(A, Z.T @ (y - p) - self.ridge * beta)
        return beta

    def fit(self, D, y, cols):
        t0 = time.time()
        self.cols = cols
        y = np.asarray(y, float)
        self.c0 = {c: np.nanmedian(np.log(D[c].values.astype(float))) for c in PHYS}
        X = D[cols].values.astype(float)
        self.binner = Binner(self.nb).fit(X)
        B = self.binner.transform(X)
        O = onehot(B, self.nb)
        Z = np.hstack([self.lin_design(D), self.tc_design(D.w.values, D.tcf.values)])
        beta = self.newton(Z, y, 0.0, np.zeros(Z.shape[1]), 25)
        n = len(D); T = np.zeros(n); self.trees = []
        rng = np.random.default_rng(self.seed)
        for it in range(self.n_rounds):
            p = expit(Z @ beta + T)
            g = p - y; h = np.maximum(p * (1 - p), 1e-6)
            rows = np.sort(rng.choice(n, int(self.subsample * n), replace=False)) if self.subsample < 1 else np.arange(n)
            feats = rng.random(B.shape[1]) < self.colsample if self.colsample < 1 else None
            tr = grow_tree(B, O, g, h, rows, self.nb, self.max_depth, self.msl, self.lam, feats)
            tr.val = tr.val * self.lr
            T += tr.predict(B)
            self.trees.append(tr)
            if (it + 1) % self.lin_every == 0:
                beta = self.newton(Z, y, T, beta, 2)
            if self.verbose and (it + 1) % 50 == 0:
                pp = np.clip(expit(Z @ beta + T), 1e-6, 1 - 1e-6)
                print(f'  round {it + 1}  train ll {-np.mean(y * np.log(pp) + (1 - y) * np.log(1 - pp)):.4f}'
                      f'  {time.time() - t0:.0f} s', flush=True)
        self.beta = beta
        return self

    def parts(self, D):
        """eta = a * log(tc) + r for every row of D."""
        B = self.binner.transform(D[self.cols].values.astype(float))
        T = np.sum([t.predict(B) for t in self.trees], 0)
        L = self.lin_design(D)
        nl = L.shape[1]
        a = self.beta[nl:][np.searchsorted(WINDOWS, D.w.values)]
        return a, L @ self.beta[:nl] + T - a * LT0

    def slopes(self):
        return dict(zip(WINDOWS, np.round(self.beta[-len(WINDOWS):], 2)))


def integrate_cct(models, D, rec=None, status=None, phys_perm=None, p_perm=0.30):
    """Same rule as model3.integrate (clearing-time distribution, auto-reclose mixture), vectorised over tc."""
    n = len(D)
    rec = np.zeros(n) if rec is None else rec
    status = np.zeros(n, int) if status is None else status
    cl = D.cleared.values > 0
    P = tc_dist(D.p_pott.values)
    P[TC_GRID[None, :] <= D.w.values[:, None]] = 0
    P /= P.sum(1, keepdims=True)
    ltc = np.log(np.where(cl, D.tc.values, 100.0))
    lg = np.log(TC_GRID)[None, :]

    def probs(Dx):
        parts = [m.parts(Dx) for m in models]
        pc = np.mean([expit(a * ltc + r) for a, r in parts], 0)
        pn = np.mean([(expit(a[:, None] * lg + r[:, None]) * P).sum(1) for a, r in parts], 0)
        return pc, pn

    pc0, pn0 = probs(D)
    if (rec > 0).any():
        Dp = D.copy()
        for c in phys_perm.columns:
            Dp[c] = phys_perm[c].values
        pc1, pn1 = probs(Dp)
        mix = np.where(status == 1, pc1, np.where(status == 2, pc0, (1 - p_perm * rec) * pc0 + p_perm * rec * pc1))
        pc0 = np.where(rec > 0, mix, pc0)
        pn0 = (1 - p_perm * rec) * pn0 + p_perm * rec * pn1
    return np.where(cl, pc0, pn0)


def _fold(args):
    Dtr, Dte, cols, kw, seeds = args
    t0 = time.time()
    models = [CCTBoost(seed=s, **kw).fit(Dtr, Dtr.y.values, cols) for s in seeds]
    return integrate_cct(models, Dte), models[0].slopes(), time.time() - t0


def run_cv(kw=KW, seeds=(0,), name='cct', workers=8):
    """Leave-one-month-out CV, one process per fold (numpy histograms are single-threaded)."""
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[v] = '1'
    TR, TE = prep_train()
    cols = tree_cols(TR)
    oof = np.zeros(len(TR))
    months = np.unique(TR.month)
    jobs = [(TR[TR.month.values != gv], TR[TR.month.values == gv], cols, kw, seeds) for gv in months]
    with ProcessPoolExecutor(workers) as ex:
        for gv, (p, slopes, sec) in zip(months, ex.map(_fold, jobs)):
            oof[TR.month.values == gv] = p
            print(f'month {gv}: {sec:.0f} s  slopes {slopes}', flush=True)
    np.save(os.path.join(CACHE, f'oof_{name}.npy'), oof)
    report(TR, oof, label=name + ' raw')
    report(TR, cal_cv(TR, oof), label=name + ' cal')
    return oof


def _fit_one(args):
    D, cols, kw, s = args
    return CCTBoost(seed=s, **kw).fit(D, D.y.values, cols)


def run_test(kw=KW, seeds=SEEDS, name='cct'):
    TR, TE = prep_train()
    cols = tree_cols(TR)
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[v] = '1'
    with ProcessPoolExecutor(len(seeds)) as ex:
        models = list(ex.map(_fit_one, [(TR, cols, kw, s) for s in seeds]))
    _, Xte, _, _, evte, _, _ = load_all()
    Xte = fix_pmu(Xte, evte)
    w = evte.window_ms.values
    ck = detect_clear(Xte)
    status = reclose_status(Xte, w, ck)
    rec = reclose_prob(evte)
    _, Pte = load_phys()
    perm = phys_frame_perm(Pte, w)
    p_raw = integrate_cct(models, TE, rec=rec, status=status, phys_perm=perm)
    pd.DataFrame({'event_id': evte.event_id, 'p_raw': p_raw, 'w': w}).to_csv(
        os.path.join(CACHE, f'test_pred_{name}.csv'), index=False)


if __name__ == '__main__':
    run_cv() if sys.argv[1] == "cv" else run_test()
