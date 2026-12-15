from common import *

def chan_jumps(X):
    """per-channel jump vs last available value for V channels. returns (n, frames, 3)"""
    V = X[:, :, [0, 5, 9]]
    J = np.full(V.shape, np.nan)
    last = np.full((V.shape[0], 3), np.nan)
    for j in range(V.shape[1]):
        cur = V[:, j]
        J[:, j] = cur - last
        last = np.where(np.isnan(cur), last, cur)
    return J

def detect_clear(X, thr=0.08):
    """first frame index > T0+1 with a voltage up-jump (max over PMUs) > thr; -1 if none."""
    J = chan_jumps(X)
    M = np.nanmax(J, axis=2)
    M[:, :T0 + 2] = -np.inf
    M = np.nan_to_num(M, nan=-np.inf)
    hit = M > thr
    out = np.where(hit.any(1), hit.argmax(1), -1)
    return out
