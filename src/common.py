import os
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")  # competition files: training_data/, test_data/, system_info/
CACHE = os.path.join(ROOT, "cache")          # intermediate artefacts (features, simulations, OOF predictions)
SUBMISSIONS = os.path.join(ROOT, "submissions")
os.makedirs(CACHE, exist_ok=True)
WINDOWS = [0, 50, 100, 125, 150, 175, 200, 250, 300, 400, 500]
CH = ['V4', 'theta4', 'f4', 'P_L4-5', 'P_L4-6', 'V7', 'theta7', 'f7', 'P_L7-8', 'V9', 'theta9', 'f9']
T0 = 20  # index of t=0 frame


def load_all():
    tr = np.load(f"{DATA}/training_data/train_pmu.npz")
    te = np.load(f"{DATA}/test_data/test_pmu.npz")
    evtr = pd.read_csv(f"{DATA}/training_data/train_events.csv", parse_dates=["time_utc"])
    evte = pd.read_csv(f"{DATA}/test_data/test_events.csv", parse_dates=["time_utc"])
    sctr = pd.read_csv(f"{DATA}/training_data/train_scada.csv")
    scte = pd.read_csv(f"{DATA}/test_data/test_scada.csv")
    assert (tr["event_id"] == evtr.event_id.values).all() and (te["event_id"] == evte.event_id.values).all()
    assert (sctr.event_id == evtr.event_id).all() and (scte.event_id == evte.event_id).all()
    return tr["X"].astype(np.float64), te["X"].astype(np.float64), tr["t"], evtr, evte, sctr, scte


def score(y, dec, w):
    """dec: array of 'stable'/'unstable'/'wait'."""
    y = np.asarray(y); dec = np.asarray(dec); w = np.asarray(w)
    nd = np.select([dec == "unstable", dec == "stable"], [1, 0], -1)
    res = []
    for win in np.unique(w):
        m = w == win
        g = 1 - win / 600
        pts = np.where(nd[m] < 0, 0.0, np.where(nd[m] == y[m], g, -2.0))
        res.append(0.5 * pts[y[m] == 1].mean() + 0.5 * pts[y[m] == 0].mean())
    perfect = np.mean([1 - x / 600 for x in WINDOWS])
    return 100 * np.mean(res) / perfect


def vmean(X):
    """mean of available PMU voltage magnitudes, per frame (normalised by pre-fault)."""
    V = X[:, :, [0, 5, 9]]
    pre = np.nanmedian(V[:, :T0 + 1], axis=1, keepdims=True)
    R = V / pre
    return np.nanmean(R, axis=2), np.nanmin(R, axis=2)


def detect_clear(X, w_ms=None):
    """Return detected clearing frame index (first recovered frame) or -1 if not cleared within available data.
    Uses voltage recovery: during fault normalised voltage is depressed; at clearing it jumps up."""
    n = X.shape[0]
    vm, _ = vmean(X)
    out = np.full(n, -1)
    for i in range(n):
        v = vm[i]
        last = T0 + (len(v) - T0 - 1 if w_ms is None else int(w_ms[i] // 10))
        # fault-on level: first available frames after fault
        k = T0 + 1
        while k <= last and np.isnan(v[k]):
            k += 1
        if k > last:
            continue
        fl = v[k]
        lvl = fl
        for j in range(k + 1, last + 1):
            if np.isnan(v[j]):
                continue
            if v[j] - lvl > 0.12 and v[j] > 0.85:
                out[i] = j
                break
            lvl = min(max(lvl, v[j]), lvl + 0.05) if v[j] < 0.85 else lvl
        # keep
    return out
