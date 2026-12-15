"""Generates notebooks/solution_notebook.ipynb (explained solution; includes the starter notebook).

    python src/make_notebook.py      # then run it in Jupyter (cwd = notebooks/)
"""
import nbformat as nbf
import os

HERE = os.path.dirname(os.path.abspath(__file__))
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))

md(r"""
# Transient-stability challenge: explained solution

**Final result: 2nd of 20 on the private leaderboard (70.98); public leaderboard 71.88.**

This notebook **contains the starter notebook** (data loading, one event, the scoring rule) and walks through the solution step by step.
The heavy code lives in `src/` as plain Python modules; this notebook imports them and shows the intermediate results.

**The idea in one sentence.** An event becomes unstable essentially when the fault lasts longer than the system's *critical clearing time* (CCT) at that moment. So we model
$P(\text{unstable}\mid \text{state}, t_{\text{clear}})$. While the fault is still on, we **integrate over the clearing-time distribution** of the protection scheme that is actually active. Then we choose `stable / unstable / wait` to maximise the expected score.

| Version | What it adds | CV (leave one month out) | Public LB |
|---|---|---|---|
| Direct classifier per window | GBM on truncated PMU/SCADA features | ≈ 49 (*leaky*) | – |
| Clearing-time integrated model | monotone g(x, t_c) + integration over t_c | ≈ 62.5 (*leaky*) | – |
| No `alarms_in_hour` leak, data corrections, calibration | honest (submission 02) | ≈ 63.1 | 68.6 |
| + physics simulator (simulated CCT) | physics features, auto-reclose, G3 inertia (01) | ≈ 64.0 | 68.1 |
| Ensemble of the models above | logit average, recalibrated (03, 04) | ≈ 65.0–65.1 | 71.9 / 71.0 |
| + distilled 0 ms model | the 0 ms model learns from the 50 ms model's probability (05) | ≈ 65.5 | 70.2 |
| **+ structured CCT model for cleared events** | $\sigma(a_w \log t_c + F(x))$, censored-CCT view (06, section 8b) | **≈ 65.7** | 70.3 |

The public score has been 4–7 points above the CV. The two measure different events: the CV uses January–September, the public board October–December. In test, 52 % of the faults are on lines with fast (POTT) protection, against 28 % in training, and only ≈8 % of the events are unstable (13.7 % in training). Test events are easier.

The "leaky" versions used `alarms_in_hour`. In training this column carries information about the event's own outcome; in test it does not (section 5b), so their CV was inflated.

**Reproduce the submissions from scratch:** `python src/run_all.py` (≈30 min on 8 cores; it reproduces the six uploaded files exactly). With `REBUILD = False` this notebook reads the cached artefacts in `cache/`.

**Contents.** 0 methods and course links · 1 data (starter) · 2 scoring rule · 3–4 clearing time · 5 test-period changes · 6 model · 7 physics · 8 validation · 9 submissions · 10 where the points are lost · 11 overfitting · 12 plan of attack.
""")

md(r"""
## 0. Methods at a glance, and links to the course
| Step | What we did | Method | Course reference |
|---|---|---|---|
| **Data processing** | Fixed a SCADA sign flip, a frozen SCADA value, a 40 ms PMU time shift; capped/imputed units online; NaN-robust feature extraction | data cleaning, imputation with a classifier | Exercise 5 (feature engineering) |
| **Data augmentation** | Training copies with whole PMUs or bursts of frames removed, at the rates seen in test | robustness to sensor faults | – (standard ML practice) |
| **Feature engineering** | Every training event cut at the 11 moments exactly like the test set; pre-fault, fault-on and post-clearing features | time-series features | Exercise 5; Lecture 3 (feature selection) |
| **Clearing detection** | First voltage jump > 0.08 pu, per channel | rule-based change-point detection | – |
| **Clustering / latent regimes** | No k-means. The protection scheme of each line is a **hidden two-state Markov chain** (POTT/DIST) fitted with forward–backward; every event gets P(POTT). This *clusters events in time* into two regimes, using the unlabelled test events too | hidden Markov model (unsupervised) | Lecture 5 (clustering), Lecture 8 (Markov chains) |
| **Regression** | Grid state estimation from SCADA + PMU | weighted least squares (Gauss–Newton) with a ridge-like prior that keeps the system non-singular | Lecture 2 (regression, singular matrices), Lecture 4 (regularised regression) |
| **Non-linear fitting** | Fault position and resistance that reproduce the measured fault-on voltages | non-linear least squares (grid search) | Lecture 3 (non-linear regression) |
| **Physics-informed features** | Swing-equation simulator → critical clearing time (CCT) and margin $t_c-\text{CCT}$ | domain model as feature generator | – (power-systems knowledge) |
| **Classification** | $g(x_t,t_c)=P(\text{unstable}\mid x_t,t_c)$ with monotone constraints; ≈13 % positives | gradient-boosted trees | Lecture 6 (classification), Exercise 6 (imbalance) |
| **Calibration** | Per-window recalibration on out-of-fold predictions | logistic regression (Platt scaling) | Lecture 6 (logistic regression) |
| **Validation** | Leave one month out (9 folds), calibration also out-of-fold | grouped, time-aware CV | Lecture 3 (validation) |
| **Decision** | stable / unstable / wait chosen by expected score; thresholds follow from the −2 penalty and class weights | decision-focused learning, cost-asymmetric decisions | Lecture 5 (DFL), Lecture 2 (wind trading: decisions from asymmetric costs) |
| **Censored-data model** | The label only says whether $t_c$ exceeded the event's CCT (interval-censored). Log-logistic CCT: $P=\sigma(a_w\log t_c+b_w+F(x))$, with $F$ boosted by a small Newton booster written for it | logistic regression with an offset + gradient boosting | Lecture 6 (logistic regression); survival analysis is general statistics knowledge |
| **Ensembling** | Logit average of models with and without physics; the structured model joins only for already-cleared events | variance reduction | *Pattern Recognition and ML* (Bishop), ch. 14, in *Further reading* |

**Not used, and why.**
* *Quantile regression* (Lecture 4): we need a probability, not a quantile. The decision thresholds play the role of the critical ratio.
* *Reinforcement learning / MDPs* (Lectures 7–9): `wait` looks like an optimal-stopping problem, but every test event is scored **once**, at its own moment. The Bellman recursion therefore collapses to a one-step comparison of expected values against `wait` (value 0), which is exactly our decision rule.
* *k-means clustering of operating states*: the trees already split the operating space. Clusters would only add a coarser copy of features the model already has.
""")

code(r"""
import os, sys, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.abspath("..") if os.path.basename(os.path.abspath(".")) == "notebooks" else os.path.abspath(".")
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)

REBUILD = False   # True: rerun the whole pipeline (python src/run_all.py, ~30 min)
from common import *           # paths (DATA, CACHE, SUBMISSIONS), WINDOWS, load_all, score
from clear_det import detect_clear
""")

md(r"""
## 1. Data (from the starter notebook)
As in the starter: training PMU (4,000 events, full recording from −0.2 s to +1.0 s), test PMU (12,100 events, cut at `window_ms`), events, SCADA and the `system_info/` tables.
""")

code(r"""
Xtr, Xte, frame_times_seconds, evtr, evte, sctr, scte = load_all()
pmu_channel_names = CH
system_tables = {f[:-4]: pd.read_csv(f"{DATA}/system_info/{f}") for f in sorted(os.listdir(f"{DATA}/system_info")) if f.endswith(".csv")}
print("PMU arrays (events x frames x channels):", Xtr.shape, Xte.shape)
print("channels:", pmu_channel_names)
print("unstable share in training: %.3f" % evtr["unstable"].mean())
print("system tables:", list(system_tables))
""")

md("### One event (starter)\nFrames run from −0.20 s to +1.00 s at 100 frames/s; the fault starts at t = 0.")

code(r"""
event_index = int(np.argmax(evtr["unstable"].values))
fig, axes = plt.subplots(1, 3, figsize=(14, 3.5), sharex=True)
for ax, ch in zip(axes, ["V4", "f7", "theta9"]):
    ax.plot(frame_times_seconds, Xtr[event_index, :, pmu_channel_names.index(ch)])
    ax.set_title(ch); ax.axvline(0, color="black", lw=0.8)
    ax.axvline(evtr.t_clear_s[event_index], color="red", lw=0.8, ls="--")
    ax.set_xlabel("time after fault (s)")
fig.suptitle(f"training event {evtr.event_id[event_index]} on line {evtr.faulted_line[event_index]} (unstable); red = clearing")
fig.tight_layout()
""")

md("### The scoring rule (starter)\nThe starter's function; `common.score` is an identical copy.")

code(r"""
def leaderboard_score(true_outcomes, decisions, window_ms):
    numeric_decisions = np.select([decisions == "unstable", decisions == "stable"], [1, 0], -1)
    window_scores = []
    for window in np.unique(window_ms):
        in_window = window_ms == window
        o, d = true_outcomes[in_window], numeric_decisions[in_window]
        g = 1 - window / 600
        pts = np.where(d < 0, 0.0, np.where(d == o, g, -2.0))
        window_scores.append(0.5 * pts[o == 1].mean() + 0.5 * pts[o == 0].mean())
    perfect = np.mean([1 - w / 600 for w in WINDOWS])
    return 100 * np.mean(window_scores) / perfect

rng = np.random.default_rng(0)
y_demo = evtr.unstable.values; w_demo = rng.choice(WINDOWS, len(y_demo)); d_demo = rng.choice(["stable", "unstable", "wait"], len(y_demo))
print("random guess:", round(leaderboard_score(y_demo, d_demo, w_demo), 1), "| identical to common.score:", np.isclose(leaderboard_score(y_demo, d_demo, w_demo), score(y_demo, d_demo, w_demo)))
""")

md(r"""
## 2. The scoring rule decides the strategy (decision-focused)
At moment $t$ a correct call earns $g_t = 1 - t/600$, a wrong call $-2$ and `wait` 0, and each class carries half the weight. If the window holds $N_u$ unstable and $N_s$ stable events, the expected contribution of a call on an event with probability $p$ of being unstable is

$$E[\text{unstable}] = \frac{p\,g_t}{N_u} - \frac{2(1-p)}{N_s},\qquad E[\text{stable}] = \frac{(1-p)\,g_t}{N_s} - \frac{2p}{N_u},\qquad E[\text{wait}] = 0 .$$

We take the action with the largest expected value, with $N_u \approx \sum p$ over the window. Consequences:
* Unstable events are rare, so **each one is worth much more**: $p\approx0.25$ is already enough to call `unstable`.
* Calling `stable` needs a very small $p$ (≈ 5–7 %).
* Hence **well-calibrated probabilities are critical**.
""")

code(r"""
pi = 0.10
rows = []
for t in WINDOWS:
    g = 1 - t / 600
    # equivalent thresholds on p for prevalence pi: unstable if p/(1-p) > 2/g * pi/(1-pi); stable if p/(1-p) < g/2 * pi/(1-pi)
    ou = 2 / g * pi / (1 - pi); os_ = g / 2 * pi / (1 - pi)
    rows.append((t, round(g, 3), round(ou / (1 + ou), 3), round(os_ / (1 + os_), 4)))
pd.DataFrame(rows, columns=["window_ms", "points if correct", "call unstable if p >", "call stable if p <"]).set_index("window_ms").T
""")

md(r"""
## 3. Key observation: the clearing time is almost everything
* With clearing ≤ 200 ms, **no** training event is unstable.
* Lines with **POTT** teleprotection almost always clear in 50–100 ms (≈84 %). With **DIST** only ≈31 % clear fast (zone 1, 50–150 ms). The rest clear uniformly between 200 and 700 ms.
* So at early moments the main uncertainty is *how long the fault will last*.
""")

code(r"""
pl = system_tables["protection_log"].assign(effective_from=lambda d: pd.to_datetime(d.effective_from, utc=True))
def logged_scheme(r):
    s = pl[(pl.line == r.faulted_line) & (pl.effective_from <= r.time_utc)]
    return s.iloc[-1].scheme
ev = evtr.assign(scheme=evtr.apply(logged_scheme, axis=1), tc_ms=(evtr.t_clear_s * 1000).round())
display(ev.groupby(["scheme", pd.cut(ev.tc_ms, [0, 100, 150, 200, 250, 300, 400, 500, 700])]).unstable.agg(["mean", "size"]).unstack(0).round(3))
fig, ax = plt.subplots(figsize=(9, 3))
for s in ["DIST", "POTT"]:
    ax.hist(ev.tc_ms[ev.scheme == s], bins=np.arange(40, 710, 10), alpha=.6, label=s, density=True)
ax.set_xlabel("clearing time (ms)"); ax.legend(); ax.set_title("Training clearing-time distribution by logged protection scheme");
""")

md(r"""
## 4. Detecting the clearing from the PMUs
When the breaker opens, the voltage at all three PMUs jumps up. We take the first jump > 0.08 pu, channel by channel so that dropped frames do not matter. On training data this finds the exact frame for **99.97 %** of events. For each test event cut at $t$ we therefore know either the exact clearing time, or that $t_c > t$.
""")

code(r"""
from preprocess import fix_pmu, fix_scada
Xtr_f = fix_pmu(Xtr, evtr)
true = np.ceil(evtr.t_clear_s.values * 100 - 1e-6).astype(int) + T0
ck = detect_clear(Xtr_f)
print("exact clearing frame detected:", (ck == true).mean())
""")

md(r"""
## 5. The test period (Oct–Dec) differs from training: changes we found
The description warns that *"Not every change appears in the logs"*. Using only the test inputs (allowed by the rules; nothing is labelled by hand) we found the following.

### 5a. The *effective* protection scheme (the log is wrong)
Events cut at ≥ 100 ms show whether the fault cleared fast, and the share of fast clearings per line and period reveals the scheme that is really active. A **two-state HMM** (POTT/DIST) per line, with fast-clearing probabilities 0.83/0.16, gives each event a probability `p_pott`. This includes events cut at 0 and 50 ms, which cannot observe their own clearing. Results:
* L6-9 returns to POTT on **18 Nov** (the log says 10 Dec).
* L7-8 returns to POTT on **20 Dec** (the log says 5 Dec).
""")

code(r"""
from build import load_feats
TR, TE = load_feats()
ck_te = detect_clear(fix_pmu(Xte, evte))
A = pd.concat([evtr.assign(window_ms=1000, tcd=(detect_clear(Xtr_f) - T0) * 10),
               evte.assign(tcd=np.where(ck_te > 0, (ck_te - T0) * 10, 9999))], ignore_index=True)
A = A[A.window_ms >= 100]
A["fast"] = (A.tcd <= 100).astype(float)
A["period"] = A.time_utc.dt.month.astype(str).str.zfill(2) + np.where(A.time_utc.dt.day <= 10, "a", np.where(A.time_utc.dt.day <= 20, "b", "c"))
tab = A.pivot_table(index="period", columns="faulted_line", values="fast", aggfunc="mean").round(2)
display(tab.tail(12))
fig, ax = plt.subplots(figsize=(10, 3))
TEp = TE.assign(t=pd.to_datetime(TE.time_utc), ln=np.array(["L4-5","L4-6","L5-7","L6-9","L7-8","L8-9","L5-6"])[TE.line])
for ln in ["L4-5", "L6-9", "L7-8"]:
    d = TEp[TEp.ln == ln].sort_values("t"); ax.plot(d.t, d.p_pott, label=ln)
ax.set_ylabel("P(POTT) from HMM"); ax.legend(); ax.set_title("Effective protection scheme inferred from observed clearing times (test)");
""")

md(r"""
### 5b. `alarms_in_hour` is a leak: informative in training, useless in test
In training it follows almost exactly Poisson(1.3) for stable and Poisson(2.3) for unstable events (the event raises its own alarms). In test, the events that the model sees as clearly unstable at late moments (≥ 250 ms, where AUC > 0.98) have **no** more alarms than the stable ones. So the column is **dropped**; in the first model it was worth about 10 points of fake CV at moment 0.
""")

code(r"""
display(evtr.groupby("unstable").alarms_in_hour.agg(["mean", "size"]).rename(index={0: "train stable", 1: "train unstable"}))
pr = pd.read_csv(os.path.join(CACHE, "test_pred_01_integrated_physics.csv"))
late = pr.w >= 250
print("test, confidently unstable (p>0.9):", round(evte.alarms_in_hour[late & (pr.p > 0.9)].mean(), 2),
      "| confidently stable (p<0.01):", round(evte.alarms_in_hour[late & (pr.p < 0.01)].mean(), 2))
""")

md(r"""
### 5c. SCADA
* **P_L4-5** changes sign from 1 Dec (meter replaced, `equipment_log`), while the PMU stays positive.
* **P_G2** is **frozen at 0.8517** from 5 to 29 Nov (G2 RTU firmware). It is rebuilt from the bus-7 balance: $P_{G2} \approx 1.022\,(P_{L7\text{-}8} - P_{L5\text{-}7})$.
""")

code(r"""
d = pd.concat([evtr.assign(P45_scada=sctr["P_L4-5"], PG2=sctr.P_G2, bal=sctr["P_L7-8"] - sctr["P_L5-7"]),
               evte.assign(P45_scada=scte["P_L4-5"], PG2=scte.P_G2, bal=scte["P_L7-8"] - scte["P_L5-7"])])
d["P45_pmu"] = np.r_[np.nanmedian(Xtr[:, :21, 3], 1), np.nanmedian(Xte[:, :21, 3], 1)]
d["month"] = d.time_utc.dt.month
display(d.groupby("month")[["P45_scada", "P45_pmu"]].median().round(3).T)
fig, ax = plt.subplots(figsize=(10, 3))
m = d.time_utc >= "2026-10-15"
ax.plot(d.time_utc[m], d.PG2[m], ".", ms=2, label="SCADA P_G2"); ax.plot(d.time_utc[m], 1.022 * d.bal[m], ".", ms=2, alpha=.4, label="from bus-7 balance")
ax.legend(); ax.set_title("G2 RTU problem: P_G2 frozen");
""")

md(r"""
### 5d. PMUs
* **PMU4 arrives 4 frames (40 ms) late** between 1 and 14 Dec (firmware/GPS; fixed with the GPS receiver on 15 Dec), so it is shifted back.
* **PMU9** loses bursts of 1–9 frames right after fault inception in test (2 % → 9 % of frames lost). PMU7 is fully missing for 13 % of October; PMU9 for 63 % of November.
* Training data has none of this, so we use **data augmentation**: in the training copies we drop whole PMUs and PMU9 bursts at rates similar to the test set.
""")

code(r"""
def onset(X, j):
    V = X[:, :, j]; pre = np.nanmedian(V[:, :20], 1)
    drop = V < pre[:, None] - 0.05; drop[:, :15] = False
    return np.where(drop.any(1), drop.argmax(1), -1)
lag = np.where((onset(Xte, 0) > 0) & (onset(Xte, 5) > 0), onset(Xte, 0) - onset(Xte, 5), np.nan)
dd = pd.DataFrame({"day": evte.time_utc.dt.strftime("%m-%d"), "lag": lag}).dropna()
display(dd[(dd.day >= "11-28") & (dd.day <= "12-17")].groupby("day").lag.median().to_frame("PMU4 - PMU7 onset lag (frames)").T)
""")

md(r"""
### 5e. Auto-reclose
From 1 Nov, L5-7 and L6-9 reclose after ≈300 ms; on a permanent fault (≈30 %) they trip again ≈80 ms later. In test this shows up as a **second voltage dip** ≈300 ms after clearing. It also appears (unlogged) on L4-6 from mid-December. Training data has **no reclosing at all**, so physics is essential here: we simulate *fault → trip → reclose onto the fault → trip* and mix the two outcomes 70 % / 30 %. When the second fault is already visible (or the reclose has already happened without it), we use that scenario only.
""")

code(r"""
from predict import reclose_status
w = evte.window_ms.values
st_rec = reclose_status(fix_pmu(Xte, evte), w, ck_te)
r = pd.DataFrame({"line": evte.faulted_line, "nov+": evte.time_utc >= "2026-11-01", "status": st_rec})
r = r[r.status > 0]
display(r.assign(refault=r.status == 1).groupby(["line", "nov+"]).refault.agg(["mean", "size"]).round(2))
""")

md(r"""
### 5f. Units online
* `unit_commitment` has no data from 1 to 13 Dec, so it is imputed with a classifier on SCADA/load (expected number of units).
* 9–30 Oct: G2 unit 6 is on *hot standby* (not synchronised) but the commitment table counts it, so G2 is capped at 5 units.
* From 3 Dec, G1 has at most 2 units.

### 5g. G3: new rotors with **less inertia** (not logged)
With the physics simulator (section 7) we compare the PMU angle drift measured during the first 100 ms of the fault with the simulated drift. The bus-9/bus-4 ratio is ≈ 0.96 throughout training and October. From **26 Nov** (end of the G3 refurbishment) the measured drift is 20–40 % larger: G3 accelerates faster, so its effective inertia is ≈ **0.68×** nominal. This makes the system less stable in December. It is applied both in the simulator and in the `H_G3` features.
(Full diagnostic: `src/diagnostics/phys_inertia.py`, `src/diagnostics/phys_h3.py`.)
""")

md(r"""
## 6. The model
**Features** for each event cut at moment $t$ (in training we build all 11 cut versions of every event, cut exactly like the test set):
* pre-fault: corrected SCADA; pre-fault PMU (voltages, flows, angle differences); hourly load/wind/solar/interchange; units online → inertias $H$ and "acceleration potential" $P_G/H$; L5-7 series capacitor; `p_pott` from the HMM;
* fault severity (if $t \ge 10$ ms): voltage dip at each PMU, flow changes;
* dynamics up to $t$: relative bus angles and their slopes, frequencies, cleared yes/no, observed $t_c$, post-clearing voltages;
* physics (section 7): simulated CCT and the **margin** $t_c - \text{CCT}$.

**Model** $g(x_t, t_c) = P(\text{unstable} \mid x_t, t_c)$: `HistGradientBoostingClassifier` with a **monotone increasing constraint** on $t_c$ and on the margins (a longer fault never makes the system more stable). It is trained with the true $t_c$.

**Prediction**:
* if the fault has already cleared: $p = g(x_t, t_c^{obs})$;
* otherwise: $p = \sum_{\tau > t} g(x_t, \tau)\, P(t_c=\tau \mid t_c>t,\ \text{scheme})$, with the POTT/DIST mixture weighted by `p_pott`;
* auto-reclose: mixture of the scenarios with and without the second fault;
* **calibration** per moment (logistic regression on the logit, fitted on out-of-fold predictions);
* the decision rule from section 2.

Going from a "direct classifier" to the "clearing-time integrated model" raised CV from 49 to 62.5: the model learns the physical relation (the CCT) from the whole training set instead of learning the clearing-time mixture separately for every moment.
""")

md(r"""
## 7. Physics simulator (classical machine model, `src/physics.py`)
1. **WLS state estimation** (Gauss-Newton) from SCADA voltages and flows plus PMUs, with zero injection at buses 4, 7, 9 → complex voltages at all 9 buses (residuals ≈ 0).
2. Constant-impedance loads (as `grid_model.json` states; wind and solar as negative load), EMF behind $X'_d$.
3. **Fault location**: grid search over the position $\alpha$ along the line and the resistance $R_f\in[0,0.04]$ that reproduce the PMU fault-on voltages. Finding: the organiser's simulator uses the **full-plant** $X'_d$ (not scaled by units online), which drops the fit error from 0.036 to 0.006 pu, while the **inertia does scale** with units online.
4. Kron reduction to the internal nodes and the swing equation (RK2, 5 ms, damping $D=5$); unstable when two angles separate by > 360°. The **CCT** is found by bisection.
5. Scenarios: estimated fault; a prior grid of $(\alpha, R_f)$ for moment 0 (before the fault is visible); reclose onto a permanent fault; L5-6 in service from December.

Physics alone (the sign of $t_c - \text{CCT}$) classifies ≈95 % of training events correctly (AUC ≈ 0.986). It is the piece that lets us **extrapolate** to what training never saw (L5-6, auto-reclose, G3 inertia).
""")

code(r"""
from model3 import load_phys
from sklearn.metrics import roc_auc_score
Ptr, Pte = load_phys()
ok = ~np.isnan(Ptr["cct_est"])
margin = evtr.t_clear_s.values - Ptr["cct_est"]
print("physics only: AUC = %.4f, accuracy = %.3f" % (roc_auc_score(evtr.unstable[ok], margin[ok]), ((margin[ok] > 0) == evtr.unstable.values[ok]).mean()))
fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(Ptr["cct_est"][ok] * 1000, evtr.t_clear_s[ok] * 1000, c=evtr.unstable[ok], s=4, cmap="coolwarm")
ax.plot([0, 1200], [0, 1200], "k--", lw=.8); ax.set_xlim(0, 1250); ax.set_ylim(0, 720)
ax.set_xlabel("simulated CCT (ms)"); ax.set_ylabel("actual clearing time (ms)"); ax.set_title("red = unstable; above the diagonal => predicted unstable");
""")

md(r"""
## 8. Validation: leave one month out
The test set is the future, so each fold holds out one whole month (9 folds). All figures are *out-of-fold*, and the calibration is also fitted without the evaluated month.
""")

code(r"""
from model import report, decide
from model3 import prep_train, cal_cv
from ensemble import blend, cal_cv_mode
TRp, _ = prep_train()
OOF = {name: np.load(os.path.join(CACHE, f"oof_{name}.npy")) for name in ["int", "phys_noline", "phys_noline_small"]}
report(TRp, cal_cv(TRp, OOF["int"]), label="02 integrated, no physics      ")
report(TRp, cal_cv(TRp, OOF["phys_noline"]), label="01 integrated + physics        ")
report(TRp, cal_cv_mode(TRp, blend([OOF["phys_noline"], OOF["int"]]), "window"), label="03 ensemble 01+02              ")
report(TRp, cal_cv_mode(TRp, blend(list(OOF.values())), "window"), label="04 ensemble 01+02+small trees  ");
""")

code(r"""
oof = cal_cv_mode(TRp, blend([OOF[k] for k in ["int", "phys_noline", "phys_noline_small"]]), "window")
dec = decide(oof, TRp.w.values)
rows = []
for t in WINDOWS:
    m = TRp.w.values == t; d = dec[m]; y = TRp.y.values[m]
    rows.append((t, (d == "unstable").sum(), ((d == "unstable") & (y == 0)).sum(), (d == "stable").sum(), ((d == "stable") & (y == 1)).sum(), (d == "wait").sum()))
pd.DataFrame(rows, columns=["window", "unstable calls", "wrong", "stable calls", "wrong", "wait"]).set_index("window").T
""")

md(r"""
### 8b. A structured model of the critical clearing time (submission 06)
The label only tells us whether the fault lasted longer than the event's critical clearing time: $y=1 \Leftrightarrow \text{CCT} < t_c$. The CCT itself is never observed; it is *interval-censored*, as in survival analysis. If $\log\text{CCT}$ is the event's predictable part plus logistic noise, then

$$P(\text{unstable}\mid x, t_c) = \sigma\big(a_w \log t_c + b_w + F(x)\big)$$

with one slope $a_w$ and offset $b_w$ per window. A small slope means a wide CCT uncertainty, as at 0 ms, where nothing of the fault is seen yet. $F(x)$ is a linear term in the log simulated CCTs plus boosted trees, and **the trees never see $t_c$**. The model is therefore monotone and smooth in $t_c$ by construction, a different inductive bias from the HGB members, where $t_c$ enters every tree. sklearn's boosting has no offset term, so `src/cctboost.py` contains a small histogram Newton booster (leaf value $-G/(H+\lambda)$, as in XGBoost).

On its own it scores like the best single model. It is better than the ensemble on events **already cleared** (known $t_c$, where the smooth form shares information across clearing times) and worse on events not yet cleared. So it joins the ensemble **only for cleared events**, a rule fixed before scoring it. The 0 ms window is untouched (no event is cleared there) and keeps the distilled model of 05.
""")

code(r"""
from sklearn.metrics import log_loss
OOF["cct"] = np.load(os.path.join(CACHE, "oof_cct.npy"))
cl = TRp.cleared.values > 0
b3 = blend([OOF[k] for k in ["int", "phys_noline", "phys_noline_small"]])
p04 = cal_cv_mode(TRp, b3, "window")
pcct = cal_cv_mode(TRp, OOF["cct"], "window")
report(TRp, pcct, label="structured CCT model alone     ")
report(TRp, cal_cv_mode(TRp, np.where(cl, blend([b3, OOF["cct"]], [0.75, 0.25]), b3), "window"), label="04 + CCT model, cleared only (0 ms not distilled)")
rows = []
for t in [250, 300, 400, 500]:
    for c, lab in [(True, "cleared"), (False, "not cleared")]:
        m = (TRp.w.values == t) & (cl == c)
        rows.append((t, lab, m.sum(), log_loss(TRp.y.values[m], np.clip(p04[m], 1e-6, 1 - 1e-6)), log_loss(TRp.y.values[m], np.clip(pcct[m], 1e-6, 1 - 1e-6))))
pd.DataFrame(rows, columns=["window", "events", "n", "log loss ensemble 04", "log loss CCT model"]).round(4)
""")

md(r"""
With the 0 ms decisions of 05 kept, the CV goes from 65.53 to **65.74 (+0.21), better in 9 of 9 months**. The gain sits in the late windows (300–500 ms: 81→83, 86→88, 87→89 % of max). Using the model for all events would give 65.85 on average, but only 7 of 9 months improve and the 50 ms window gets worse, so we keep the rule fixed in advance. These comparisons are reproduced by `src/diagnostics/eval_members.py`.
""")

md(r"""
## 9. Submissions
`REBUILD = True` reproduces everything from scratch. Otherwise we load the files already written by `src/run_all.py`. Files are numbered in upload order. `submissions/discarded/` holds files that must not be uploaded.
""")

code(r"""
if REBUILD:
    import subprocess
    subprocess.run([sys.executable, os.path.join(ROOT, "src", "run_all.py")], check=True)
log = pd.DataFrame([
    ("01_integrated_physics.csv", "integrated model + physics", 64.0, 68.13),
    ("02_integrated_no_physics.csv", "integrated model, no physics", 63.1, 68.64),
    ("03_ensemble_phys_nophys.csv", "logit average of 01 + 02", 65.0, 71.88),
    ("04_ensemble_3models.csv", "03 + physics model with smaller trees", 65.1, 70.98),
    ("05_ensemble_distilled_0ms.csv", "04 + distilled model for the 0 ms window", 65.5, 70.24),
    ("06_ensemble_cct_cleared.csv", "05 + structured CCT model for cleared events", 65.7, 70.31),
], columns=["file", "model", "CV", "public LB"])
display(log)
submission = pd.read_csv(os.path.join(SUBMISSIONS, "06_ensemble_cct_cleared.csv"))
assert len(submission) == 12100 and submission.decision.isin(["stable", "unstable", "wait"]).all()
assert (submission.event_id == evte.event_id).all()
display(pd.crosstab(evte.window_ms, submission.decision))
""")

md(r"""
## 10. Where the points are lost
100 means calling every event correctly at its moment. That is impossible: at 0–50 ms the protection has not acted yet, and **whether it will clear fast or slow is random**. No feature predicts it (AUC ≈ 0.5 for both schemes), and it does not cluster in time either. To see what is achievable we compare, window by window (as % of the points a perfect forecaster would get in that window):
* **current**: our ensemble, out of fold;
* **ceiling**: what an optimal forecaster would get if it knew each event's exact critical clearing time but not the future clearing time;
* **oracle**: the future clearing time is known too (not achievable; only a reference).

(`src/headroom.py`; the "true" CCT is where $g(x_{50\,ms}, t_c)$ crosses 0.5, which reproduces 97 % of the labels.)
""")

code(r"""
path = os.path.join(CACHE, "headroom.csv")
if not os.path.exists(path):
    import headroom; headroom.compute()
H = pd.read_csv(path, index_col=0)
display(H)
weight = np.array([1 - t / 600 for t in WINDOWS]); weight = weight / weight.sum()
gap = (H.loc["ceiling: CCT known", [str(t) for t in WINDOWS]].values - H.loc["current (ensemble 04)", [str(t) for t in WINDOWS]].values) * weight
fig, ax = plt.subplots(figsize=(9, 3))
ax.bar([str(t) for t in WINDOWS], gap); ax.set_xlabel("window (ms)"); ax.set_ylabel("CV points")
ax.set_title("CV points between us and the ceiling, per window (total %.1f)" % gap.sum());
""")

md(r"""
**Reading.**
* About **7 of the ~9 points** to the ceiling sit at **0 ms**. At that moment there is not a single frame of the fault, only the pre-fault state, the line and the scheme, so the fault's position and resistance are unknown. Most of that gap is therefore *not* reachable. The ceiling assumes the CCT is known, and at 0 ms it cannot be.
* From 50 ms on, the gap is 2–9 % per window, about **2.4 points** in total. Here the fault is visible, and the gap is the error of our CCT estimate. Better physics and better learning can attack it.
* At 400–500 ms a correct call is worth only 0.33–0.17 while a wrong one costs −2. Only near-certain calls pay, so these windows weigh little in the total.
""")

md(r"""
## 11. Can chasing the best validation score make us overfit?
**Yes, in three different ways.** We measure them below with the out-of-fold predictions.

1. **Overfitting the public leaderboard.** The public score uses 30 % of the test set: ≈330 events per moment, of which only ≈28 are unstable. A single unstable event moves the total by 0.2–0.7 points (from `wait` to right, or from right to wrong), so one or two events change the ranking between similar versions. If we upload many similar versions and keep the one with the best public score, we pick **luck** (the winner's curse). The private score (the other 70 %) will not repeat it.
2. **Overfitting the CV.** The CV is also a sample: 4,000 events, about 550 unstable, 9 months. Every choice taken because "CV went up 0.2" (a threshold, a weight, a hyper-parameter, which models enter the ensemble) adds a bit of selection bias. After many tries the CV becomes optimistic too.
3. **Distribution shift that no validation sees.** The CV covers January–September. The test (October–December) has auto-reclose, L5-6, lighter G3 rotors and broken sensors. For those, neither the CV nor the public score is a reliable judge. Physics and reasoning are.
""")

code(r"""
y, w, mon = TRp.y.values, TRp.w.values, TRp.month.values
d01 = decide(cal_cv(TRp, OOF["phys_noline"]), w)
d03 = decide(cal_cv_mode(TRp, blend([OOF["phys_noline"], OOF["int"]]), "window"), w)
d04 = decide(cal_cv_mode(TRp, blend(list(OOF.values())), "window"), w)
rng = np.random.default_rng(0)
idx = {(t, c): np.where((w == t) & (y == c))[0] for t in WINDOWS for c in (0, 1)}
S = []
for _ in range(2000):   # samples shaped like the public leaderboard: 330 events per moment, 28 unstable
    s = np.concatenate([np.r_[rng.choice(idx[(t, 0)], 302), rng.choice(idx[(t, 1)], 28)] for t in WINDOWS])
    S.append([score(y[s], d[s], w[s]) for d in (d01, d03, d04)])
S = np.array(S)
print("public-LB-like samples: SD of one submission's score  %.1f" % S[:, 1].std())
print("                        SD of the difference 03 - 04  %.1f   (they agree on 98.5 %% of decisions)" % (S[:, 1] - S[:, 2]).std())
print("                        SD of the difference 03 - 01  %.1f" % (S[:, 1] - S[:, 0]).std())
print("expected public 'gain' from pure luck when keeping the best of K equally good submissions:")
for K in [5, 20, 50]:
    print("   K = %2d  ->  +%.1f points" % (K, rng.normal(0, S[:, 1].std(), (5000, K)).max(1).mean()))
per_month = lambda d: np.array([score(y[mon == m], d[mon == m], w[mon == m]) for m in np.unique(mon)])
m01, m03, m04 = per_month(d01), per_month(d03), per_month(d04)
print("CV by month (03):", m03.round(1), " -> SD %.1f, standard error of the mean %.1f" % (m03.std(ddof=1), m03.std(ddof=1) / 3))
for a, b, name in [(m03, m01, "03 vs 01"), (m04, m03, "04 vs 03")]:
    dd = a - b
    print("%s: mean gain %+.2f, standard error %.2f, better in %d of 9 months" % (name, dd.mean(), dd.std(ddof=1) / 3, (dd > 0).sum()))
""")

md(r"""
**What the numbers say.**
* The public score of one submission has a noise of ≈2 points (≈±4 at 95 %), as the organisers warn. 03 and 04 differ by 0.9 on the public board (71.9 vs 71.0), while the noise of their *difference* is ≈0.8. That gap is **noise**, and the CV calls them a tie.
* 03 against 01/02 gained +3 to +4 public points, against a noise of ≈1.3 on that difference. Together with +1.0 in CV, this is a **real** improvement, and it is expected: averaging models reduces variance.
* Keeping the best of 20 equally good submissions would show ≈+4 points **from luck alone**.

**Our rules against overfitting**
1. The **CV decides**, the public score is only a sanity check. A drop of more than ≈5 points would point to a bug or a test-period problem we missed.
2. A change is accepted only if it has a **reason** (physics, statistics), improves the CV by clearly more than its noise (≳ 0.5 points, in most months), and is not a fragile knob. Example: a decision margin gave +0.35 CV at 0.1 but destroyed the 500 ms window at 0.3, so it was rejected.
3. **Few knobs, principled defaults**: equal-weight averages, a fixed calibration protocol fitted out of fold, the same hyper-parameters everywhere.
4. Test-period changes (reclose, L5-6, G3) are judged with **physics and data consistency**, not with the public score.
5. **Final choice (2 submissions)**: the best by CV, plus the most robust alternative (different modelling assumptions). Never "the best public score" just because it is the best public score.
""")

md(r"""
## 12. Plan of attack
Target set at the start: CV ≈ 66–67. We reached 65.7, and after E the remaining ideas no longer pass the CV (the ensemble is saturated and 0 ms is at its limit), so the work ends with G. The ceiling with a perfect CCT is ≈74, and its 0 ms part is mostly out of reach. The public score has been the CV + 4 to 7 points (the test events are easier, see the top of the notebook): 70.3 for 06. The private score (70 % of the test) should land in the same range, give or take the ±4 public noise.

| # | Action | Windows it attacks | Expected CV gain | Cost / risk | Status |
|---|---|---|---|---|---|
| A | **Distillation for 0 ms**: train the 0 ms model on the 50 ms model's probability (it already "knows" the fault severity) instead of the noisy 0/1 label | 0 | +0.40, better in 9 of 9 months (0 ms: 10.7 → 14 % of max) | low | **done** (`src/distill.py`, submission 05) |
| B | **Seed averaging in the CV** too (the final models already average 3 seeds), so the calibration matches the final models | all | +0 – 0.3 | low | **done, no gain**: one model alone goes from 63.97 to 64.51, but inside the ensemble it gives 65.38 (vs 65.53), worse in 6/9 months. The ensemble already averages away that variance (`src/diagnostics/eval_members.py`) |
| C | **More diverse ensemble members** (deeper trees) | all | +0.1 – 0.3 | low | **done, no gain**: the deep-tree member scores 64.12 alone, and the ensemble with all members 65.47 (vs 65.53). The ensemble is saturated (`src/diagnostics/eval_members.py`) |
| H | **Pseudo-labels** from confidently predicted test events (allowed: automatic, no human judgement) | all | ≈ 0 | medium | **assessed, not pursued**: 4,943 confident cleared test events, but only 13 unstable. They are easy fast-clearing cases that teach nothing about the stability boundary (`src/diagnostics/test_audit.py`) |
| I | **Structured CCT model** (censored-data view, section 8b) as a member of a different kind, used for cleared events | 150 – 500 | +0.21, better in 9 of 9 months | medium | **done** (`src/cctboost.py`, submission 06) (`src/diagnostics/eval_members.py`) |
| D | **Per-event dynamic calibration of the simulator**: fit inertia and mechanical power so the simulated fault-on angles match the PMU angles, then recompute the CCT | 100 – 500 | ≈ 0 in training | high | **tested and downgraded**: the simulated fault-on angle drift already matches the PMUs (correlation 0.94–0.95, ratio 0.98), and the mismatch adds no AUC (0.9734 → 0.9730). The CCT error comes from the post-clearing dynamics, so effort moves to E. Kept only for the G3 inertia in test |
| E | **Simulator fidelity**, checked by simulating every training event at its true clearing time | 0 – 500 | ≈ 0 | medium | **done, no gain**. (1) The label uses a 6 s horizon and our simulator 1.5 s, but every simulated instability is first-swing (99 % before 1.1 s), so nothing changes. (2) Damping D=10 ranks the CCT slightly better than D=5 (1-D log loss 0.091 vs 0.094; agreement with the labels 96.2 vs 95.1 %), but the physics model's CV does not improve (63.87 vs 63.97, better in 4/9 months): the trees already correct that bias. Damping proportional to inertia is worse. (3) A 50-point grid of fault positions and resistances, integrated over their documented uniform distributions, gives the same 0 ms AUC as the 6-point grid (0.705 vs 0.704) and no gain in the distilled model (−0.16): the 0 ms window is at its limit, since what separates it from 50 ms (AUC 0.72 vs 0.91) is the random fault position and resistance (`src/diagnostics/sim_fidelity.py`, `src/diagnostics/prior_0ms.py`) |
| F | **Test-period check**: ensemble vs physics-only probability by line and month in test, compared with the same ratio in training | test only | not measurable in CV | low | **done, no anomaly**: the ratios on the reclose lines (L5-7 1.03–1.18 vs 1.03 in training; L6-9 0.99–1.16 vs 0.98) and in December match training; the new line L5-6 (POTT, fast clearing) is near zero in both (`src/diagnostics/test_audit.py`) |
| G | **Freeze**, full rerun of `run_all.py`, choose the 2 finals with the rules of section 11 | – | – | – | **done**: the rerun from scratch reproduces the six uploaded files exactly (0 differing decisions in each). Finals: **06** (best CV) and **03** (best public score). Kaggle ranks the better of the two on the private board, so the second pick should hedge rather than duplicate: 05 differs from 06 in only 23 decisions, 03 in 448 (mostly the 0 ms window, where 03 has no distillation) |

**Submission policy:** use the daily quota only for versions that passed CV (so far A → 05 and I → 06), record each one in `README.md`, and never tune on the public score.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = os.path.join(HERE, "..", "notebooks", "solution_notebook.ipynb")
nbf.write(nb, out)
print("written", os.path.abspath(out))
