# Transient-stability prediction on the IEEE 9-bus system

Solution for the Kaggle competition *Machine Learning for Energy Systems: Transient-Stability* (DTU course 46765, Fall 2026).

After a short circuit, the grid operator must say, as early as possible, whether the system will stay **stable**, become **unstable** (a generator slips a pole), or **wait** for more data. A correct call at moment *t* earns `1 − t/600`, a wrong call costs `−2`, and stable/unstable events carry equal weight.

## Approach

1. **Clearing time is the key variable.** In the training data no fault cleared within 200 ms is unstable. We detect the clearing instant from the PMU voltage jump (99.97 % exact) and infer which protection scheme (POTT or distance) is *actually* active on each line with an HMM over the observed clearing times. The protection log is wrong for two lines.
2. **Clearing-time integrated model.** A gradient-boosting model `g(x_t, t_c) = P(unstable | features at moment t, clearing time)` is trained with a monotone constraint on `t_c`. While the fault is still on, the prediction integrates `g` over the clearing-time distribution of the active scheme.
3. **Physics simulator.** A classical-machine model of the 9-bus grid (WLS state estimation, fault location fitted to PMU voltages, Kron reduction, swing equation) computes each event's **critical clearing time**. On its own it gets AUC ≈ 0.986. It lets the model extrapolate to conditions absent from training: auto-reclose, the new line L5-6 and the lower inertia of the refurbished G3 units.
4. **Data corrections** for problems found in the test period: a leaky column (`alarms_in_hour`), a SCADA sign flip, a frozen SCADA value, a PMU time shift, PMU frame-loss bursts, gaps in the unit commitment and unlogged equipment changes.
5. **Decision rule.** Probabilities are recalibrated per moment. Each event then gets the action with the highest expected score under the class-balanced metric.
6. **Ensemble.** Logit average of models with and without physics. The 0 ms model is distilled from the 50 ms ensemble's probability. A structured model of the critical clearing time, `sigmoid(a_w log t_c + F(x))` with the CCT treated as interval-censored, joins the average for events whose fault is already cleared.

Validation: leave one month out (9 folds). CV score ≈ **65.7** for the best submission (0 = wait everywhere, 100 = perfect).

The full explanation, with figures, is in [`notebooks/solution_notebook.ipynb`](notebooks/solution_notebook.ipynb).

## Repository layout

```
├── data/                    competition data (not versioned): training_data/, test_data/, system_info/
├── docs/competition/        competition brief and slides (not versioned)
├── notebooks/
│   └── solution_notebook.ipynb   explained solution (includes the starter notebook)
├── src/
│   ├── run_all.py           reproduces every submission from scratch
│   ├── common.py            paths, loading, scoring rule
│   ├── preprocess.py        data corrections + PMU augmentation
│   ├── clear_det.py         clearing-time detection from PMU
│   ├── features.py          feature extraction, protection-scheme HMM
│   ├── build.py             feature tables for every moment
│   ├── physics.py           grid model, state estimation, swing-equation simulator
│   ├── phys_prep.py, phys_sim.py, phys_feats.py   simulated critical clearing times
│   ├── model.py, model2.py, model3.py, calib.py   models, CV and calibration
│   ├── predict.py, predict3.py                    final models -> submissions
│   ├── member.py, ensemble.py, distill.py         extra members, ensembles, distilled 0 ms model
│   ├── cctboost.py          structured CCT model (own histogram Newton booster)
│   ├── headroom.py          per-window score ceilings
│   ├── make_notebook.py     generates the solution notebook
│   └── diagnostics/         exploratory checks (simulator calibration, G3 inertia, ...)
├── submissions/
│   ├── NN_name.csv          submitted files, numbered in upload order
│   └── descartadas/         files that should not be submitted
├── cache/                   generated artefacts (not versioned)
└── course_content/          course material (not versioned)
```

## Reproduce

```bash
pip install -r requirements.txt
# put the competition files in data/ (training_data/, test_data/, system_info/)
python src/run_all.py          # ~30 min on 8 cores -> submissions/01_*.csv ... 06_*.csv (verified: identical to the uploaded files)
python src/make_notebook.py    # regenerate the explained notebook
```

## Submission log

| # | File | Model | CV | Public LB | Date |
|---|---|---|---|---|---|
| 01 | `01_integrated_physics.csv` | integrated model + physics features | 64.0 | 68.13 | 2026-11-09 |
| 02 | `02_integrated_no_physics.csv` | integrated model, no physics | 63.1 | 68.64 | 2026-11-09 |
| 03 | `03_ensemble_phys_nophys.csv` | logit average of 01 + 02, recalibrated | 65.0 | 71.88 | 2026-11-10 |
| 04 | `04_ensemble_3models.csv` | 03 + physics model with smaller trees (`member.py phys_noline_small`) | 65.1 | 70.98 | 2026-11-10 |
| 05 | `05_ensemble_distilled_0ms.csv` | 04 with a distilled model for the 0 ms window (`distill.py`), better in 9/9 months | 65.5 | 70.24 | 2026-11-10 |
| 06 | `06_ensemble_cct_cleared.csv` | 05 + structured CCT model (`cctboost.py`) for cleared events, better in 9/9 months; 23 test decisions differ from 05 | 65.7 | 70.31 | 2026-11-10 |
