# Diagnostics

Checks behind the modelling decisions. They are not needed to reproduce the submissions. Run them from the
repository root after `python src/run_all.py`, which fills `cache/`; for example `python src/diagnostics/test_audit.py`.

| Script | Question | Outcome |
|---|---|---|
| `phys_val.py` | First validation of the simulator (undamped) on the training events | Fault-fit error, agreement with the labels at the true clearing time and AUC of t_c − CCT, overall and per line |
| `phys_var.py` | Is a plant's X'd the full-plant value or scaled by the units online? | Full-plant value |
| `phys_var2.py` | Is the inertia scaled by the units online? | Yes |
| `phys_var3.py` | Which damping D? | D = 5 pu |
| `phys_speed.py` | Time step, horizon and bisection steps of the simulator | dt = 5 ms, 1.5 s horizon, 7 bisection steps chosen |
| `phys_inertia.py`, `phys_h3.py`, `phys_h3b.py` | Did G3's inertia change after the refurbishment? | Yes, ≈ 0.68 × from 26 November |
| `diag_g.py` | How well does g(x, t_c) separate the outcomes once t_c is known? | Used for the per-window ceilings |
| `eval_members.py` | Which ensemble members help? (plan steps B, C, I) | Seed averaging and deeper trees: no; structured CCT model for cleared events: +0.21, better in 9/9 months |
| `sim_fidelity.py` | Would a more faithful simulator help? (step E) | 6 s horizon: no change; D = 10 ranks the CCT slightly better but the model's CV does not improve |
| `prior_0ms.py` | Can physics predict the 0 ms window better? (step E) | Same AUC as the features already used; no gain |
| `test_audit.py` | Do the test-period predictions behave like training? Are pseudo-labels worth it? (steps F, H) | No anomaly; only 13 confident unstable test events, so no pseudo-labels |

`eval_members.py` needs three extra out-of-fold files for steps B and C:
`python src/member.py phys_noline_s3 cv`, `python src/member.py int_s3 cv` and `python src/member.py phys_noline_deep cv`.
