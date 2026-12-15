"""Reproduce the submissions from scratch (~30 min on 8 cores; verified 2026-11-10 to give the uploaded files exactly).

    python src/run_all.py

1. build.py        corrected data + features for every observation window       -> cache/feats.pkl
2. phys_feats.py   classical-model simulator: simulated critical clearing times  -> cache/phys.pkl
3. model2.py       leave-one-month-out CV of the integrated model (no physics)    -> cache/oof_int.npy
4. model3.py       leave-one-month-out CV of the integrated model + physics       -> cache/oof_phys*.npy
5. predict3.py     final physics model on all training data  -> submissions/01_integrated_physics.csv
6. predict.py      final no-physics model                     -> submissions/02_integrated_no_physics.csv
7. member.py       extra ensemble member (CV + test)          -> cache/oof_phys_noline_small.npy, test_pred_*.csv
8. ensemble.py     logit-average ensembles, recalibrated      -> submissions/03_*.csv, 04_*.csv
9. distill.py      distilled model for the 0 ms window        -> submissions/05_*.csv
10. cctboost.py    structured CCT model (CV + test)           -> cache/oof_cct.npy, test_pred_cct.csv
11. ensemble.py + distill.py: 05 with the CCT model for cleared events -> submissions/06_*.csv
"""
import subprocess, sys, os, time

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = [['build.py'], ['phys_feats.py'], ['model2.py'], ['model3.py'],
         ['predict3.py', 'phys_noline', '01_integrated_physics.csv'],
         ['-c', 'import predict; predict.main("02_integrated_no_physics.csv")'],
         ['member.py', 'phys_noline_small', 'cv'], ['member.py', 'phys_noline_small', 'test'],
         ['ensemble.py', '03_ensemble_phys_nophys.csv', 'phys_noline', 'int'],
         ['ensemble.py', '04_ensemble_3models.csv', 'phys_noline', 'int', 'phys_noline_small'],
         ['distill.py', '05_ensemble_distilled_0ms.csv', '04_ensemble_3models.csv', 'phys_noline', 'int', 'phys_noline_small'],
         ['cctboost.py', 'cv'], ['cctboost.py', 'test'],
         ['ensemble.py', 'descartadas/ensemble_cct_cleared_base.csv', 'phys_noline', 'int', 'phys_noline_small', '+cct'],
         ['distill.py', '06_ensemble_cct_cleared.csv', 'descartadas/ensemble_cct_cleared_base.csv',
          'phys_noline', 'int', 'phys_noline_small']]
for step in STEPS:
    t0 = time.time()
    print('>>', ' '.join(step), flush=True)
    subprocess.run([sys.executable] + step, cwd=HERE, check=True)
    print(f'   done in {time.time() - t0:.0f} s', flush=True)
