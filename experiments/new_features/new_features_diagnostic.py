"""Post-screen diagnostic, validation only; NOT part of the Step 5 gate.
Is ridge's small positive R2oos more than the constant training-mean return?
Usage: py new_features_diagnostic.py [smoke_run_all_runs.csv]   (optional: also logs the smoke-test run)"""
import os, sys
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
import crypto_forecast as cf
import new_features_experiment as nf

rows = []
for asset in nf.ASSETS:
    for fs, extra in nf.FEATURE_SETS.items():
        data = cf.prepare(asset, extra=extra)
        r = data['val']['r']; mu = data['train']['r'].mean()
        if fs == 'base':
            m = nf.val_metrics(np.full(len(r), mu), data)
            nf.log('4-diagnostic', 'none', 'Training-mean constant', 'mean of training returns', -1, m,
                   f'{asset}; diagnostic only, not used in the gate; mean={mu:.6f}')
            rows.append(dict(asset=asset, feature_set='-', model='Training-mean constant', R2oos=m['R2_oos_return'], MAPE=m['MAPE'], DirAcc=m['DirAcc']))
        # same fit as in the Step 4 screen (deterministic), only decomposed here
        est = RidgeCV(alphas=np.logspace(-2, 5, 30)).fit(nf.flat(data['train']['X']), data['train']['y'])
        rh, _ = cf.to_returns(est.predict(nf.flat(data['val']['X'])), data)
        rows.append(dict(asset=asset, feature_set=fs, model='Ridge', R2oos=nf.val_metrics(rh, data)['R2_oos_return'],
                         R2_vs_train_mean=1 - np.sum((r - rh) ** 2) / np.sum((r - mu) ** 2),
                         corr_pred_actual=np.corrcoef(rh, r)[0, 1], share_pred_positive=np.mean(rh > 0),
                         alpha=est.alpha_, alpha_at_grid_max=bool(np.isclose(est.alpha_, 1e5))))
t = pd.DataFrame(rows)
t.to_csv('results/tables/newfeatures_step4_diagnostic_val.csv', index=False)
print(t.to_string(index=False))

if len(sys.argv) > 1:
    s = pd.read_csv(sys.argv[1]); s = s[(s.part == 'val') & (s.seed >= 0)]
    for x in s.to_dict('records'):
        nf.log('1-smoke', 'base', x['model'], 'quick=True: 2 epochs', x['seed'], x,
               f"{x['asset']}; smoke test in a copy of the folder; code check only, not used for any decision")
    print('logged smoke-test validation rows:', len(s))
sys.stdout.flush(); os._exit(0)
