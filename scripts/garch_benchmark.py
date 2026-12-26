"""GARCH(1,1) benchmark and its Diebold-Mariano tests against the proposed model.

The main run (crypto_forecast.py) adds GARCH automatically when the `arch` package is
installed. This script adds it afterwards to a finished run that was made without `arch`,
using the saved predictions in results/predictions. Run it from the repository root:

    python scripts/garch_benchmark.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np, pandas as pd
import crypto_forecast as cf

PROP = cf.PROPOSED
rows, dms = [], []
for asset in cf.CFG['assets']:
    data = cf.prepare(asset)
    for part in ['val', 'test']:
        P = data[part]
        r_hat = cf.benchmark_returns(data, part)['GARCH(1,1), constant mean']
        p_hat = cf.walk_forward(r_hat, P)
        row = dict(asset=asset, part=part, model='GARCH(1,1), constant mean')
        row.update(cf.price_metrics(P['actual_price'], p_hat)); row.update(cf.return_metrics(P['r'], r_hat, data))
        rows.append(row)
        if part == 'test':
            pred = pd.read_csv(f"{cf.CFG['out_dir']}/predictions/{asset}_main_test_predicted_returns.csv")
            e_g = P['actual_price'] - p_hat
            for seed in cf.CFG['seeds']:
                e_p = P['actual_price'] - cf.walk_forward(pred[f'{PROP} | seed {seed}'].values, P)
                dm, p = cf.dm_test(e_g, e_p)
                dms.append(dict(asset=asset, baseline='GARCH(1,1), constant mean', seed=seed, DM=dm, p=p))
pd.DataFrame(rows).to_csv(f"{cf.CFG['out_dir']}/tables/garch_metrics.csv", index=False)
pd.DataFrame(dms).to_csv(f"{cf.CFG['out_dir']}/tables/garch_dm_tests_per_seed.csv", index=False)
print(pd.DataFrame(rows)[['asset', 'part', 'RMSE', 'MAPE', 'MSE_std']].round(4).to_string(index=False))
print(pd.DataFrame(dms).round(4).to_string(index=False))
