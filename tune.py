"""Validation-only hyperparameter search for the proposed model.
The test set is never read here. Usage: python tune.py <asset> <out.csv>"""
import os, sys, itertools, time
os.environ.setdefault('QUICK', '0')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch, torch.nn as nn
import crypto_forecast as cf

torch.set_num_threads(2)
asset, out = sys.argv[1], sys.argv[2]
SEEDS = [0, 1, 2]


class Tunable(nn.Module):
    def __init__(self, f, dropout):
        super().__init__()
        self.g = cf.GRUBranch(f, dropout=dropout)
        self.t = cf.TransformerBranch(f, dropout=dropout / 2)
        self.head = cf.FusionHead(192, dropout=dropout)
    def forward(self, x): return self.head(torch.cat([self.g(x), self.t(x)], 1))


grid = list(itertools.product([1e-3, 1e-4], [1e-4, 1e-2], [0.2, 0.5]))
data = cf.prepare(asset)
rows = []
done = set()
if os.path.exists(out):
    prev = pd.read_csv(out); rows = prev.to_dict('records')
    done = {(r['lr'], r['wd'], r['dropout'], r['seed']) for r in rows}
for lr, wd, dr in grid:
    for seed in SEEDS:
        if (lr, wd, dr, seed) in done: continue
        cf.CFG.update(lr=lr, weight_decay=wd)
        cf.MODELS['tunable'] = lambda f, dr=dr: Tunable(f, dr)
        t0 = time.time()
        model, hist, info = cf.train_model('tunable', data, seed)
        P = data['val']
        r_hat, n_clip = cf.to_returns(cf.predict_std(model, P['X']), data)
        m = cf.price_metrics(P['actual_price'], cf.walk_forward(r_hat, P))
        m.update(cf.return_metrics(P['r'], r_hat, data))
        rows.append(dict(lr=lr, wd=wd, dropout=dr, seed=seed, epochs=info['epochs'], best_epoch=int(hist.val_mse.idxmin()) + 1,
                         **m, minutes=(time.time() - t0) / 60))
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"lr={lr} wd={wd} dropout={dr} seed={seed}: val MAPE {m['MAPE']:.4f} MSE_std {m['MSE_std']:.4f} "
              f"(zero {m['MSE_std_zero']:.4f}) epochs {info['epochs']} [{(time.time()-t0)/60:.1f} min]", flush=True)
print('DONE')
