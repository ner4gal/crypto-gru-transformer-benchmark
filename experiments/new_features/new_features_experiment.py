"""New-information experiment (Steps 3-5). VALIDATION SET ONLY: this script never computes a test metric.

  py new_features_experiment.py check    causality and sample checks for the new features
  py new_features_experiment.py repro    base feature set must reproduce results/ (proposed, seed 0, BTC)
  py new_features_experiment.py screen   Step 4: ridge and shallow boosting, 4 feature sets x 2 assets
  py new_features_experiment.py neural   Step 5: only for feature sets that pass the Step 4 gate

Every fitted model is appended to results/experiments_log.csv."""
import os, sys, csv, datetime
import numpy as np
import pandas as pd
import crypto_forecast as cf

ASSETS = ['BTC-USD', 'ETH-USD']
FEATURE_SETS = {'base': (), 'base+fg': ('fg',), 'base+cross': ('cross',), 'base+fg+cross': ('fg', 'cross')}
GATE_R2 = 0.005                       # Step 5 gate, fixed before any result was seen
LOG = 'results/experiments_log.csv'
LOG_COLS = ['timestamp', 'step', 'feature_set', 'model', 'config', 'seed', 'val_MAPE', 'val_RMSE',
            'val_R2oos_return', 'val_DirAcc', 'notes']


def log(step, feature_set, model, config, seed, m, notes):
    new = not os.path.exists(LOG)
    with open(LOG, 'a', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        if new: w.writerow(LOG_COLS)
        w.writerow([datetime.datetime.now().isoformat(timespec='seconds'), step, feature_set, model, config, seed,
                    m['MAPE'], m['RMSE'], m['R2_oos_return'], m['DirAcc'], notes])


def val_metrics(r_hat, data):
    V = data['val']
    m = cf.price_metrics(V['actual_price'], cf.walk_forward(r_hat, V))
    m.update(cf.return_metrics(V['r'], r_hat, data))
    return m


def check():
    """Change every raw input AFTER day t; features up to day t must not move."""
    real_series, real_fg = cf.load_series, cf.load_fear_greed
    rng = np.random.default_rng(0)
    for asset in ASSETS:
        ref = {k: cf.prepare(asset, extra=e) for k, e in FEATURE_SETS.items()}
        for k in FEATURE_SETS:
            for part in ['train', 'val', 'test']:
                assert (ref[k][part]['date'] == ref['base'][part]['date']).all(), 'sample dates differ'
            assert np.array_equal(ref[k]['val']['X'][:, :, :40], ref['base']['val']['X']), 'base columns changed'
        both = ('fg', 'cross')
        full = cf.make_features(cf.load_asset_with_macro(asset, both), extra=both)
        for cut in pd.to_datetime(['2020-03-12', '2021-06-30', '2022-12-31', '2023-08-15']):
            def shocked(s):
                s = s.copy(); late = s.index > cut
                s.loc[late] = s.loc[late].astype(float) * rng.uniform(0.5, 2.0, size=(late.sum(),) + s.shape[1:])
                return s
            def series_future_shocked(tk):
                return shocked(real_series(tk).astype(float))
            cf.load_series = series_future_shocked
            raw = pd.read_csv('data/fear_greed.csv', index_col='date', parse_dates=True)['value'].sort_index().astype(float)
            def fg_future_shocked():
                s = shocked(raw)
                return s.reindex(pd.date_range(s.index[0], s.index[-1])).ffill()
            cf.load_fear_greed = fg_future_shocked
            alt = cf.make_features(cf.load_asset_with_macro(asset, both), extra=both)
            cf.load_series, cf.load_fear_greed = real_series, real_fg
            a, b = full.loc[:cut], alt.loc[:cut]
            pd.testing.assert_frame_equal(a, b)
            assert not full.loc[cut:].iloc[1:].equals(alt.loc[cut:].iloc[1:]), 'the shock had no effect'
        print(asset, 'causality OK; same samples in all feature sets; the 40 base columns are unchanged')


def repro():
    old = pd.read_csv('results/tables/BTC-USD_main_all_runs.csv')
    old = old[(old.model == cf.PROPOSED) & (old.seed == 0) & (old.part == 'val')].iloc[0]
    _, df, _ = cf.run_neural('BTC-USD', [cf.PROPOSED], [0], tag='nfcheck_base', parts=('val',))
    r = df.iloc[0]; diff = r.MAPE - old.MAPE
    ok = abs(diff) <= 0.001
    log('3-repro', 'base', cf.PROPOSED, 'default CFG', 0, r,
        f'BTC-USD; reproduction check on {cf.DEVICE}; stored val MAPE {old.MAPE:.4f}; diff {diff:+.4f}; {"OK" if ok else "OUTSIDE +/-0.001"}')
    print(f'stored {old.MAPE:.4f} (epochs {old.epochs:.0f}, R2oos {old.R2_oos_return:+.4f}) | now {r.MAPE:.4f} '
          f'(epochs {r.epochs}, R2oos {r.R2_oos_return:+.4f}) | diff {diff:+.4f} | {"OK" if ok else "FAILED"}')


def flat(X):
    """Last-day features + 5-day and 20-day means of the window (already scaled by prepare)."""
    return np.concatenate([X[:, -1], X[:, -5:].mean(axis=1), X[:, -20:].mean(axis=1)], axis=1)


def screen():
    from sklearn.linear_model import RidgeCV
    from sklearn.ensemble import HistGradientBoostingRegressor
    rows = []
    for asset in ASSETS:
        for fs, extra in FEATURE_SETS.items():
            data = cf.prepare(asset, extra=extra)
            Xt, Xv, yt = flat(data['train']['X']), flat(data['val']['X']), data['train']['y']
            rw = val_metrics(np.zeros(len(data['val']['r'])), data)
            if fs == 'base':
                log('4-screen', 'none', 'Random walk', 'zero return', -1, rw, f'{asset}; benchmark')
                rows.append(dict(asset=asset, feature_set='-', model='Random walk', **rw))
            models = {
                'Ridge': (RidgeCV(alphas=np.logspace(-2, 5, 30)), 'RidgeCV alphas=logspace(-2,5,30), LOO on train'),
                'Boosting': (HistGradientBoostingRegressor(max_depth=2, learning_rate=0.02, max_iter=200,
                             early_stopping=False, random_state=0), 'HistGB depth=2 lr=0.02 iter=200'),
            }
            for name, (est, config) in models.items():
                est.fit(Xt, yt)
                r_hat, n_clip = cf.to_returns(est.predict(Xv), data)
                m = val_metrics(r_hat, data)
                passed = m['R2_oos_return'] > GATE_R2 and m['MAPE'] < rw['MAPE']
                note = f'{asset}; {Xt.shape[1]} inputs; clipped {n_clip}; gate {"PASS" if passed else "fail"}'
                if name == 'Ridge': note += f'; alpha={est.alpha_:.4g}'
                log('4-screen', fs, name, config, 0, m, note)
                rows.append(dict(asset=asset, feature_set=fs, model=name, gate=passed, rw_MAPE=rw['MAPE'],
                                 pred_sd=float(np.std(r_hat)), **m))
    t = pd.DataFrame(rows)
    t.to_csv('results/tables/newfeatures_step4_screen_val.csv', index=False)
    print(t[['asset', 'feature_set', 'model', 'R2_oos_return', 'MAPE', 'RMSE', 'DirAcc', 'pred_sd', 'gate']].to_string(index=False))


def neural():
    t = pd.read_csv('results/tables/newfeatures_step4_screen_val.csv')
    t = t[t.model != 'Random walk']
    todo = sorted({(r.asset, r.feature_set) for r in t.itertuples() if str(r.gate) == 'True'})
    if not todo:
        print('No feature set passed the Step 4 gate: neural training is not run.'); return
    dfs = []
    for asset, fs in todo:
        data, df, _ = cf.run_neural(asset, [cf.PROPOSED] + cf.DL_BASELINES, cf.CFG['seeds'], tag=f'nf_{fs}',
                                    parts=('val',), extra=FEATURE_SETS[fs])
        rw = val_metrics(np.zeros(len(data['val']['r'])), data)
        df['feature_set'] = fs; df['rw_MAPE'] = rw['MAPE']
        for r in df.to_dict('records'):
            log('5-neural', fs, r['model'], 'default CFG', r['seed'], r, f'{asset}; epochs {r["epochs"]}')
        dfs.append(df)
        pd.concat(dfs).to_csv('results/tables/newfeatures_step5_neural_val.csv', index=False)
    a = pd.concat(dfs)
    s = a.groupby(['asset', 'feature_set', 'model']).agg(
        MAPE=('MAPE', 'mean'), MAPE_sd=('MAPE', 'std'), RMSE=('RMSE', 'mean'), RMSE_sd=('RMSE', 'std'),
        R2oos=('R2_oos_return', 'mean'), R2oos_sd=('R2_oos_return', 'std'), DirAcc=('DirAcc', 'mean'),
        DirAcc_sd=('DirAcc', 'std'), rw_MAPE=('rw_MAPE', 'first')).reset_index()
    s['PASS'] = (s.model == cf.PROPOSED) & (s.MAPE < s.rw_MAPE) & (s.R2oos > 0)
    s.to_csv('results/tables/newfeatures_step5_summary_val.csv', index=False)
    print(s.to_string(index=False))


if __name__ == '__main__':
    {'check': check, 'repro': repro, 'screen': screen, 'neural': neural}[sys.argv[1]]()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)      # skips the torch/Python 3.15 crash at interpreter shutdown (all files are already closed)
