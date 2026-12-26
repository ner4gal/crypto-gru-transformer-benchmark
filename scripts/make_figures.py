import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
RES = 'results'; OUT = 'figures'
P = 'Proposed (GRU+Transformer, parallel)'
R = json.load(open('results/summary_numbers.json'))
C1, C2, C3, CG = '#1f5fa8', '#d9822b', '#7a4ba6', '#7f8c8d'

runs = pd.read_csv(f'{RES}/tables/BTC-USD_main_all_runs.csv')
t = runs[(runs.model == P) & (runs.part == 'test')].sort_values('MAPE')
seed = int(t.iloc[len(t) // 2]['seed'])
print('median seed', seed)
d = pd.read_csv(f'{RES}/predictions/BTC-USD_main_test_predicted_returns.csv', parse_dates=['date'])
wf = d.close_prev * np.exp(d[f'{P} | seed {seed}'])

# Figure 2: training curves
h = pd.read_csv(f'{RES}/predictions/BTC-USD_main_{P}_seed{seed}_history.csv')
zero_val = R['BTC-USD_val_mean']['Random walk']['MSE_std']
fig, ax = plt.subplots(figsize=(5.2, 3.9))
ax.plot(h.epoch, h.train_mse, color=C1, lw=1.6, label='Training MSE')
ax.plot(h.epoch, h.val_mse, color=C2, lw=1.6, label='Validation MSE')
ax.axhline(1.0, color=CG, ls=':', lw=1.1, label='Zero forecast, training (= 1)')
ax.axhline(zero_val, color=CG, ls='--', lw=1.1, label='Zero forecast, validation')
best = int(h.val_mse.idxmin())
ax.scatter([h.epoch[best]], [h.val_mse[best]], color=C2, zorder=5, s=22)
ax.annotate('weights kept\n(lowest validation MSE)', (h.epoch[best], h.val_mse[best]), xytext=(h.epoch[best] + 3, 0.47),
            fontsize=7.5, arrowprops=dict(arrowstyle='->', lw=0.8))
ax.set_xlabel('Epoch'); ax.set_ylabel('MSE on standardized returns'); ax.grid(alpha=0.3); ax.legend(fontsize=7.5, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
fig.tight_layout(); fig.savefig(f'{OUT}/figure2_training_curves.png', dpi=600); plt.close(fig)

# Figure 3: test MAPE by model, BTC and ETH
order = ['Random walk', 'ARIMA(5,1,0)', 'GARCH(1,1)', 'LSTM', 'GRU', 'BiLSTM', 'CNN-LSTM', 'Proposed']
key = {'Proposed': P, 'GARCH(1,1)': None}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
for ax, a, lab in zip(axs, ['BTC-USD', 'ETH-USD'], ['(a) BTC–USD', '(b) ETH–USD']):
    m, s = R[f'{a}_test_mean'], R[f'{a}_test_sd']
    vals, errs, cols = [], [], []
    for o in order:
        if o == 'GARCH(1,1)': vals.append(R[f'{a}_test_garch']['MAPE']); errs.append(0)
        else:
            k = key.get(o, o); vals.append(m[k]['MAPE']); e = s[k]['MAPE']; errs.append(e if e == e else 0)
        cols.append(C3 if o == 'Proposed' else (CG if o in ('Random walk', 'ARIMA(5,1,0)', 'GARCH(1,1)') else C1))
    x = np.arange(len(order))
    ax.bar(x, vals, yerr=errs, color=cols, capsize=2.5, width=0.7)
    ax.axhline(vals[0], color='k', ls='--', lw=0.9)
    lo = min(vals) - 0.03; hi = max(np.array(vals) + np.array(errs)) + 0.02
    ax.set_ylim(lo, hi); ax.set_xticks(x); ax.set_xticklabels(order, rotation=40, ha='right', fontsize=7.5)
    ax.set_ylabel('Test MAPE (%)'); ax.grid(axis='y', alpha=0.3)
    ax.text(0.02, 0.95, lab, transform=ax.transAxes, va='top', fontweight='bold')
fig.tight_layout(); fig.savefig(f'{OUT}/figure3_model_comparison.png', dpi=600); plt.close(fig)

# Figure 4: walk-forward predictions (BTC)
fig, ax = plt.subplots(figsize=(7.2, 2.9))
ax.plot(d.date, d.close_actual, color=C1, lw=1.0, label='Actual close')
ax.plot(d.date, wf, color=C2, lw=0.8, alpha=0.9, label='Walk-forward forecast (proposed model)')
ax.set_ylabel('BTC–USD price (USD)'); ax.grid(alpha=0.3); ax.legend(fontsize=8)
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10])); ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f'{v/1000:.0f}k'))
fig.autofmt_xdate(rotation=0, ha='center')
fig.tight_layout(); fig.savefig(f'{OUT}/figure4_walkforward_forecasts.png', dpi=600); plt.close(fig)

# Figure 5: residuals of proposed vs random walk
res = d.close_actual - wf; res_rw = d.close_actual - d.close_prev
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={'width_ratios': [1.6, 1]})
axs[0].plot(d.date, res, color=C1, lw=0.6); axs[0].axhline(0, color='k', lw=0.7)
axs[0].set_ylabel('Residual (USD)'); axs[0].grid(alpha=0.3)
axs[0].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7])); axs[0].xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
axs[0].text(0.01, 0.96, '(a)', transform=axs[0].transAxes, va='top', fontweight='bold')
bins = np.linspace(-10000, 10000, 61)
axs[1].hist(res_rw, bins=bins, color=CG, alpha=0.6, label='Random walk')
axs[1].hist(res, bins=bins, histtype='step', color=C1, lw=1.2, label='Proposed')
axs[1].set_xlabel('Residual (USD)'); axs[1].set_ylabel('Days'); axs[1].legend(fontsize=7.5); axs[1].grid(alpha=0.3)
axs[1].text(0.02, 0.96, '(b)', transform=axs[1].transAxes, va='top', fontweight='bold')
fig.tight_layout(); fig.savefig(f'{OUT}/figure5_residuals.png', dpi=600); plt.close(fig)

# Figure 6: walk-forward vs open-loop
P0 = d.close_prev.iloc[0]
ol = P0 * np.exp(np.cumsum(d[f'{P} | seed {seed}']))
fig, ax = plt.subplots(figsize=(7.2, 2.9))
ax.plot(d.date, d.close_actual, color=C1, lw=1.0, label='Actual close')
ax.plot(d.date, wf, color=C2, lw=0.7, label='Walk-forward (one step ahead)')
ax.plot(d.date, ol, color=C3, lw=1.1, label='Open-loop (1 to 698 steps from 3 Feb 2024)')
ax.axhline(P0, color=CG, ls='--', lw=0.9, label='Random walk, open-loop (flat)')
ax.set_ylabel('BTC–USD price (USD)'); ax.grid(alpha=0.3); ax.legend(fontsize=7.5, loc='upper left')
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10])); ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f'{v/1000:.0f}k'))
fig.tight_layout(); fig.savefig(f'{OUT}/figure6_walkforward_vs_openloop.png', dpi=600); plt.close(fig)
print('ok')
