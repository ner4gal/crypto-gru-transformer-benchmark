# %% [markdown]
# # Parallel GRU–Transformer forecasting of cryptocurrency returns (revised pipeline)
#
# This notebook reproduces every experiment in the revised manuscript (JDSIS #12817).
# Compared with the earlier notebook it fixes several problems:
#
# 1. **Target alignment.** Each 60-day window ending on day *t* is now paired with the
#    return of the *next* day, r(t+1) = log(C(t+1)/C(t)). The earlier code paired the window
#    with a return from inside the window, which was also one of the input features.
# 2. **No look-ahead in preprocessing.** Scalers (and the optional correlation filter) are
#    fitted on the training period only.
# 3. **Bitcoin calendar.** Bitcoin trades every day. Equity and FX series are aligned to the
#    Bitcoin calendar and filled *forward* only, so weekends are no longer dropped.
# 4. **Early stopping** keeps a real copy of the best weights and always restores them.
# 5. **Fixed dates** instead of `period='5y'`, so results do not change with the run date.
#
# It also adds what the reviewers asked for: random-walk, ARIMA and GARCH benchmarks,
# Diebold–Mariano tests with the Harvey–Leybourne–Newbold correction against every model,
# five seeds for every neural model, ablations selected on the validation set, ETH–USD
# baselines, return-level MSE against a zero forecast, clipping counts, timing, and a
# record of software versions and hardware.

# %% Imports and configuration
import os, sys, json, time, math, random, copy, platform, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import RobustScaler, StandardScaler
from scipy import stats
import matplotlib
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

CFG = dict(
    assets=['BTC-USD', 'ETH-USD'],
    macro={'spy': 'SPY', 'qqq': 'QQQ', 'vix': '^VIX', 'dxy': 'DX-Y.NYB'},
    download_start='2019-01-01',      # extra year only for indicator warm-up (200-day SMA)
    first_target='2020-01-01',        # first day whose return is used as a target
    download_end='2026-01-01',        # yfinance end date is exclusive -> data to 2025-12-31
    train_end='2022-12-31',           # targets up to this date: training
    val_end='2024-02-02',             # targets up to this date: validation; later: test
    seq_len=60,
    batch_size=64,
    max_epochs=100,
    lr=1e-3,
    weight_decay=1e-4,
    lr_factor=0.5, lr_patience=10,
    es_patience=20,
    grad_clip=1.0,
    clip_return=0.15,                 # +/-15% daily clip on predicted log-returns
    seeds=[0, 1, 2, 3, 4],
    corr_filter=None,                 # e.g. 0.95 to drop highly correlated features (fitted on train)
    data_dir='data', out_dir='results',
    quick=False,                      # True: 2 epochs, 1 seed (smoke test only)
)
if os.environ.get('QUICK') == '1':
    CFG.update(quick=True)
if CFG['quick']:
    CFG.update(max_epochs=int(os.environ.get('QUICK_EPOCHS', 2)), seeds=[0])

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.makedirs(CFG['data_dir'], exist_ok=True)
for sub in ['', '/predictions', '/figures', '/tables']:
    os.makedirs(CFG['out_dir'] + sub, exist_ok=True)
print('Device:', DEVICE)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# %% Data loading (cached CSV files, so the exact data can be shared and re-used)
def _download(ticker):
    import yfinance as yf
    d = yf.download(ticker, start=CFG['download_start'], end=CFG['download_end'],
                    progress=False, auto_adjust=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d.columns = [c.lower().replace(' ', '_') for c in d.columns]
    d.index = pd.to_datetime(d.index).tz_localize(None)
    return d


def load_series(ticker):
    """Load one ticker from data/<ticker>.csv, downloading it once if missing."""
    path = os.path.join(CFG['data_dir'], ticker.replace('^', '') + '.csv')
    if not os.path.exists(path):
        print('Downloading', ticker)
        _download(ticker).to_csv(path)
    d = pd.read_csv(path, index_col=0, parse_dates=True)
    d.columns = [c.lower().replace(' ', '_') for c in d.columns]
    return d.sort_index()


def load_fear_greed():
    """Crypto Fear & Greed Index on a complete daily calendar, forward-filled only.
    The value dated d is published at about 00:00 UTC on day d, so it is known well
    before the close of day d."""
    fg = pd.read_csv(os.path.join(CFG['data_dir'], 'fear_greed.csv'), index_col='date', parse_dates=True)['value']
    fg = fg.sort_index().astype(float)
    return fg.reindex(pd.date_range(fg.index[0], fg.index[-1])).ffill()


CROSS_ASSET = {'BTC-USD': 'ETH-USD', 'ETH-USD': 'BTC-USD'}


def load_asset_with_macro(asset, extra=()):
    """Asset OHLCV on its own (daily) calendar; macro closes aligned and forward-filled.
    US markets close at about 21:00 UTC, before the 00:00 UTC close of the daily crypto
    bar, so a macro close dated t is known when the crypto close of day t is observed.
    extra: optional feature groups, 'fg' (Fear & Greed) and/or 'cross' (the other coin)."""
    df = load_series(asset)[['open', 'high', 'low', 'close', 'volume']].copy()
    for name, tk in CFG['macro'].items():
        m = load_series(tk)['close'].rename(f'{name}_close')
        df = df.join(m, how='left')
        df[f'{name}_close'] = df[f'{name}_close'].ffill()   # forward fill only
    if 'fg' in extra:
        fg = load_fear_greed()
        df = df.join(pd.DataFrame({'fg_value': fg, 'fg_ma7': fg.rolling(7).mean(), 'fg_ma30': fg.rolling(30).mean(),
                                   'fg_change': fg.diff()}), how='left')
    if 'cross' in extra:                                    # same calendar, same day t
        other = CROSS_ASSET[asset]
        df = df.join(load_series(other)['close'].rename('other_close'), how='left')
        df['ethbtc'] = df['other_close'] / df['close'] if other == 'ETH-USD' else df['close'] / df['other_close']
    return df


# %% Feature engineering (all features use information up to and including day t)
def make_features(df, use_macro=True, extra=()):
    c, o, h, l, v = df['close'], df['open'], df['high'], df['low'], df['volume']
    lr = np.log(c).diff()
    F = pd.DataFrame(index=df.index)
    for k in [1, 2, 5, 10, 20]:
        F[f'logret_{k}d'] = np.log(c / c.shift(k))
    F['hl_spread'] = (h - l) / c
    F['oc_return'] = (c - o) / o
    for k in [10, 20, 50, 200]:
        F[f'log_price_sma{k}'] = np.log(c / c.rolling(k).mean())
    for k in [10, 20, 50]:
        F[f'log_price_ema{k}'] = np.log(c / c.ewm(span=k, adjust=False).mean())
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean(); loss = (-delta.clip(upper=0)).rolling(14).mean()
    F['rsi14'] = (100 - 100 / (1 + gain / loss)) / 100
    ema12 = c.ewm(span=12, adjust=False).mean(); ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26; sig = macd.ewm(span=9, adjust=False).mean()
    F['macd_rel'] = macd / c; F['macd_signal_rel'] = sig / c; F['macd_hist_rel'] = (macd - sig) / c
    sma20 = c.rolling(20).mean(); sd20 = c.rolling(20).std()
    F['bb20_width'] = 4 * sd20 / sma20
    F['bb20_position'] = (c - (sma20 - 2 * sd20)) / (4 * sd20)
    for k in [5, 10, 20, 50]:
        F[f'vol_{k}d'] = lr.rolling(k).std()
    gk = 0.5 * np.log(h / l) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2
    F['gk_vol'] = np.sqrt(gk.clip(lower=0)); F['gk_vol_20d'] = F['gk_vol'].rolling(20).mean()
    F['log_volume_change'] = np.log(v.replace(0, np.nan)).diff()
    F['volume_ratio20'] = v / v.rolling(20).mean()
    if use_macro:
        F['spy_logret'] = np.log(df['spy_close']).diff()
        F['qqq_logret'] = np.log(df['qqq_close']).diff()
        F['vix_log'] = np.log(df['vix_close'])
        F['vix_logchange'] = np.log(df['vix_close']).diff()
        F['dxy_logret'] = np.log(df['dxy_close']).diff()
        F['corr60_btc_spy'] = lr.rolling(60).corr(F['spy_logret'])
    idx = df.index
    for name, val, per in [('dow', idx.dayofweek, 7), ('month', idx.month - 1, 12), ('quarter', idx.quarter - 1, 4)]:
        F[f'{name}_sin'] = np.sin(2 * np.pi * val / per); F[f'{name}_cos'] = np.cos(2 * np.pi * val / per)
    if 'fg' in extra:                                       # Fear & Greed value dated t (never t+1)
        F['fg_level'] = df['fg_value'] / 100; F['fg_change_1d'] = df['fg_change'] / 100
        F['fg_mean7'] = df['fg_ma7'] / 100; F['fg_mean7_minus_30'] = (df['fg_ma7'] - df['fg_ma30']) / 100
    if 'cross' in extra:                                    # the other coin, closes up to day t
        oc = df['other_close']
        for k in [1, 5, 20]:
            F[f'other_logret_{k}d'] = np.log(oc / oc.shift(k))
        for k in [1, 5]:
            F[f'ethbtc_logchange_{k}d'] = np.log(df['ethbtc'] / df['ethbtc'].shift(k))
        F['corr20_btc_eth'] = lr.rolling(20).corr(np.log(oc).diff())
    F = F.replace([np.inf, -np.inf], np.nan)
    return F


# %% Windows, targets and chronological split
class WindowDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32); self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]


def prepare(asset, seq_len=None, use_macro=True, extra=()):
    """Returns windows X (n, L, f), next-day log-returns y, and the dates/prices needed
    to turn predicted returns into prices. Sample i uses features of days t-L+1..t and
    targets r(t+1) = log(C(t+1)/C(t)); it belongs to the split of its target date t+1."""
    L = seq_len or CFG['seq_len']
    df = load_asset_with_macro(asset, extra)
    F = make_features(df, use_macro, extra)
    close = df['close']
    target = np.log(close.shift(-1) / close)          # r(t+1), stored on row t
    valid = F.notna().all(axis=1) & target.notna()
    F = F[valid]; target = target[valid]; close_t = close[valid]
    target_date = pd.Series(df.index, index=df.index).shift(-1)[valid]

    dates_t = F.index
    keep = np.where(target_date.values >= np.datetime64(CFG['first_target']))[0]
    keep = keep[keep >= L - 1]
    split = np.where(target_date.values[keep] <= np.datetime64(CFG['train_end']), 'train',
             np.where(target_date.values[keep] <= np.datetime64(CFG['val_end']), 'val', 'test'))
    tr_rows = keep[split == 'train']

    # feature selection and scaling: training rows only
    cols = list(F.columns)
    if CFG['corr_filter']:
        corr = F.iloc[:tr_rows.max() + 1].corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        drop = [c for c in upper.columns if (upper[c] > CFG['corr_filter']).any()]
        cols = [c for c in cols if c not in drop]
    Fv = F[cols].values
    fscaler = RobustScaler().fit(Fv[:tr_rows.max() + 1])     # all feature rows up to the last training day
    Fs = fscaler.transform(Fv)
    tscaler = StandardScaler().fit(target.values[tr_rows].reshape(-1, 1))
    ys = tscaler.transform(target.values.reshape(-1, 1)).ravel()

    X = np.stack([Fs[i - L + 1:i + 1] for i in keep]).astype(np.float32)
    out = dict(asset=asset, L=L, features=cols, fscaler=fscaler, tscaler=tscaler)
    for s in ['train', 'val', 'test']:
        m = split == s; rows = keep[m]
        out[s] = dict(X=X[m], y=ys[rows].astype(np.float32), r=target.values[rows],
                      date=pd.DatetimeIndex(target_date.values[rows]), base_price=close_t.values[rows],
                      actual_price=close_t.values[rows] * np.exp(target.values[rows]))
    out['log_close'] = np.log(close)                      # full series, for ARIMA filtering
    print(f"{asset}: {len(cols)} features | train {len(out['train']['y'])} ({out['train']['date'][0].date()}–{out['train']['date'][-1].date()}) "
          f"| val {len(out['val']['y'])} | test {len(out['test']['y'])} ({out['test']['date'][0].date()}–{out['test']['date'][-1].date()})")
    return out


# %% Models
class PositionalEncoding(nn.Module):
    def __init__(self, d, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d); pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x): return x + self.pe[:, :x.size(1)]


class GRUBranch(nn.Module):           # BiGRU, final forward + backward states of the top layer
    out_dim = 128
    def __init__(self, f, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(f, hidden, layers, batch_first=True, bidirectional=True, dropout=dropout)
    def forward(self, x):
        _, h = self.gru(x)
        return torch.cat([h[-2], h[-1]], dim=1)


class TransformerBranch(nn.Module):   # linear projection + sinusoidal PE + pre-LN encoder, mean pooling
    out_dim = 64
    def __init__(self, f, d=64, heads=4, ff=128, layers=2, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(f, d); self.pe = PositionalEncoding(d); self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
    def forward(self, x):
        return self.enc(self.drop(self.pe(self.proj(x)))).mean(dim=1)


class CNNBranch(nn.Module):           # used only in the ablation
    out_dim = 64
    def __init__(self, f, ch=64):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(f, ch, 3, padding=1), nn.BatchNorm1d(ch), nn.ReLU(),
                                 nn.Conv1d(ch, ch, 3, padding=1), nn.BatchNorm1d(ch), nn.ReLU())
    def forward(self, x): return self.net(x.transpose(1, 2)).mean(dim=2)


class FusionHead(nn.Module):          # Linear->GELU->Dropout plus linear skip, LayerNorm, output
    def __init__(self, d_in, d=64, dropout=0.2):
        super().__init__()
        self.main = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Dropout(dropout))
        self.skip = nn.Linear(d_in, d); self.norm = nn.LayerNorm(d); self.out = nn.Linear(d, 1)
    def forward(self, h): return self.out(self.norm(self.main(h) + self.skip(h))).squeeze(-1)


class ParallelHybrid(nn.Module):
    """Branches read the same window in parallel; outputs are concatenated and fused."""
    def __init__(self, f, gru=True, trans=True, cnn=False):
        super().__init__()
        self.branches = nn.ModuleList()
        if cnn: self.branches.append(CNNBranch(f))
        if gru: self.branches.append(GRUBranch(f))
        if trans: self.branches.append(TransformerBranch(f))
        self.head = FusionHead(sum(b.out_dim for b in self.branches))
    def forward(self, x): return self.head(torch.cat([b(x) for b in self.branches], dim=1))


class SequentialGRUTransformer(nn.Module):
    """Ablation: the BiGRU output sequence is fed into the Transformer (chained design)."""
    def __init__(self, f):
        super().__init__()
        self.gru = nn.GRU(f, 64, 2, batch_first=True, bidirectional=True, dropout=0.2)
        self.trans = TransformerBranch(128)
        self.head = FusionHead(64)
    def forward(self, x):
        seq, _ = self.gru(x)
        return self.head(self.trans(seq))


class RNNBaseline(nn.Module):
    def __init__(self, f, cell='lstm', hidden=128, bidirectional=False):
        super().__init__()
        rnn = nn.LSTM if cell == 'lstm' else nn.GRU
        self.rnn = rnn(f, hidden, 2, batch_first=True, bidirectional=bidirectional, dropout=0.2)
        self.out = nn.Linear(hidden * (2 if bidirectional else 1), 1)
    def forward(self, x):
        seq, _ = self.rnn(x)
        return self.out(seq[:, -1]).squeeze(-1)


class CNNLSTM(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(f, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
                                  nn.Conv1d(64, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
                                  nn.MaxPool1d(2))
        self.lstm = nn.LSTM(64, 128, 2, batch_first=True, dropout=0.2)
        self.out = nn.Linear(128, 1)
    def forward(self, x):
        z = self.conv(x.transpose(1, 2)).transpose(1, 2)
        seq, _ = self.lstm(z)
        return self.out(seq[:, -1]).squeeze(-1)


MODELS = {
    'Proposed (GRU+Transformer, parallel)': lambda f: ParallelHybrid(f, gru=True, trans=True),
    'GRU branch only': lambda f: ParallelHybrid(f, gru=True, trans=False),
    'Transformer branch only': lambda f: ParallelHybrid(f, gru=False, trans=True),
    'GRU->Transformer (sequential)': lambda f: SequentialGRUTransformer(f),
    'CNN+GRU': lambda f: ParallelHybrid(f, cnn=True, gru=True, trans=False),
    'CNN+Transformer': lambda f: ParallelHybrid(f, cnn=True, gru=False, trans=True),
    'CNN+GRU+Transformer': lambda f: ParallelHybrid(f, cnn=True, gru=True, trans=True),
    'LSTM': lambda f: RNNBaseline(f, 'lstm', 128),
    'GRU': lambda f: RNNBaseline(f, 'gru', 128),
    'BiLSTM': lambda f: RNNBaseline(f, 'lstm', 64, bidirectional=True),
    'CNN-LSTM': lambda f: CNNLSTM(f),
}
PROPOSED = 'Proposed (GRU+Transformer, parallel)'
ABLATION = [PROPOSED, 'GRU branch only', 'Transformer branch only', 'GRU->Transformer (sequential)',
            'CNN+GRU', 'CNN+Transformer', 'CNN+GRU+Transformer']
DL_BASELINES = ['LSTM', 'GRU', 'BiLSTM', 'CNN-LSTM']


def n_params(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)


# %% Training (MSE on standardized log-returns, AdamW, ReduceLROnPlateau, early stopping)
def predict_std(model, X, bs=512):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model(torch.tensor(X[i:i + bs]).to(DEVICE)).cpu().numpy())
    return np.concatenate(out)


def train_model(name, data, seed):
    set_seed(seed)
    f = data['train']['X'].shape[2]
    model = MODELS[name](f).to(DEVICE)
    g = torch.Generator(); g.manual_seed(seed)
    tl = DataLoader(WindowDataset(data['train']['X'], data['train']['y']), batch_size=CFG['batch_size'],
                    shuffle=True, generator=g)
    Xv, yv = data['val']['X'], data['val']['y']
    opt = torch.optim.AdamW(model.parameters(), lr=CFG['lr'], weight_decay=CFG['weight_decay'])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, 'min', factor=CFG['lr_factor'], patience=CFG['lr_patience'])
    crit = nn.MSELoss()
    best, best_state, wait, hist = np.inf, None, 0, []
    t0 = time.perf_counter(); epochs = 0
    for ep in range(CFG['max_epochs']):
        model.train(); tr_loss, nb = 0.0, 0
        for xb, yb in tl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(); loss = crit(model(xb), yb); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CFG['grad_clip']); opt.step()
            tr_loss += loss.item() * len(yb); nb += len(yb)
        pv = predict_std(model, Xv)
        v_loss = float(np.mean((pv - yv) ** 2)); v_mae = float(np.mean(np.abs(pv - yv)))
        hist.append(dict(epoch=ep + 1, train_mse=tr_loss / nb, val_mse=v_loss, val_mae=v_mae, lr=opt.param_groups[0]['lr']))
        sched.step(v_loss); epochs = ep + 1
        if v_loss < best - 1e-8:
            best, best_state, wait = v_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= CFG['es_patience']: break
    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)                      # always restore the best weights
    return model, pd.DataFrame(hist), dict(train_time_s=train_time, epochs=epochs,
                                           time_per_epoch_s=train_time / epochs, params=n_params(model))


# %% Forecast post-processing and metrics
def to_returns(pred_std, data):
    r = data['tscaler'].inverse_transform(pred_std.reshape(-1, 1)).ravel()
    clipped = np.abs(r) > CFG['clip_return']
    return np.clip(r, -CFG['clip_return'], CFG['clip_return']), int(clipped.sum())


def walk_forward(r_hat, part):        # P_hat(t+1) = observed C(t) * exp(r_hat)
    return part['base_price'] * np.exp(r_hat)


def open_loop(r_hat, part):           # P_hat(t+k) = C(origin) * exp(sum of predicted returns)
    return part['base_price'][0] * np.exp(np.cumsum(r_hat))


def price_metrics(p_true, p_hat):
    e = p_true - p_hat
    return dict(RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(np.abs(e))),
                MAPE=float(np.mean(np.abs(e / p_true)) * 100),
                R2=float(1 - np.sum(e ** 2) / np.sum((p_true - p_true.mean()) ** 2)))


def return_metrics(r_true, r_hat, data):
    nz = r_true != 0
    if np.all(r_hat == 0):                       # random walk: no direction is predicted
        da, sharpe = np.nan, np.nan
    else:
        da = float(np.mean(np.sign(r_hat[nz]) == np.sign(r_true[nz])) * 100)
        strat = np.sign(r_hat) * r_true
        sharpe = float(np.sqrt(365) * strat.mean() / strat.std()) if strat.std() > 0 else np.nan
    mu, sd = data['tscaler'].mean_[0], data['tscaler'].scale_[0]
    z_true, z_hat = (r_true - mu) / sd, (r_hat - mu) / sd
    mse, mse0 = float(np.mean((z_hat - z_true) ** 2)), float(np.mean(((0 - mu) / sd - z_true) ** 2))
    return dict(DirAcc=da, Sharpe=sharpe, MSE_std=mse, MSE_std_zero=mse0, R2_oos_return=1 - mse / mse0)


def dm_test(e_base, e_prop, h=1):
    """Diebold–Mariano test on squared price errors with the Harvey–Leybourne–Newbold
    small-sample correction, two-sided. d = e_base^2 - e_prop^2, so DM > 0 means the
    proposed model has the smaller squared errors."""
    d = e_base ** 2 - e_prop ** 2; n = len(d); dbar = d.mean()
    gamma = [np.sum((d[k:] - dbar) * (d[:n - k] - dbar)) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    dm = dbar / np.sqrt(var)
    dm_hln = dm * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * (1 - stats.t.cdf(abs(dm_hln), df=n - 1))
    return float(dm_hln), float(p)


# %% Statistical benchmarks: random walk, ARIMA(5,1,0), GARCH(1,1) with constant mean
def benchmark_returns(data, part):
    out = {'Random walk': np.zeros(len(data[part]['r']))}
    try:
        from statsmodels.tsa.arima.model import ARIMA
        lc = data['log_close']
        train_lc = lc[lc.index <= pd.Timestamp(CFG['train_end'])]
        res = ARIMA(train_lc.values, order=(5, 1, 0)).fit()
        full = res.apply(lc.values)                         # same parameters, filtered on all data
        pred_log = pd.Series(full.fittedvalues, index=lc.index)   # one-step-ahead forecast of log C(t)
        d = data[part]['date']
        out['ARIMA(5,1,0)'] = pred_log.loc[d].values - np.log(data[part]['base_price'])
    except Exception as ex:
        print('ARIMA skipped:', ex)
    try:
        from arch import arch_model
        tr_r = data['train']['r'] * 100
        g = arch_model(tr_r, mean='Constant', vol='GARCH', p=1, q=1, dist='normal').fit(disp='off')
        out['GARCH(1,1), constant mean'] = np.full(len(data[part]['r']), g.params['mu'] / 100)
    except Exception as ex:
        print('GARCH skipped:', ex)
    return out


# %% Experiment runner
def run_neural(asset, names, seeds, seq_len=None, use_macro=True, tag='main', parts=('val', 'test'), extra=()):
    data = prepare(asset, seq_len, use_macro, extra)
    rows, preds = [], {}
    for name in names:
        for seed in seeds:
            model, hist, info = train_model(name, data, seed)
            hist.to_csv(f"{CFG['out_dir']}/predictions/{asset}_{tag}_{name}_seed{seed}_history.csv".replace('>', ''), index=False)
            for part in parts:
                P = data[part]
                t0 = time.perf_counter(); ps = predict_std(model, P['X']); t_inf = time.perf_counter() - t0
                r_hat, n_clip = to_returns(ps, data)
                p_hat = walk_forward(r_hat, P)
                row = dict(asset=asset, tag=tag, model=name, seed=seed, part=part, L=data['L'], macro=use_macro,
                           n=len(r_hat), clipped=n_clip, infer_ms_per_sample=1000 * t_inf / len(r_hat), **info)
                row.update(price_metrics(P['actual_price'], p_hat)); row.update(return_metrics(P['r'], r_hat, data))
                rows.append(row)
                preds[(name, seed, part)] = r_hat
            # train-set return MSE (standardized), for comparison with the zero forecast
            ptr = predict_std(model, data['train']['X'])
            rows[-1]['train_MSE_std'] = float(np.mean((ptr - data['train']['y']) ** 2))
            print(f"  {asset} {tag} {name} seed {seed}: " +
                  ', '.join(f"{r['part']} MAPE {r['MAPE']:.3f}%" for r in rows[-len(parts):]))
    return data, pd.DataFrame(rows), preds


def summarize(df, by=('model', 'part'), cols=('RMSE', 'MAE', 'MAPE', 'R2', 'DirAcc', 'Sharpe', 'MSE_std')):
    g = df.groupby(list(by))[list(cols)]
    s = g.mean().round(4).astype(str) + ' ± ' + g.std(ddof=1).fillna(0).round(4).astype(str)
    return s


def save_predictions(data, preds, bench, asset, tag):
    for part in ['val', 'test']:
        P = data[part]
        df = pd.DataFrame({'date': P['date'], 'close_prev': P['base_price'], 'close_actual': P['actual_price'], 'r_actual': P['r']})
        for (name, seed, pp), r in preds.items():
            if pp == part: df[f'{name} | seed {seed}'] = r
        for name, r in bench.get(part, {}).items(): df[name] = r
        df.to_csv(f"{CFG['out_dir']}/predictions/{asset}_{tag}_{part}_predicted_returns.csv".replace('>', ''), index=False)


def main_comparison(asset):
    """Table 2 (BTC) / Table 7 (ETH): proposed and baselines, five seeds, test set."""
    data, df, preds = run_neural(asset, [PROPOSED] + DL_BASELINES, CFG['seeds'], tag='main')
    bench = {part: benchmark_returns(data, part) for part in ['val', 'test']}
    rows = []
    for part in ['val', 'test']:
        P = data[part]
        for name, r in bench[part].items():
            row = dict(asset=asset, tag='main', model=name, seed=-1, part=part, n=len(r))
            row.update(price_metrics(P['actual_price'], walk_forward(r, P))); row.update(return_metrics(P['r'], r, data))
            rows.append(row)
    df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    # Diebold–Mariano tests on the test set: proposed (each seed) vs every other model
    P = data['test']; dm_rows = []
    others = DL_BASELINES + list(bench['test'].keys())
    for seed in CFG['seeds']:
        e_prop = P['actual_price'] - walk_forward(preds[(PROPOSED, seed, 'test')], P)
        for o in others:
            if o in bench['test']: r_o = bench['test'][o]
            else: r_o = preds[(o, seed, 'test')]
            e_o = P['actual_price'] - walk_forward(r_o, P)
            dm, p = dm_test(e_o, e_prop)
            dm_rows.append(dict(asset=asset, seed=seed, baseline=o, DM_HLN=dm, p_value=p))
    dm_df = pd.DataFrame(dm_rows)
    dm_sum = dm_df.groupby('baseline').agg(DM_mean=('DM_HLN', 'mean'), DM_min=('DM_HLN', 'min'), DM_max=('DM_HLN', 'max'),
                                           p_median=('p_value', 'median'), n_seeds_p_lt_005=('p_value', lambda x: int((x < 0.05).sum())))
    save_predictions(data, preds, bench, asset, 'main')
    df.to_csv(f"{CFG['out_dir']}/tables/{asset}_main_all_runs.csv", index=False)
    dm_df.to_csv(f"{CFG['out_dir']}/tables/{asset}_dm_tests_per_seed.csv", index=False)
    dm_sum.to_csv(f"{CFG['out_dir']}/tables/{asset}_dm_tests_summary.csv")
    summarize(df[df.part == 'test']).to_csv(f"{CFG['out_dir']}/tables/{asset}_main_test_summary.csv")
    return data, df, preds, bench, dm_sum


def ablation(asset):
    """Table 3: architecture variants, five seeds, compared on the VALIDATION set."""
    _, df, _ = run_neural(asset, ABLATION, CFG['seeds'], tag='ablation', parts=('val',))
    _, df2, _ = run_neural(asset, [PROPOSED], CFG['seeds'], use_macro=False, tag='ablation_nomacro', parts=('val',))
    df2['model'] = PROPOSED + ', no macro features'
    df = pd.concat([df, df2], ignore_index=True)
    df.to_csv(f"{CFG['out_dir']}/tables/{asset}_ablation_all_runs.csv", index=False)
    s = summarize(df, cols=('RMSE', 'MAE', 'MAPE', 'R2', 'MSE_std', 'params', 'time_per_epoch_s'))
    s.to_csv(f"{CFG['out_dir']}/tables/{asset}_ablation_val_summary.csv")
    return df


def seq_length(asset, lengths=(20, 40, 60, 90, 120)):
    """Window length on the VALIDATION set (proposed model, five seeds)."""
    dfs = []
    for L in lengths:
        _, df, _ = run_neural(asset, [PROPOSED], CFG['seeds'], seq_len=L, tag=f'L{L}', parts=('val',))
        dfs.append(df)
    df = pd.concat(dfs, ignore_index=True)
    df.to_csv(f"{CFG['out_dir']}/tables/{asset}_seqlen_all_runs.csv", index=False)
    summarize(df, by=('L', 'part'), cols=('RMSE', 'MAPE')).to_csv(f"{CFG['out_dir']}/tables/{asset}_seqlen_val_summary.csv")
    return df


def reconstruction_and_subperiods(data, preds):
    """Table 4 (quarterly MAPE) and Table 5 (walk-forward vs open-loop), all seeds."""
    P = data['test']; rows, q = [], []
    for seed in CFG['seeds']:
        r = preds[(PROPOSED, seed, 'test')]
        for how, fn in [('Walk-forward (one step ahead)', walk_forward), ('Open-loop from 2024-02-03 origin', open_loop)]:
            rows.append(dict(seed=seed, reconstruction=how, **price_metrics(P['actual_price'], fn(r, P))))
        ape = np.abs(P['actual_price'] - walk_forward(r, P)) / P['actual_price'] * 100
        q.append(pd.Series(ape, index=P['date']).groupby(pd.PeriodIndex(P['date'], freq='Q')).agg(['mean', 'size']).assign(seed=seed))
    rec = pd.DataFrame(rows); rec.to_csv(f"{CFG['out_dir']}/tables/{data['asset']}_reconstruction.csv", index=False)
    qq = pd.concat(q); qs = qq.groupby(level=0).agg(MAPE_mean=('mean', 'mean'), MAPE_sd=('mean', 'std'), N_days=('size', 'first'))
    qs.to_csv(f"{CFG['out_dir']}/tables/{data['asset']}_quarterly_mape.csv")
    return rec, qs


# %% Figures (600 dpi, no titles inside the images, as the journal requires)
def figures(data, preds, df_main, bench, asset):
    plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans'})
    P = data['test']; d = P['date']
    # pick the seed with the median test MAPE as the representative run
    t = df_main[(df_main.model == PROPOSED) & (df_main.part == 'test')].sort_values('MAPE')
    seed = int(t.iloc[len(t) // 2]['seed'])
    p_hat = walk_forward(preds[(PROPOSED, seed, 'test')], P)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(d, P['actual_price'], label='Actual close', lw=1.4)
    ax.plot(d, p_hat, label='Walk-forward prediction (proposed)', lw=1.0, alpha=0.85)
    ax.set_ylabel('Price (USD)'); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{CFG['out_dir']}/figures/{asset}_predictions.png", dpi=600); plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.scatter(P['actual_price'], p_hat, s=6, alpha=0.6)
    lo, hi = P['actual_price'].min(), P['actual_price'].max(); ax.plot([lo, hi], [lo, hi], 'r--', lw=1.2, label='y = x')
    ax.set_xlabel('Actual price (USD)'); ax.set_ylabel('Predicted price (USD)'); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{CFG['out_dir']}/figures/{asset}_scatter.png", dpi=600); plt.close(fig)
    res = P['actual_price'] - p_hat
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].plot(d, res, lw=0.8); ax[0].axhline(0, color='k', lw=0.8); ax[0].set_ylabel('Residual (USD)'); ax[0].grid(alpha=0.3)
    ax[0].text(0.01, 0.95, '(a)', transform=ax[0].transAxes, va='top', fontweight='bold')
    ax[1].hist(res, bins=50); ax[1].set_xlabel('Residual (USD)'); ax[1].set_ylabel('Count'); ax[1].grid(alpha=0.3)
    ax[1].text(0.01, 0.95, '(b)', transform=ax[1].transAxes, va='top', fontweight='bold')
    fig.tight_layout(); fig.savefig(f"{CFG['out_dir']}/figures/{asset}_residuals.png", dpi=600); plt.close(fig)
    h = pd.read_csv(f"{CFG['out_dir']}/predictions/{asset}_main_{PROPOSED}_seed{seed}_history.csv")
    zero_val = float(np.mean(data['val']['y'] ** 2))
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot(h.epoch, h.train_mse, label='Training MSE'); ax.plot(h.epoch, h.val_mse, label='Validation MSE')
    ax.axhline(1.0, color='grey', ls=':', lw=1, label='Zero forecast, training (= 1)')
    ax.axhline(zero_val, color='grey', ls='--', lw=1, label='Zero forecast, validation')
    ax.set_xlabel('Epoch'); ax.set_ylabel('MSE (standardized returns)'); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{CFG['out_dir']}/figures/{asset}_training_loss.png", dpi=600); plt.close(fig)
    return seed


# %% Run information (software versions, hardware, seeds) for the reproducibility section
def run_info():
    import sklearn, scipy, statsmodels
    info = dict(python=sys.version.split()[0], torch=torch.__version__, numpy=np.__version__, pandas=pd.__version__,
                sklearn=sklearn.__version__, scipy=scipy.__version__, statsmodels=statsmodels.__version__,
                platform=platform.platform(), processor=platform.processor() or platform.machine(),
                cpu_count=os.cpu_count(), device=str(DEVICE),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, config=CFG)
    try:
        import arch; info['arch'] = arch.__version__
    except Exception: pass
    try:
        import yfinance; info['yfinance'] = yfinance.__version__
    except Exception: pass
    json.dump(info, open(f"{CFG['out_dir']}/run_info.json", 'w'), indent=2, default=str)
    return info


# %% Main
if __name__ == '__main__':
    t_start = time.time()
    print(json.dumps(run_info(), indent=1, default=str)[:600])
    btc_data, btc_df, btc_preds, btc_bench, btc_dm = main_comparison('BTC-USD')
    print(summarize(btc_df[btc_df.part == 'test'])); print(btc_dm)
    rec, qs = reconstruction_and_subperiods(btc_data, btc_preds); print(rec.groupby('reconstruction').mean(numeric_only=True)); print(qs)
    rep_seed = figures(btc_data, btc_preds, btc_df, btc_bench, 'BTC-USD')
    if os.environ.get('SKIP_ABLATION') != '1':
        abl = ablation('BTC-USD'); print(summarize(abl, cols=('MAPE', 'RMSE', 'MSE_std')))
        sl = seq_length('BTC-USD'); print(summarize(sl, by=('L', 'part'), cols=('MAPE', 'RMSE')))
    if os.environ.get('SKIP_ETH') != '1':
        eth_data, eth_df, eth_preds, eth_bench, eth_dm = main_comparison('ETH-USD')
        print(summarize(eth_df[eth_df.part == 'test'])); print(eth_dm)
        figures(eth_data, eth_preds, eth_df, eth_bench, 'ETH-USD')
    print(f'Done in {(time.time() - t_start) / 60:.1f} min. Results in {CFG["out_dir"]}/')
