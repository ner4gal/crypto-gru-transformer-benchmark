# What changed from `metaml.ipynb` to `crypto_forecast_revised.ipynb`

## Bugs that affect the results

| # | Problem in the old notebook | Effect | Fix |
|---|---|---|---|
| 1 | **Target taken from inside the input window.** `y_seq.append(scaled_returns[i-sequence_length])` pairs the window of days *i−60 … i−1* with the return from day *i−60* to *i−59*. That return is also an input feature (`log_return_1d` on day *i−59*). | The network can copy the answer from its input. This is why the training loss is so low (about 0.06 on standardized returns, where a zero forecast gives 1.0), as Reviewer B noticed. The "forecast" applied to each price is an old return, not a next-day forecast. | The window ending on day *t* now predicts r(t+1) = log(C(t+1)/C(t)). |
| 2 | Feature and target scalers fitted on **all** data, including the test period. | Information about the test period leaks into training. | Scalers are fitted on training rows only. |
| 3 | Correlation-based feature selection on all data. | Same leak. | Off by default; if switched on, fitted on training rows only. |
| 4 | Stacking used `KFold(shuffle=True)`, and its feature/target arrays were shifted by 60 days against each other. | Out-of-fold predictions use the future; the targets don't match the features. | Stacked ensemble removed (it is no longer in the paper). |
| 5 | `df.dropna()` after joining with SPY/QQQ/VIX/DXY. | All Bitcoin weekends and US holidays were dropped (1,256 "days" in 5 years). | Bitcoin calendar kept; market series forward-filled only. |
| 6 | Early stopping saved `state_dict().copy()` (a shallow copy) and restored only if stopping was triggered. | The "best" weights were overwritten during training; runs that reached 100 epochs kept the last weights. | `copy.deepcopy`, and the best weights are always restored. |
| 7 | `period='5y'`. | Data window moves with the date the code is run, so results can't be reproduced. | Fixed dates: 2019 (warm-up only), targets 1 Jan 2020 – 31 Dec 2025. |

## Differences from the paper that are now resolved

- Split: train targets ≤ 31 Dec 2022, validation to 2 Feb 2024, test 3 Feb 2024 – 31 Dec 2025 (698 days).
- Learning-rate scheduler halves the rate (factor 0.5), as the paper says (the old code used 0.7).
- Model: BiGRU (2 × 64 per direction, final states) and Transformer (projection to 64, sinusoidal positional encoding, 2 pre-LN blocks, 4 heads, FFN 128, mean pooling) in parallel, concatenated (192) and fused by Linear→GELU→Dropout plus a linear skip and LayerNorm. With the 40 features this gives **209,665 parameters, the number in Table 8**. The rebuilt LSTM, GRU, BiLSTM and CNN–LSTM baselines also match Table 8 exactly (219,265 / 164,481 / 153,729 / 251,905).
- BiLSTM uses 64 units per direction (Reviewer B, comment 9).

## Added for the reviewers

- Random walk, ARIMA(5,1,0) and GARCH(1,1) with constant mean as benchmarks (Reviewer A3, B1).
- Diebold–Mariano tests with the Harvey–Leybourne–Newbold correction, two-sided, against every model, for each seed (A3, B1).
- Five seeds for every neural model, including the baselines (A2, A6, B8).
- Ablation with Transformer-only and sequential GRU→Transformer variants, compared on the **validation** set (A6, B3, B4, B5).
- Window length chosen on the validation set (B4).
- ETH–USD with the same baselines (B8).
- Return-level MSE on train/validation/test against the zero forecast (B2), counts of clipped predictions (B9).
- Training time per epoch and inference time per sample, parameter counts, software versions and hardware in `results/run_info.json` (A8).
- All figures at 600 dpi with no titles inside the image (editor).
- Every predicted return saved to CSV, so all tables can be recomputed.

## How to run

1. Open `crypto_forecast_revised.ipynb` in Jupyter or Colab (a GPU runtime is much faster).
2. Run all cells. The first run downloads the six series to `data/*.csv`; later runs reuse them.
3. Results go to `results/tables`, `results/figures`, `results/predictions`.
4. Smoke test: set `CFG['quick'] = True` in the configuration cell (two epochs, one seed).

A full run trains about 115 models (five seeds each). On a two-core CPU this takes roughly five hours.
