# New-information experiment: summary

JDSIS manuscript #12817. Run on 26 December 2026.

**Conclusion: no additional predictability found.** Adding the Fear & Greed Index, the other coin's returns, or both did not make next-day returns predictable on the validation set, for BTC-USD or ETH-USD. No feature set passed the pre-set gate, so no neural models were trained on the new features and the final test run (Step 6) was not done. No test metric was used or examined for any decision here.

All numbers below are for the validation set (1 January 2023 to 2 February 2024, 398 days).

## 1. Setup

- Windows 10, NVIDIA GTX 1080, Python 3.15.3, torch 2.14.1+cu126. CUDA works on this card.
- Smoke test (quick mode, in a copy of the folder): the full pipeline ran to the end.
- Known problem: with this Python/torch combination, any script that trains a model crashes when Python exits, after all work is done and all files are saved. It does not affect results.
- Reproduction check (base features, proposed model, seed 0, BTC): validation MAPE 1.5788%, against 1.5789% stored. Passed (tolerance ±0.001).

## 2. Data checks

**Fear & Greed Index** (alternative.me, saved to `data/fear_greed.csv`)

| Check | Result |
|---|---|
| Range | 1 February 2018 to 26 December 2026, 3,247 days |
| Duplicated dates | None |
| Missing days, whole file | 14, 15 and 16 April 2018; 26 October 2024 |
| Missing days, study period (2019–2025) | 26 October 2024 only, which is in the test period |
| Values | 5 to 95, none empty |

Missing days are filled forward with the previous day's value. The sample for day t uses the value dated t, never t+1.

**Other coin:** ETH-USD for BTC and BTC-USD for ETH, from the existing files, same calendar and same day t.

**Causality test:** all raw data after four different cut-off days was randomly altered. Every feature up to the cut-off day stayed identical, for both coins. All feature sets use the same samples (1,096 training, 398 validation), and the original 40 features are unchanged.

| Feature set | Features |
|---|---|
| base | 40 |
| base+fg | 44 |
| base+cross | 46 |
| base+fg+cross | 50 |

## 3. Signal screen (Step 4)

Gate, set in advance: R² on returns above 0.005 **and** MAPE below the random walk. R² is measured against the zero forecast.

**BTC-USD** (random walk: MAPE 1.5488%, RMSE 717.00)

| Feature set | Model | R² on returns | MAPE (%) | RMSE | Direction correct (%) | Gate |
|---|---|---|---|---|---|---|
| base | Ridge | 0.0037 | 1.5505 | 715.91 | 49.5 | Fail |
| base | Boosting | -0.0308 | 1.5888 | 723.12 | 52.5 | Fail |
| base+fg | Ridge | 0.0035 | 1.5508 | 715.93 | 49.7 | Fail |
| base+fg | Boosting | -0.0314 | 1.5854 | 722.45 | 50.5 | Fail |
| base+cross | Ridge | 0.0041 | 1.5503 | 715.73 | 49.5 | Fail |
| base+cross | Boosting | -0.0208 | 1.5822 | 720.61 | 53.0 | Fail |
| base+fg+cross | Ridge | 0.0039 | 1.5506 | 715.74 | 49.7 | Fail |
| base+fg+cross | Boosting | -0.0330 | 1.5911 | 723.67 | 52.5 | Fail |

**ETH-USD** (random walk: MAPE 1.7452%, RMSE 47.38)

| Feature set | Model | R² on returns | MAPE (%) | RMSE | Direction correct (%) | Gate |
|---|---|---|---|---|---|---|
| base | Ridge | 0.0039 | 1.7568 | 47.38 | 50.5 | Fail |
| base | Boosting | -0.0614 | 1.8702 | 49.03 | 50.5 | Fail |
| base+fg | Ridge | 0.0037 | 1.7573 | 47.38 | 50.5 | Fail |
| base+fg | Boosting | -0.0552 | 1.8616 | 48.95 | 49.2 | Fail |
| base+cross | Ridge | 0.0042 | 1.7565 | 47.37 | 50.5 | Fail |
| base+cross | Boosting | -0.0501 | 1.8392 | 48.71 | 50.5 | Fail |
| base+fg+cross | Ridge | 0.0040 | 1.7570 | 47.37 | 50.5 | Fail |
| base+fg+cross | Boosting | -0.0540 | 1.8432 | 48.73 | 48.7 | Fail |

All 16 models fail both parts of the gate: no R² is above 0.005, and no MAPE is below the random walk.

### Why ridge has a small positive R²

It is the average upward drift, not a signal from the features. This check was added after the screen and was not used in the gate.

- Always predicting the average training return gives R² of 0.0057 (BTC) and 0.0042 (ETH), with MAPE of 1.5516% and 1.7582%, both worse than the random walk. For BTC the constant beats every ridge model on R²; for ETH ridge equals it at best (difference 0.00001).
- Ridge chose the strongest penalty available in every case, which removes almost all influence of the features. It predicts a positive return on at least 99.5% of days.
- The correlation between ridge predictions and actual returns is zero or slightly negative (-0.036 to 0.000).

Note that the constant forecast for BTC would pass the R² half of the gate by itself. The MAPE half is what stops it. In the paper, R² against the zero forecast should be shown next to this constant benchmark.

## 4. Decision (Step 5)

| Condition | Result |
|---|---|
| Feature sets passing the gate, BTC-USD | 0 of 4 |
| Feature sets passing the gate, ETH-USD | 0 of 4 |
| Neural training on new features | Not run |
| Step 6, final test run | Not run |

**No additional predictability found.**

This covers these features, these two simple models and this 398-day validation period. It does not prove that next-day returns are unpredictable in general; a very small effect could go undetected in a sample of this size.

## 5. Points for the paper revision

1. **The neural models stop learning anything useful almost immediately.** In the 115 stored training histories, the best validation loss, whose weights are the ones kept, comes at epoch 1 or 2 in 76 runs and by epoch 4 in 106 runs. After that, training loss keeps falling while validation loss rises. For the proposed model on BTC, average training loss goes from 1.01 to 0.57 while validation loss goes from 0.36 to 0.87. The reported models are therefore close to untrained, and differences between architectures in the ablation and window-length tables should not be read as real design effects without further evidence. This supports the benchmark framing, and reviewers may ask about it.
2. **GARCH is missing from the stored results.** `CHANGES.md` lists GARCH(1,1) as a benchmark, but the stored validation results for both coins have no GARCH rows, and the `arch` package is not listed in `results/run_info.json`. The code skips GARCH with only a printed message when the package is missing. `arch` is installed on this computer, so it can be added.
3. **`tune.py` is empty** (0 bytes). If it held the earlier ridge, boosting and logistic checks, that code needs to be recovered.

## 6. Files

| File | Content |
|---|---|
| `results/experiments_log.csv` | Every model run, including the smoke test, the reproduction check and the extra constant-forecast check |
| `results/tables/newfeatures_step4_screen_val.csv` | Step 4 table, full precision |
| `results/tables/newfeatures_step4_diagnostic_val.csv` | Ridge compared with the constant forecast |
| `crypto_forecast.py` | New optional argument `extra=('fg','cross')`; the default is unchanged |
| `new_features_experiment.py`, `new_features_diagnostic.py`, `fetch_fear_greed.py` | Code for this experiment |
| `data/fear_greed.csv` | Fear & Greed data |

In the log, seed -1 marks benchmarks that have no seed. The coin is given in the notes column.
