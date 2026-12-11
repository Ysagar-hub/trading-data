# Historical Trading Data Pipeline (2000–2021)

Automated Python pipeline for merging 415 historical CSV series (`2000-01-01` to `2021-12-31`), inspecting schema/completeness, engineering time-series features, generating ticker summaries and plots, and running baseline forecasting/classification experiments.

## Scripts
- `merge_data.py` — Merges CSV files from `data/` into `merged_2000_2021.parquet`.
- `inspect_merged.py` — Prints dataset shape, columns, missing values, and top tickers by row count.
- `build_features.py` — Sorts by `(ticker, Date)` and computes daily/log returns, intraday range, rolling SMAs/volatility, and drawdowns into `features_2000_2021.parquet`.
- `analyze_tickers.py` — Computes total return, CAGR, annualized volatility, max drawdown, and total traded amount into `ticker_summary.csv`.
- `plot_overview.py` — Saves price + SMA, rolling volatility, and drawdown charts under `charts/`.
- `baseline_forecast.py` — Chronological (80/20 split, cutoff `2020-11-09`) `RidgeCV` baseline for next-day `return_1d`.
- `volatility_forecast.py` — Chronological `RidgeCV` baseline for next-day squared return (`return_1d^2`).
- `upgrade_model.py` — Evaluates 5-day return regression (`RidgeCV`) and 5-day up/down direction classification (`HistGradientBoostingClassifier`).

## Baseline Results (Chronological 80/20 Split)
- **Next-Day Return (`baseline_forecast.py`, `RidgeCV`, alpha `10000.0`):** Test `RMSE: 0.073899`, `MAE: 0.025173`, `R2: -0.031467`, Directional Accuracy: `45.3027%`.
- **5-Day Return (`upgrade_model.py`, `RidgeCV`):** Test `RMSE: 0.090716`, `MAE: 0.056906`, `R2: -0.043390`.
- **5-Day Direction (`upgrade_model.py`, `HistGradientBoostingClassifier`):** Test Accuracy: `52.0379%`, `ROC-AUC: 0.5213`.
