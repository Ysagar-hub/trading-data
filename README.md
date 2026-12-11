# Historical Market Data Pipeline (2000–2021)

Automated Python pipeline to merge 415 historical CSV series (`2000-01-01` to `2021-12-31`) into Parquet and engineer time-series return, volatility, moving average, and liquidity features.

## Pipeline Steps
1. `python merge_data.py` — Merges CSV files from `data/` into `merged_2000_2021.parquet`.
2. `python inspect_merged.py` — Prints schema, missing values, and top tickers by row count.
3. `python build_features.py` — Sorts by `(ticker, Date)` and computes returns, log returns, intraday range, rolling SMAs/volatility, and drawdowns into `features_2000_2021.parquet`.
