import numpy as np
import pandas as pd

df = pd.read_parquet("merged_2000_2021.parquet")

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
for col in [
    "Total Transactions",
    "Total Traded Shares",
    "Total Traded Amount",
    "Max. Price",
    "Min. Price",
    "Close Price",
]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = (
    df.dropna(subset=["Date", "Close Price", "ticker"])
    .sort_values(["ticker", "Date"])
    .drop_duplicates(subset=["ticker", "Date"], keep="last")
    .reset_index(drop=True)
)

g = df.groupby("ticker", group_keys=False)

# Daily & log returns
df["return_1d"] = g["Close Price"].pct_change()
df["log_return_1d"] = np.log(df["Close Price"] / g["Close Price"].shift(1))

# Intraday range & VWAP approximation
df["intraday_range_pct"] = (df["Max. Price"] - df["Min. Price"]) / df["Min. Price"].replace(0, np.nan)
df["vwap_approx"] = df["Total Traded Amount"] / df["Total Traded Shares"].replace(0, np.nan)

# Moving averages & rolling volatility
for win in [7, 21, 63]:
    df[f"sma_{win}"] = g["Close Price"].transform(lambda s: s.rolling(win, min_periods=1).mean())
    df[f"vol_{win}"] = g["return_1d"].transform(lambda s: s.rolling(win, min_periods=max(2, win // 2)).std())

# Rolling max & drawdown
df["cum_max_close"] = g["Close Price"].cummax()
df["drawdown_pct"] = (df["Close Price"] - df["cum_max_close"]) / df["cum_max_close"].replace(0, np.nan)

df.to_parquet("features_2000_2021.parquet", index=False)
print("Saved features_2000_2021.parquet:", df.shape)
print("Date range:", df["Date"].min().date(), "to", df["Date"].max().date())
print("Top 10 tickers by total traded amount:")
top_amt = (
    df.groupby("ticker")["Total Traded Amount"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)
print(top_amt)
