import numpy as np
import pandas as pd

df = pd.read_parquet("features_2000_2021.parquet")
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df = df.dropna(subset=["Date", "Close Price", "ticker"]).sort_values(["ticker", "Date"])

focus_tickers = ["SCB", "NABIL", "NICA", "NRIC", "NTC"]
available = [t for t in focus_tickers if t in set(df["ticker"].unique())]
tickers = available if available else df["ticker"].value_counts().head(10).index.tolist()

rows = []
for t in tickers:
    sub = df[df["ticker"] == t].copy()
    if len(sub) < 2:
        continue
    start_p = sub["Close Price"].iloc[0]
    end_p = sub["Close Price"].iloc[-1]
    days = max((sub["Date"].iloc[-1] - sub["Date"].iloc[0]).days, 1)
    years = days / 365.25

    total_ret = (end_p / start_p - 1.0) if start_p > 0 else np.nan
    cagr = ((end_p / start_p) ** (1.0 / years) - 1.0) if (start_p > 0 and end_p > 0 and years > 0) else np.nan
    ann_vol = sub["return_1d"].std() * np.sqrt(252)
    max_dd = sub["drawdown_pct"].min() if "drawdown_pct" in sub.columns else np.nan
    total_amt = sub["Total Traded Amount"].sum() if "Total Traded Amount" in sub.columns else np.nan

    rows.append({
        "ticker": t,
        "rows": len(sub),
        "start_date": sub["Date"].iloc[0].date(),
        "end_date": sub["Date"].iloc[-1].date(),
        "start_close": round(start_p, 2),
        "end_close": round(end_p, 2),
        "total_return_pct": round(total_ret * 100, 2) if pd.notna(total_ret) else np.nan,
        "cagr_pct": round(cagr * 100, 2) if pd.notna(cagr) else np.nan,
        "ann_vol_pct": round(ann_vol * 100, 2) if pd.notna(ann_vol) else np.nan,
        "max_drawdown_pct": round(max_dd * 100, 2) if pd.notna(max_dd) else np.nan,
        "total_traded_amount": total_amt,
    })

summary = pd.DataFrame(rows).sort_values("total_traded_amount", ascending=False)
summary.to_csv("ticker_summary.csv", index=False)
print(summary.to_string(index=False))
print("\nSaved ticker_summary.csv")
