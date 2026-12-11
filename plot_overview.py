from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

out_dir = Path("charts")
out_dir.mkdir(exist_ok=True)

df = pd.read_parquet("features_2000_2021.parquet")
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df = df.dropna(subset=["Date", "Close Price", "ticker"]).sort_values(["ticker", "Date"])

focus_tickers = ["SCB", "NABIL", "NICA", "NRIC", "NTC"]
available = [t for t in focus_tickers if t in set(df["ticker"].unique())]
tickers = available[:4] if available else df["ticker"].value_counts().head(4).index.tolist()

for t in tickers:
    sub = df[df["ticker"] == t]
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    fig.suptitle(f"{t} Historical Overview (2000-2021)", fontsize=13)

    axes[0].plot(sub["Date"], sub["Close Price"], label="Close Price", linewidth=1.2)
    if "sma_21" in sub.columns:
        axes[0].plot(sub["Date"], sub["sma_21"], label="SMA 21", linewidth=0.9, alpha=0.85)
    if "sma_63" in sub.columns:
        axes[0].plot(sub["Date"], sub["sma_63"], label="SMA 63", linewidth=0.9, alpha=0.85)
    axes[0].set_ylabel("Price")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[0].grid(True, alpha=0.25)

    if "vol_21" in sub.columns:
        axes[1].plot(sub["Date"], sub["vol_21"], label="Vol 21d", linewidth=1.0)
    if "vol_63" in sub.columns:
        axes[1].plot(sub["Date"], sub["vol_63"], label="Vol 63d", linewidth=1.0, alpha=0.8)
    axes[1].set_ylabel("Rolling Std")
    axes[1].legend(loc="upper left", fontsize=8)
    axes[1].grid(True, alpha=0.25)

    if "drawdown_pct" in sub.columns:
        axes[2].fill_between(sub["Date"], sub["drawdown_pct"] * 100, 0, alpha=0.45)
    axes[2].set_ylabel("Drawdown (%)")
    axes[2].set_xlabel("Date")
    axes[2].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_dir / f"{t}_overview.png", dpi=140)
    plt.close(fig)

print("Saved charts in:", out_dir.resolve())
