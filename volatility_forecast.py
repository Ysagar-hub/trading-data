import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_parquet("features_2000_2021.parquet")
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=["Date", "Close Price", "return_1d", "ticker"]).sort_values(["ticker", "Date"]).reset_index(drop=True)

g = df.groupby("ticker", group_keys=False)
df["sq_ret_1d"] = df["return_1d"] ** 2
df["target_next_sq_ret"] = g["sq_ret_1d"].shift(-1)

for lag in [1, 2, 3, 5, 10]:
    df[f"lag_sq_ret_{lag}"] = g["sq_ret_1d"].shift(lag)

feature_cols = [
    c for c in [
        "lag_sq_ret_1", "lag_sq_ret_2", "lag_sq_ret_3", "lag_sq_ret_5", "lag_sq_ret_10",
        "intraday_range_pct", "vol_21", "vol_63", "drawdown_pct",
    ] if c in df.columns
]

model_df = df.dropna(subset=["target_next_sq_ret"]).copy()
cutoff_date = model_df["Date"].quantile(0.80)

train_df = model_df[model_df["Date"] <= cutoff_date]
test_df = model_df[model_df["Date"] > cutoff_date]

pipe = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    RidgeCV(alphas=np.logspace(-2, 4, 25)),
)
pipe.fit(train_df[feature_cols], train_df["target_next_sq_ret"])
pred = np.clip(pipe.predict(test_df[feature_cols]), 0, None)

rmse = np.sqrt(mean_squared_error(test_df["target_next_sq_ret"], pred))
mae = mean_absolute_error(test_df["target_next_sq_ret"], pred)
r2 = r2_score(test_df["target_next_sq_ret"], pred)

print(f"Volatility Baseline (Next Squared Return) | RMSE: {rmse:.6f} | MAE: {mae:.6f} | R2: {r2:.4f}")
