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

for lag in [1, 2, 3, 5, 10]:
    df[f"lag_ret_{lag}"] = g["return_1d"].shift(lag)

df["ret_mean_5"] = g["return_1d"].transform(lambda s: s.shift(1).rolling(5, min_periods=2).mean())
df["ret_mean_21"] = g["return_1d"].transform(lambda s: s.shift(1).rolling(21, min_periods=5).mean())

sma21_safe = df["sma_21"].replace(0, np.nan) if "sma_21" in df.columns else pd.Series(np.nan, index=df.index)
sma63_safe = df["sma_63"].replace(0, np.nan) if "sma_63" in df.columns else pd.Series(np.nan, index=df.index)

df["close_to_sma21"] = (df["Close Price"] / sma21_safe) - 1.0
df["close_to_sma63"] = (df["Close Price"] / sma63_safe) - 1.0

# Target: next-period 1-day return
df["target_next_ret_1d"] = g["return_1d"].shift(-1)

feature_cols = [
    c for c in [
        "lag_ret_1", "lag_ret_2", "lag_ret_3", "lag_ret_5", "lag_ret_10",
        "ret_mean_5", "ret_mean_21",
        "intraday_range_pct", "vol_21", "vol_63",
        "close_to_sma21", "close_to_sma63", "drawdown_pct",
    ] if c in df.columns
]

model_df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["target_next_ret_1d"]).copy()

cutoff_date = model_df["Date"].quantile(0.80)
train_df = model_df[model_df["Date"] <= cutoff_date]
test_df = model_df[model_df["Date"] > cutoff_date]

X_train = train_df[feature_cols].replace([np.inf, -np.inf], np.nan)
y_train = train_df["target_next_ret_1d"]
X_test = test_df[feature_cols].replace([np.inf, -np.inf], np.nan)
y_test = test_df["target_next_ret_1d"]

pipe = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    RidgeCV(alphas=np.logspace(-2, 4, 25)),
)
pipe.fit(X_train, y_train)
pred = pipe.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, pred))
mae = mean_absolute_error(y_test, pred)
r2 = r2_score(y_test, pred)
dir_acc = (np.sign(pred) == np.sign(y_test)).mean()

print(f"Train rows: {len(train_df)}, Test rows: {len(test_df)} (cutoff: {cutoff_date.date()})")
print(f"RidgeCV Alpha: {pipe.named_steps['ridgecv'].alpha_:.4f}")
print(f"Test RMSE: {rmse:.6f} | MAE: {mae:.6f} | R2: {r2:.6f} | Directional Acc: {dir_acc:.4%}")

try:
    import lightgbm as lgb
    lgbm = lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.03,
        num_leaves=31,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm.fit(X_train.fillna(0), y_train)
    lgb_pred = lgbm.predict(X_test.fillna(0))
    lgb_rmse = np.sqrt(mean_squared_error(y_test, lgb_pred))
    lgb_mae = mean_absolute_error(y_test, lgb_pred)
    lgb_dir = (np.sign(lgb_pred) == np.sign(y_test)).mean()
    print(f"LightGBM Test RMSE: {lgb_rmse:.6f} | MAE: {lgb_mae:.6f} | Directional Acc: {lgb_dir:.4%}")
except ImportError:
    print("LightGBM not installed; RidgeCV baseline completed.")
