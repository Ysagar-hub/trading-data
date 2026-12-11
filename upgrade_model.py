import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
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
df["vol_ratio_21_63"] = df["vol_21"] / df["vol_63"].replace(0, np.nan) if {"vol_21", "vol_63"}.issubset(df.columns) else np.nan

sma21_safe = df["sma_21"].replace(0, np.nan) if "sma_21" in df.columns else pd.Series(np.nan, index=df.index)
sma63_safe = df["sma_63"].replace(0, np.nan) if "sma_63" in df.columns else pd.Series(np.nan, index=df.index)
df["close_to_sma21"] = (df["Close Price"] / sma21_safe) - 1.0
df["close_to_sma63"] = (df["Close Price"] / sma63_safe) - 1.0

# 5-day forward return & binary direction target
df["target_ret_5d"] = (g["Close Price"].shift(-5) / df["Close Price"].replace(0, np.nan)) - 1.0
df["target_up_5d"] = (df["target_ret_5d"] > 0).astype(int)

feature_cols = [
    c for c in [
        "lag_ret_1", "lag_ret_2", "lag_ret_3", "lag_ret_5", "lag_ret_10",
        "ret_mean_5", "ret_mean_21", "vol_ratio_21_63",
        "intraday_range_pct", "vol_21", "vol_63",
        "close_to_sma21", "close_to_sma63", "drawdown_pct",
    ] if c in df.columns
]

model_df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["target_ret_5d"]).copy()
cutoff_date = model_df["Date"].quantile(0.80)

train_df = model_df[model_df["Date"] <= cutoff_date]
test_df = model_df[model_df["Date"] > cutoff_date]

X_train = train_df[feature_cols].replace([np.inf, -np.inf], np.nan)
X_test = test_df[feature_cols].replace([np.inf, -np.inf], np.nan)

# Regression on 5-day return
reg = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    RidgeCV(alphas=np.logspace(-2, 4, 25)),
)
reg.fit(X_train, train_df["target_ret_5d"])
pred_5d = reg.predict(X_test)
print(
    f"5d Return RidgeCV | RMSE: {np.sqrt(mean_squared_error(test_df['target_ret_5d'], pred_5d)):.6f} | "
    f"MAE: {mean_absolute_error(test_df['target_ret_5d'], pred_5d):.6f} | "
    f"R2: {r2_score(test_df['target_ret_5d'], pred_5d):.6f}"
)

# Binary classification on 5-day direction
clf = HistGradientBoostingClassifier(
    max_iter=150,
    learning_rate=0.05,
    max_leaf_nodes=31,
    random_state=42,
)
clf.fit(X_train, train_df["target_up_5d"])
proba_up = clf.predict_proba(X_test)[:, 1]
pred_up = (proba_up >= 0.5).astype(int)

print(
    f"5d Direction HGB | Accuracy: {accuracy_score(test_df['target_up_5d'], pred_up):.4%} | "
    f"ROC-AUC: {roc_auc_score(test_df['target_up_5d'], proba_up):.4f}"
)
