import pandas as pd

df = pd.read_parquet("merged_2000_2021.parquet")
print("Shape:", df.shape)
print("Columns:", list(df.columns))
print("\nDtypes & non-null:\n", df.dtypes)
print("\nMissing values:\n", df.isna().sum())
print("\nHead:\n", df.head(5))
print("\nTop 15 tickers by rows:\n", df["ticker"].value_counts().head(15))
