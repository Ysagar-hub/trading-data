from pathlib import Path
import pandas as pd

dfs = []
for p in sorted(Path("data").glob("*.csv")):
    try:
        df = pd.read_csv(p)
        if not df.empty:
            df["ticker"] = p.stem.split("_")[0]
            dfs.append(df)
    except Exception as e:
        print("Skip:", p.name, e)

out = pd.concat(dfs, ignore_index=True).drop_duplicates()
out.to_parquet("merged_2000_2021.parquet", index=False)
print("Done:", out.shape, "tickers:", out["ticker"].nunique())
