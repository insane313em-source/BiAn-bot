import os
import glob
import pandas as pd

RAW_GLOB = "data/raw/spot_perp/perp_quotes_20251227_*.parquet"
OUT_PATH = "data/derived/quotes_compacted_20251227.parquet"

# 只取必要列，省内存
COLS = ["ts", "symbol", "mid"]

def main():
    files = sorted(glob.glob(RAW_GLOB))
    if not files:
        raise RuntimeError(f"No files match {RAW_GLOB}")

    dfs = []
    good = 0
    bad = 0

    for p in files:
        try:
            df = pd.read_parquet(p, columns=COLS)
            if len(df) == 0:
                continue
            dfs.append(df)
            good += 1
        except Exception:
            # 某些文件可能是写到一半的坏 parquet，跳过
            bad += 1

    print(f"[compact] files total={len(files)} good={good} bad={bad}")

    if not dfs:
        raise RuntimeError("No readable parquet rows found.")

    all_df = pd.concat(dfs, ignore_index=True)
    all_df["ts"] = pd.to_datetime(all_df["ts"], utc=True)

    # 排序 + 去重（同一symbol同一ts保留最后一条）
    all_df = all_df.sort_values(["symbol", "ts"]).drop_duplicates(["symbol", "ts"], keep="last")
    all_df = all_df.reset_index(drop=True)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    all_df.to_parquet(OUT_PATH, index=False)
    print(f"[compact] wrote rows={len(all_df):,} -> {OUT_PATH}")

    # 打印每个symbol的行数，确认不是只有几行
    print(all_df.groupby("symbol").size())

if __name__ == "__main__":
    main()
