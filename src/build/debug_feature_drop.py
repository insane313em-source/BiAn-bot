import numpy as np
import pandas as pd
import glob

LABELS_PATH = "data/labels/hit_labels/hit_labels_20251227_compacted.parquet"
KLINES_GLOB = "data/raw/spot_perp/perp_klines_1m_*.parquet"

def add_ts_ns(df, col="ts"):
    s = pd.to_datetime(df[col], utc=True)
    x = s.astype("int64")
    med = int(np.median(x.dropna().to_numpy())) if len(x.dropna()) else 0
    if med < 10**14:
        x = x * 1_000_000
    df[col] = s
    df["ts_ns"] = x
    return df

def normalize_for_asof(df):
    # 注意：只去掉 (symbol, ts_ns) 重复，不动其它列
    df = df.drop_duplicates(subset=["symbol","ts_ns"], keep="last")
    df = df.sort_values(["ts_ns","symbol"], kind="mergesort").reset_index(drop=True)
    return df

def read_klines():
    files = sorted(glob.glob(KLINES_GLOB))
    if not files:
        raise RuntimeError("No kline files")
    df = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    df = add_ts_ns(df, "ts")

    df = df.sort_values(["symbol","ts_ns"]).reset_index(drop=True)
    df["log_ret"] = (
        df.groupby("symbol")["close"]
        .apply(lambda s: np.log(s / s.shift(1)))
        .reset_index(level=0, drop=True)
    )
    df["rv_5m"] = (
        df.groupby("symbol")["log_ret"]
        .rolling(5, min_periods=5).std()
        .reset_index(level=0, drop=True)
    )
    out = df[["ts","ts_ns","symbol","rv_5m"]]
    return normalize_for_asof(out)

def main():
    labels = pd.read_parquet(LABELS_PATH)
    labels["hit"] = labels["hit"].astype(bool)
    print("[L0] labels rows:", len(labels), "positives:", int(labels["hit"].sum()))

    # 先看看正样本在哪些组合上（top 10）
    top = (
        labels.groupby(["delta","T_minutes","symbol","side"])["hit"]
        .mean().sort_values(ascending=False).head(10)
    )
    print("\n[L0] top hit-rate groups:\n", top.to_string())

    labels = add_ts_ns(labels, "ts")

    # 关键对账 1：normalize 会不会把 hit=1 全杀掉？
    labels_n = normalize_for_asof(labels)
    print("\n[L1] after normalize rows:", len(labels_n), "positives:", int(labels_n["hit"].sum()))

    # 看看 normalize 后 hit 是否还存在同样的 top 组合（只看 hit=1 的数量分布）
    pos_groups = (
        labels_n[labels_n["hit"]]
        .groupby(["delta","T_minutes","symbol","side"])
        .size()
        .sort_values(ascending=False)
        .head(10)
    )
    print("\n[L1] positive groups after normalize (top 10 counts):\n", pos_groups.to_string())

    kl = read_klines()
    print("\n[K] klines rows:", len(kl), "rv_5m NaNs:", int(kl["rv_5m"].isna().sum()))

    # 关键对账 2：merge 后正样本还有多少？
    merged = pd.merge_asof(
        labels_n,
        kl,
        on="ts_ns",
        by="symbol",
        direction="backward",
        tolerance=int(pd.Timedelta("2min").value),
    )
    print("\n[M] after merge rows:", len(merged), "positives:", int(merged["hit"].sum()))
    print("[M] rv_5m NaNs:", int(merged["rv_5m"].isna().sum()))

    # 关键对账 3：dropna(rv_5m) 后正样本还有多少？
    dropped = merged.dropna(subset=["rv_5m"]).reset_index(drop=True)
    print("\n[D] after dropna(rv_5m) rows:", len(dropped), "positives:", int(dropped["hit"].sum()))

    # 如果 merge 之后 positives=0，输出几个正样本在 merge 时的“最近kline间隔”诊断
    # 做法：取 labels_n 中 hit=1 的样本，和 kl 用更大 tolerance 尝试对齐，看看间隔
    pos = labels_n[labels_n["hit"]].copy()
    print("\n[POS] labels positives rows:", len(pos))
    if len(pos) > 0:
        merged_wide = pd.merge_asof(
            pos,
            kl,
            on="ts_ns",
            by="symbol",
            direction="backward",
            tolerance=int(pd.Timedelta("60min").value),  # 放大诊断
            suffixes=("", "_k"),
        )
        # 注意：kline ts 列名是 'ts_k'（因为 kl 里也有 ts）
        if "ts_k" in merged_wide.columns:
            merged_wide["dt_sec"] = (merged_wide["ts"] - merged_wide["ts_k"]).dt.total_seconds()
            print("\n[POS] dt_sec describe (labels ts - matched kline ts):")
            print(merged_wide["dt_sec"].describe(percentiles=[0.5,0.9,0.99]).to_string())
        else:
            print("\n[POS] merged_wide columns:", merged_wide.columns.tolist())

if __name__ == "__main__":
    main()
