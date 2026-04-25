import os
import glob
import numpy as np
import pandas as pd

LABELS_GLOB = "data/labels/hit_labels/hit_labels_*.parquet"
KLINES_GLOB = "data/raw/spot_perp/perp_klines_1m_*.parquet"
QUOTES_GLOB = "data/raw/spot_perp/perp_quotes_*.parquet"

OUT_DIR = "data/features/training"


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def read_parquet_glob(pattern: str, columns=None) -> pd.DataFrame:
    files = sorted(glob.glob(pattern))
    if not files:
        raise RuntimeError(f"No parquet files match pattern: {pattern}")
    dfs = []
    for p in files:
        dfs.append(pd.read_parquet(p, columns=columns) if columns else pd.read_parquet(p))
    return pd.concat(dfs, ignore_index=True)


def add_ts_ns(df: pd.DataFrame, col: str = "ts") -> pd.DataFrame:
    """
    给 df 添加统一尺度 join key: ts_ns (int64, epoch ns)
    兼容原始 ts 是 ms 或 ns。
    """
    s = pd.to_datetime(df[col], utc=True)
    x = s.astype("int64")

    # 判断数量级：ms ~ 1e12-1e13, ns ~ 1e18
    med = int(np.median(x.dropna().to_numpy())) if len(x.dropna()) else 0
    if med < 10**14:  # 认为是 ms
        x = x * 1_000_000

    df[col] = s
    df["ts_ns"] = x
    return df


def normalize_for_asof(df: pd.DataFrame) -> pd.DataFrame:
    """
    pandas merge_asof 的坑点：
    - 即使有 by=，也要求 left/right 在 on=ts_ns 上全局排序（不能因为分组切换导致 ts 回跳）
    所以我们必须按 [ts_ns, symbol] 排序，而不是 [symbol, ts_ns]。
    """
    # 去重：同一 symbol 同一 ts_ns 保留最后
    df = df.drop_duplicates(subset=["symbol", "ts_ns"], keep="last")

    # 关键：全局按 ts_ns 排序
    df = df.sort_values(["ts_ns", "symbol"], kind="mergesort").reset_index(drop=True)
    return df


def load_klines() -> pd.DataFrame:
    df = read_parquet_glob(KLINES_GLOB)
    df = add_ts_ns(df, "ts")

    # 为了计算 rolling，先按 symbol, ts 排
    df = df.sort_values(["symbol", "ts_ns"]).reset_index(drop=True)

    df["log_ret"] = (
        df.groupby("symbol")["close"]
        .apply(lambda s: np.log(s / s.shift(1)))
        .reset_index(level=0, drop=True)
    )

    df["rv_1m"] = (
        df.groupby("symbol")["log_ret"]
        .rolling(1, min_periods=1).std()
        .reset_index(level=0, drop=True)
    )
    df["rv_5m"] = (
        df.groupby("symbol")["log_ret"]
        .rolling(5, min_periods=5).std()
        .reset_index(level=0, drop=True)
    )
    df["rv_15m"] = (
        df.groupby("symbol")["log_ret"]
        .rolling(15, min_periods=15).std()
        .reset_index(level=0, drop=True)
    )

    out = df[["ts", "ts_ns", "symbol", "rv_1m", "rv_5m", "rv_15m"]]
    return normalize_for_asof(out)


def load_quotes_spread() -> pd.DataFrame:
    df = read_parquet_glob(QUOTES_GLOB, columns=["ts", "symbol", "spread"])
    df = add_ts_ns(df, "ts")

    # spread rolling 需要先按 symbol, ts 排
    df = df.sort_values(["symbol", "ts_ns"]).reset_index(drop=True)
    df["spread_mid"] = (
        df.groupby("symbol")["spread"]
        .rolling(10, min_periods=1).mean()
        .reset_index(level=0, drop=True)
    )

    out = df[["ts", "ts_ns", "symbol", "spread_mid"]]
    return normalize_for_asof(out)


def main():
    ensure_dir(OUT_DIR)

    # 1) labels
    labels = read_parquet_glob(LABELS_GLOB)
    labels = add_ts_ns(labels, "ts")

    # 几何特征
    labels["abs_delta"] = labels["delta"].abs()
    labels["delta_over_sqrtT"] = labels["delta"] / np.sqrt(labels["T_minutes"].astype(float))

    labels = normalize_for_asof(labels)

    # 2) klines
    kl = load_klines()

    # 3) merge labels + klines（on=ts_ns 必须全局有序）
    features = pd.merge_asof(
        labels,                   # 已按 ts_ns 全局排序
        kl,                       # 已按 ts_ns 全局排序
        on="ts_ns",
        by="symbol",
        direction="backward",
        tolerance=int(pd.Timedelta("2min").value),  # ns
    )

    features = normalize_for_asof(features)

    # 4) merge spread
    sp = load_quotes_spread()

    features = pd.merge_asof(
        features,                 # 已按 ts_ns 全局排序
        sp,                       # 已按 ts_ns 全局排序
        on="ts_ns",
        by="symbol",
        direction="backward",
        tolerance=int(pd.Timedelta("20s").value),   # ns
    )

    # 5) 清理 NaN
    # 数据量小：rv_15m 可能没有，先不强制
    features = features.dropna(subset=["rv_5m", "spread_mid"]).reset_index(drop=True)

    if features.empty:
        raise RuntimeError(
            "features is empty after merge/dropna. "
            "Most common原因：你K线历史不足5分钟（rv_5m为空）。先让K线采集跑10-20分钟再来。"
        )

    day = features["ts"].dt.strftime("%Y%m%d").iloc[0]
    out_path = os.path.join(OUT_DIR, f"features_{day}.parquet")
    features.to_parquet(out_path, index=False)

    print(f"[features] wrote {len(features):,} rows -> {out_path}")


if __name__ == "__main__":
    main()
