import os
import glob
import numpy as np
import pandas as pd

LABELS_PATH = "data/labels/hit_labels/hit_labels_20251227_compacted.parquet"
KLINES_GLOB = "data/raw/spot_perp/perp_klines_1m_*.parquet"
OUT_DIR = "data/features/training"


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def add_ts_ns(df: pd.DataFrame, col: str = "ts") -> pd.DataFrame:
    s = pd.to_datetime(df[col], utc=True)
    x = s.astype("int64")
    med = int(np.median(x.dropna().to_numpy())) if len(x.dropna()) else 0
    if med < 10**14:
        x = x * 1_000_000
    df[col] = s
    df["ts_ns"] = x
    return df


def sort_for_asof(df: pd.DataFrame) -> pd.DataFrame:
    # merge_asof 要求 on key 全局有序：按 [ts_ns, symbol]
    return df.sort_values(["ts_ns", "symbol"], kind="mergesort").reset_index(drop=True)


def read_klines() -> pd.DataFrame:
    files = sorted(glob.glob(KLINES_GLOB))
    if not files:
        raise RuntimeError(f"No klines files match: {KLINES_GLOB}")

    df = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    df = add_ts_ns(df, "ts")

    # rolling 需要按 symbol 内排序
    df = df.sort_values(["symbol", "ts_ns"]).reset_index(drop=True)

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
    df["rv_15m"] = (
        df.groupby("symbol")["log_ret"]
        .rolling(15, min_periods=15).std()
        .reset_index(level=0, drop=True)
    )

    out = df[["ts", "ts_ns", "symbol", "rv_5m", "rv_15m"]]

    # ✅ klines 可以去重：每分钟一条，(symbol, ts_ns) 应该唯一
    out = out.drop_duplicates(subset=["symbol", "ts_ns"], keep="last")
    out = sort_for_asof(out)
    return out


def main():
    ensure_dir(OUT_DIR)

    labels = pd.read_parquet(LABELS_PATH)
    labels["hit"] = labels["hit"].astype(bool)
    labels = add_ts_ns(labels, "ts")

    # ✅ labels 绝对不能按 (symbol, ts_ns) 去重，因为同一 ts 有多种 (delta,T,side)
    labels = sort_for_asof(labels)

    # 几何特征
    labels["abs_delta"] = labels["delta"].abs()
    labels["delta_over_sqrtT"] = labels["delta"] / np.sqrt(labels["T_minutes"].astype(float))

    kl = read_klines()

    out = pd.merge_asof(
        labels,
        kl,
        on="ts_ns",
        by="symbol",
        direction="backward",
        tolerance=int(pd.Timedelta("2min").value),
        suffixes=("", "_k"),
    )

    # 只要求 rv_5m（rv_15m 可能缺）
    out = out.dropna(subset=["rv_5m"]).reset_index(drop=True)

    out_path = os.path.join(OUT_DIR, "features_20251227_compacted.parquet")
    out.to_parquet(out_path, index=False)

    print(f"[features] wrote {len(out):,} rows -> {out_path}")
    pos = int(out["hit"].astype(int).sum())
    print(f"[features] positives={pos} / {len(out)}")


if __name__ == "__main__":
    main()
