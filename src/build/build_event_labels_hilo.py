import os
import glob
from datetime import datetime, timezone

import numpy as np
import pandas as pd

RAW_GLOB = "data/raw/spot_perp/perp_klines_1m_*.parquet"
OUT_DIR = "data/labels/event_labels_hilo"

# 你要的事件合约窗口（分钟）
T_LIST = [10, 30, 60, 1440]  # 24h = 1440
# 先固定 0.10%，后续可加更多 delta 做“自适应阈值”
DELTA_LIST = [0.001]

SYMBOLS = {"BTCUSDT", "ETHUSDT"}


def utc_today_tag():
    return datetime.now(timezone.utc).strftime("%Y%m%d")


def _ensure_utc_ts(s: pd.Series) -> pd.Series:
    # 正确处理 tz-aware / tz-naive datetime
    if pd.api.types.is_datetime64_any_dtype(s):
        ts = pd.to_datetime(s, utc=True)
    else:
        ts = pd.to_datetime(s, utc=True, errors="coerce")
    return ts



def load_klines() -> pd.DataFrame:
    files = sorted(glob.glob(RAW_GLOB))
    if not files:
        raise RuntimeError(f"No kline parquet found: {RAW_GLOB}")

    # 读所有文件，但只取必要列（如果你的列名不同，按 0) 的输出告诉我我改）
    dfs = []
    for p in files:
        df = pd.read_parquet(p)
        # 兼容常见列名：ts 或 open_time
        if "ts" not in df.columns:
            if "open_time" in df.columns:
                df = df.rename(columns={"open_time": "ts"})
            elif "openTime" in df.columns:
                df = df.rename(columns={"openTime": "ts"})
            else:
                raise RuntimeError(f"Cannot find ts column in {p}. cols={list(df.columns)}")

        # 兼容 symbol 列名
        if "symbol" not in df.columns:
            if "s" in df.columns:
                df = df.rename(columns={"s": "symbol"})
            else:
                raise RuntimeError(f"Cannot find symbol column in {p}. cols={list(df.columns)}")

        need = ["ts", "symbol", "open", "high", "low", "close"]
        missing = [c for c in need if c not in df.columns]
        if missing:
            raise RuntimeError(f"Missing columns {missing} in {p}. cols={list(df.columns)}")

        df = df[need].copy()
        dfs.append(df)

    out = pd.concat(dfs, ignore_index=True)

    # 标准化
    out["ts"] = _ensure_utc_ts(out["ts"])
    out = out.dropna(subset=["ts"])

    # 只保留 BTC/ETH
    out = out[out["symbol"].isin(SYMBOLS)].copy()

    # 去重 + 排序
    out = out.sort_values(["symbol", "ts"]).drop_duplicates(["symbol", "ts"], keep="last")

    # 转 float（防止是字符串）
    for c in ["open", "high", "low", "close"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=["open", "high", "low", "close"])

    return out


def build_labels_for_symbol(df_sym: pd.DataFrame) -> pd.DataFrame:
    """
    严格触达定义（1m 高低点路径）：
      entry = 当前分钟 open
      UP: max(high[t+1 ... t+T]) >= entry*(1+delta)
      DOWN: min(low[t+1 ... t+T]) <= entry*(1-delta)

    注意：我们从下一分钟开始算未来路径，避免“当前分钟 high/low”把当下就触达算进去（更贴近你下单后未来走势）。
    """
    df_sym = df_sym.sort_values("ts").reset_index(drop=True)

    ts = df_sym["ts"].to_numpy()
    entry = df_sym["open"].to_numpy(dtype=np.float64)
    high = df_sym["high"].to_numpy(dtype=np.float64)
    low = df_sym["low"].to_numpy(dtype=np.float64)

    n = len(df_sym)
    rows = []

    # 未来窗口用“shift(-1)”后 rolling，避免把当前分钟算进未来
    s_high_future = pd.Series(high).shift(-1)
    s_low_future = pd.Series(low).shift(-1)

    for T in T_LIST:
        # future max/min over next T minutes
        # rolling 在正向上是“往后不方便”，我们用反转 rolling 技巧
        # 先取 future series（已经 shift -1），再反转做 rolling
        max_f = (
            s_high_future[::-1]
            .rolling(window=T, min_periods=T)
            .max()[::-1]
            .to_numpy(dtype=np.float64)
        )
        min_f = (
            s_low_future[::-1]
            .rolling(window=T, min_periods=T)
            .min()[::-1]
            .to_numpy(dtype=np.float64)
        )

        valid = ~np.isnan(max_f) & ~np.isnan(min_f)
        if not valid.any():
            continue

        for delta in DELTA_LIST:
            up_barrier = entry * (1.0 + delta)
            dn_barrier = entry * (1.0 - delta)

            hit_up = (max_f >= up_barrier) & valid
            hit_dn = (min_f <= dn_barrier) & valid

            # 只输出 valid 行（末尾不足 T 的不输出）
            idx = np.where(valid)[0]
            # UP rows
            rows.append(pd.DataFrame({
                "ts": ts[idx],
                "symbol": df_sym["symbol"].iloc[0],
                "side": "UP",
                "T_minutes": T,
                "delta": delta,
                "entry": entry[idx],
                "barrier": up_barrier[idx],
                "hit": hit_up[idx].astype(np.int8),
            }))
            # DOWN rows
            rows.append(pd.DataFrame({
                "ts": ts[idx],
                "symbol": df_sym["symbol"].iloc[0],
                "side": "DOWN",
                "T_minutes": T,
                "delta": delta,
                "entry": entry[idx],
                "barrier": dn_barrier[idx],
                "hit": hit_dn[idx].astype(np.int8),
            }))

    if not rows:
        return pd.DataFrame(columns=["ts","symbol","side","T_minutes","delta","entry","barrier","hit"])

    return pd.concat(rows, ignore_index=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    df = load_klines()
    print(f"[hilo-labels] loaded rows={len(df):,} symbols={df['symbol'].value_counts().to_dict()}")
    print(f"[hilo-labels] ts range: {df['ts'].min()} -> {df['ts'].max()}")

    outs = []
    for sym in sorted(df["symbol"].unique()):
        part = build_labels_for_symbol(df[df["symbol"] == sym])
        print(f"[hilo-labels] {sym} rows={len(part):,} positives={int(part['hit'].sum()):,}")
        outs.append(part)

    out = pd.concat(outs, ignore_index=True)
    # 再次排序
    out = out.sort_values(["symbol","ts","side","T_minutes","delta"]).reset_index(drop=True)

    out_path = os.path.join(OUT_DIR, f"event_labels_hilo_{utc_today_tag()}.parquet")
    out.to_parquet(out_path, index=False)
    print(f"[hilo-labels] wrote -> {out_path} rows={len(out):,} positives={int(out['hit'].sum()):,}")

    # 简单诊断：每个 T 的命中率
    g = out.groupby(["symbol","side","T_minutes","delta"])["hit"].mean().sort_values(ascending=False)
    print("\n[hilo-labels] top hit-rates:")
    print(g.head(20))


if __name__ == "__main__":
    main()
