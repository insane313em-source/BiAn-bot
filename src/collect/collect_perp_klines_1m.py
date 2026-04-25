import time
import os
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from binance.client import Client

SYMBOLS = ["BTCUSDT", "ETHUSDT"]
INTERVAL = Client.KLINE_INTERVAL_1MINUTE

# 以脚本位置推导项目根目录：.../src/collect/collect_xxx.py -> parents[2] = 项目根
ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "raw" / "spot_perp"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def load_last_ts(symbol: str):
    # 兼容两种命名：
    # 1) perp_klines_1m_{symbol}_YYYYMMDD_HHMMSS.parquet
    # 2) perp_klines_1m_YYYYMMDD.parquet（你现在磁盘里这种）
    files = sorted(OUT_DIR.glob(f"perp_klines_1m_{symbol}_*.parquet"))
    if files:
        df = pd.read_parquet(files[-1])
        return df.loc[df["symbol"] == symbol, "ts"].max() if "symbol" in df.columns else df["ts"].max()

    files2 = sorted(OUT_DIR.glob("perp_klines_1m_*.parquet"))
    if not files2:
        return None
    df2 = pd.read_parquet(files2[-1])
    if "symbol" in df2.columns:
        v = df2.loc[df2["symbol"] == symbol, "ts"]
        return v.max() if len(v) else None
    return df2["ts"].max()

def get_client():
    # klines 是 public，但 binance SDK 有时仍会带签名逻辑；这里用 get 更稳
    api_key = os.environ.get("BINANCE_API_KEY", "").strip()
    api_secret = os.environ.get("BINANCE_API_SECRET", "").strip()
    return Client(api_key, api_secret)

def fetch(client: Client, symbol: str, start_ts_ms: int):
    kl = client.futures_klines(
        symbol=symbol,
        interval=INTERVAL,
        startTime=start_ts_ms,
        limit=1000,
    )
    rows = []
    for k in kl:
        rows.append({
            "ts": pd.to_datetime(k[0], unit="ms", utc=True),
            "symbol": symbol,
            "open": float(k[1]),
            "high": float(k[2]),
            "low": float(k[3]),
            "close": float(k[4]),
            "volume": float(k[5]),
        })
    return rows

def main():
    print(f"[collect-klines] started | out_dir={OUT_DIR}")
    client = get_client()

    while True:
        for symbol in SYMBOLS:
            last_ts = load_last_ts(symbol)
            if last_ts is None or pd.isna(last_ts):
                start_ms = int((datetime.now(timezone.utc).timestamp() - 3600) * 1000)
            else:
                start_ms = int(last_ts.timestamp() * 1000) + 60_000

            rows = fetch(client, symbol, start_ms)
            if not rows:
                continue

            df = pd.DataFrame(rows)
            out = OUT_DIR / f"perp_klines_1m_{symbol}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.parquet"
            df.to_parquet(out, index=False)
            print(f"[collect-klines] {symbol} wrote {len(df)} rows -> {out}")

        time.sleep(60)

if __name__ == "__main__":
    main()
