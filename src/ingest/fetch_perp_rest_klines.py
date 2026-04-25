import os
import time
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Tuple

import requests
import pyarrow as pa
import pyarrow.parquet as pq

BASE_URL = "https://fapi.binance.com"
SYMBOLS = ["BTCUSDT", "ETHUSDT"]
INTERVAL = "1m"
LIMIT = 1500  # Binance 单次最多 1500 根
OUT_DIR = "data/raw/spot_perp"

# 每隔多久轮询一次（秒）。1m K 线，建议 10-20 秒轮询，避免错过
POLL_SECONDS = 15


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def day_path(prefix: str, day: datetime) -> str:
    ymd = day.strftime("%Y%m%d")
    return os.path.join(OUT_DIR, f"{prefix}_{ymd}.parquet")


class ParquetAppender:
    def __init__(self, schema: pa.Schema):
        self.schema = schema
        self.writer: pq.ParquetWriter | None = None
        self.current_path: str | None = None

    def _ensure_writer(self, path: str):
        if self.writer is None or self.current_path != path:
            if self.writer is not None:
                self.writer.close()
            os.makedirs(os.path.dirname(path), exist_ok=True)
            # 同日重启避免覆盖：加时间后缀
            if os.path.exists(path):
                base, ext = os.path.splitext(path)
                stamp = utc_now().strftime("%H%M%S")
                path = f"{base}_{stamp}{ext}"
            self.writer = pq.ParquetWriter(path, self.schema, compression="zstd")
            self.current_path = path
            print(f"[writer] writing to {path}")

    def append_rows(self, rows: List[Dict]):
        if not rows:
            return
        path = day_path("perp_klines_1m", utc_now())
        self._ensure_writer(path)
        table = pa.Table.from_pylist(rows, schema=self.schema)
        self.writer.write_table(table)

    def close(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None
            self.current_path = None


def fetch_klines(symbol: str, start_ms: int | None = None) -> List[List]:
    """
    GET /fapi/v1/klines
    返回数组，每条:
    [
      open_time, open, high, low, close, volume,
      close_time, quote_asset_volume, num_trades,
      taker_buy_base_vol, taker_buy_quote_vol, ignore
    ]
    """
    params = {
        "symbol": symbol,
        "interval": INTERVAL,
        "limit": LIMIT,
    }
    if start_ms is not None:
        params["startTime"] = start_ms

    r = requests.get(f"{BASE_URL}/fapi/v1/klines", params=params, timeout=10)
    r.raise_for_status()
    return r.json()


def ms_to_dt(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc)


def load_latest_open_time_ms(convention_state: Dict[str, int]) -> int | None:
    # 这里为了简单不从磁盘恢复状态：重启会从近LIMIT根拉起
    return None


def main():
    schema = pa.schema([
        ("ts", pa.timestamp("ms", tz="UTC")),  # kline open time
        ("symbol", pa.string()),
        ("open", pa.float64()),
        ("high", pa.float64()),
        ("low", pa.float64()),
        ("close", pa.float64()),
        ("volume", pa.float64()),
        ("source", pa.string()),
    ])
    appender = ParquetAppender(schema)

    # 为避免重复写入，维护每个symbol已写入的最新open_time(ms)
    last_open_ms: Dict[str, int] = {}

    print("[rest] start polling klines ...")

    try:
        while True:
            for sym in SYMBOLS:
                try:
                    # 如果我们有 last_open_ms，则从下一根开始拉
                    start_ms = None
                    if sym in last_open_ms:
                        start_ms = last_open_ms[sym] + 60_000  # 下一分钟

                    kl = fetch_klines(sym, start_ms=start_ms)

                    rows: List[Dict] = []
                    for item in kl:
                        open_time = int(item[0])
                        if sym in last_open_ms and open_time <= last_open_ms[sym]:
                            continue  # 去重
                        rows.append({
                            "ts": ms_to_dt(open_time),
                            "symbol": sym,
                            "open": float(item[1]),
                            "high": float(item[2]),
                            "low": float(item[3]),
                            "close": float(item[4]),
                            "volume": float(item[5]),
                            "source": "binance_perp_rest_klines_1m",
                        })

                    if rows:
                        # 更新last_open_ms为最后一条
                        last_open_ms[sym] = int(kl[-1][0])
                        appender.append_rows(rows)
                        print(f"[rest] {sym} wrote {len(rows)} rows, last={ms_to_dt(last_open_ms[sym]).isoformat()}")

                except Exception as e:
                    print(f"[rest] {sym} error: {e!r}")

            time.sleep(POLL_SECONDS)

    except KeyboardInterrupt:
        print("stopped by user")

    finally:
        appender.close()


if __name__ == "__main__":
    main()
