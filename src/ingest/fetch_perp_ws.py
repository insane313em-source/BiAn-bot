import asyncio
import json
import os
from datetime import datetime, timezone

import pyarrow as pa
import pyarrow.parquet as pq
import websockets

SYMBOLS = ["btcusdt", "ethusdt"]
OUT_DIR = "data/raw/spot_perp"

WS_BASE = "wss://fstream.binance.com/stream?streams="

# 每次写入间隔（秒）
FLUSH_EVERY_SECONDS = 1

schema = pa.schema([
    ("ts", pa.timestamp("ms", tz="UTC")),
    ("symbol", pa.string()),
    ("bid", pa.float64()),
    ("ask", pa.float64()),
    ("mid", pa.float64()),
    ("spread", pa.float64()),
    ("source", pa.string()),
])


def utc_now():
    return datetime.now(timezone.utc)


def minute_tag(dt: datetime) -> str:
    return dt.strftime("%Y%m%d_%H%M")


def final_path_for_minute(dt: datetime) -> str:
    tag = minute_tag(dt)
    return os.path.join(OUT_DIR, f"perp_quotes_{tag}.parquet")


def temp_path_for_minute(dt: datetime) -> str:
    tag = minute_tag(dt)
    return os.path.join(OUT_DIR, f"perp_quotes_{tag}.partial")


class MinuteParquetWriter:
    def __init__(self):
        self.current_tag = None
        self.writer = None
        self.temp_path = None
        self.final_path = None

    def _roll_if_needed(self, dt: datetime):
        tag = minute_tag(dt)
        if self.current_tag != tag:
            self.close()  # close previous minute file
            self.current_tag = tag
            os.makedirs(OUT_DIR, exist_ok=True)
            self.temp_path = temp_path_for_minute(dt)
            self.final_path = final_path_for_minute(dt)
            # 覆盖写（分钟级文件，不需要追加）
            self.writer = pq.ParquetWriter(self.temp_path, schema, compression="zstd")
            print(f"[writer] open minute file: {self.final_path}")

    def write_rows(self, rows):
        if not rows:
            return
        now = utc_now()
        self._roll_if_needed(now)
        table = pa.Table.from_pylist(rows, schema=schema)
        self.writer.write_table(table)

    def close(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None
            # 原子 rename：partial -> parquet（Windows 上也可用）
            try:
                if self.temp_path and os.path.exists(self.temp_path):
                    # 若 final 已存在，先删（极少发生：重启同一分钟）
                    if self.final_path and os.path.exists(self.final_path):
                        os.remove(self.final_path)
                    os.replace(self.temp_path, self.final_path)
                    print(f"[writer] finalized: {self.final_path}")
            except Exception as e:
                print(f"[writer] finalize error: {e!r}")
            self.temp_path = None
            self.final_path = None


async def consume_book_ticker():
    streams = "/".join([f"{s}@bookTicker" for s in SYMBOLS])
    url = WS_BASE + streams

    writer = MinuteParquetWriter()
    last_flush = utc_now()
    latest = {}

    print("[ws] connecting:", url)

    while True:
        try:
            async with websockets.connect(url, ping_interval=20, ping_timeout=20) as ws:
                print("[ws] connected")
                async for msg in ws:
                    data = json.loads(msg)
                    payload = data.get("data", {})
                    if not payload:
                        continue

                    symbol = payload.get("s")  # BTCUSDT
                    bid = float(payload.get("b"))
                    ask = float(payload.get("a"))
                    mid = (bid + ask) / 2.0
                    spread = ask - bid

                    latest[symbol] = {
                        "ts": utc_now(),
                        "symbol": symbol,
                        "bid": bid,
                        "ask": ask,
                        "mid": mid,
                        "spread": spread,
                        "source": "binance_perp_ws_bookTicker",
                    }

                    now = utc_now()
                    if (now - last_flush).total_seconds() >= FLUSH_EVERY_SECONDS:
                        # 每秒写一次：两条（BTC/ETH）= 每分钟约 120 行
                        writer.write_rows(list(latest.values()))
                        last_flush = now

        except Exception as e:
            print(f"[ws] error: {e!r} -> reconnect in 3s")
            await asyncio.sleep(3)
        finally:
            # 确保断线也会 finalize 当前分钟文件
            writer.close()


def main():
    asyncio.run(consume_book_ticker())


if __name__ == "__main__":
    main()
