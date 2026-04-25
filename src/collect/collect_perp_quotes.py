import os
import time
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from binance.client import Client

SYMBOLS = ["BTCUSDT", "ETHUSDT"]

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "raw" / "spot_perp"
OUT_DIR.mkdir(parents=True, exist_ok=True)

API_KEY = os.environ.get("BINANCE_API_KEY", "").strip()
API_SECRET = os.environ.get("BINANCE_API_SECRET", "").strip()
client = Client(API_KEY, API_SECRET)

def fetch_once(symbol):
    book = client.futures_order_book(symbol=symbol, limit=5)
    bid = float(book["bids"][0][0])
    ask = float(book["asks"][0][0])
    mid = (bid + ask) / 2.0
    return {"ts": datetime.now(timezone.utc), "symbol": symbol, "bid": bid, "ask": ask, "mid": mid}

def main():
    print(f"[collect-quotes] started | out_dir={OUT_DIR}")
    buf = []
    last_flush = time.time()

    while True:
        for sym in SYMBOLS:
            try:
                buf.append(fetch_once(sym))
            except Exception as e:
                print(f"[collect-quotes] error {sym}: {e}")

        now = time.time()
        if now - last_flush >= 30 and buf:
            df = pd.DataFrame(buf)
            ts_str = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            out = OUT_DIR / f"perp_quotes_{ts_str}.parquet"
            df.to_parquet(out, index=False)
            print(f"[collect-quotes] wrote {len(df)} rows -> {out}")
            buf.clear()
            last_flush = now

        time.sleep(1.5)

if __name__ == "__main__":
    main()
