# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import glob
import json
import math
import datetime as dt
from typing import Dict, Any, Optional, Tuple

import pandas as pd

from src.app.signal_log import load_indexed_by_id, append_jsonl

# === 配置 ===
SIGNALS_PATH = "data/logs/event_signals_30m.jsonl"
OUTCOMES_PATH = "data/logs/event_outcomes_30m.jsonl"
KLINE_GLOB = "data/raw/spot_perp/perp_klines_1m_*.parquet"

# 你的事件定义（保持与 run_30m_gate 一致）
WINDOW_MIN = 30

def _parse_iso(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))

def _abs(p: str) -> str:
    return os.path.join(os.getcwd(), p)

def _load_klines(symbol: str, t0: dt.datetime, t1: dt.datetime) -> Optional[pd.DataFrame]:
    files = sorted(glob.glob(_abs(KLINE_GLOB)))
    if not files:
        return None
    # 取最近一些文件，避免读太多（根据你的写入频率可调）
    files = files[-500:]

    df = pd.read_parquet(files, columns=["ts", "symbol", "high", "low", "close"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    df = df.dropna(subset=["ts"])
    df = df[df["symbol"] == symbol].copy()
    if len(df) == 0:
        return None

    mask = (df["ts"] >= pd.Timestamp(t0)) & (df["ts"] <= pd.Timestamp(t1))
    df = df[mask].sort_values("ts")
    if len(df) == 0:
        return None
    return df

def _judge_event_hit(
    df: pd.DataFrame,
    entry: float,
    delta: float,
    side: str,
) -> Tuple[Optional[bool], Dict[str, Any]]:
    """
    side: "UP" or "DN"
    - UP 赢：窗口内 max(high) >= entry*(1+delta)
    - DN 赢：窗口内 min(low)  <= entry*(1-delta)
    """
    if df is None or len(df) == 0 or entry <= 0:
        return None, {"reason": "no_kline_rows"}

    hi = float(df["high"].max())
    lo = float(df["low"].min())

    up_bar = float(entry) * (1.0 + float(delta))
    dn_bar = float(entry) * (1.0 - float(delta))

    if side == "UP":
        hit = hi >= up_bar
        return bool(hit), {"hi": hi, "lo": lo, "barrier": up_bar}
    else:
        hit = lo <= dn_bar
        return bool(hit), {"hi": hi, "lo": lo, "barrier": dn_bar}

def main():
    signals = load_indexed_by_id(_abs(SIGNALS_PATH))
    outcomes = load_indexed_by_id(_abs(OUTCOMES_PATH))

    now = dt.datetime.now(dt.timezone.utc)
    wrote = 0

    for sid, s in signals.items():
        if sid in outcomes:
            continue

        # 取必须字段
        symbol = s.get("symbol")
        side = s.get("chosen_side")
        t0_iso = s.get("t0_utc")
        entry = float(s.get("mark", 0.0))
        delta = float(s.get("delta", 0.001))

        if not (symbol and side and t0_iso):
            continue

        t0 = _parse_iso(t0_iso)
        t1 = t0 + dt.timedelta(minutes=WINDOW_MIN)

        # 还没到期就别判
        if now < (t1 + dt.timedelta(minutes=1)):
            continue

        df = _load_klines(symbol, t0, t1)
        hit, extra = _judge_event_hit(df, entry=entry, delta=delta, side=side)

        if hit is None:
            # 没有足够 k 线，先不写 outcome，等下次再跑
            continue

        out = {
            "signal_id": sid,
            "ts_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "symbol": symbol,
            "window_min": WINDOW_MIN,
            "delta": delta,
            "chosen_side": side,
            "t0_utc": t0_iso,
            "t1_utc": t1.isoformat(timespec="seconds"),
            "entry": entry,
            "hit": int(hit),
            "extra": extra,
        }
        append_jsonl(_abs(OUTCOMES_PATH), out)
        wrote += 1

    print(f"[grade] done. wrote={wrote} (new outcomes)")

if __name__ == "__main__":
    main()
