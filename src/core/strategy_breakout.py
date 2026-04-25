from dataclasses import dataclass
from typing import Optional
import numpy as np
from .risk import atr_from_klines, sl_tp_from_atr

@dataclass
class Signal:
    symbol: str
    direction: str     # LONG / SHORT
    entry_ref: float   # 用于计算 stop/tp 的参考价格（一般用 mark）
    stop: float
    take_profit: float
    atr: float
    reason: str

def breakout_signal(symbol: str, klines_1m: list[list], quote_mark: float,
                    lookback_min: int = 15,
                    atr_len: int = 14,
                    sl_mult: float = 1.2,
                    tp_r_mult: float = 1.5) -> Optional[Signal]:
    """
    最简单的：突破最近 lookback_min 根 1m K 线的 high/low
    """
    if len(klines_1m) < max(lookback_min + 2, atr_len + 2):
        return None

    # recent window (exclude latest forming bar if you want; 这里简单取最后 lookback_min 根)
    window = klines_1m[-lookback_min:]
    highs = [float(k[2]) for k in window]
    lows  = [float(k[3]) for k in window]

    hh = float(np.max(highs))
    ll = float(np.min(lows))

    atr = atr_from_klines(klines_1m, atr_len=atr_len)
    if not np.isfinite(atr) or atr <= 0:
        return None

    # 用 mark 与 hh/ll 比较（你也可以用 last close）
    if quote_mark > hh:
        direction = "LONG"
        entry_ref = quote_mark
        stop, tp = sl_tp_from_atr(entry_ref, direction, atr, sl_mult, tp_r_mult)
        return Signal(symbol, direction, entry_ref, stop, tp, atr, reason=f"breakout_up > HH({lookback_min}m)")
    if quote_mark < ll:
        direction = "SHORT"
        entry_ref = quote_mark
        stop, tp = sl_tp_from_atr(entry_ref, direction, atr, sl_mult, tp_r_mult)
        return Signal(symbol, direction, entry_ref, stop, tp, atr, reason=f"breakout_down < LL({lookback_min}m)")
    return None
