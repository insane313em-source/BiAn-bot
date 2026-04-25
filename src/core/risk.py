import math
import numpy as np

def true_range(high, low, prev_close):
    return max(high - low, abs(high - prev_close), abs(low - prev_close))

def atr_from_klines(klines: list[list], atr_len: int = 14) -> float:
    """
    klines: futures_klines raw. index: 2=high, 3=low, 4=close
    """
    highs = [float(k[2]) for k in klines]
    lows  = [float(k[3]) for k in klines]
    closes= [float(k[4]) for k in klines]

    if len(closes) < atr_len + 2:
        return float("nan")

    trs = []
    for i in range(1, len(closes)):
        tr = true_range(highs[i], lows[i], closes[i-1])
        trs.append(tr)

    # simple ATR
    atr = np.mean(trs[-atr_len:])
    return float(atr)

def calc_qty_from_risk(entry: float, stop: float, risk_budget_usdt: float, notional_cap_usdt: float) -> float:
    """
    qty * |entry-stop| ~= risk_budget
    also cap notional to notional_cap_usdt
    """
    dist = abs(entry - stop)
    if dist <= 0:
        return 0.0

    qty_risk = risk_budget_usdt / dist
    qty_cap = notional_cap_usdt / entry

    qty = min(qty_risk, qty_cap)
    # Binance quantity step 你后续要查 exchangeInfo 做 round_step；这里先粗暴 3 位
    qty = math.floor(qty * 1000) / 1000.0
    return max(qty, 0.0)

def sl_tp_from_atr(entry: float, direction: str, atr: float, sl_mult: float, tp_r_mult: float):
    """
    direction: LONG / SHORT
    """
    if direction == "LONG":
        stop = entry - atr * sl_mult
        r = entry - stop
        tp = entry + r * tp_r_mult
    else:
        stop = entry + atr * sl_mult
        r = stop - entry
        tp = entry - r * tp_r_mult
    return float(stop), float(tp)
