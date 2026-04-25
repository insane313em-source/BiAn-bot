from __future__ import annotations

from typing import Any, Dict, List, Tuple


def _to_float(x: Any, default: float = 0.0) -> float:
    """
    Binance depth 返回的 price/qty 通常是字符串，例如 "87862.10"。
    这里统一转 float；失败则返回 default。
    """
    try:
        return float(x)
    except Exception:
        return default


def _normalize_levels(levels: List[List[Any]]) -> List[Tuple[float, float]]:
    """
    levels: [[price, qty], ...] 可能是 str / float 混合
    返回 [(price_float, qty_float), ...]
    """
    out: List[Tuple[float, float]] = []
    for lvl in levels or []:
        if not isinstance(lvl, (list, tuple)) or len(lvl) < 2:
            continue
        p = _to_float(lvl[0], 0.0)
        q = _to_float(lvl[1], 0.0)
        if q <= 0:
            continue
        out.append((p, q))
    return out


def orderbook_imbalance(orderbook: Dict[str, Any], depth: int = 5) -> float:
    """
    Order Book Imbalance (OBI) in [-1, +1]:
      OBI = (sum_bid_qty - sum_ask_qty) / (sum_bid_qty + sum_ask_qty)

    - Binance depth 的 bids/asks 默认是字符串
    - 本函数会自动转换为 float
    - 空盘口返回 0.0
    """
    bids_raw = (orderbook or {}).get("bids", [])
    asks_raw = (orderbook or {}).get("asks", [])

    bids = _normalize_levels(bids_raw)[:depth]
    asks = _normalize_levels(asks_raw)[:depth]

    bid_vol = sum(q for _, q in bids)
    ask_vol = sum(q for _, q in asks)
    denom = bid_vol + ask_vol
    if denom <= 0:
        return 0.0
    return (bid_vol - ask_vol) / denom
