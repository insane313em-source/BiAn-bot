import time
import requests

BASE = "https://fapi.binance.com"  # USDT-M Futures public base

def _get(url, params=None, timeout=10):
    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()

def get_futures_mark_price(symbol: str) -> float:
    """
    返回 UM Futures markPrice（更适合风控/触发）
    public endpoint, no api key needed
    """
    data = _get(f"{BASE}/fapi/v1/premiumIndex", params={"symbol": symbol})
    return float(data["markPrice"])

def get_futures_last_price(symbol: str) -> float:
    """
    返回 UM Futures last price（成交价）
    public endpoint, no api key needed
    """
    data = _get(f"{BASE}/fapi/v1/ticker/price", params={"symbol": symbol})
    return float(data["price"])

def get_best_bid_ask(symbol: str):
    """
    返回最优 bid/ask，用于估算滑点与确认 entry
    """
    data = _get(f"{BASE}/fapi/v1/ticker/bookTicker", params={"symbol": symbol})
    bid = float(data["bidPrice"])
    ask = float(data["askPrice"])
    return bid, ask

def get_entry_price(symbol: str, mode: str = "mark") -> float:
    """
    mode:
      - "mark": markPrice（推荐，稳定）
      - "last": last price
      - "mid": (bid+ask)/2
    """
    mode = mode.lower()
    if mode == "mark":
        return get_futures_mark_price(symbol)
    if mode == "last":
        return get_futures_last_price(symbol)
    if mode == "mid":
        bid, ask = get_best_bid_ask(symbol)
        return (bid + ask) / 2.0
    raise ValueError(f"Unknown mode: {mode}")
