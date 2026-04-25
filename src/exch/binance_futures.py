import time
from dataclasses import dataclass
from typing import Any
from binance.client import Client

@dataclass
class Quote:
    bid: float
    ask: float
    mark: float

class BinanceFutures:
    def __init__(self, api_key: str, api_secret: str, testnet: bool = False):
        self.client = Client(api_key, api_secret)
        # python-binance: futures testnet 需要改 base url（不同版本略不同）
        if testnet:
            self.client.FUTURES_URL = "https://testnet.binancefuture.com/fapi"

        self._sync_time()

    def _sync_time(self):
        # 修复你遇到的 -1021 / ahead-of-server 问题
        server_time = self.client.futures_time()["serverTime"]  # ms
        local_time = int(time.time() * 1000)
        self.time_offset_ms = server_time - local_time

    def _ts(self) -> int:
        return int(time.time() * 1000 + self.time_offset_ms)

    def set_leverage(self, symbol: str, leverage: int):
        return self.client.futures_change_leverage(symbol=symbol, leverage=leverage, recvWindow=5000, timestamp=self._ts())

    def get_quote(self, symbol: str) -> Quote:
        book = self.client.futures_order_book(symbol=symbol, limit=5)
        bid = float(book["bids"][0][0])
        ask = float(book["asks"][0][0])
        mp = self.client.futures_mark_price(symbol=symbol)
        mark = float(mp["markPrice"])
        return Quote(bid=bid, ask=ask, mark=mark)

    def fetch_klines_1m(self, symbol: str, limit: int = 500) -> list[list[Any]]:
        # futures klines: interval="1m"
        return self.client.futures_klines(symbol=symbol, interval="1m", limit=limit)

    def position_risk(self, symbol: str):
        return self.client.futures_position_information(symbol=symbol, recvWindow=5000, timestamp=self._ts())

    def market_order(self, symbol: str, side: str, qty: float):
        # side: BUY (long), SELL (short)
        return self.client.futures_create_order(
            symbol=symbol,
            side=side,
            type="MARKET",
            quantity=qty,
            recvWindow=5000,
            timestamp=self._ts()
        )

    def stop_market(self, symbol: str, side: str, stop_price: float, qty: float):
        # side 是平仓方向：若持有多单，需要 SELL 止损；空单需要 BUY 止损
        return self.client.futures_create_order(
            symbol=symbol,
            side=side,
            type="STOP_MARKET",
            stopPrice=str(stop_price),
            closePosition="false",
            quantity=qty,
            recvWindow=5000,
            timestamp=self._ts(),
            workingType="MARK_PRICE"
        )

    def take_profit_market(self, symbol: str, side: str, tp_price: float, qty: float):
        return self.client.futures_create_order(
            symbol=symbol,
            side=side,
            type="TAKE_PROFIT_MARKET",
            stopPrice=str(tp_price),
            closePosition="false",
            quantity=qty,
            recvWindow=5000,
            timestamp=self._ts(),
            workingType="MARK_PRICE"
        )
