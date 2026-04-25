import os
import json
import math
import time
from datetime import datetime, timezone

from dotenv import load_dotenv
load_dotenv(override=True)  # 强制用 .env 覆盖系统环境变量（避免 setx 干扰）

from binance.client import Client

from src.ingest.binance_public import get_best_bid_ask, get_futures_mark_price

PLAN_PATH = "data/reports/perp_event_plan.json"

# ===== risk / behavior =====
USDT_RISK_PER_TRADE = 5.0
LEVERAGE = 3
MAX_NOTIONAL_USDT = 200.0
SLIPPAGE_GUARD_BPS = 20

DRY_RUN = False        # ✅ 实盘前先 True；准备好后改 False
POLL_SEC = 2.0
RECV_WINDOW = 10000   # ms

LOG_PATH = "data/logs/perp_orders.jsonl"

# ===== guardrails =====
ALLOWED_SYMBOLS = {"BTCUSDT", "ETHUSDT"}
REQUIRE_FLAT_BOTH_SIDES = True   # Hedge：要求 LONG/SHORT 都为 0 才允许开新单


# ---------------- utils ----------------
def now_utc() -> datetime:
    return datetime.now(timezone.utc)

def now_utc_iso() -> str:
    return now_utc().isoformat()

def write_log(event: dict):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    payload = {"ts_utc": now_utc_iso(), **event}
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")

def load_plan() -> dict:
    with open(PLAN_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def parse_iso(ts: str) -> datetime:
    return datetime.fromisoformat(ts)

def clean_secret(x: str) -> str:
    x = (x or "").strip().strip('"').strip("'")
    # remove BOM / zero width
    x = x.replace("\ufeff", "").replace("\u200b", "")
    return x

def calc_qty(entry: float, stop: float) -> float:
    """
    固定风险：亏损≈|entry-stop|*qty
    qty=risk/move，且限制名义价值
    """
    move = abs(entry - stop)
    if move <= 0:
        raise ValueError("Invalid stop distance")

    qty = USDT_RISK_PER_TRADE / move
    notional = qty * entry
    if notional > MAX_NOTIONAL_USDT:
        qty = MAX_NOTIONAL_USDT / entry

    # 简单精度：3 位（后续可用 exchangeInfo 自动对齐 stepSize）
    qty = math.floor(qty * 1000) / 1000.0
    if qty <= 0:
        raise ValueError("qty <= 0 after rounding")
    return qty

def side_to_order(plan_side: str) -> str:
    # UP -> BUY 开 LONG；DOWN -> SELL 开 SHORT
    return "BUY" if plan_side == "UP" else "SELL"

def plan_to_position_side(plan_side: str) -> str:
    return "LONG" if plan_side == "UP" else "SHORT"

def opposite_order_side(order_side: str) -> str:
    return "SELL" if order_side == "BUY" else "BUY"

def sync_time(client: Client) -> int:
    """
    Fix Binance -1021 timestamp drift:
    python-binance uses client.timestamp_offset (ms).
    """
    server = client.futures_time()
    local_ms = int(time.time() * 1000)
    offset = int(server["serverTime"]) - local_ms
    client.timestamp_offset = offset
    return offset

def get_position_amt_hedge(client: Client, symbol: str, position_side: str) -> float:
    """
    Hedge mode：futures_position_information 返回 LONG/SHORT 两条。
    """
    pos = client.futures_position_information(symbol=symbol, recvWindow=RECV_WINDOW)
    for p in pos:
        if p.get("positionSide") == position_side:
            return float(p["positionAmt"])
    return 0.0

def pretty(plan, bid, ask, mark, entry_ref, qty) -> str:
    direction = "LONG" if plan["side"] == "UP" else "SHORT"
    return f"""
================ ORDER PREVIEW (PERP EVENT SIM / HEDGE / Client) ================
time_utc: {now_utc_iso()}
symbol:   {plan['symbol']}
posSide:  {direction}
T:        {plan['T_minutes']} min
delta:    {plan['delta']*100:.2f}%

entry_ref(now): {entry_ref:.4f}
target:         {plan['target_price']:.4f}
stop:           {plan['stop_price']:.4f}

market bid/ask: {bid:.4f} / {ask:.4f}
mark price:     {mark:.4f}

qty:         {qty}
notional~:    {qty*mark:.2f} USDT
leverage:     {LEVERAGE}x
risk_budget:  {USDT_RISK_PER_TRADE} USDT (approx)

NOTE:
- Will NOT place any order unless you type YES (case-insensitive)
- DRY_RUN={DRY_RUN}
===============================================================================
""".strip()


# ---------------- main ----------------
def main():
    plan = load_plan()
    sym = plan["symbol"]

    # guard: whitelist
    if sym not in ALLOWED_SYMBOLS:
        print(f"[guard] symbol not allowed: {sym}")
        write_log({"type": "abort", "reason": "symbol_not_allowed", "symbol": sym})
        return

    # price snapshot
    bid, ask = get_best_bid_ask(sym)
    mark = get_futures_mark_price(sym)
    entry_ref = ask if plan["side"] == "UP" else bid

    # guard: slippage
    diff_bps = abs(mark - entry_ref) / entry_ref * 10000
    if diff_bps > SLIPPAGE_GUARD_BPS:
        print(f"[guard] slippage too high: {diff_bps:.2f} bps > {SLIPPAGE_GUARD_BPS} bps. abort.")
        write_log({"type": "abort", "reason": "slippage_guard", "diff_bps": diff_bps})
        return

    qty = calc_qty(entry_ref, plan["stop_price"])
    print(pretty(plan, bid, ask, mark, entry_ref, qty))

    ans = input('Type "YES" to place the MARKET entry order, anything else to abort: ').strip()
    if ans.upper() != "YES":
        print("Abort.")
        write_log({"type": "abort", "reason": "user_abort", "input": ans})
        return

    if DRY_RUN:
        print("DRY_RUN is True -> not placing order. Set DRY_RUN=False when ready.")
        write_log({"type": "dry_run_confirmed", "symbol": sym, "qty": qty, "entry_ref": entry_ref})
        return

    # ---- load + clean secrets ----
    key = clean_secret(os.environ.get("BINANCE_API_KEY"))
    sec = clean_secret(os.environ.get("BINANCE_API_SECRET"))
    print("[auth] key_head:", key[:6], "key_len:", len(key), "sec_len:", len(sec))
    if len(key) < 20 or len(sec) < 20:
        raise RuntimeError("API key/secret looks too short; check your .env formatting")

    client = Client(api_key=key, api_secret=sec)

    # time sync to avoid -1021
    offset = sync_time(client)
    write_log({"type": "time_sync", "offset_ms": offset})

    # auth sanity check (so we never proceed with wrong key)
    try:
        acc = client.futures_account(recvWindow=RECV_WINDOW)
        print("[auth] futures_account OK. canTrade:", acc.get("canTrade"))
    except Exception as e:
        print("[auth] futures_account FAILED:", e)
        write_log({"type": "error", "where": "futures_account_check", "err": str(e)})
        return

    # Hedge mode params
    position_side = plan_to_position_side(plan["side"])  # "LONG" or "SHORT"
    order_side = side_to_order(plan["side"])             # "BUY" or "SELL"
    close_side = opposite_order_side(order_side)         # opposite

    # guard: require both sides flat
    if REQUIRE_FLAT_BOTH_SIDES:
        long_amt = get_position_amt_hedge(client, sym, "LONG")
        short_amt = get_position_amt_hedge(client, sym, "SHORT")
        if abs(long_amt) > 1e-12 or abs(short_amt) > 1e-12:
            print(f"[guard] existing positions on {sym}: LONG={long_amt}, SHORT={short_amt}. abort.")
            write_log({"type": "abort", "reason": "not_flat_position",
                       "symbol": sym, "LONG": long_amt, "SHORT": short_amt})
            return

    # set leverage
    client.futures_change_leverage(symbol=sym, leverage=LEVERAGE, recvWindow=RECV_WINDOW)

    write_log({
        "type": "submit",
        "symbol": sym,
        "order_side": order_side,
        "positionSide": position_side,
        "qty": qty,
        "entry_ref": entry_ref,
    })

    # 1) market entry
    entry_order = client.futures_create_order(
        symbol=sym,
        side=order_side,
        positionSide=position_side,
        type="MARKET",
        quantity=qty,
        recvWindow=RECV_WINDOW,
    )
    print("[order] entry:", entry_order)
    write_log({"type": "entry_resp", "resp": entry_order})

    # 2) TP
    tp_order = client.futures_create_order(
        symbol=sym,
        side=close_side,
        positionSide=position_side,
        type="TAKE_PROFIT_MARKET",
        stopPrice=str(plan["target_price"]),
        closePosition=True,
        workingType="MARK_PRICE",
        recvWindow=RECV_WINDOW,
    )
    print("[order] TP:", tp_order)
    write_log({"type": "tp_resp", "resp": tp_order})

    # 3) SL
    sl_order = client.futures_create_order(
        symbol=sym,
        side=close_side,
        positionSide=position_side,
        type="STOP_MARKET",
        stopPrice=str(plan["stop_price"]),
        closePosition=True,
        workingType="MARK_PRICE",
        recvWindow=RECV_WINDOW,
    )
    print("[order] SL:", sl_order)
    write_log({"type": "sl_resp", "resp": sl_order})

    # 4) expiry monitor
    expires_at = parse_iso(plan["expires_at_utc"])
    print(f"[monitor] expiry at {expires_at.isoformat()} (UTC). polling every {POLL_SEC}s")

    while True:
        if now_utc() >= expires_at:
            break
        time.sleep(POLL_SEC)

    # 5) expiry force close (only this positionSide)
    try:
        amt = get_position_amt_hedge(client, sym, position_side)
    except Exception as e:
        amt = 0.0
        write_log({"type": "warn", "where": "position_information", "err": str(e)})

    if abs(amt) > 1e-12:
        close_qty = math.floor(abs(amt) * 1000) / 1000.0
        try:
            close_order = client.futures_create_order(
                symbol=sym,
                side=close_side,
                positionSide=position_side,
                type="MARKET",
                quantity=close_qty,
                reduceOnly=True,
                recvWindow=RECV_WINDOW,
            )
            print("[expiry] forced close:", close_order)
            write_log({"type": "expiry_forced_close", "resp": close_order})
        except Exception as e:
            print("[expiry] close failed:", e)
            write_log({"type": "error", "where": "expiry_close", "err": str(e)})
    else:
        print("[expiry] no position to close.")
        write_log({"type": "expiry_no_position", "symbol": sym, "positionSide": position_side})

    # 6) cancel remaining open orders (TP/SL if still present)
    try:
        cancel = client.futures_cancel_all_open_orders(symbol=sym, recvWindow=RECV_WINDOW)
        print("[expiry] cancel open orders:", cancel)
        write_log({"type": "cancel_open_orders", "resp": cancel})
    except Exception as e:
        print("[expiry] cancel open orders failed:", e)
        write_log({"type": "warn", "where": "cancel_open_orders", "err": str(e)})

    print("[done] event cycle finished.")


if __name__ == "__main__":
    main()
