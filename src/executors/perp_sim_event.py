import os, json, time
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta, timezone

@dataclass
class PerpEventPlan:
    symbol: str
    side: str            # "UP" -> LONG, "DOWN" -> SHORT
    T_minutes: int
    delta: float
    entry_price: float
    target_price: float
    stop_price: float
    expires_at_utc: str
    p_blend: float
    p_hist: float
    p_model: float
    hist_n: int
    wilson_lo: float
    wilson_hi: float

def utc_now():
    return datetime.now(timezone.utc)

def round_price(symbol: str, px: float) -> float:
    # 简化：先不做精确 tickSize。后面接 exchangeInfo 自动对齐
    return float(px)

def build_plan_from_card(card: dict, entry_price: float) -> PerpEventPlan:
    sym = card["symbol"]
    side = card["side"]
    T = int(card["T_minutes"])
    d = float(card["delta"])

    if side == "UP":
        target = entry_price * (1 + d)
        stop = entry_price * (1 - d)
    else:
        target = entry_price * (1 - d)
        stop = entry_price * (1 + d)

    exp = utc_now() + timedelta(minutes=T)

    return PerpEventPlan(
        symbol=sym,
        side=side,
        T_minutes=T,
        delta=d,
        entry_price=round_price(sym, entry_price),
        target_price=round_price(sym, target),
        stop_price=round_price(sym, stop),
        expires_at_utc=exp.isoformat(),
        p_blend=float(card["p_blend"]),
        p_hist=float(card["p_hist"]),
        p_model=float(card["p_model"]),
        hist_n=int(card["hist_n"]),
        wilson_lo=float(card["wilson_lo"]),
        wilson_hi=float(card["wilson_hi"]),
    )

def save_plan(plan: PerpEventPlan, path="data/reports/perp_event_plan.json"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(plan), f, ensure_ascii=False, indent=2)
    return path

def format_plan(plan: PerpEventPlan) -> str:
    direction = "做多(LONG)" if plan.side == "UP" else "做空(SHORT)"
    return (
        "【永续模拟事件：交易计划（Dry-run，不下单）】\n"
        f"标的：{plan.symbol}\n"
        f"方向：{direction}\n"
        f"窗口：{plan.T_minutes} 分钟（到期：{plan.expires_at_utc}）\n"
        f"事件阈值：{plan.delta*100:.2f}%\n\n"
        f"入场参考价：{plan.entry_price:.4f}\n"
        f"止盈目标价：{plan.target_price:.4f}\n"
        f"止损价格：{plan.stop_price:.4f}\n\n"
        f"融合概率 p_blend：{plan.p_blend:.3f}\n"
        f"历史胜率 p_hist：{plan.p_hist:.3f}（n={plan.hist_n}, Wilson[{plan.wilson_lo:.3f},{plan.wilson_hi:.3f}]）\n"
        f"模型概率 p_model：{plan.p_model:.3f}\n\n"
        "下一步：确认后可执行（place_perp_order.py 将要求输入 YES 才会下单）\n"
    )
