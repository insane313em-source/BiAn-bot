# -*- coding: utf-8 -*-
"""
30m 事件合约 · 轮询门控引擎（手动确认 + 超时作废继续轮询）

本版本修复/增强：
✅ VolShock 不再误报：区分
   - no_kline_files_match_glob（glob 没匹配到文件）
   - symbol_not_found_in_recent_klines_after_filter（文件有，但最近窗口过滤后没有该symbol）
   - no_volume_col / too_few_rows / ema_zero
✅ K线读取更稳：从“最新往前”拼，直到凑够该symbol所需行数
✅ 输出同屏：当前时间/信号时间/截止时间/剩余秒数 + 当前价格(mark/bid/ask) + UP/DN TP/SL
✅ EXECUTE 时询问 YES/NO；YES 写入订单历史；NO 放弃并继续轮询；超时自动作废继续轮询
"""

from __future__ import annotations

import os
import json
import time
import glob
import math
import argparse
import datetime as dt
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import requests
import numpy as np
import pandas as pd

try:
    from scipy.stats import beta as _beta_dist  # type: ignore
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


# =========================
# 参数区
# =========================

T_MINUTES = 30
DELTA = 0.001  # 0.10%

PAYOUT_BY_T = {10: 1.80, 30: 1.85, 60: 1.85, 1440: 1.85}
FEE = 0.0

SIGNAL_TTL_SEC = 60
REFRESH_SEC = 15
MAX_WAIT_MIN = 10

OBI_RECHECK_SEC = 10
OBI_SAMPLE_INTERVAL = 1.0
OBI_DEPTH = 5
OBI_THRESHOLD = 0.15
OBI_REQUIRE_PASSES = 8

CI_MAX_WIDTH = 0.12

MAX_POS_PCT = 0.05
STAKE_USDT = 100.0

LABELS_GLOB = "data/labels/event_labels_hilo/event_labels_hilo_*.parquet"
KLINE_GLOB  = "data/raw/spot_perp/perp_klines_1m_*.parquet"

ORDERS_LOG  = "data/logs/event_orders_30m.jsonl"
SIGNALS_LOG = "data/logs/event_signals_30m.jsonl"

BINANCE_FAPI = "https://fapi.binance.com"


# =========================
# 时间工具
# =========================

def now_utc() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)

def fmt_utc(ts: dt.datetime) -> str:
    return ts.strftime("%Y-%m-%d %H:%M:%S UTC")


# =========================
# 市场快照（公共API）
# =========================

@dataclass
class MarketSnapshot:
    symbol: str
    ts_utc: dt.datetime
    mark: float
    bid: float
    ask: float
    orderbook: Dict[str, List[List[float]]]

def _http_get_json(url: str, params: dict, timeout: float = 8.0) -> dict:
    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()

def get_depth(symbol: str, limit: int = 5) -> Dict[str, List[List[float]]]:
    j = _http_get_json(f"{BINANCE_FAPI}/fapi/v1/depth", params={"symbol": symbol, "limit": limit})
    bids = [[float(p), float(q)] for p, q in j.get("bids", [])]
    asks = [[float(p), float(q)] for p, q in j.get("asks", [])]
    return {"bids": bids, "asks": asks}

def get_book_ticker(symbol: str) -> Tuple[float, float]:
    j = _http_get_json(f"{BINANCE_FAPI}/fapi/v1/ticker/bookTicker", params={"symbol": symbol})
    return float(j["bidPrice"]), float(j["askPrice"])

def get_mark_price(symbol: str) -> float:
    j = _http_get_json(f"{BINANCE_FAPI}/fapi/v1/premiumIndex", params={"symbol": symbol})
    return float(j["markPrice"])

def get_market_snapshot(symbol: str, depth_limit: int = 5) -> MarketSnapshot:
    ob = get_depth(symbol, limit=depth_limit)
    bid, ask = get_book_ticker(symbol)
    mark = get_mark_price(symbol)
    return MarketSnapshot(
        symbol=symbol,
        ts_utc=now_utc(),
        mark=mark,
        bid=bid,
        ask=ask,
        orderbook=ob,
    )

def orderbook_imbalance(orderbook: Dict[str, List[List[float]]], depth: int = 5) -> float:
    bids = orderbook.get("bids", [])[:depth]
    asks = orderbook.get("asks", [])[:depth]
    bid_vol = float(sum(q for _, q in bids))
    ask_vol = float(sum(q for _, q in asks))
    denom = bid_vol + ask_vol
    if denom <= 0:
        return 0.0
    return (bid_vol - ask_vol) / denom


# =========================
# K线：更稳的读取 & VolShock
# =========================

def load_recent_klines(symbol: str, need_rows: int = 200) -> pd.DataFrame:
    """
    更稳：从最新文件往前拼接，直到凑够 need_rows 行（按symbol过滤后）。
    避免“最近文件刚好都是另一个symbol”导致过滤后为空。
    """
    files = sorted(glob.glob(KLINE_GLOB))
    if not files:
        return pd.DataFrame()

    parts: List[pd.DataFrame] = []
    got = 0

    for p in reversed(files):  # 最新 -> 更早
        try:
            df = pd.read_parquet(p)
        except Exception:
            continue

        if "symbol" in df.columns:
            df = df[df["symbol"] == symbol]

        if df.empty:
            continue

        parts.append(df)
        got += len(df)
        if got >= need_rows:
            break

    if not parts:
        return pd.DataFrame()

    out = pd.concat(reversed(parts), ignore_index=True)  # 恢复时间顺序
    if "ts" in out.columns:
        out = out.sort_values("ts")
    if len(out) > need_rows:
        out = out.iloc[-need_rows:].copy()
    return out

def volume_shock_from_klines(symbol: str) -> Tuple[float, str]:
    """
    VolShock = 最近1分钟成交量 / 近60分钟EMA
    note 会精确说明 fallback 原因
    """
    any_files = sorted(glob.glob(KLINE_GLOB))
    if not any_files:
        return 1.0, "fallback(no_kline_files_match_glob)"

    df = load_recent_klines(symbol, need_rows=120)

    if df.empty:
        # 文件有，但最近拼出来的窗口过滤后没有该symbol
        return 1.0, "fallback(symbol_not_found_in_recent_klines_after_filter)"

    if "volume" not in df.columns:
        return 1.0, f"fallback(no_volume_col cols={list(df.columns)})"

    if len(df) < 20:
        return 1.0, f"fallback(too_few_rows(n={len(df)}))"

    vol = df["volume"].astype(float).values
    v_last = float(vol[-1])

    N = min(60, len(vol))
    alpha = 2.0 / (N + 1.0)
    ema = 0.0
    for x in vol[-N:]:
        ema = alpha * float(x) + (1 - alpha) * ema

    if ema <= 1e-12:
        return 1.0, "fallback(ema_zero)"

    return (v_last / ema), f"ok(rows={len(df)}, col=volume)"


# =========================
# Bayes：p_wave + 95%CI
# =========================

def pick_latest_labels_file() -> Optional[str]:
    files = sorted(glob.glob(LABELS_GLOB))
    return files[-1] if files else None

@dataclass
class BayesProb:
    p: float
    ci_lo: float
    ci_hi: float
    n: int
    hits: int

def beta_posterior(hits: int, n: int, a0: float = 1.0, b0: float = 1.0) -> BayesProb:
    if n <= 0:
        return BayesProb(p=0.5, ci_lo=0.0, ci_hi=1.0, n=0, hits=0)

    a = a0 + hits
    b = b0 + (n - hits)
    p_mean = a / (a + b)

    if _HAS_SCIPY:
        lo = float(_beta_dist.ppf(0.025, a, b))
        hi = float(_beta_dist.ppf(0.975, a, b))
    else:
        var = (a * b) / (((a + b) ** 2) * (a + b + 1))
        sd = math.sqrt(max(1e-12, var))
        lo = max(0.0, p_mean - 1.96 * sd)
        hi = min(1.0, p_mean + 1.96 * sd)

    return BayesProb(p=float(p_mean), ci_lo=lo, ci_hi=hi, n=int(n), hits=int(hits))

def load_event_bayes(symbol: str, side: str, T_minutes: int, delta: float) -> Tuple[BayesProb, str]:
    path = pick_latest_labels_file()
    if not path:
        return beta_posterior(0, 0), "fallback(no_labels_file)"

    df = pd.read_parquet(path)
    side_map = {"UP": {"UP"}, "DN": {"DN", "DOWN"}}
    valid_sides = side_map.get(side, {side})

    need_cols = {"symbol", "side", "T_minutes", "delta", "hit"}
    if not need_cols.issubset(set(df.columns)):
        return beta_posterior(0, 0), f"fallback(labels_schema_mismatch cols={list(df.columns)})"

    sub = df[
        (df["symbol"] == symbol)
        & (df["T_minutes"].astype(int) == int(T_minutes))
        & (df["delta"].astype(float) == float(delta))
        & (df["side"].isin(valid_sides))
    ].copy()

    if sub.empty:
        return beta_posterior(0, 0), "fallback(no_rows_for_combo)"

    hit = sub["hit"].astype(bool)
    n = int(len(hit))
    hits = int(hit.sum())
    bp = beta_posterior(hits, n)
    return bp, f"ok(file={os.path.basename(path)}, n={n}, hits={hits})"


# =========================
# EV & 强度
# =========================

def calc_ev(p: float, payout: float, fee: float = 0.0) -> float:
    return p * payout - 1.0 - fee

def momentum_from_klines(symbol: str) -> Tuple[float, float, str]:
    df = load_recent_klines(symbol, need_rows=10)
    if df.empty or "close" not in df.columns:
        return 0.0, 0.0, "fallback(no_close_or_empty)"
    c = df["close"].astype(float).values
    if len(c) < 4:
        return 0.0, 0.0, f"fallback(too_few_close(n={len(c)}))"
    ret_1m = float(c[-1] / c[-2] - 1.0)
    ret_3m = float(c[-1] / c[-4] - 1.0)
    return ret_1m, ret_3m, "ok"

def strength_score(side: str, obi_now: float, obi_pass_ratio: float, volshock: float, ret_1m: float, ret_3m: float) -> Tuple[int, Dict[str, float]]:
    score = 50.0
    explain: Dict[str, float] = {}

    if side == "UP":
        v = 25.0 * max(0.0, min(1.0, (obi_now - 0.0)))
        score += v
        explain["obi_align"] = v
    else:
        v = 25.0 * max(0.0, min(1.0, (-obi_now - 0.0)))
        score += v
        explain["obi_align"] = v

    recheck_bonus = 15.0 * max(0.0, min(1.0, obi_pass_ratio))
    score += recheck_bonus
    explain["recheck_bonus"] = recheck_bonus

    vs = max(0.0, min(1.0, (volshock - 1.0) / 2.0))
    vol_bonus = 8.0 * vs
    score += vol_bonus
    explain["vol_bonus"] = vol_bonus

    mom = 0.0
    if side == "UP":
        mom = max(0.0, ret_1m) + 0.5 * max(0.0, ret_3m)
    else:
        mom = max(0.0, -ret_1m) + 0.5 * max(0.0, -ret_3m)
    mom_bonus = 10.0 * min(1.0, mom / 0.001)
    score += mom_bonus
    explain["mom_bonus"] = mom_bonus

    score = max(0.0, min(100.0, score))
    return int(round(score)), explain


# =========================
# 复核：OBI 连续站队
# =========================

@dataclass
class RecheckResult:
    passes: int
    total: int
    ratio: float
    series: List[float]
    stats: Dict[str, float]

def poll_obi_series(symbol: str, seconds: int, depth: int, side: str) -> RecheckResult:
    total = int(max(1, seconds / OBI_SAMPLE_INTERVAL))
    series: List[float] = []
    passes = 0
    for _ in range(total):
        try:
            ms = get_market_snapshot(symbol, depth_limit=depth)
            obi = orderbook_imbalance(ms.orderbook, depth=depth)
        except Exception:
            obi = 0.0
        series.append(float(obi))

        ok = (obi > OBI_THRESHOLD) if side == "UP" else (obi < -OBI_THRESHOLD)
        if ok:
            passes += 1
        time.sleep(OBI_SAMPLE_INTERVAL)

    arr = np.array(series, dtype=float)
    stats = {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "q10": float(np.quantile(arr, 0.10)),
        "q50": float(np.quantile(arr, 0.50)),
        "q90": float(np.quantile(arr, 0.90)),
    }
    ratio = passes / total
    return RecheckResult(passes=passes, total=total, ratio=float(ratio), series=series, stats=stats)


# =========================
# 候选
# =========================

@dataclass
class Candidate:
    symbol: str
    side: str
    payout: float
    bayes: BayesProb
    ev: float

    obi_now: float
    recheck: RecheckResult

    volshock: float
    volshock_note: str

    ret_1m: float
    ret_3m: float
    mom_note: str

    strength: int
    strength_explain: Dict[str, float]

    mark: float
    bid: float
    ask: float

    tp: float
    sl: float

    status: str
    reason: str

def build_candidate(symbol: str, side: str, payout: float) -> Candidate:
    bayes, _ = load_event_bayes(symbol, side, T_MINUTES, DELTA)
    ci_width = float(bayes.ci_hi - bayes.ci_lo)

    ev = calc_ev(bayes.p, payout, FEE)

    ms0 = get_market_snapshot(symbol, depth_limit=OBI_DEPTH)
    obi_now = orderbook_imbalance(ms0.orderbook, depth=OBI_DEPTH)

    recheck = poll_obi_series(symbol, seconds=OBI_RECHECK_SEC, depth=OBI_DEPTH, side=side)

    volshock, volshock_note = volume_shock_from_klines(symbol)
    ret_1m, ret_3m, mom_note = momentum_from_klines(symbol)

    strength, explain = strength_score(side, obi_now, recheck.ratio, volshock, ret_1m, ret_3m)

    if side == "UP":
        tp = ms0.mark * (1.0 + DELTA)
        sl = ms0.mark * (1.0 - DELTA)
    else:
        tp = ms0.mark * (1.0 - DELTA)
        sl = ms0.mark * (1.0 + DELTA)

    if ev <= 0:
        status = "SKIP"
        reason = "EV<=0（赔率下期望不为正）"
    elif ci_width > CI_MAX_WIDTH:
        status = "WAIT"
        reason = f"不确定性偏大（CI宽度={ci_width:.3f} > {CI_MAX_WIDTH:.3f}）"
    else:
        if recheck.passes >= OBI_REQUIRE_PASSES:
            status = "EXECUTE"
            reason = "门控通过（EV>0 + CI合格 + OBI连续复核通过）"
        else:
            status = "WAIT"
            reason = f"OBI连续复核未通过（{recheck.passes}/{recheck.total} < {OBI_REQUIRE_PASSES}）"

    return Candidate(
        symbol=symbol,
        side=side,
        payout=payout,
        bayes=bayes,
        ev=ev,
        obi_now=obi_now,
        recheck=recheck,
        volshock=volshock,
        volshock_note=volshock_note,
        ret_1m=ret_1m,
        ret_3m=ret_3m,
        mom_note=mom_note,
        strength=strength,
        strength_explain=explain,
        mark=ms0.mark,
        bid=ms0.bid,
        ask=ms0.ask,
        tp=tp,
        sl=sl,
        status=status,
        reason=reason,
    )


# =========================
# 输出 & 记录
# =========================

def suggest_position_pct(ev: float, strength: int) -> float:
    if ev <= 0:
        return 0.0
    ev_scale = max(0.0, min(1.0, ev / 0.6))
    s_scale  = max(0.0, min(1.0, strength / 100.0))
    pct = MAX_POS_PCT * ev_scale * s_scale
    return float(max(0.0, min(MAX_POS_PCT, pct)))

def write_jsonl(path: str, obj: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")

def choose_direction(up: Candidate, dn: Candidate) -> Tuple[Candidate, Candidate]:
    if up.status == "EXECUTE" and dn.status != "EXECUTE":
        return up, dn
    if dn.status == "EXECUTE" and up.status != "EXECUTE":
        return dn, up
    if up.status == "EXECUTE" and dn.status == "EXECUTE":
        return (up, dn) if up.strength >= dn.strength else (dn, up)
    return (up, dn) if up.ev >= dn.ev else (dn, up)

def print_time_block_with_price(signal_time: dt.datetime, expire_time: dt.datetime, now: dt.datetime,
                                mark: float, bid: float, ask: float,
                                tp_up: float, sl_up: float, tp_dn: float, sl_dn: float):
    ttl_left = max(0, int((expire_time - now).total_seconds()))
    print("时间与价格（同一屏提醒你别超时）")
    print(f"  当前时间      : {fmt_utc(now)}")
    print(f"  信号生成时间  : {fmt_utc(signal_time)}")
    print(f"  最晚下单时间  : {fmt_utc(expire_time)}")
    print(f"  剩余可执行时间: {ttl_left} 秒")
    if ttl_left <= 0:
        print("  ⛔ 已超时：信号作废（继续轮询）")
    elif ttl_left <= 10:
        print("  ⚠️ 警告：剩余 < 10 秒，若要下单请立刻决定")
    else:
        print("  ✅ 信号仍在有效期内")

    print(f"\n  当前价格(参考) : mark={mark:.2f}  bid={bid:.2f}  ask={ask:.2f}")
    print("  风控参考(仅提示，不等于事件合约自带)：")
    print(f"    UP 参考: TP={tp_up:.2f}  SL={sl_up:.2f}")
    print(f"    DN 参考: TP={tp_dn:.2f}  SL={sl_dn:.2f}")
    print("──────────────────────────────────────────────────────────────────────")

def print_candidate_detail(c: Candidate, chosen: bool):
    ci_width = c.bayes.ci_hi - c.bayes.ci_lo
    side_cn = "上涨偏向" if c.side == "UP" else "下跌偏向"
    chosen_txt = "（最终）" if chosen else ""

    pos_pct = suggest_position_pct(c.ev, c.strength)
    amt = STAKE_USDT * pos_pct

    rule = f"OBI > +{OBI_THRESHOLD:.2f}" if c.side == "UP" else f"OBI < -{OBI_THRESHOLD:.2f}"
    pass_ok = "🟢" if c.recheck.passes >= OBI_REQUIRE_PASSES else "🔴"
    last5 = "  ".join([f"{x:+.3f}" for x in c.recheck.series[-5:]])

    explain_txt = " ".join([f"{k}={v:+.2f}" for k, v in c.strength_explain.items()])

    print(f"\n—— 候选 {c.side}（{side_cn}）{chosen_txt} ——")
    print(f"状态: {c.status}（{c.reason}）")
    print(f"概率: p_wave={c.bayes.p:.3f}  95%CI=[{c.bayes.ci_lo:.3f},{c.bayes.ci_hi:.3f}]  CI宽度={ci_width:.3f}  n={c.bayes.n} hits={c.bayes.hits}")
    print(f"期望: EV={c.ev:+.3f}  (公式: p*payout-1, payout={c.payout:.2f})")
    print(f"盘口: OBI_now={c.obi_now:+.3f}  |  复核规则: {rule}  通过={c.recheck.passes}/{c.recheck.total}  需要≥{OBI_REQUIRE_PASSES} {pass_ok}")
    print("OBI 序列统计:")
    st = c.recheck.stats
    print(f"  mean={st['mean']:+.3f} std={st['std']:.3f} min={st['min']:+.3f} max={st['max']:+.3f}")
    print(f"  q10={st['q10']:+.3f} q50={st['q50']:+.3f} q90={st['q90']:+.3f}")
    print(f"  last5: {last5}")
    print(f"波动/动量: ret_1m={c.ret_1m*100:+.3f}%  ret_3m={c.ret_3m*100:+.3f}%  | note={c.mom_note}")
    print(f"量能: VolShock={c.volshock:.2f}x  | note={c.volshock_note}")
    print(f"方向强度: {c.strength:>3d}/100  | 解释: {explain_txt}")
    print(f"仓位建议: {pos_pct*100:.2f}%  ≈  {amt:.2f} USDT（上限 {MAX_POS_PCT*100:.1f}%）")
    print(f"价格: mark={c.mark:.2f}  bid={c.bid:.2f}  ask={c.ask:.2f}  |  TP={c.tp:.2f}  SL={c.sl:.2f}（TP/SL 为参考）")


# =========================
# 主循环
# =========================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT", help="BTCUSDT / ETHUSDT")
    ap.add_argument("--watch", action="store_true", help="开启轮询模式")
    ap.add_argument("--refresh", type=int, default=REFRESH_SEC)
    ap.add_argument("--max_wait_min", type=int, default=MAX_WAIT_MIN)
    args = ap.parse_args()

    symbol = args.symbol.strip().upper()
    payout = PAYOUT_BY_T.get(T_MINUTES, 1.85)

    def run_once_and_print_and_maybe_confirm() -> None:
        signal_time = now_utc()
        expire_time = signal_time + dt.timedelta(seconds=SIGNAL_TTL_SEC)

        up = build_candidate(symbol, "UP", payout)
        dn = build_candidate(symbol, "DN", payout)

        now = now_utc()
        chosen, _ = choose_direction(up, dn)

        print("\n🖥️  30 分钟事件合约 · 交易终端（实时 Binance + 连续复核 + 手动确认）")
        print("══════════════════════════════════════════════════════════════════════")
        print(f"标的: {symbol}  窗口: {T_MINUTES}m  阈值: {DELTA*100:.2f}%  payout={payout:.2f}")
        print("──────────────────────────────────────────────────────────────────────")

        print_time_block_with_price(
            signal_time=signal_time,
            expire_time=expire_time,
            now=now,
            mark=chosen.mark,
            bid=chosen.bid,
            ask=chosen.ask,
            tp_up=up.tp,
            sl_up=up.sl,
            tp_dn=dn.tp,
            sl_dn=dn.sl,
        )

        ttl_left = max(0, int((expire_time - now).total_seconds()))
        print(f"UP: status={up.status:7s} pass={up.recheck.passes:2d}/{up.recheck.total} strength={up.strength:3d} EV={up.ev:+.3f}")
        print(f"DN: status={dn.status:7s} pass={dn.recheck.passes:2d}/{dn.recheck.total} strength={dn.strength:3d} EV={dn.ev:+.3f}")
        print("──────────────────────────────────────────────────────────────────────")
        print(f"最终选择: {'上涨偏向' if chosen.side=='UP' else '下跌偏向'}  |  状态: {chosen.status}  |  剩余可执行时间: {ttl_left}s")
        print("══════════════════════════════════════════════════════════════════════")

        print_candidate_detail(up, chosen=(chosen.side == "UP"))
        print_candidate_detail(dn, chosen=(chosen.side == "DN"))

        write_jsonl(SIGNALS_LOG, {
            "ts_utc": fmt_utc(signal_time),
            "expire_utc": fmt_utc(expire_time),
            "symbol": symbol,
            "T_minutes": T_MINUTES,
            "delta": DELTA,
            "payout": payout,
            "up": {"status": up.status, "p": up.bayes.p, "ci": [up.bayes.ci_lo, up.bayes.ci_hi], "ev": up.ev, "obi": up.obi_now, "passes": up.recheck.passes, "strength": up.strength, "volshock": up.volshock, "vol_note": up.volshock_note},
            "dn": {"status": dn.status, "p": dn.bayes.p, "ci": [dn.bayes.ci_lo, dn.bayes.ci_hi], "ev": dn.ev, "obi": dn.obi_now, "passes": dn.recheck.passes, "strength": dn.strength, "volshock": dn.volshock, "vol_note": dn.volshock_note},
            "chosen": {"side": chosen.side, "status": chosen.status, "reason": chosen.reason},
            "price": {"mark": chosen.mark, "bid": chosen.bid, "ask": chosen.ask, "tp": chosen.tp, "sl": chosen.sl},
        })

        if chosen.status == "EXECUTE":
            now2 = now_utc()
            ttl_left2 = int((expire_time - now2).total_seconds())
            if ttl_left2 <= 0:
                print("\n⛔ 已超时：不允许下单（自动作废，继续轮询）\n")
                return

            pos_pct = suggest_position_pct(chosen.ev, chosen.strength)
            amt = STAKE_USDT * pos_pct

            print("\n【触发 EXECUTE】")
            print(f"建议：请在 {ttl_left2}s 内决定是否下单（超时自动作废）")
            print(f"建议金额(参考)：{amt:.2f} USDT  （仓位比例 {pos_pct*100:.2f}%）")
            user = input("请输入 YES 或 NO：").strip().upper()

            now3 = now_utc()
            if now3 >= expire_time:
                print("\n⛔ 你输入时已超时：本次机会作废（继续轮询）\n")
                return

            if user == "YES":
                order = {
                    "ts_utc": fmt_utc(now3),
                    "signal_ts_utc": fmt_utc(signal_time),
                    "expire_utc": fmt_utc(expire_time),
                    "symbol": symbol,
                    "side": chosen.side,
                    "T_minutes": T_MINUTES,
                    "delta": DELTA,
                    "payout": payout,
                    "p_wave": chosen.bayes.p,
                    "ci": [chosen.bayes.ci_lo, chosen.bayes.ci_hi],
                    "ev": chosen.ev,
                    "obi_now": chosen.obi_now,
                    "recheck_passes": chosen.recheck.passes,
                    "recheck_total": chosen.recheck.total,
                    "strength": chosen.strength,
                    "volshock": chosen.volshock,
                    "volshock_note": chosen.volshock_note,
                    "price": {"mark": chosen.mark, "bid": chosen.bid, "ask": chosen.ask, "tp_ref": chosen.tp, "sl_ref": chosen.sl},
                    "stake_ref": STAKE_USDT,
                    "pos_pct_suggest": pos_pct,
                    "amount_suggest": amt,
                    "note": "脚本内确认YES；实际下单请立刻去Binance App事件合约执行（别超时）。",
                }
                write_jsonl(ORDERS_LOG, order)
                print(f"\n✅ 已记录订单意图 -> {ORDERS_LOG}")
                print("👉 现在请立刻去 Binance App 事件合约按同方向/同窗口下单（别超时）。\n")
            else:
                print("\n✅ 已放弃本次机会（NO）：继续轮询...\n")
            return

        print(f"\n状态：{chosen.status}（门控未通过）")
        print("操作：不下单。等待更好的微结构/更高强度/更正期望再考虑。")
        print("──────────────────────────────────────────────────────────────────────")
        print(f"[log] wrote -> {SIGNALS_LOG}\n")

    if not args.watch:
        run_once_and_print_and_maybe_confirm()
        return

    print(f"[engine] WAIT 引擎启动：每 {args.refresh}s 刷新，最多等待 {args.max_wait_min} 分钟 | symbol={symbol}")
    t0 = time.time()
    max_wait = args.max_wait_min * 60

    while True:
        if time.time() - t0 > max_wait:
            print("[engine] 已达到等待上限，停止轮询。")
            break

        try:
            run_once_and_print_and_maybe_confirm()
        except Exception as e:
            print(f"[engine] 本轮异常：{type(e).__name__}: {e}")
            print(f"[engine] {args.refresh}s 后重试...\n")

        time.sleep(args.refresh)


if __name__ == "__main__":
    main()
