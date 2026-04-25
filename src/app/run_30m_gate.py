# -*- coding: utf-8 -*-
"""
v4 | 30m 事件合约 · 轮询门控引擎（Bayes + 多因子 + 分桶计数融合 + 手动确认 + 自动结算）

新增 6 点技术支撑：
1) ATR/TR 归一化：barrier / ATR
2) VWAP 偏离：z = (price - VWAP) / ATR
3) 多档 OBI + 深度斜率：OBI_1/OBI_5/OBI_20 + slope
4) Microprice 偏移：micro_bias = (microprice - mid)/mid
5) Regime 状态机：TREND / CHOP / SHOCK（基于 rv 比值 + ADX + VolShock）
6) 分桶计数融合：对关键因子分桶，使用你“YES确认”的历史单自动做 Beta 后验，融合成 p_bucket

关键设计：
- 冷启动：桶后验缺样本 -> 回退全局 Bayes（labels）
- EXECUTE：提示“当前时间/截止时间/剩余秒数/价格/TP-SL”，询问 YES/NO
- YES：写入 orders jsonl
- 每轮自动结算已到期订单：用本地 1m K线 high/low 判断 30 分钟内是否触达 barrier

依赖：
- numpy pandas requests
- scipy 可选（没有也能跑，用正态近似 CI）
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
# 核心配置
# =========================

T_MINUTES = 30
DELTA = 0.00086  # 0.086%

# ---- labels support guard & delta mapping ----
# DELTA is the *execution* delta (your intended event). Labels may only contain discrete deltas.
# We compute global Bayes using DELTA_STATS to avoid empty support (n=0) silently turning into p=0.5.
DELTA_STATS_MODE = "map"  # "map" (recommended) or "strict"
DELTA_STATS: float = DELTA  # will be overwritten at runtime after reading labels meta

PAYOUT_BY_T = {10: 1.80, 30: 1.85, 60: 1.85, 1440: 1.85}
FEE = 0.0

SIGNAL_TTL_SEC = 60
REFRESH_SEC = 15
MAX_WAIT_MIN = 10

# 盘口复核
OBI_RECHECK_SEC = 10
OBI_SAMPLE_INTERVAL = 1.0
OBI_DEPTH_MAIN = 5
OBI_THRESHOLD = 0.15
OBI_REQUIRE_PASSES = 8

# 风控/统计门控
CI_MAX_WIDTH = 0.12
MIN_STRENGTH_EXECUTE = 75

MAX_POS_PCT = 0.05
STAKE_USDT = 100.0

# 数据路径（项目根目录相对路径）
LABELS_GLOB = "data/labels/event_labels_hilo/event_labels_hilo_*.parquet"
KLINE_GLOB  = "data/raw/spot_perp/perp_klines_1m_*.parquet"

ORDERS_LOG  = "data/logs/event_orders_30m.jsonl"
SIGNALS_LOG = "data/logs/event_signals_30m.jsonl"
BUCKET_DB   = "data/stats/bucket_posteriors_30m.json"  # 分桶后验缓存（自动维护）

BINANCE_FAPI = "https://fapi.binance.com"


# =========================
# 时间工具
# =========================

def now_utc() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)

def fmt_utc(ts: dt.datetime) -> str:
    return ts.strftime("%Y-%m-%d %H:%M:%S UTC")

def parse_utc(s: str) -> dt.datetime:
    # 允许 "YYYY-mm-dd HH:MM:SS UTC"
    s = s.replace(" UTC", "")
    return dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc)


# =========================
# IO 辅助
# =========================

def ensure_dir_for(path: str):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)

def write_jsonl(path: str, obj: dict):
    ensure_dir_for(path)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")

def read_jsonl(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


# =========================
# 市场快照（公共 API）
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

def get_depth(symbol: str, limit: int = 20) -> Dict[str, List[List[float]]]:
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

def get_market_snapshot(symbol: str, depth_limit: int = 20) -> MarketSnapshot:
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


# =========================
# 盘口特征：OBI / slope / microprice
# =========================

def _sum_qty(levels: List[List[float]], depth: int) -> float:
    return float(sum(q for _, q in levels[:depth]))

def orderbook_imbalance(orderbook: Dict[str, List[List[float]]], depth: int) -> float:
    bids = orderbook.get("bids", [])[:depth]
    asks = orderbook.get("asks", [])[:depth]
    bid_vol = _sum_qty(bids, depth)
    ask_vol = _sum_qty(asks, depth)
    denom = bid_vol + ask_vol
    if denom <= 0:
        return 0.0
    return (bid_vol - ask_vol) / denom

def orderbook_slope(orderbook: Dict[str, List[List[float]]], depths: Tuple[int, int, int] = (1, 5, 20)) -> float:
    """
    简单“深度衰减”斜率：OBI_1 -> OBI_5 -> OBI_20 是否一致增强
    返回值：正数表示随深度更偏多（更稳定），负数相反
    """
    d1, d5, d20 = depths
    o1 = orderbook_imbalance(orderbook, min(d1, 20))
    o5 = orderbook_imbalance(orderbook, min(d5, 20))
    o20 = orderbook_imbalance(orderbook, min(d20, 20))
    # 斜率近似：末端 - 起点（再加一点中间权重）
    return float((o20 - o1) + 0.5 * (o5 - o1))

def microprice_bias(orderbook: Dict[str, List[List[float]]]) -> float:
    """
    microprice = (ask*bid_qty + bid*ask_qty) / (bid_qty + ask_qty)
    bias = (microprice - mid)/mid
    """
    bids = orderbook.get("bids", [])
    asks = orderbook.get("asks", [])
    if not bids or not asks:
        return 0.0
    bid_p, bid_q = float(bids[0][0]), float(bids[0][1])
    ask_p, ask_q = float(asks[0][0]), float(asks[0][1])
    denom = bid_q + ask_q
    if denom <= 0:
        return 0.0
    micro = (ask_p * bid_q + bid_p * ask_q) / denom
    mid = 0.5 * (bid_p + ask_p)
    if mid <= 0:
        return 0.0
    return float((micro - mid) / mid)


# =========================
# K线读取（Windows 安全） & 技术指标：ATR/VWAP/ADX/VolShock/momentum/rv
# =========================

def list_kline_files() -> List[str]:
    return sorted(glob.glob(KLINE_GLOB))

def load_recent_klines(symbol: str, need_rows: int = 300) -> pd.DataFrame:
    """
    从最新文件往前拼接直到满足 need_rows（只读具体文件，避免 Windows glob 直接读 parquet 崩）
    """
    files = list_kline_files()
    if not files:
        return pd.DataFrame()

    parts: List[pd.DataFrame] = []
    got = 0

    for p in reversed(files):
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

    out = pd.concat(reversed(parts), ignore_index=True)
    if "ts" in out.columns:
        out = out.sort_values("ts")
    if len(out) > need_rows:
        out = out.iloc[-need_rows:].copy()
    return out

def realized_vol_from_close(close: np.ndarray, window: int) -> float:
    if len(close) < window + 1:
        return 0.0
    r = np.diff(np.log(np.maximum(close, 1e-12)))
    r = r[-window:]
    return float(np.sqrt(np.mean(r * r)))

def compute_rv_features(df: pd.DataFrame) -> Tuple[float, float, str]:
    if df.empty or "close" not in df.columns:
        return 0.0, 0.0, "fallback(no_close_or_empty)"
    c = df["close"].astype(float).values
    rv_5m = realized_vol_from_close(c, 5)
    rv_15m = realized_vol_from_close(c, 15)
    return rv_5m, rv_15m, "ok"

def compute_atr(df: pd.DataFrame, period: int = 14) -> Tuple[float, str]:
    need_cols = {"high", "low", "close"}
    if df.empty or not need_cols.issubset(set(df.columns)):
        return 0.0, f"fallback(missing_cols need={sorted(list(need_cols))})"
    if len(df) < period + 2:
        return 0.0, f"fallback(too_few_rows(n={len(df)}))"

    high = df["high"].astype(float).values
    low = df["low"].astype(float).values
    close = df["close"].astype(float).values

    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))

    atr = float(pd.Series(tr).rolling(period).mean().iloc[-1])
    if not np.isfinite(atr) or atr <= 0:
        return 0.0, "fallback(atr_nonpos)"
    return atr, "ok"

def compute_vwap(df: pd.DataFrame, window: int = 60) -> Tuple[float, str]:
    need_cols = {"high", "low", "close", "volume"}
    if df.empty or not need_cols.issubset(set(df.columns)):
        return 0.0, "fallback(missing_cols_for_vwap)"
    if len(df) < max(5, window):
        return 0.0, f"fallback(too_few_rows(n={len(df)}))"

    sub = df.iloc[-window:].copy()
    tp = (sub["high"].astype(float) + sub["low"].astype(float) + sub["close"].astype(float)) / 3.0
    vol = sub["volume"].astype(float)
    denom = float(vol.sum())
    if denom <= 0:
        return 0.0, "fallback(vwap_denom_zero)"
    vwap = float((tp * vol).sum() / denom)
    return vwap, "ok"

def compute_adx(df: pd.DataFrame, period: int = 14) -> Tuple[float, str]:
    """
    经典 ADX 近似实现（够用做 regime）
    """
    need_cols = {"high", "low", "close"}
    if df.empty or not need_cols.issubset(set(df.columns)):
        return 0.0, "fallback(missing_cols_for_adx)"
    if len(df) < period * 3:
        return 0.0, f"fallback(too_few_rows(n={len(df)}))"

    high = df["high"].astype(float).values
    low = df["low"].astype(float).values
    close = df["close"].astype(float).values

    up_move = np.diff(high, prepend=high[0])
    down_move = -np.diff(low, prepend=low[0])

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))

    tr_n = pd.Series(tr).rolling(period).sum()
    plus_di = 100.0 * (pd.Series(plus_dm).rolling(period).sum() / np.maximum(tr_n, 1e-12))
    minus_di = 100.0 * (pd.Series(minus_dm).rolling(period).sum() / np.maximum(tr_n, 1e-12))

    dx = 100.0 * (np.abs(plus_di - minus_di) / np.maximum((plus_di + minus_di), 1e-12))
    adx = float(dx.rolling(period).mean().iloc[-1])
    if not np.isfinite(adx):
        return 0.0, "fallback(adx_nan)"
    return adx, "ok"

def momentum_from_klines(df: pd.DataFrame) -> Tuple[float, float, str]:
    if df.empty or "close" not in df.columns:
        return 0.0, 0.0, "fallback(no_close_or_empty)"
    c = df["close"].astype(float).values
    if len(c) < 4:
        return 0.0, 0.0, f"fallback(too_few_close(n={len(c)}))"
    ret_1m = float(c[-1] / c[-2] - 1.0)
    ret_3m = float(c[-1] / c[-4] - 1.0)
    return ret_1m, ret_3m, "ok"

def volume_shock_from_klines(symbol: str) -> Tuple[float, str]:
    """
    VolShock = 最近1分钟成交量 / 近60分钟EMA
    """
    files = list_kline_files()
    if not files:
        return 1.0, "fallback(no_kline_files_match_glob)"

    df = load_recent_klines(symbol, need_rows=180)
    if df.empty:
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
# 全局 Bayes：来自 labels 的 p_wave + CI
# =========================

@dataclass
class BayesProb:
    p: float
    ci_lo: float
    ci_hi: float
    n: int
    hits: int
    note: str

def pick_latest_labels_file() -> Optional[str]:
    files = sorted(glob.glob(LABELS_GLOB))
    return files[-1] if files else None


def load_labels_meta() -> Dict[str, object]:
    """Load minimal metadata (symbols/T/delta) from the latest labels parquet.
    Used for *hard guards* to avoid silently running on an empty statistical support set.
    """
    path = pick_latest_labels_file()
    if not path:
        return {"path": None, "symbols": [], "Ts": [], "deltas": []}
    try:
        df = pd.read_parquet(path, columns=["symbol", "T_minutes", "delta"])
    except Exception as e:
        return {"path": path, "symbols": [], "Ts": [], "deltas": [], "error": str(e)}

    return {
        "path": path,
        "symbols": sorted(df["symbol"].astype(str).unique().tolist()),
        "Ts": sorted(df["T_minutes"].astype(int).unique().tolist()),
        "deltas": sorted(df["delta"].astype(float).unique().tolist()),
    }

def _nearest(values: List[float], x: float) -> float:
    if not values:
        return float("nan")
    arr = np.asarray(values, dtype=float)
    return float(arr[np.argmin(np.abs(arr - float(x)))])

def resolve_delta_stats(symbol: str, T_minutes: int, delta_exec: float) -> float:
    """Resolve DELTA_STATS from labels.
    - strict: mismatch raises
    - map: choose nearest labels delta (conservative if you trade smaller delta than stats)
    """
    meta = load_labels_meta()
    if not meta.get("path"):
        raise RuntimeError("labels file not found; cannot compute global Bayesian win-rate.")
    if meta.get("error"):
        raise RuntimeError(f"labels file cannot be read: {meta.get('error')}")

    symbols = set(meta.get("symbols", []))
    Ts = set(meta.get("Ts", []))
    deltas = meta.get("deltas", [])

    if symbol not in symbols:
        raise RuntimeError(f"symbol {symbol} not found in labels; available={sorted(list(symbols))[:10]}...")
    if int(T_minutes) not in Ts:
        raise RuntimeError(f"T_minutes {T_minutes} not found in labels; available={sorted(list(Ts))}")

    nearest = _nearest(deltas, float(delta_exec))
    if not np.isfinite(nearest):
        raise RuntimeError("labels has no delta values.")

    if abs(nearest - float(delta_exec)) > 1e-12:
        if DELTA_STATS_MODE.lower() == "strict":
            raise RuntimeError(
                f"DELTA mismatch: exec={delta_exec} not in labels. nearest={nearest}. "
                f"Fix DELTA or rebuild labels."
            )
        # map mode
        print(f"[guard] DELTA mismatch: exec={delta_exec} not in labels; using stats_delta={nearest} for global Bayes (mode=map)")
        return float(nearest)

    return float(delta_exec)

def beta_posterior(hits: int, n: int, a0: float = 1.0, b0: float = 1.0) -> BayesProb:
    if n <= 0:
        return BayesProb(p=0.5, ci_lo=0.0, ci_hi=1.0, n=0, hits=0, note="fallback(n=0)")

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

    return BayesProb(p=float(p_mean), ci_lo=lo, ci_hi=hi, n=int(n), hits=int(hits), note="ok")

def load_event_bayes(symbol: str, side: str, T_minutes: int, delta: float) -> BayesProb:
    path = pick_latest_labels_file()
    if not path:
        return beta_posterior(0, 0)

    df = pd.read_parquet(path)
    need_cols = {"symbol", "side", "T_minutes", "delta", "hit"}
    if not need_cols.issubset(set(df.columns)):
        bp = beta_posterior(0, 0)
        bp.note = f"fallback(schema_mismatch cols={list(df.columns)})"
        return bp

    side_map = {"UP": {"UP"}, "DN": {"DN", "DOWN"}}
    valid_sides = side_map.get(side, {side})

    sub = df[
        (df["symbol"] == symbol)
        & (df["T_minutes"].astype(int) == int(T_minutes))
        & (df["delta"].astype(float) == float(delta))
        & (df["side"].isin(valid_sides))
    ].copy()

    if sub.empty:
        bp = beta_posterior(0, 0)
        bp.note = "fallback(no_rows_for_combo)"
        return bp

    hit = sub["hit"].astype(bool)
    bp = beta_posterior(int(hit.sum()), int(len(hit)))
    bp.note = f"ok(file={os.path.basename(path)})"
    return bp


# =========================
# Regime 状态机
# =========================

@dataclass
class Regime:
    name: str   # TREND / CHOP / SHOCK
    note: str

def classify_regime(rv_5m: float, rv_15m: float, adx: float, volshock: float, adx_note: str) -> Regime:
    """
    简单但可用：
    - SHOCK: volshock >= 1.8 或 rv_5m/rv_15m >= 1.6
    - TREND: ADX >= 20 且 rv_15m 有一定值
    - CHOP: 其它
    """
    ratio = (rv_5m / max(rv_15m, 1e-12)) if (rv_5m > 0 and rv_15m > 0) else 1.0

    if volshock >= 1.8 or ratio >= 1.6:
        return Regime("SHOCK", f"ratio={ratio:.2f} volshock={volshock:.2f} adx={adx:.1f}({adx_note})")
    if adx_note == "ok" and adx >= 20.0 and rv_15m > 0:
        return Regime("TREND", f"adx={adx:.1f} ratio={ratio:.2f} volshock={volshock:.2f}")
    return Regime("CHOP", f"adx={adx:.1f}({adx_note}) ratio={ratio:.2f} volshock={volshock:.2f}")


# =========================
# 期望/仓位
# =========================

def calc_ev(p: float, payout: float, fee: float = 0.0) -> float:
    return p * payout - 1.0 - fee

def suggest_position_pct(ev: float, strength: int, ci_width: float, regime: str) -> float:
    if ev <= 0:
        return 0.0
    if ci_width > CI_MAX_WIDTH:
        return 0.0

    ev_scale = max(0.0, min(1.0, ev / 0.6))
    s_scale  = max(0.0, min(1.0, strength / 100.0))

    # regime 调整
    if regime == "CHOP":
        regime_scale = 0.6
    elif regime == "SHOCK":
        regime_scale = 0.8
    else:
        regime_scale = 1.0

    pct = MAX_POS_PCT * ev_scale * s_scale * regime_scale
    return float(max(0.0, min(MAX_POS_PCT, pct)))


# =========================
# 分桶计数融合（Beta 后验）
# =========================

def _bucket_obi(x: float) -> str:
    ax = abs(x)
    if ax < 0.15: return "obi<0.15"
    if ax < 0.35: return "obi0.15-0.35"
    if ax < 0.60: return "obi0.35-0.60"
    return "obi>0.60"

def _bucket_volshock(v: float) -> str:
    if v < 0.8: return "vs<0.8"
    if v < 1.2: return "vs0.8-1.2"
    if v < 1.8: return "vs1.2-1.8"
    return "vs>1.8"

def _bucket_vwap_z(z: float) -> str:
    if z < -0.8: return "z<-0.8"
    if z < -0.2: return "z-0.8--0.2"
    if z < 0.2: return "z-0.2-0.2"
    if z < 0.8: return "z0.2-0.8"
    return "z>0.8"

def _bucket_regime(r: str) -> str:
    return f"reg={r}"

def _bucket_atr_ratio(x: float) -> str:
    # barrier/ATR（越小越容易触达，但方向更难）
    if x <= 0: return "atr_ratio_na"
    if x < 0.8: return "bar/atr<0.8"
    if x < 1.2: return "bar/atr0.8-1.2"
    if x < 2.0: return "bar/atr1.2-2.0"
    return "bar/atr>2.0"

def load_bucket_db() -> dict:
    if not os.path.exists(BUCKET_DB):
        return {"meta": {"version": 1}, "buckets": {}}
    try:
        with open(BUCKET_DB, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"meta": {"version": 1}, "buckets": {}}

def save_bucket_db(db: dict):
    ensure_dir_for(BUCKET_DB)
    with open(BUCKET_DB, "w", encoding="utf-8") as f:
        json.dump(db, f, ensure_ascii=False, indent=2)

def norm_delta(delta: float) -> str:
    # stable formatting to avoid float representation quirks
    return f"{float(delta):.6f}".rstrip("0").rstrip(".")

def bucket_key(symbol: str, side: str, T_minutes: int, delta_exec: float, b: Dict[str, str]) -> str:
    # IMPORTANT: include T/delta to avoid mixing different event definitions in the same bucket.
    # We use *execution delta* here because bucket DB is built from your executed/confirmed samples.
    return f"{symbol}|{side}|T={int(T_minutes)}|d={norm_delta(delta_exec)}|{b['obi']}|{b['vs']}|{b['z']}|{b['reg']}|{b['atr']}"

def bucket_posterior_mean(db: dict, key: str, prior_a: float, prior_b: float) -> Tuple[float, int, int]:
    rec = db["buckets"].get(key)
    if not rec:
        a, b = prior_a, prior_b
        n, hits = 0, 0
    else:
        a = float(rec.get("a", prior_a))
        b = float(rec.get("b", prior_b))
        hits = int(rec.get("hits", 0))
        n = int(rec.get("n", 0))
    p = a / (a + b)
    return float(p), int(n), int(hits)

def bucket_update(db: dict, key: str, hit: bool, prior_a: float, prior_b: float):
    rec = db["buckets"].get(key)
    if not rec:
        rec = {"a": prior_a, "b": prior_b, "n": 0, "hits": 0}
    rec["n"] = int(rec["n"]) + 1
    rec["hits"] = int(rec["hits"]) + (1 if hit else 0)
    rec["a"] = float(rec["a"]) + (1.0 if hit else 0.0)
    rec["b"] = float(rec["b"]) + (0.0 if hit else 1.0)
    db["buckets"][key] = rec

def build_bucket_features(obi_abs: float, volshock: float, vwap_z: float, regime: str, atr_ratio: float) -> Dict[str, str]:
    return {
        "obi": _bucket_obi(obi_abs),
        "vs": _bucket_volshock(volshock),
        "z": _bucket_vwap_z(vwap_z),
        "reg": _bucket_regime(regime),
        "atr": _bucket_atr_ratio(atr_ratio),
    }


# =========================
# 自动结算（用本地 1m K线 high/low）
# =========================

def load_klines_between(symbol: str, t0: dt.datetime, t1: dt.datetime) -> pd.DataFrame:
    df = load_recent_klines(symbol, need_rows=5000)
    if df.empty or "ts" not in df.columns:
        return pd.DataFrame()
    ts = df["ts"]
    # ts 已是 UTC Timestamp
    sub = df[(ts >= t0) & (ts <= t1)].copy()
    return sub

def resolve_order_hit(symbol: str, side: str, entry_price: float, delta: float, t0: dt.datetime, t1: dt.datetime) -> Tuple[Optional[bool], str]:
    df = load_klines_between(symbol, t0, t1)
    if df.empty or not {"high", "low"}.issubset(set(df.columns)):
        return None, "no_klines_or_missing_hilo"

    high = df["high"].astype(float).max()
    low = df["low"].astype(float).min()

    if side == "UP":
        barrier = entry_price * (1.0 + delta)
        return bool(high >= barrier), f"ok(high={high:.2f} barrier={barrier:.2f})"
    else:
        barrier = entry_price * (1.0 - delta)
        return bool(low <= barrier), f"ok(low={low:.2f} barrier={barrier:.2f})"

def auto_settle_orders(db: dict):
    """
    对 ORDERS_LOG 里未结算订单：如果已过期，则根据本地 K线 high/low 结算，并写回（append 一条 settle 记录）
    同时更新 bucket_db 后验
    """
    orders = read_jsonl(ORDERS_LOG)
    if not orders:
        return

    # 只找 “intent” 记录；如果已经有对应 settle 记录就跳过
    intent_ids = []
    settled_ids = set()
    for o in orders:
        typ = o.get("type", "intent")
        oid = o.get("order_id")
        if typ == "intent" and oid:
            intent_ids.append(oid)
        if typ == "settle" and oid:
            settled_ids.add(oid)

    if not intent_ids:
        return

    for o in orders:
        if o.get("type", "intent") != "intent":
            continue
        oid = o.get("order_id")
        if not oid or oid in settled_ids:
            continue

        expire = parse_utc(o["expire_utc"])
        if now_utc() < expire:
            continue

        symbol = o["symbol"]
        side = o["side"]
        entry = float(o["price"]["mark"])
        delta = float(o["delta"])
        t0 = parse_utc(o["signal_ts_utc"])
        t1 = t0 + dt.timedelta(minutes=int(o["T_minutes"]))

        hit, note = resolve_order_hit(symbol, side, entry, delta, t0, t1)
        if hit is None:
            # 数据不够就先不结算
            continue

        # 更新分桶后验
        b = o.get("bucket_features", {})
        key = o.get("bucket_key")
        prior_a = float(o.get("prior_a", 1.0))
        prior_b = float(o.get("prior_b", 1.0))
        if key and isinstance(b, dict):
            bucket_update(db, key, bool(hit), prior_a, prior_b)

        write_jsonl(ORDERS_LOG, {
            "type": "settle",
            "order_id": oid,
            "ts_utc": fmt_utc(now_utc()),
            "symbol": symbol,
            "side": side,
            "hit": bool(hit),
            "note": note,
        })


# =========================
# 候选结构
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
            ms = get_market_snapshot(symbol, depth_limit=max(20, depth))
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

@dataclass
class Candidate:
    symbol: str
    side: str
    payout: float

    # 全局 Bayes
    bayes: BayesProb

    # 桶融合 Bayes
    p_bucket: float
    bucket_n: int
    bucket_hits: int
    bucket_features: Dict[str, str]
    bucket_key: str
    prior_a: float
    prior_b: float

    # 最终概率（融合）
    p_final: float

    # EV
    ev: float

    # 市场数据
    mark: float
    bid: float
    ask: float

    # 微结构
    obi_1: float
    obi_5: float
    obi_20: float
    obi_slope: float
    micro_bias: float
    recheck: RecheckResult

    # K线/量能/位置/状态
    rv_5m: float
    rv_15m: float
    atr: float
    atr_note: str
    barrier_over_atr: float
    vwap60: float
    vwap_note: str
    vwap_z: float
    volshock: float
    volshock_note: str
    ret_1m: float
    ret_3m: float
    mom_note: str
    adx: float
    adx_note: str
    regime: Regime

    # 参考 TP/SL
    tp: float
    sl: float

    # 强度与解释
    strength: int
    strength_explain: Dict[str, str]

    # 状态
    status: str
    reason: str


# =========================
# 强度打分（将 6 点因子真正用起来）
# =========================

def strength_score(c: Candidate) -> Tuple[int, Dict[str, str]]:
    """
    强度 = 0..100
    逻辑：把“证据”拆成模块加分/减分，并输出解释（审计友好）
    """
    score = 50.0
    ex: Dict[str, str] = {}

    # 1) OBI 多档一致性 + microprice
    # 方向一致：UP 要 OBI>0，DN 要 OBI<0
    if c.side == "UP":
        obi_align = (c.obi_1 > 0) + (c.obi_5 > 0) + (c.obi_20 > 0)
        score += 6.0 * obi_align
        ex["OBI一致性"] = f"+{6*obi_align:.1f} (1/5/20 正向={obi_align}/3)"
        score += 20.0 * max(0.0, min(1.0, c.micro_bias / 0.0002))
        ex["microprice"] = f"+{20.0 * max(0.0, min(1.0, c.micro_bias / 0.0002)):.1f} (bias={c.micro_bias:+.6f})"
    else:
        obi_align = (c.obi_1 < 0) + (c.obi_5 < 0) + (c.obi_20 < 0)
        score += 6.0 * obi_align
        ex["OBI一致性"] = f"+{6*obi_align:.1f} (1/5/20 负向={obi_align}/3)"
        score += 20.0 * max(0.0, min(1.0, (-c.micro_bias) / 0.0002))
        ex["microprice"] = f"+{20.0 * max(0.0, min(1.0, (-c.micro_bias) / 0.0002)):.1f} (bias={c.micro_bias:+.6f})"

    # 2) 连续复核
    re_bonus = 18.0 * max(0.0, min(1.0, c.recheck.ratio))
    score += re_bonus
    ex["连续复核"] = f"+{re_bonus:.1f} ({c.recheck.passes}/{c.recheck.total})"

    # 3) VWAP 位置（顺势/逆势）
    # UP：price>=vwap 更好；DN：price<=vwap 更好；z 太极端会扣分（避免追高/追杀）
    if c.vwap_note == "ok" and c.atr > 0:
        z = c.vwap_z
        if c.side == "UP":
            if c.mark >= c.vwap60:
                score += 6.0
                ex["VWAP方向"] = "+6.0 (price>=VWAP)"
            else:
                score -= 4.0
                ex["VWAP方向"] = "-4.0 (price<VWAP)"
        else:
            if c.mark <= c.vwap60:
                score += 6.0
                ex["VWAP方向"] = "+6.0 (price<=VWAP)"
            else:
                score -= 4.0
                ex["VWAP方向"] = "-4.0 (price>VWAP)"

        extreme = max(0.0, (abs(z) - 1.2))
        pen = 6.0 * min(1.0, extreme / 1.0)
        score -= pen
        ex["VWAP极端惩罚"] = f"-{pen:.1f} (z={z:+.2f})"
    else:
        ex["VWAP"] = f"0.0 ({c.vwap_note})"

    # 4) ATR 归一化：barrier/ATR
    # barrier/ATR 太大 -> 难触达；太小 -> 噪声更大（方向弱）
    if c.barrier_over_atr > 0:
        r = c.barrier_over_atr
        if r < 0.7:
            score -= 4.0
            ex["bar/ATR"] = f"-4.0 (太小={r:.2f}, 噪声偏大)"
        elif r <= 1.5:
            score += 6.0
            ex["bar/ATR"] = f"+6.0 (合适={r:.2f})"
        else:
            score -= 6.0
            ex["bar/ATR"] = f"-6.0 (太大={r:.2f}, 难触达)"
    else:
        ex["bar/ATR"] = "0.0 (atr不可用)"

    # 5) Regime 状态机
    if c.regime.name == "TREND":
        score += 6.0
        ex["Regime"] = "+6.0 (TREND 顺势更可靠)"
    elif c.regime.name == "SHOCK":
        score += 3.0
        ex["Regime"] = "+3.0 (SHOCK 量能/波动高)"
    else:
        score -= 5.0
        ex["Regime"] = "-5.0 (CHOP 噪声盘，降可信度)"

    # 6) 动量（轻权重）
    mom = 0.0
    if c.side == "UP":
        mom = max(0.0, c.ret_1m) + 0.5 * max(0.0, c.ret_3m)
    else:
        mom = max(0.0, -c.ret_1m) + 0.5 * max(0.0, -c.ret_3m)
    mom_bonus = 6.0 * min(1.0, mom / 0.001)
    score += mom_bonus
    ex["动量"] = f"+{mom_bonus:.1f} (ret1m={c.ret_1m*100:+.3f}%, ret3m={c.ret_3m*100:+.3f}%)"

    # VolShock（非硬门控：给趋势/冲击盘加一点）
    vs = max(0.0, min(1.0, (c.volshock - 1.0) / 1.0))
    vs_bonus = 5.0 * vs
    score += vs_bonus
    ex["量能加分"] = f"+{vs_bonus:.1f} (VolShock={c.volshock:.2f}x)"

    score = max(0.0, min(100.0, score))
    return int(round(score)), ex


# =========================
# 构建候选
# =========================

def _logit(p: float) -> float:
    p = max(1e-6, min(1.0 - 1e-6, float(p)))
    return math.log(p / (1.0 - p))

def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))

def blend_prob(p_global: float, ci_width: float, p_bucket: float, bucket_n: int, k: int = 80) -> Tuple[float, str]:
    """Logit shrinkage blend.
    Bucket only *nudges* the global Bayes. With small n it shrinks heavily back to global,
    preventing small-sample buckets from linearly pushing probability too far.
    """
    w = (bucket_n / (bucket_n + k)) if bucket_n > 0 else 0.0
    lg = _logit(p_global)
    lb = _logit(p_bucket)
    p = _sigmoid(lg + w * (lb - lg))
    p = float(max(0.0, min(1.0, p)))
    return p, f"logit_shrink(w={w:.2f}, n={bucket_n}, k={k}, ci_width={ci_width:.3f})"

def build_candidate(symbol: str, side: str, payout: float, bucket_db: dict) -> Candidate:
    # 全局 Bayes（labels）
    bayes = load_event_bayes(symbol, side, T_MINUTES, DELTA_STATS)
    ci_width = float(bayes.ci_hi - bayes.ci_lo)

    # 市场快照（depth 拉到 20，用于 OBI_20）
    ms = get_market_snapshot(symbol, depth_limit=20)
    ob = ms.orderbook

    obi_1 = orderbook_imbalance(ob, 1)
    obi_5 = orderbook_imbalance(ob, 5)
    obi_20 = orderbook_imbalance(ob, 20)
    obi_sl = orderbook_slope(ob, (1, 5, 20))
    micro = microprice_bias(ob)

    # 连续复核：用 OBI_DEPTH_MAIN
    recheck = poll_obi_series(symbol, seconds=OBI_RECHECK_SEC, depth=OBI_DEPTH_MAIN, side=side)

    # K线特征
    kdf = load_recent_klines(symbol, need_rows=400)
    rv_5m, rv_15m, rv_note = compute_rv_features(kdf)
    atr, atr_note = compute_atr(kdf, period=14)
    vwap60, vwap_note = compute_vwap(kdf, window=60)
    ret_1m, ret_3m, mom_note = momentum_from_klines(kdf)
    volshock, volshock_note = volume_shock_from_klines(symbol)
    adx, adx_note = compute_adx(kdf, period=14)

    # barrier/ATR
    barrier_abs = ms.mark * DELTA
    bar_over_atr = (barrier_abs / atr) if (atr and atr > 0) else 0.0

    # vwap z
    if vwap_note == "ok" and atr > 0:
        vwap_z = float((ms.mark - vwap60) / atr)
    else:
        vwap_z = 0.0

    # regime
    regime = classify_regime(rv_5m, rv_15m, adx, volshock, adx_note)

    # 分桶后验（先验=全局 bayes）
    prior_a = 1.0 + bayes.hits
    prior_b = 1.0 + (bayes.n - bayes.hits)
    bfeat = build_bucket_features(
        obi_abs=abs(obi_5),
        volshock=volshock,
        vwap_z=vwap_z,
        regime=regime.name,
        atr_ratio=bar_over_atr,
    )
    bkey = bucket_key(symbol, side, T_MINUTES, DELTA, bfeat)
    p_b, b_n, b_hits = bucket_posterior_mean(bucket_db, bkey, prior_a, prior_b)

    # 融合概率
    p_final, blend_note = blend_prob(bayes.p, ci_width, p_b, b_n)

    # EV（用融合后的 p_final）
    ev = calc_ev(p_final, payout, FEE)

    # TP/SL 参考（用于你自我风控/永续对冲）
    if side == "UP":
        tp = ms.mark * (1.0 + DELTA)
        sl = ms.mark * (1.0 - DELTA)
    else:
        tp = ms.mark * (1.0 - DELTA)
        sl = ms.mark * (1.0 + DELTA)

    # 先构一个对象（强度需要用 Candidate）
    dummy = Candidate(
        symbol=symbol, side=side, payout=payout,
        bayes=bayes,
        p_bucket=p_b, bucket_n=b_n, bucket_hits=b_hits,
        bucket_features=bfeat, bucket_key=bkey,
        prior_a=float(prior_a), prior_b=float(prior_b),
        p_final=p_final,
        ev=ev,
        mark=ms.mark, bid=ms.bid, ask=ms.ask,
        obi_1=obi_1, obi_5=obi_5, obi_20=obi_20, obi_slope=obi_sl,
        micro_bias=micro,
        recheck=recheck,
        rv_5m=rv_5m, rv_15m=rv_15m,
        atr=atr, atr_note=atr_note, barrier_over_atr=bar_over_atr,
        vwap60=vwap60, vwap_note=vwap_note, vwap_z=vwap_z,
        volshock=volshock, volshock_note=volshock_note,
        ret_1m=ret_1m, ret_3m=ret_3m, mom_note=mom_note,
        adx=adx, adx_note=adx_note,
        regime=regime,
        tp=tp, sl=sl,
        strength=0, strength_explain={},
        status="WAIT", reason=""
    )

    strength, ex = strength_score(dummy)
    dummy.strength = strength
    dummy.strength_explain = ex

    # 状态判定（更像“专业系统”的门控）
    if ev <= 0:
        dummy.status = "SKIP"
        dummy.reason = "EV<=0（赔率下期望不为正）"
    elif ci_width > CI_MAX_WIDTH:
        dummy.status = "WAIT"
        dummy.reason = f"不确定性偏大（CI宽度={ci_width:.3f} > {CI_MAX_WIDTH:.3f}）"
    elif strength < MIN_STRENGTH_EXECUTE:
        dummy.status = "WAIT"
        dummy.reason = f"方向强度不足（{strength}<{MIN_STRENGTH_EXECUTE}）"
    else:
        # OBI 连续复核为硬门槛
        if recheck.passes >= OBI_REQUIRE_PASSES:
            dummy.status = "EXECUTE"
            dummy.reason = f"门控通过（EV>0 + CI合格 + 强度达标 + OBI连续复核通过）"
        else:
            dummy.status = "WAIT"
            dummy.reason = f"OBI连续复核未通过（{recheck.passes}/{recheck.total} < {OBI_REQUIRE_PASSES}）"

    # 把 blend_note 也塞进解释里（审计）
    dummy.strength_explain["概率融合"] = blend_note

    return dummy


# =========================
# 选择方向
# =========================

def choose_direction(up: Candidate, dn: Candidate) -> Tuple[Candidate, Candidate]:
    # 优先 EXECUTE
    if up.status == "EXECUTE" and dn.status != "EXECUTE":
        return up, dn
    if dn.status == "EXECUTE" and up.status != "EXECUTE":
        return dn, up
    if up.status == "EXECUTE" and dn.status == "EXECUTE":
        # EV 高优先，次级 strength
        if up.ev != dn.ev:
            return (up, dn) if up.ev >= dn.ev else (dn, up)
        return (up, dn) if up.strength >= dn.strength else (dn, up)

    # 都不是 EXECUTE：EV 高者优先，次级强度
    if up.ev != dn.ev:
        return (up, dn) if up.ev >= dn.ev else (dn, up)
    return (up, dn) if up.strength >= dn.strength else (dn, up)


# =========================
# 输出（终端）
# =========================

def _last5(series: List[float]) -> str:
    xs = series[-5:] if len(series) >= 5 else series
    return "  ".join([f"{x:+.3f}" for x in xs])

def print_header(symbol: str, payout: float, signal_time: dt.datetime, expire_time: dt.datetime, chosen: Candidate):
    now = now_utc()
    ttl_left = max(0, int((expire_time - now).total_seconds()))

    print("\n🖥️  30 分钟事件合约 · 交易终端（Bayes + 多因子 + 分桶计数融合 + 连续复核）")
    print("══════════════════════════════════════════════════════════════════════")
    print(f"标的: {symbol}  窗口: {T_MINUTES}m  阈值: {DELTA*100:.2f}%  payout={payout:.2f}")
    print(f"信号有效期: {SIGNAL_TTL_SEC}s | 当前: {fmt_utc(now)} | 截止: {fmt_utc(expire_time)} | 剩余: {ttl_left}s")
    print("──────────────────────────────────────────────────────────────────────")
    print(f"当前价格: mark={chosen.mark:.2f}  bid={chosen.bid:.2f}  ask={chosen.ask:.2f}  | 参考TP={chosen.tp:.2f}  SL={chosen.sl:.2f}")
    print("──────────────────────────────────────────────────────────────────────")

def print_line_summary(up: Candidate, dn: Candidate):
    print(f"UP: status={up.status:7s} pass={up.recheck.passes:2d}/{up.recheck.total} strength={up.strength:3d}  p={up.p_final:.3f} EV={up.ev:+.3f}  reg={up.regime.name}")
    print(f"DN: status={dn.status:7s} pass={dn.recheck.passes:2d}/{dn.recheck.total} strength={dn.strength:3d}  p={dn.p_final:.3f} EV={dn.ev:+.3f}  reg={dn.regime.name}")
    print("──────────────────────────────────────────────────────────────────────")

def print_candidate_detail(c: Candidate, chosen: bool):
    side_cn = "上涨偏向" if c.side == "UP" else "下跌偏向"
    tag = "（最终）" if chosen else ""
    ci_width = c.bayes.ci_hi - c.bayes.ci_lo

    pos_pct = suggest_position_pct(c.ev, c.strength, ci_width, c.regime.name)
    amt = STAKE_USDT * pos_pct

    # OBI 复核规则文本
    rule = f"OBI > +{OBI_THRESHOLD:.2f}" if c.side == "UP" else f"OBI < -{OBI_THRESHOLD:.2f}"
    pass_ok = "🟢" if c.recheck.passes >= OBI_REQUIRE_PASSES else "🔴"

    print(f"\n—— 候选 {c.side}（{side_cn}）{tag} ——")
    print(f"状态: {c.status}（{c.reason}）")

    print("【概率（全局 Bayes + 分桶计数融合）】")
    print(f"  全局 p_wave={c.bayes.p:.3f}  95%CI=[{c.bayes.ci_lo:.3f},{c.bayes.ci_hi:.3f}]  CI宽度={ci_width:.3f}  n={c.bayes.n} hits={c.bayes.hits}  | {c.bayes.note}")
    print(f"  分桶 p_bucket={c.p_bucket:.3f}  桶样本 n={c.bucket_n} hits={c.bucket_hits}  | key={c.bucket_key}")
    print(f"  融合 p_final={c.p_final:.3f}  -> EV={c.ev:+.3f}  (p*payout-1, payout={c.payout:.2f})")

    print("【微结构（更难被假单骗）】")
    print(f"  OBI_1={c.obi_1:+.3f}  OBI_5={c.obi_5:+.3f}  OBI_20={c.obi_20:+.3f}  slope={c.obi_slope:+.3f}")
    print(f"  micro_bias={c.micro_bias:+.6f}")
    st = c.recheck.stats
    print(f"  连续复核: {rule}  通过={c.recheck.passes}/{c.recheck.total}  需要≥{OBI_REQUIRE_PASSES} {pass_ok}")
    print(f"  OBI序列: mean={st['mean']:+.3f} std={st['std']:.3f} q10={st['q10']:+.3f} q50={st['q50']:+.3f} q90={st['q90']:+.3f}  last5: {_last5(c.recheck.series)}")

    print("【K线因子（结构/位置/状态）】")
    print(f"  rv_5m={c.rv_5m:.6f}  rv_15m={c.rv_15m:.6f}")
    print(f"  ATR14={c.atr:.2f} ({c.atr_note})  | barrier/ATR={c.barrier_over_atr:.2f}")
    print(f"  VWAP60={c.vwap60:.2f} ({c.vwap_note})  | vwap_z={(c.vwap_z):+.2f}")
    print(f"  动量: ret_1m={c.ret_1m*100:+.3f}%  ret_3m={c.ret_3m*100:+.3f}% ({c.mom_note})")
    print(f"  量能: VolShock={c.volshock:.2f}x  | note={c.volshock_note}")
    print(f"  ADX14={c.adx:.1f} ({c.adx_note})  | Regime={c.regime.name} ({c.regime.note})")

    print("【强度 / 仓位】")
    print(f"  强度={c.strength}/100  | 触发阈值≥{MIN_STRENGTH_EXECUTE}")
    # 输出解释（控制长度：每行一条）
    for k, v in c.strength_explain.items():
        print(f"    - {k}: {v}")
    print(f"  仓位建议: {pos_pct*100:.2f}% ≈ {amt:.2f} USDT（上限 {MAX_POS_PCT*100:.1f}%）")
    print(f"  参考价格: mark={c.mark:.2f}  TP={c.tp:.2f}  SL={c.sl:.2f}（用于你自我风控/永续对冲提示）")


# =========================
# 主逻辑：单次运行 + watch 轮询 + 手动确认
# =========================

def make_order_id(symbol: str, side: str, signal_time: dt.datetime) -> str:
    return f"{symbol}_{side}_{int(signal_time.timestamp())}"

def run_once(symbol: str, payout: float, bucket_db: dict) -> Tuple[Candidate, Candidate, Candidate, dt.datetime, dt.datetime]:

    t_build_start = now_utc()

    up = build_candidate(symbol, "UP", payout, bucket_db)
    dn = build_candidate(symbol, "DN", payout, bucket_db)

    # 先自动结算旧单（能更新 bucket 后验）
    auto_settle_orders(bucket_db)
    save_bucket_db(bucket_db)

    signal_time = now_utc()
    expire_time = signal_time + dt.timedelta(seconds=SIGNAL_TTL_SEC)
    chosen, other = choose_direction(up, dn)

    # 日志
    write_jsonl(SIGNALS_LOG, {
        "ts_utc": fmt_utc(signal_time),
        "expire_utc": fmt_utc(expire_time),
        "symbol": symbol,
        "T_minutes": T_MINUTES,
        "delta": DELTA,
        "payout": payout,
        "up": {"status": up.status, "p_final": up.p_final, "ev": up.ev, "strength": up.strength, "obi5": up.obi_5, "vs": up.volshock, "reg": up.regime.name},
        "dn": {"status": dn.status, "p_final": dn.p_final, "ev": dn.ev, "strength": dn.strength, "obi5": dn.obi_5, "vs": dn.volshock, "reg": dn.regime.name},
        "chosen": {"side": chosen.side, "status": chosen.status, "reason": chosen.reason},
        "price": {"mark": chosen.mark, "bid": chosen.bid, "ask": chosen.ask},
    })

    return up, dn, chosen, signal_time, expire_time

def maybe_confirm_and_record(symbol: str, chosen: Candidate, signal_time: dt.datetime, expire_time: dt.datetime, bucket_db: dict) -> bool:
    """
    EXECUTE -> 询问 YES/NO
    YES：记录 intent 订单，返回 True（本轮结束）
    NO：返回 False（继续轮询）
    """
    now = now_utc()
    ttl_left = int((expire_time - now).total_seconds())
    if ttl_left <= 0:
        print("\n⛔ 已超时：本次信号作废（继续轮询）\n")
        return False

    ci_width = chosen.bayes.ci_hi - chosen.bayes.ci_lo
    pos_pct = suggest_position_pct(chosen.ev, chosen.strength, ci_width, chosen.regime.name)
    amt = STAKE_USDT * pos_pct

    print("\n【触发 EXECUTE】")
    print(f"建议：请在 {ttl_left}s 内决定是否下单（超时自动作废）")
    print(f"建议金额(参考)：{amt:.2f} USDT（仓位 {pos_pct*100:.2f}%）")
    ans = input("输入 YES 下单 / NO 放弃：").strip().upper()

    now2 = now_utc()
    if now2 >= expire_time:
        print("\n⛔ 你输入时已超时：本次机会作废（继续轮询）\n")
        return False

    if ans != "YES":
        print("\n✅ 已放弃本次机会（NO）：继续轮询...\n")
        return False

    oid = make_order_id(symbol, chosen.side, signal_time)
    # 记录 intent（用于之后 30m 自动结算）
    write_jsonl(ORDERS_LOG, {
        "type": "intent",
        "order_id": oid,
        "ts_utc": fmt_utc(now2),
        "signal_ts_utc": fmt_utc(signal_time),
        "expire_utc": fmt_utc(expire_time),
        "symbol": symbol,
        "side": chosen.side,
        "T_minutes": T_MINUTES,
        "delta": DELTA,
        "payout": chosen.payout,
        "p_final": chosen.p_final,
        "p_global": chosen.bayes.p,
        "ci": [chosen.bayes.ci_lo, chosen.bayes.ci_hi],
        "ev": chosen.ev,
        "strength": chosen.strength,
        "regime": chosen.regime.name,
        "bucket_features": chosen.bucket_features,
        "bucket_key": chosen.bucket_key,
        "prior_a": chosen.prior_a,
        "prior_b": chosen.prior_b,
        "price": {"mark": chosen.mark, "bid": chosen.bid, "ask": chosen.ask, "tp_ref": chosen.tp, "sl_ref": chosen.sl},
        "note": "脚本确认YES；请立刻去 Binance App 事件合约按同标的/同窗口/同方向下单（别超时）。",
    })

    print(f"\n✅ 已记录订单意图 -> {ORDERS_LOG}")
    print("👉 现在请立刻去 Binance App：事件合约 → 同标的 → 30m → 选该方向 → 输入金额 → 确认\n")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT", help="BTCUSDT / ETHUSDT")
    ap.add_argument("--watch", action="store_true", help="开启轮询模式")
    ap.add_argument("--refresh", type=int, default=REFRESH_SEC)
    ap.add_argument("--max_wait_min", type=int, default=MAX_WAIT_MIN)
    args = ap.parse_args()

    symbol = args.symbol.strip().upper()
    payout = PAYOUT_BY_T.get(T_MINUTES, 1.85)

    # ---- labels support guard ----
    global DELTA_STATS
    DELTA_STATS = resolve_delta_stats(symbol, T_MINUTES, DELTA)

    bucket_db = load_bucket_db()

    def once():
        up, dn, chosen, signal_time, expire_time = run_once(symbol, payout, bucket_db)

        print_header(symbol, payout, signal_time, expire_time, chosen)
        print_line_summary(up, dn)
        print(f"最终选择: {'上涨偏向' if chosen.side=='UP' else '下跌偏向'} | 状态: {chosen.status} | 说明: {chosen.reason}")
        print("══════════════════════════════════════════════════════════════════════")

        print_candidate_detail(up, chosen=(chosen.side == "UP"))
        print_candidate_detail(dn, chosen=(chosen.side == "DN"))

        print("\n══════════════════════════════════════════════════════════════════════")
        if chosen.status == "EXECUTE":
            ok = maybe_confirm_and_record(symbol, chosen, signal_time, expire_time, bucket_db)
            save_bucket_db(bucket_db)
            # ok=True 表示你YES记录了订单（本轮可退出或继续由你选择）
            return ok
        else:
            print("状态：WAIT/SKIP（门控未通过）")
            print("操作：不下单。等待更好的微结构/更高强度/更正期望再考虑。\n")
            save_bucket_db(bucket_db)
            return False

    if not args.watch:
        once()
        return

    print(f"[engine] WAIT 引擎启动：每 {args.refresh}s 刷新，最多等待 {args.max_wait_min} 分钟 | symbol={symbol}")
    t0 = time.time()
    max_wait = args.max_wait_min * 60

    while True:
        if time.time() - t0 > max_wait:
            print("[engine] 已达到等待上限，停止轮询。")
            break

        try:
            confirmed = once()
            # 你如果希望 YES 后“停止轮询”，就保留下面两行：
            if confirmed:
                print("[engine] 本次已确认 YES 并记录，停止轮询。")
                break
        except Exception as e:
            print(f"[engine] 本轮异常：{type(e).__name__}: {e}")
            print(f"[engine] {args.refresh}s 后重试...\n")

        time.sleep(args.refresh)


if __name__ == "__main__":
    main()
