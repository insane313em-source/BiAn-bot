import numpy as np

# =========================
# 模拟 / 接口函数（你以后换成真实数据）
# =========================

def get_price(symbol):
    return 2927.6

def get_high_low_15m(symbol):
    return 2926.9, 2919.2

def get_ema(symbol, period):
    if period == 20:
        return 2925.4
    if period == 60:
        return 2918.7

def get_vwap(symbol):
    return 2923.1

def get_volume_stats(symbol):
    """
    返回：
    - 当前1m成交量
    - 过去30m平均成交量
    """
    return 1200, 800

def get_atr_30m(symbol):
    return 4.2

# =========================
# 构建完整市场状态
# =========================

def build_state(symbol: str) -> dict:
    price = get_price(symbol)
    high_15m, low_15m = get_high_low_15m(symbol)

    ema20 = get_ema(symbol, 20)
    ema60 = get_ema(symbol, 60)
    vwap = get_vwap(symbol)

    vol_now, vol_avg = get_volume_stats(symbol)
    atr_30m = get_atr_30m(symbol)

    # --- 技术性支撑计算 ---
    trend_bias = (
        "多头" if ema20 > ema60 else
        "空头" if ema20 < ema60 else
        "中性"
    )

    vwap_bias = (price - vwap) / vwap
    volume_ratio = vol_now / max(vol_avg, 1)

    breakout_strength = abs(price - high_15m) / max(atr_30m, 1e-6)

    return {
        # 基础
        "symbol": symbol,
        "T_minutes": 30,
        "delta": 0.001,

        # === 模型 / Bayes（你已有）===
        "p_bayes_up": 0.43,
        "p_bayes_down": 0.46,
        "ci_lo": 0.41,
        "ci_hi": 0.49,
        "n_samples": 1576,

        # === 波动状态 ===
        "rv_5m": 0.00038,
        "rv_15m": 0.00023,

        # === 价格行为 ===
        "price": price,
        "high_15m": high_15m,
        "low_15m": low_15m,

        # === 技术性支撑（新增）===
        "ema20": ema20,
        "ema60": ema60,
        "trend_bias": trend_bias,

        "vwap": vwap,
        "vwap_bias": vwap_bias,

        "volume_ratio": volume_ratio,
        "atr_30m": atr_30m,
        "breakout_strength": breakout_strength,
    }
