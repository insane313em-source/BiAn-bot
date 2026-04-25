# ============================================================
# 30分钟事件交易 · 决策生成 & 中文 Trade Card 渲染（完整版）
# ============================================================

def make_trade_decision(
    state: dict,
    gate: dict,
    direction: str,
    strength: dict
) -> dict:
    """
    生成【结构化交易决策对象】
    """

    payout = 1.85
    p_wave = gate["p_wave"]
    ev = p_wave * (payout - 1) - (1 - p_wave)

    decision = {
        # =====================
        # 基本信息
        # =====================
        "symbol": state["symbol"],
        "direction": "做多" if direction == "LONG" else "做空",
        "event": "30分钟内 ≥ 0.1% 波动",
        "T_minutes": state["T_minutes"],
        "delta": state["delta"],

        # =====================
        # 概率与统计
        # =====================
        "probability": {
            "p_wave": round(p_wave, 3),
            "ci_width": round(gate["ci_width"], 3),
            "samples": state["n_samples"],
        },

        # =====================
        # 波动环境
        # =====================
        "volatility": {
            "rv_5m": round(state["rv_5m"], 6),
            "rv_15m": round(state["rv_15m"], 6),
        },

        # =====================
        # 技术性支撑
        # =====================
        "technical": {
            "ema20": round(state["ema20"], 2),
            "ema60": round(state["ema60"], 2),
            "trend_bias": state["trend_bias"],

            "vwap": round(state["vwap"], 2),
            "vwap_bias": round(state["vwap_bias"], 4),

            "volume_ratio": round(state["volume_ratio"], 2),
            "atr_30m": round(state["atr_30m"], 3),
            "breakout_strength": round(state["breakout_strength"], 2),
        },

        # =====================
        # 方向强度评分
        # =====================
        "direction_strength": strength,

        # =====================
        # 数学期望
        # =====================
        "expectation": {
            "payout": payout,
            "ev": round(ev, 3),
            "ev_positive": ev > 0,
        },

        # =====================
        # 系统结论
        # =====================
        "decision": {
            "status": "执行交易" if (ev > 0 and strength["total"] >= 70) else "观望",
            "reason": (
                "波动概率高 + 方向强度充足"
                if (ev > 0 and strength["total"] >= 70)
                else "方向强度或期望不足"
            ),
        },

        # 原始状态
        "state": state,
    }

    return decision


# ============================================================
# 中文 Trade Card 渲染
# ============================================================

def render_trade_card_cn(d: dict) -> str:
    p = d["probability"]
    v = d["volatility"]
    t = d["technical"]
    e = d["expectation"]
    ds = d["direction_strength"]

    return f"""
================== 📊 30分钟交易决策卡 ==================

【基本信息】
交易标的    : {d['symbol']}
交易方向    : {d['direction']}
事件定义    : {d['event']}

【一、概率评估（模型 + 贝叶斯）】
波动概率 p_wave : {p['p_wave']}
置信区间宽度 CI : {p['ci_width']}
历史样本数     : {p['samples']}

【二、波动环境】
5分钟波动率  rv_5m  : {v['rv_5m']}
15分钟波动率 rv_15m : {v['rv_15m']}

【三、趋势与结构】
EMA20 / EMA60 : {t['ema20']} / {t['ema60']}
趋势判断      : {t['trend_bias']}
VWAP 偏离     : {t['vwap_bias']:.2%}

【四、成交量与突破质量】
成交量放大比  : {t['volume_ratio']} ×
30m ATR       : {t['atr_30m']}
突破强度评分  : {t['breakout_strength']}（相对ATR）

【五、方向强度评分（0–100）】
总评分        : {ds['total']}
趋势一致性    : {ds['detail']['trend_score']} / 25
VWAP 位置     : {ds['detail']['vwap_score']} / 25
成交量确认    : {ds['detail']['volume_score']} / 25
突破质量      : {ds['detail']['breakout_score']} / 25

【六、数学期望】
事件合约赔率  : {e['payout']}
单位期望 EV   : {e['ev']}

【七、系统结论】
决策建议 : {d['decision']['status']}
决策理由 : {d['decision']['reason']}

=========================================================
"""
