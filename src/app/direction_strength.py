# ============================================================
# Direction Strength with Market Microstructure
# ============================================================

def direction_strength(
    state: dict,
    side: str,
    *,
    obi: float,
    vol_shock: float
) -> dict:
    """
    side: 'UP' or 'DOWN'
    obi: order book imbalance [-1, 1]
    vol_shock: volume shock ratio
    """

    score = 0
    detail = {}

    rv5 = state["rv_5m"]
    rv15 = state["rv_15m"]

    # 1️⃣ 波动状态
    if rv5 > 0.0003:
        score += 30
        detail["volatility"] = "HIGH"
    elif rv5 > 0.00015:
        score += 18
        detail["volatility"] = "MID"
    else:
        score += 5
        detail["volatility"] = "LOW"

    # 2️⃣ 波动加速
    if rv5 > rv15 * 1.2:
        score += 20
        detail["acceleration"] = "UP"
    else:
        score += 8
        detail["acceleration"] = "FLAT"

    # 3️⃣ 盘口不平衡（关键）
    if side == "UP":
        obi_effect = obi
    else:
        obi_effect = -obi

    if obi_effect > 0.15:
        score += 25
        detail["orderbook"] = "STRONG"
    elif obi_effect > 0.05:
        score += 15
        detail["orderbook"] = "WEAK"
    else:
        score += 5
        detail["orderbook"] = "NEUTRAL"

    detail["obi"] = round(obi, 3)

    # 4️⃣ 成交量冲击
    if vol_shock > 1.5:
        score += 20
        detail["volume"] = "SHOCK"
    elif vol_shock > 1.1:
        score += 10
        detail["volume"] = "ACTIVE"
    else:
        score += 3
        detail["volume"] = "NORMAL"

    detail["vol_shock"] = round(vol_shock, 2)

    # 5️⃣ 噪声惩罚
    if rv5 < 0.0001 and vol_shock < 0.9:
        score -= 20
        detail["noise_penalty"] = True
    else:
        detail["noise_penalty"] = False

    score = max(0, min(100, score))

    return {
        "total": score,
        "detail": detail
    }
