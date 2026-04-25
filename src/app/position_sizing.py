# ============================================================
# 仓位算法：EV × 方向强度 × 风险控制
# ============================================================

def clamp(x, lo, hi):
    return max(lo, min(x, hi))


def kelly_fraction(p: float, payout: float) -> float:
    """
    Kelly fraction for binary event:
    win: + (payout - 1)
    loss: -1
    """
    b = payout - 1
    if b <= 0:
        return 0.0
    f = (p * (b + 1) - 1) / b
    return max(0.0, f)


def position_fraction(
    p_wave: float,
    payout: float,
    direction_strength: float,
    *,
    k: float = 0.25,
    f_min: float = 0.01,
    f_max: float = 0.05,
):
    """
    返回仓位比例（账户百分比）
    """
    f_kelly = kelly_fraction(p_wave, payout)
    if f_kelly <= 0:
        return {
            "fraction": 0.0,
            "reason": "Kelly <= 0，数学期望不足"
        }

    f = k * f_kelly
    strength_factor = clamp(direction_strength / 100.0, 0.3, 1.0)
    f *= strength_factor
    f = clamp(f, f_min, f_max)

    return {
        "fraction": round(f, 4),
        "kelly_raw": round(f_kelly, 4),
        "strength_factor": round(strength_factor, 3),
        "reason": "OK"
    }


def position_size_usdt(account_equity: float, fraction: float) -> float:
    return round(account_equity * fraction, 2)
