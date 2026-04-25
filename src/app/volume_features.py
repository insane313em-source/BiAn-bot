# ============================================================
# Volume Shock
# ============================================================

def volume_shock(recent_vol: float, ema_vol: float) -> float:
    if ema_vol <= 0:
        return 1.0
    return recent_vol / ema_vol
