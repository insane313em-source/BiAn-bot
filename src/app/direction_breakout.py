def breakout_direction(state: dict):
    if state["price"] > state["high_15m"]:
        return "LONG"
    if state["price"] < state["low_15m"]:
        return "SHORT"
    return None
