import pandas as pd
from src.core.decision import DecisionEngineV2
from src.executors.perp_sim_event import build_plan_from_card, save_plan, format_plan
from src.ingest.binance_public import get_entry_price, get_best_bid_ask

FEATURES_PATH = "data/features/training/features_20251227_compacted.parquet"

CAND_DELTAS = [0.001, 0.002, 0.003, 0.005, 0.008, 0.010]
CAND_T = [1, 3, 5, 10, 15, 30]
CAND_SIDE = ["UP", "DOWN"]
SYMBOLS = ["BTCUSDT", "ETHUSDT"]

# 硬闸门：宁可不做，也不乱做
MIN_SUPPORT = 500
MIN_WILSON_LO = 0.02
MIN_P_BLEND = 0.33

# entry 价格来源：mark/mid/last（推荐 mark 或 mid）
ENTRY_MODE = "mark"


def main():
    hist = pd.read_parquet(FEATURES_PATH)
    hist["ts"] = pd.to_datetime(hist["ts"], utc=True)
    hist["hit"] = hist["hit"].astype(int)

    latest = (
        hist.sort_values("ts")
            .groupby("symbol")
            .tail(1)
            .set_index("symbol")
    )

    engine = DecisionEngineV2(blend_w=0.5)

    candidates = [{"symbol": s, "side": side, "T_minutes": T, "delta": d}
                  for s in SYMBOLS for side in CAND_SIDE for T in CAND_T for d in CAND_DELTAS]

    for sym in SYMBOLS:
        if sym not in latest.index:
            continue

        state = {
            "symbol": sym,
            "rv_5m": float(latest.loc[sym]["rv_5m"]),
            "rv_15m": float(latest.loc[sym].get("rv_15m", float("nan"))),
        }

        cards = engine.score_candidates(
            state, hist, candidates,
            min_support=MIN_SUPPORT,
            min_wilson_lo=MIN_WILSON_LO
        )

        if len(cards) == 0:
            print(f"[plan] {sym}: no trade card passed filters")
            continue

        top = cards.iloc[0].to_dict()
        if float(top["p_blend"]) < MIN_P_BLEND:
            print(f"[plan] {sym}: top p_blend={top['p_blend']:.3f} < {MIN_P_BLEND} -> skip")
            continue

        # ✅ 用 Binance Futures 公共接口取实时 entry
        entry = get_entry_price(sym, mode=ENTRY_MODE)
        bid, ask = get_best_bid_ask(sym)

        plan = build_plan_from_card(top, entry_price=entry)
        path = save_plan(plan)

        print(format_plan(plan))
        print(f"[market] {sym} bid={bid:.4f} ask={ask:.4f} entry({ENTRY_MODE})={entry:.4f}")
        print(f"[plan] saved -> {path}\n")


if __name__ == "__main__":
    main()
