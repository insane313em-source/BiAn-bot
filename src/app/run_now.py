import pandas as pd
from src.core.decision import DecisionEngineV2
from src.executors.app_event_card import format_app_card

FEATURES_PATH = "data/features/training/features_20251227_compacted.parquet"

CAND_DELTAS = [0.001, 0.002, 0.003, 0.005, 0.008, 0.010]
CAND_T = [1, 3, 5, 10, 15, 30]
CAND_SIDE = ["UP", "DOWN"]
SYMBOLS = ["BTCUSDT", "ETHUSDT"]

def main():
    hist = pd.read_parquet(FEATURES_PATH)
    hist["ts"] = pd.to_datetime(hist["ts"], utc=True)
    hist["hit"] = hist["hit"].astype(int)

    # 最新状态：每个 symbol 取最新一条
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
        cards = engine.score_candidates(state, hist, candidates, min_support=500, min_wilson_lo=0.02)

        print("\n==============================")
        print("SYMBOL:", sym, "state:", state)
        if len(cards) == 0:
            print("No trade card passed filters.")
            continue

        top = cards.iloc[0].to_dict()
        print(format_app_card(top))

if __name__ == "__main__":
    main()
