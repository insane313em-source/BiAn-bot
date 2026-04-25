import numpy as np
import pandas as pd
from joblib import load

FEATURES_PATH = "data/features/training/features_20251227_compacted.parquet"
BASE_MODEL_PATH = "data/models/base/logreg_base.joblib"
CAL_PATH = "data/models/calibration/isotonic_valid.joblib"

# 你要筛的候选空间（先按你现有 labels）
CAND_DELTAS = [0.001, 0.002, 0.003, 0.005, 0.008, 0.010]
CAND_T = [1, 3, 5, 10, 15, 30]
CAND_SIDE = ["UP", "DOWN"]
SYMBOLS = ["BTCUSDT", "ETHUSDT"]

MIN_SUPPORT = 200   # 历史样本数门槛（防止小样本胡扯）
TOPK = 5


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z*z/n
    center = (p + z*z/(2*n)) / denom
    half = (z * np.sqrt((p*(1-p) + z*z/(4*n))/n)) / denom
    return center - half, center + half


def main():
    df = pd.read_parquet(FEATURES_PATH)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df["hit"] = df["hit"].astype(int)

    base = load(BASE_MODEL_PATH)
    cal_pack = load(CAL_PATH)
    iso = cal_pack["calibrator"]
    feature_cols = cal_pack["feature_cols"]

    # 用最新一条“市场状态”做当前预测（你后面会换成实时流）
    # 这里为了稳定：每个 symbol 取最新一条 rv_5m/rv_15m 状态
    latest_state = (
        df.sort_values("ts")
          .groupby("symbol")
          .tail(1)
          .set_index("symbol")
    )

    cards = []
    for sym in SYMBOLS:
        if sym not in latest_state.index:
            continue

        state_row = latest_state.loc[sym]

        for side in CAND_SIDE:
            for T in CAND_T:
                for d in CAND_DELTAS:
                    # 过滤：只看历史上出现过的组合（支持度）
                    sub = df[
                        (df["symbol"] == sym) &
                        (df["side"] == side) &
                        (df["T_minutes"] == T) &
                        (df["delta"] == d)
                    ]
                    n = len(sub)
                    if n < MIN_SUPPORT:
                        continue

                    k = int(sub["hit"].sum())
                    hr = k / n
                    lo, hi = wilson_ci(k, n)

                    # 构造“当前候选”的特征（用最新状态 + 该候选的 delta/T）
                    delta_over_sqrtT = d / np.sqrt(float(T))
                    row = {
                        "delta_over_sqrtT": delta_over_sqrtT,
                        "rv_5m": float(state_row["rv_5m"]),
                    }
                    if "rv_15m" in feature_cols:
                        row["rv_15m"] = float(state_row.get("rv_15m", np.nan))
                    if "spread_mid" in feature_cols:
                        row["spread_mid"] = float(state_row.get("spread_mid", np.nan))

                    X = np.array([[row[c] for c in feature_cols]], dtype=float)
                    p_raw = float(base.predict_proba(X)[0, 1])
                    p_cal = float(iso.transform([p_raw])[0])

                    cards.append({
                        "symbol": sym,
                        "side": side,
                        "T_minutes": T,
                        "delta": d,
                        "p_raw": p_raw,
                        "p_cal": p_cal,
                        "hist_n": n,
                        "hist_hit_rate": hr,
                        "hist_wilson_lo": lo,
                        "hist_wilson_hi": hi,
                        "state_rv_5m": float(state_row["rv_5m"]),
                    })

    if not cards:
        print("No candidates passed MIN_SUPPORT. Reduce MIN_SUPPORT or collect more data.")
        return

    out = pd.DataFrame(cards)
    # 以 p_cal 优先，其次用下界（稳健）
    out = out.sort_values(["p_cal", "hist_wilson_lo"], ascending=False).reset_index(drop=True)

    print("\n=== TOP Trade Cards (you confirm to place order) ===")
    print(out.head(TOPK).to_string(index=False))

    # 也把完整表保存，方便你做 UI
    out_path = "data/reports/trade_cards_latest.parquet"
    import os
    os.makedirs("data/reports", exist_ok=True)
    out.to_parquet(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
