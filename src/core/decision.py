import numpy as np
import pandas as pd
from joblib import load

def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z*z/n
    center = (p + z*z/(2*n)) / denom
    half = (z * np.sqrt((p*(1-p) + z*z/(4*n))/n)) / denom
    return center - half, center + half

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

class DecisionEngineV2:
    """
    输入：当前市场状态（rv_5m/rv_15m）+ 候选事件集合
    输出：Trade Cards（含 hist 证据 + model 概率 + blend）
    """
    def __init__(
        self,
        v2_path="data/models/v2/model_v2.joblib",
        cal_path="data/models/v2/calibrator_isotonic.joblib",
        blend_w=0.5,
    ):
        pack = load(v2_path)
        self.model = pack["model"]
        self.num_cols = pack["num_cols"]
        self.cat_cols = pack["cat_cols"]
        self.iso = load(cal_path)["calibrator"]
        self.blend_w = blend_w

    def score_candidates(self, state: dict, hist_df: pd.DataFrame, candidates: list,
                         min_support=500, min_wilson_lo=0.02):
        """
        state: {"symbol":"ETHUSDT","rv_5m":..., "rv_15m":...}
        hist_df: features 表（含 symbol/side/T_minutes/delta/hit）
        candidates: [{"symbol","side","T_minutes","delta"}...]
        """
        cards = []
        sym = state["symbol"]

        for c in candidates:
            if c["symbol"] != sym:
                continue
            side = c["side"]; T = int(c["T_minutes"]); d = float(c["delta"])

            sub = hist_df[
                (hist_df["symbol"] == sym) &
                (hist_df["side"] == side) &
                (hist_df["T_minutes"] == T) &
                (hist_df["delta"] == d)
            ]
            n = len(sub)
            if n < min_support:
                continue
            k = int(sub["hit"].sum())
            hr = k / n
            lo, hi = wilson_ci(k, n)
            if lo < min_wilson_lo:
                continue

            row = {
                "rv_5m": float(state["rv_5m"]),
                "rv_15m": float(state.get("rv_15m", np.nan)),
                "delta_over_sqrtT": d / np.sqrt(float(T)),
                "symbol": sym,
                "side": side,
                "T_minutes": T,
                "delta": d,
            }
            X = pd.DataFrame([row])[self.num_cols + self.cat_cols]
            p_raw = float(self.model.predict_proba(X)[0, 1])
            p_model = float(self.iso.transform([p_raw])[0])

            p_blend = float(sigmoid((1 - self.blend_w) * logit(hr) + self.blend_w * logit(p_model)))

            cards.append({
                "symbol": sym,
                "side": side,
                "T_minutes": T,
                "delta": d,
                "p_hist": hr,
                "p_model": p_model,
                "p_blend": p_blend,
                "hist_n": n,
                "wilson_lo": lo,
                "wilson_hi": hi,
                "state_rv_5m": float(state["rv_5m"]),
                "state_rv_15m": float(state.get("rv_15m", np.nan)),
            })

        out = pd.DataFrame(cards)
        if len(out) == 0:
            return out
        out = out.sort_values(["p_blend", "wilson_lo", "hist_n"], ascending=False).reset_index(drop=True)
        return out
