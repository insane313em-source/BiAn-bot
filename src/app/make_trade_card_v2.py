import glob
import numpy as np
import pandas as pd
import joblib

from src.stats.bayes_winrate import add_bayes_winrate


# ---------------- utils ----------------
def find_latest(path_glob: str) -> str:
    files = sorted(glob.glob(path_glob))
    if not files:
        raise FileNotFoundError(f"No files matched: {path_glob}")
    return files[-1]


def ensure_utc_ts(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, errors="coerce")


def compute_rv_from_quotes(df_q: pd.DataFrame, window: str) -> float:
    """
    Realized vol proxy:
      rv = sqrt(sum(logret^2)) within last `window` (e.g. '5min', '15min')
    """
    df = df_q.sort_values("ts").copy()
    df["mid"] = pd.to_numeric(df["mid"], errors="coerce")
    df = df.dropna(subset=["ts", "mid"])
    if len(df) < 20:
        return np.nan

    df = df.set_index("ts").sort_index()
    end = df.index.max()
    start = end - pd.Timedelta(window)
    df = df.loc[df.index >= start]
    if len(df) < 20:
        return np.nan

    r = np.log(df["mid"]).diff().dropna()
    if len(r) < 10:
        return np.nan

    return float(np.sqrt(np.sum((r.values) ** 2)))


def load_live_state_from_compacted_quotes(path: str, symbols):
    """
    From quotes_compacted parquet compute current state: rv_5m, rv_15m
    Required cols: ts, symbol, mid
    """
    q = pd.read_parquet(path, columns=["ts", "symbol", "mid"])
    q["ts"] = ensure_utc_ts(q["ts"])
    q = q.dropna(subset=["ts", "symbol", "mid"])
    q = q[q["symbol"].isin(symbols)].copy()

    states = []
    for sym in symbols:
        qs = q[q["symbol"] == sym].copy()
        rv_5m = compute_rv_from_quotes(qs, "5min")
        rv_15m = compute_rv_from_quotes(qs, "15min")
        states.append({"symbol": sym, "rv_5m": rv_5m, "rv_15m": rv_15m})
    return pd.DataFrame(states)


def model_unpack(model_obj):
    """
    joblib may store dict({model: pipeline, ...}) or direct estimator/pipeline
    """
    if isinstance(model_obj, dict):
        if "model" not in model_obj:
            raise RuntimeError(f"Model dict has no 'model'. keys={list(model_obj.keys())}")
        return model_obj["model"]
    return model_obj


def calibrator_unpack(cal_obj):
    """
    joblib may store dict({calibrator/model/iso/...}) or direct calibrator
    """
    if isinstance(cal_obj, dict):
        for k in ["calibrator", "model", "iso", "estimator"]:
            if k in cal_obj:
                return cal_obj[k]
        raise RuntimeError(f"Calibrator dict has no known key. keys={list(cal_obj.keys())}")
    return cal_obj


def calibrator_predict(calibrator, p_raw: np.ndarray) -> np.ndarray:
    """
    p_raw shape=(n,) -> p_cal shape=(n,)
    supports:
      - predict_proba
      - isotonic.predict
    """
    p_raw = np.asarray(p_raw, dtype=float).reshape(-1)

    if calibrator is None:
        return p_raw

    if hasattr(calibrator, "predict_proba"):
        return calibrator.predict_proba(p_raw.reshape(-1, 1))[:, 1].astype(float)

    if hasattr(calibrator, "predict"):
        out = calibrator.predict(p_raw.reshape(-1, 1))
        out = np.asarray(out, dtype=float).reshape(-1)
        return np.clip(out, 0.0, 1.0)

    raise RuntimeError(f"Unknown calibrator type: {type(calibrator)}")


def ev_per_1(p: float, payout: float, fee: float) -> float:
    """
    Expected value per 1 USDT stake.
    Assume:
      win  -> profit = payout-1 (net)
      lose -> profit = -1
      fee  -> subtract fee (as fraction of stake)
    """
    p = float(np.clip(p, 0.0, 1.0))
    return p * (payout - 1.0) + (1.0 - p) * (-1.0) - fee


# ---------------- config ----------------
SYMBOLS = ["BTCUSDT", "ETHUSDT"]
T_LIST = [10, 30, 60, 1440]
DELTA_LIST = [0.001]
SIDES = ["UP", "DOWN"]

TOP_K = 12

# reliability filters
MIN_N = 200
MAX_CI_WIDTH = 0.25

# probability filter (still useful)
MIN_P_FINAL = 0.10

# EV config (edit later to match Binance app)
PAYOUT = 1.90       # win returns 1.90x stake (net profit = 0.90)
FEE = 0.002         # 0.2% friction
STAKE_USDT = 100.0  # only for EV$ display

# optional: time-penalty in EV (per 1 stake)
# makes very long windows less attractive unless EV is strong
TIME_PENALTY_LAMBDA = 0.0  # set to 0.0 first; later you can use e.g. 0.01


def main():
    # 1) load model + calibrator
    model_path = find_latest("data/models/v2/model*.joblib")
    cal_path = find_latest("data/models/v2/calibrator*.joblib")

    model_obj = joblib.load(model_path)
    model = model_unpack(model_obj)

    cal_obj = joblib.load(cal_path)
    calibrator = calibrator_unpack(cal_obj)

    print(f"[card] model: {model_path}")
    print(f"[card] model type: {type(model_obj)} -> {type(model)}")
    print(f"[card] calibrator: {cal_path}")
    print(f"[card] calibrator type: {type(cal_obj)} -> {type(calibrator)}")
    print(f"[card] EV params: PAYOUT={PAYOUT} FEE={FEE} STAKE={STAKE_USDT}")

    # 2) live state
    quotes_path = find_latest("data/derived/quotes_compacted_*.parquet")
    state = load_live_state_from_compacted_quotes(quotes_path, SYMBOLS)
    state = state.dropna(subset=["rv_5m", "rv_15m"]).copy()
    if state.empty:
        print("[card] state empty (rv not available). run quotes collector + compact_quotes longer.")
        return

    # 3) load labels for Bayes stats
    labels_path = find_latest("data/labels/event_labels_hilo/event_labels_hilo_*.parquet")
    labels = pd.read_parquet(labels_path)

    need = ["ts", "symbol", "side", "T_minutes", "delta", "hit"]
    miss = [c for c in need if c not in labels.columns]
    if miss:
        raise RuntimeError(f"[card] labels missing columns {miss}. cols={list(labels.columns)}")

    labels = labels[labels["symbol"].isin(SYMBOLS)].copy()
    labels["ts"] = ensure_utc_ts(labels["ts"])
    labels["hit"] = pd.to_numeric(labels["hit"], errors="coerce").fillna(0).astype(int)
    labels["delta"] = pd.to_numeric(labels["delta"], errors="coerce")
    labels["T_minutes"] = pd.to_numeric(labels["T_minutes"], errors="coerce")
    labels = labels.dropna(subset=["symbol", "side", "T_minutes", "delta"])

    labels = labels[labels["T_minutes"].isin(T_LIST) & labels["delta"].isin(DELTA_LIST)].copy()

    bayes = add_bayes_winrate(
        labels,
        group_cols=("symbol", "side", "T_minutes", "delta"),
        hit_col="hit",
        ci=0.95,
    )

    # 4) build candidate grid (feed pipeline-required columns!)
    grid = []
    for _, st in state.iterrows():
        sym = st["symbol"]
        rv_5m = float(st["rv_5m"])
        rv_15m = float(st["rv_15m"])

        for side in SIDES:
            for T in T_LIST:
                for delta in DELTA_LIST:
                    delta_over_sqrtT = float(delta / np.sqrt(float(T)))

                    X = pd.DataFrame([{
                        "symbol": sym,
                        "side": side,
                        "T_minutes": int(T),
                        "delta": float(delta),
                        "rv_5m": float(rv_5m),
                        "rv_15m": float(rv_15m),
                        "delta_over_sqrtT": float(delta_over_sqrtT),
                    }])

                    p_raw = float(model.predict_proba(X)[:, 1][0])
                    p_cal = float(calibrator_predict(calibrator, np.array([p_raw]))[0])

                    grid.append({
                        "symbol": sym,
                        "side": side,
                        "T_minutes": int(T),
                        "delta": float(delta),
                        "p_raw": p_raw,
                        "p_cal": p_cal,
                        "state_rv_5m": rv_5m,
                        "state_rv_15m": rv_15m,
                    })

    cards = pd.DataFrame(grid)

    # 5) merge Bayes stats
    cards = cards.merge(bayes, on=["symbol", "side", "T_minutes", "delta"], how="left")
    cards = cards.dropna(subset=["p_bayes", "ci_lo", "ci_hi", "ci_width", "n_samples"]).copy()

    # 6) reliability filters
    cards = cards[cards["n_samples"] >= MIN_N].copy()
    cards = cards[cards["ci_width"] <= MAX_CI_WIDTH].copy()
    if cards.empty:
        print("[card] no card passed reliability filters.")
        print("  tip: temporarily set MIN_N=50, MAX_CI_WIDTH=0.40")
        return

    # 7) blend: CI narrower -> trust history more
    w_hist = 1.0 / (1.0 + 10.0 * cards["ci_width"].astype(float))
    w_hist = w_hist.clip(0.15, 0.70)
    cards["w_hist"] = w_hist

    cards["p_final"] = (1.0 - cards["w_hist"]) * cards["p_cal"] + cards["w_hist"] * cards["p_bayes"]

    # 8) EV + filters
    cards["ev_per_1"] = cards["p_final"].astype(float).apply(lambda p: ev_per_1(p, PAYOUT, FEE))
    # optional time penalty
    if TIME_PENALTY_LAMBDA and TIME_PENALTY_LAMBDA > 0:
        cards["ev_per_1"] = cards["ev_per_1"] - TIME_PENALTY_LAMBDA * np.log1p(cards["T_minutes"].astype(float))

    cards["ev_usdt"] = cards["ev_per_1"] * STAKE_USDT

    # keep only positive EV
    cards = cards[cards["ev_per_1"] > 0].copy()
    if cards.empty:
        print("[card] no POSITIVE-EV card under current PAYOUT/FEE assumptions.")
        print("  tip: adjust PAYOUT to match app, or collect more data, or lower delta / change features.")
        return

    # still apply a light p filter
    cards = cards[cards["p_final"] >= MIN_P_FINAL].copy()
    if cards.empty:
        print("[card] positive-EV existed but p_final below MIN_P_FINAL; lower MIN_P_FINAL temporarily.")
        return

    # 9) rank by EV (primary) then narrower CI (secondary)
    cards = cards.sort_values(["ev_per_1", "ci_width"], ascending=[False, True]).head(TOP_K)

    show_cols = [
        "symbol", "side", "T_minutes", "delta",
        "p_raw", "p_cal",
        "p_bayes", "ci_lo", "ci_hi", "ci_width",
        "n_samples", "n_hits",
        "w_hist", "p_final",
        "ev_per_1", "ev_usdt",
        "state_rv_5m", "state_rv_15m",
    ]

    print("\n=== TOP Trade Cards (v2 + Bayes CI + EV) ===")
    print(cards[show_cols].to_string(index=False))

    # also print the single best suggestion in a "human" format
    best = cards.iloc[0].to_dict()
    print("\n=== BEST (human summary) ===")
    print(
        f"{best['symbol']} {best['side']}  T={int(best['T_minutes'])}m  delta={best['delta']*100:.2f}%\n"
        f"p_final={best['p_final']:.3f}  bayes={best['p_bayes']:.3f}  CI=[{best['ci_lo']:.3f},{best['ci_hi']:.3f}]  n={int(best['n_samples'])}\n"
        f"EV/1={best['ev_per_1']:.4f}  EV@{STAKE_USDT:.0f}={best['ev_usdt']:.2f} USDT  (assume payout={PAYOUT}, fee={FEE})"
    )


if __name__ == "__main__":
    main()
