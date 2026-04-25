import os, json, glob
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import joblib


# ---------------- paths (auto find latest) ----------------
def find_latest(path_glob: str) -> str:
    files = sorted(glob.glob(path_glob))
    if not files:
        raise FileNotFoundError(f"No files matched: {path_glob}")
    return files[-1]


LABELS_PATH = find_latest("data/labels/event_labels_hilo/event_labels_hilo_*.parquet")
FEATURES_PATH = find_latest("data/features/training/features_*_compacted.parquet")
MODEL_PATH = find_latest("data/models/v2/model*.joblib")

# calibrator：可选（找不到就用 raw）
try:
    CAL_PATH = find_latest("data/models/v2/*cal*.joblib")
except FileNotFoundError:
    CAL_PATH = None

OUT_DIR = "data/reports"

# 事件窗口
T_LIST = [10, 30, 60, 1440]
DELTA_LIST = [0.001]
SYMBOLS = ["BTCUSDT", "ETHUSDT"]

# walk-forward：按“天”滚动（数据少时会自动退化为单次评估）
MIN_TRAIN_DAYS = 2
TEST_DAYS = 1
STEP_DAYS = 1

# reliability bins
BINS = [0.0,0.05,0.10,0.15,0.20,0.30,0.40,0.50,0.60,0.70,0.80,0.90,1.0]


# ---------------- metrics ----------------
def now_utc_iso():
    return datetime.now(timezone.utc).isoformat()

def ece(y, p, bins):
    y = np.asarray(y).astype(float)
    p = np.asarray(p).astype(float)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi)
        if m.any():
            e += (m.mean()) * abs(p[m].mean() - y[m].mean())
    return float(e)

def brier(y, p):
    y = np.asarray(y).astype(float)
    p = np.asarray(p).astype(float)
    return float(np.mean((p - y) ** 2))

def logloss(y, p, eps=1e-12):
    y = np.asarray(y).astype(float)
    p = np.clip(np.asarray(p).astype(float), eps, 1-eps)
    return float(-np.mean(y*np.log(p) + (1-y)*np.log(1-p)))

def auc_approx(y, p):
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    pos = p[y==1]
    neg = p[y==0]
    if len(pos)==0 or len(neg)==0:
        return float("nan")
    ranks = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    r_pos = ranks[:len(pos)].sum()
    U = r_pos - len(pos)*(len(pos)+1)/2
    return float(U / (len(pos)*len(neg)))

def reliability_table(y, p, bins):
    y = np.asarray(y).astype(float)
    p = np.asarray(p).astype(float)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi)
        if not m.any():
            continue
        rows.append({
            "p_lo": lo, "p_hi": hi,
            "n": int(m.sum()),
            "p_mean": float(p[m].mean()),
            "hit_rate": float(y[m].mean()),
        })
    return rows


# ---------------- join (stable) ----------------
def prepare_join(features: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """
    最稳的 asof 合并：按 symbol 分组分别 merge_asof（不使用 by），避免 left keys must be sorted 的坑。
    """
    features = features.copy()
    labels = labels.copy()

    features["ts"] = pd.to_datetime(features["ts"], utc=True, errors="coerce")
    labels["ts"] = pd.to_datetime(labels["ts"], utc=True, errors="coerce")

    features = features.dropna(subset=["ts", "symbol"])
    labels = labels.dropna(subset=["ts", "symbol"])

    need_f = {"ts", "symbol", "rv_5m", "rv_15m"}
    miss = need_f - set(features.columns)
    if miss:
        raise RuntimeError(f"features missing columns: {miss}. cols={list(features.columns)}")

    features = (
        features.sort_values(["symbol", "ts"], kind="mergesort")
        .drop_duplicates(["symbol", "ts"], keep="last")
        .reset_index(drop=True)
    )

    labels = (
        labels.sort_values(["symbol", "ts", "side", "T_minutes", "delta"], kind="mergesort")
        .drop_duplicates(["symbol", "ts", "side", "T_minutes", "delta"], keep="last")
        .reset_index(drop=True)
    )

    outs = []
    syms = sorted(set(labels["symbol"].unique()) & set(features["symbol"].unique()))
    if not syms:
        raise RuntimeError("No overlapping symbols between labels and features")

    for sym in syms:
        l = labels[labels["symbol"] == sym].sort_values("ts", kind="mergesort").reset_index(drop=True)
        r = features[features["symbol"] == sym].sort_values("ts", kind="mergesort").reset_index(drop=True)

        m = pd.merge_asof(
            l, r,
            on="ts",
            direction="backward",
            tolerance=pd.Timedelta("5min"),
            allow_exact_matches=True,
        )
        m = m.dropna(subset=["rv_5m", "rv_15m"])
        outs.append(m)

    return pd.concat(outs, ignore_index=True)


# ---------------- probs ----------------
def add_model_probs(df, model, calibrator):
    """
    规范化列名 + 计算 v2 概率：
    - 优先使用 labels 侧字段（通常是 *_x）
    - 兼容 merge 后出现 symbol_x/symbol_y, T_minutes_x/T_minutes_y, delta_x/delta_y, hit_x/hit_y
    """
    df = df.copy()

    # ---- canonicalize columns ----
    def pick(col_base):
        # 优先 x，再原名，再 y
        for c in [f"{col_base}_x", col_base, f"{col_base}_y"]:
            if c in df.columns:
                return c
        return None

    sym_c = pick("symbol")
    side_c = pick("side")
    T_c = pick("T_minutes")
    delta_c = pick("delta")
    hit_c = pick("hit")

    if sym_c is None:
        raise RuntimeError(f"Missing symbol columns. cols={list(df.columns)}")
    if side_c is None:
        raise RuntimeError(f"Missing side columns. cols={list(df.columns)}")
    if T_c is None:
        raise RuntimeError(f"Missing T_minutes columns. cols={list(df.columns)}")
    if delta_c is None:
        raise RuntimeError(f"Missing delta columns. cols={list(df.columns)}")
    if hit_c is None:
        raise RuntimeError(f"Missing hit columns. cols={list(df.columns)}")

    # 写回规范列
    df["symbol"] = df[sym_c]
    df["side"] = df[side_c]
    df["T_minutes"] = df[T_c]
    df["delta"] = df[delta_c]
    df["hit"] = df[hit_c]

    # 类型
    df["delta"] = pd.to_numeric(df["delta"], errors="coerce")
    df["T_minutes"] = pd.to_numeric(df["T_minutes"], errors="coerce")
    df["hit"] = pd.to_numeric(df["hit"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["delta", "T_minutes", "hit", "rv_5m", "rv_15m"]).copy()
    df["hit"] = df["hit"].astype(int)

    # v2 feature
    df["delta_over_sqrtT"] = df["delta"] / np.sqrt(df["T_minutes"].astype(float))

    X = df[["rv_5m", "rv_15m", "delta_over_sqrtT"]]
    p_raw = model.predict_proba(X)[:, 1].astype(float)

    if calibrator is None:
        p_cal = p_raw
    else:
        p_cal = calibrator.predict_proba(p_raw.reshape(-1, 1))[:, 1].astype(float)

    df["p_raw"] = p_raw
    df["p_cal"] = p_cal

    # 只保留我们需要的列，防止后面继续被 x/y 污染
    keep = [
        "ts", "symbol", "side", "T_minutes", "delta",
        "hit", "entry", "barrier",
        "rv_5m", "rv_15m",
        "delta_over_sqrtT",
        "p_raw", "p_cal",
    ]
    keep = [c for c in keep if c in df.columns]
    return df[keep]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("[wf] labels:", LABELS_PATH)
    print("[wf] features:", FEATURES_PATH)
    print("[wf] model:", MODEL_PATH)
    print("[wf] calibrator:", CAL_PATH if CAL_PATH else "(none -> use raw)")

    labels = pd.read_parquet(LABELS_PATH)
    # labels 必须有：ts symbol side T_minutes delta hit
    for c in ["ts", "symbol", "side", "T_minutes", "delta", "hit"]:
        if c not in labels.columns:
            raise RuntimeError(f"labels missing {c}. cols={list(labels.columns)}")

    labels = labels[labels["symbol"].isin(SYMBOLS) & labels["T_minutes"].isin(T_LIST) & labels["delta"].isin(DELTA_LIST)].copy()
    labels["hit"] = labels["hit"].astype(int)

    feats = pd.read_parquet(FEATURES_PATH)
    feats = feats[feats["symbol"].isin(SYMBOLS)].copy()

    joined = prepare_join(feats, labels)
    print("[wf] joined rows:", len(joined))
    print("[wf] joined cols:", list(joined.columns))

    # ---- load model (dict-safe) ----
model_obj = joblib.load(MODEL_PATH)
print("[wf] model_obj type:", type(model_obj))

if isinstance(model_obj, dict):
    if "model" not in model_obj:
        raise RuntimeError(f"Model dict has no 'model' key. keys={list(model_obj.keys())}")
    model = model_obj["model"]
else:
    model = model_obj

    print("[wf] model type:", type(model_obj))


    calibrator = joblib.load(CAL_PATH) if CAL_PATH else None
    joined = add_model_probs(joined, model, calibrator)

    joined, days = split_by_day(joined)
    print("[wf] days:", [str(d.date()) for d in days])

    results = []

    # 数据少：退化成 “整体一次评估”
    if len(days) < (MIN_TRAIN_DAYS + TEST_DAYS):
        print(f"[wf] not enough days for walk-forward (have {len(days)} days). Running single-pass evaluation on all data.")
        for T in T_LIST:
            sub = joined[(joined["T_minutes"] == T)]
            if len(sub) < 200:
                continue
            y = sub["hit"].to_numpy()
            p = sub["p_cal"].to_numpy()
            results.append({
                "fold": 0,
                "train_days": [],
                "test_days": [str(d.date()) for d in days],
                "T_minutes": int(T),
                "n": int(len(sub)),
                "pos": int(y.sum()),
                "pos_rate": float(y.mean()),
                "brier": brier(y,p),
                "logloss": logloss(y,p),
                "auc": auc_approx(y,p),
                "ece": ece(y,p,BINS),
                "reliability": reliability_table(y,p,BINS),
            })
    else:
        fold = 0
        i = 0
        while i + MIN_TRAIN_DAYS + TEST_DAYS <= len(days):
            train_days = days[i : i + MIN_TRAIN_DAYS]
            test_days = days[i + MIN_TRAIN_DAYS : i + MIN_TRAIN_DAYS + TEST_DAYS]
            i += STEP_DAYS
            fold += 1

            test = joined[joined["day"].isin(test_days)]

            for T in T_LIST:
                sub = test[(test["T_minutes"] == T)]
                if len(sub) < 200:
                    continue
                y = sub["hit"].to_numpy()
                p = sub["p_cal"].to_numpy()
                results.append({
                    "fold": fold,
                    "train_days": [str(d.date()) for d in train_days],
                    "test_days": [str(d.date()) for d in test_days],
                    "T_minutes": int(T),
                    "n": int(len(sub)),
                    "pos": int(y.sum()),
                    "pos_rate": float(y.mean()),
                    "brier": brier(y,p),
                    "logloss": logloss(y,p),
                    "auc": auc_approx(y,p),
                    "ece": ece(y,p,BINS),
                    "reliability": reliability_table(y,p,BINS),
                })

    out = {
        "ts_utc": now_utc_iso(),
        "labels_path": LABELS_PATH,
        "features_path": FEATURES_PATH,
        "model_path": MODEL_PATH,
        "cal_path": CAL_PATH,
        "folds": results,
    }

    out_path = os.path.join(OUT_DIR, f"wf_event_eval_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"[wf] wrote -> {out_path}")

    df = pd.DataFrame(results)
    if df.empty:
        print("[wf] no eval rows produced (too few samples). collect more data.")

    agg = df.groupby("T_minutes").agg(
        folds=("fold","count"),
        n=("n","sum"),
        pos_rate=("pos_rate","mean"),
        brier=("brier","mean"),
        logloss=("logloss","mean"),
        auc=("auc","mean"),
        ece=("ece","mean"),
    ).sort_index()

    print("\n[wf] summary:")
    print(agg.to_string())


if __name__ == "__main__":
    main()
