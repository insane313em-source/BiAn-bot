import os
import glob
import numpy as np
import pandas as pd
from joblib import load, dump

from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss

FEATURES_GLOB = "data/features/training/features_*compacted*.parquet"
BASE_MODEL_PATH = "data/models/base/logreg_base.joblib"
OUT_DIR = "data/models/calibration"


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def read_latest_features():
    files = sorted(glob.glob(FEATURES_GLOB))
    if not files:
        raise RuntimeError(f"No features files found: {FEATURES_GLOB}")
    path = files[-1]
    df = pd.read_parquet(path)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.sort_values(["ts", "symbol"]).reset_index(drop=True)
    return df, path


def time_split(df: pd.DataFrame, train_frac: float = 0.8):
    n = len(df)
    cut = max(1, int(n * train_frac))
    train = df.iloc[:cut].copy()
    valid = df.iloc[cut:].copy()
    return train, valid


def reliability_table(y, p, bins=10):
    # 分桶看校准质量：每桶样本数、预测均值、真实命中率
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)

    rows = []
    for i in range(bins):
        lo, hi = edges[i], edges[i+1]
        if i < bins - 1:
            m = (p >= lo) & (p < hi)
        else:
            m = (p >= lo) & (p <= hi)

        n = int(m.sum())
        if n == 0:
            rows.append((lo, hi, 0, np.nan, np.nan))
            continue
        rows.append((lo, hi, n, float(p[m].mean()), float(y[m].mean())))

    return pd.DataFrame(rows, columns=["p_lo", "p_hi", "n", "p_mean", "hit_rate"])


def main():
    ensure_dir(OUT_DIR)

    df, fpath = read_latest_features()
    df["hit"] = df["hit"].astype(int)

    # 读取 base 模型并推断它用的特征（从 pipeline 里拿不到列名，所以按我们训练时同样的逻辑选）
    base = load(BASE_MODEL_PATH)

    # 这几个是我们训练时的列；不存在就跳过
    candidate_cols = ["delta_over_sqrtT", "rv_5m", "rv_15m", "spread_mid"]
    feature_cols = [c for c in candidate_cols if c in df.columns]

    # 和训练脚本一致：稀疏就去掉
    if "rv_15m" in feature_cols and df["rv_15m"].notna().mean() < 0.5:
        feature_cols.remove("rv_15m")
    if "spread_mid" in feature_cols and df["spread_mid"].notna().mean() < 0.5:
        feature_cols.remove("spread_mid")

    df = df.dropna(subset=feature_cols + ["hit"]).reset_index(drop=True)

    train_df, valid_df = time_split(df, 0.8)

    X_valid = valid_df[feature_cols].to_numpy(dtype=float)
    y_valid = valid_df["hit"].to_numpy(dtype=int)

    p_raw = base.predict_proba(X_valid)[:, 1]

    # isotonic 校准：单调映射 p_raw -> p_cal
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(p_raw, y_valid)
    p_cal = iso.transform(p_raw)

    # 指标对比（校准前后）
    b_raw = brier_score_loss(y_valid, p_raw)
    b_cal = brier_score_loss(y_valid, p_cal)
    ll_raw = log_loss(y_valid, p_raw, labels=[0, 1])
    ll_cal = log_loss(y_valid, p_cal, labels=[0, 1])

    print(f"[cal] valid brier raw={b_raw:.6f}  cal={b_cal:.6f}")
    print(f"[cal] valid logloss raw={ll_raw:.6f} cal={ll_cal:.6f}")

    # 分桶表
    tab_raw = reliability_table(y_valid, p_raw, bins=10)
    tab_cal = reliability_table(y_valid, p_cal, bins=10)

    print("\n[cal] reliability (raw):")
    print(tab_raw.to_string(index=False))
    print("\n[cal] reliability (calibrated):")
    print(tab_cal.to_string(index=False))

    # 保存
    out_path = os.path.join(OUT_DIR, "isotonic_valid.joblib")
    dump({"calibrator": iso, "feature_cols": feature_cols, "features_file": fpath}, out_path)
    print(f"\n[cal] saved -> {out_path}")


if __name__ == "__main__":
    main()
