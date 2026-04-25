import os
import glob
import numpy as np
import pandas as pd
from joblib import dump

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

FEATURES_GLOB = "data/features/training/features_*compacted*.parquet"
OUT_DIR = "data/models/base"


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
    print(f"[train] loaded {len(df):,} rows from {path}")
    return df, path


def time_split(df: pd.DataFrame, train_frac: float = 0.8):
    n = len(df)
    cut = max(1, int(n * train_frac))
    train = df.iloc[:cut].copy()
    valid = df.iloc[cut:].copy()
    return train, valid


def main():
    ensure_dir(OUT_DIR)

    df, path = read_latest_features()

    # 目标
    df["hit"] = df["hit"].astype(int)

    # 特征：全部可解释、不会“玄学”
    feature_cols = [
        "delta_over_sqrtT",
        "rv_5m",
        "rv_15m",      # 可能有 NaN，会处理
        "spread_mid",  # 如果你的文件里没有这一列就会自动跳过
    ]

    # 兼容：如果某列不存在就移除
    feature_cols = [c for c in feature_cols if c in df.columns]

    # rv_15m 如果 NaN 太多会影响训练，允许去掉
    if "rv_15m" in feature_cols and df["rv_15m"].notna().mean() < 0.5:
        feature_cols.remove("rv_15m")
        print("[train] rv_15m too sparse -> removed")

    # spread_mid 如果不存在就不使用（你当前 compacted features 里一般没有 spread_mid）
    if "spread_mid" in feature_cols and df["spread_mid"].notna().mean() < 0.5:
        feature_cols.remove("spread_mid")
        print("[train] spread_mid too sparse/missing -> removed")

    # 清理缺失
    df = df.dropna(subset=feature_cols + ["hit"]).reset_index(drop=True)

    # 再确认两类样本
    classes = np.unique(df["hit"].to_numpy())
    if len(classes) < 2:
        raise RuntimeError(f"Only one class in data: {classes}")

    # 时间切分
    train_df, valid_df = time_split(df, 0.8)

    X_train = train_df[feature_cols].to_numpy(dtype=float)
    y_train = train_df["hit"].to_numpy(dtype=int)

    X_valid = valid_df[feature_cols].to_numpy(dtype=float)
    y_valid = valid_df["hit"].to_numpy(dtype=int)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            solver="lbfgs",
            max_iter=2000,
            class_weight="balanced",
        ))
    ])

    model.fit(X_train, y_train)

    p_train = model.predict_proba(X_train)[:, 1]
    p_valid = model.predict_proba(X_valid)[:, 1]

    train_brier = brier_score_loss(y_train, p_train)
    valid_brier = brier_score_loss(y_valid, p_valid)
    valid_ll = log_loss(y_valid, p_valid, labels=[0, 1])
    try:
        valid_auc = roc_auc_score(y_valid, p_valid)
    except Exception:
        valid_auc = float("nan")

    print(f"[metrics] train brier = {train_brier:.6f}")
    print(f"[metrics] valid brier = {valid_brier:.6f}")
    print(f"[metrics] valid logloss = {valid_ll:.6f}")
    print(f"[metrics] valid AUC = {valid_auc:.6f}")

    clf = model.named_steps["clf"]
    coefs = clf.coef_[0]
    intercept = clf.intercept_[0]

    coef_table = pd.DataFrame({"feature": feature_cols, "coef": coefs}).sort_values("coef", ascending=False)
    print("\n[model] intercept:", intercept)
    print("[model] coefficients:")
    print(coef_table.to_string(index=False))

    # 保存
    out_model_path = os.path.join(OUT_DIR, "logreg_base.joblib")
    dump(model, out_model_path)
    print(f"\n[train] saved model -> {out_model_path}")

    out_meta_path = os.path.join(OUT_DIR, "train_meta.txt")
    with open(out_meta_path, "w", encoding="utf-8") as f:
        f.write(f"source_features={path}\n")
        f.write(f"rows_total={len(df)}\n")
        f.write(f"rows_train={len(train_df)}\n")
        f.write(f"rows_valid={len(valid_df)}\n")
        f.write(f"features={feature_cols}\n")
        f.write(f"train_brier={train_brier}\n")
        f.write(f"valid_brier={valid_brier}\n")
        f.write(f"valid_logloss={valid_ll}\n")
        f.write(f"valid_auc={valid_auc}\n")
    print(f"[train] saved meta -> {out_meta_path}")


if __name__ == "__main__":
    main()
