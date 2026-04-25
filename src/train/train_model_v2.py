import os
import glob
import numpy as np
import pandas as pd
from joblib import dump

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

FEATURES_GLOB = "data/features/training/features_*compacted*.parquet"
OUT_DIR = "data/models/v2"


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
    df["hit"] = df["hit"].astype(int)
    return df, path


def three_way_time_split(df: pd.DataFrame, train=0.7, calib=0.15, test=0.15):
    n = len(df)
    a = int(n * train)
    b = int(n * (train + calib))
    return df.iloc[:a].copy(), df.iloc[a:b].copy(), df.iloc[b:].copy()


def main():
    ensure_dir(OUT_DIR)

    df, path = read_latest_features()

    # 只用我们确认存在的列
    num_cols = ["rv_5m", "rv_15m", "delta_over_sqrtT"]
    num_cols = [c for c in num_cols if c in df.columns]

    cat_cols = ["symbol", "side", "T_minutes", "delta"]  # 事件定义本身也进模型
    cat_cols = [c for c in cat_cols if c in df.columns]

    df = df.dropna(subset=num_cols + cat_cols + ["hit"]).reset_index(drop=True)

    train_df, calib_df, test_df = three_way_time_split(df, 0.7, 0.15, 0.15)

    X_train, y_train = train_df[num_cols + cat_cols], train_df["hit"]
    X_calib, y_calib = calib_df[num_cols + cat_cols], calib_df["hit"]
    X_test, y_test = test_df[num_cols + cat_cols], test_df["hit"]

    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("scaler", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ],
        remainder="drop",
    )

    model = Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(
            solver="lbfgs",
            max_iter=2000,
            class_weight="balanced",
        ))
    ])

    model.fit(X_train, y_train)

    p_test = model.predict_proba(X_test)[:, 1]
    b = brier_score_loss(y_test, p_test)
    ll = log_loss(y_test, p_test, labels=[0, 1])
    try:
        auc = roc_auc_score(y_test, p_test)
    except Exception:
        auc = float("nan")

    print(f"[v2] test brier={b:.6f} logloss={ll:.6f} AUC={auc:.6f}")
    print(f"[v2] rows train={len(train_df):,} calib={len(calib_df):,} test={len(test_df):,}")

    out_model_path = os.path.join(OUT_DIR, "model_v2.joblib")
    dump({"model": model, "num_cols": num_cols, "cat_cols": cat_cols, "source_features": path}, out_model_path)
    print(f"[v2] saved -> {out_model_path}")


if __name__ == "__main__":
    main()
