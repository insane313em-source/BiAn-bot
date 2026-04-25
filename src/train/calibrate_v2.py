import os, glob
import numpy as np
import pandas as pd
from joblib import load, dump
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss

FEATURES_GLOB = "data/features/training/features_*compacted*.parquet"
V2_PATH = "data/models/v2/model_v2.joblib"
OUT_DIR = "data/models/v2"

def ensure_dir(p): os.makedirs(p, exist_ok=True)

def three_way_time_split(df, train=0.7, calib=0.15, test=0.15):
    n=len(df)
    a=int(n*train); b=int(n*(train+calib))
    return df.iloc[:a].copy(), df.iloc[a:b].copy(), df.iloc[b:].copy()

def reliability_table(y, p, bins=10):
    y=np.asarray(y).astype(int); p=np.asarray(p).astype(float)
    edges=np.linspace(0,1,bins+1)
    rows=[]
    for i in range(bins):
        lo,hi=edges[i],edges[i+1]
        m=(p>=lo)&(p<hi) if i<bins-1 else (p>=lo)&(p<=hi)
        n=int(m.sum())
        if n==0: rows.append((lo,hi,0,np.nan,np.nan)); continue
        rows.append((lo,hi,n,float(p[m].mean()),float(y[m].mean())))
    return pd.DataFrame(rows, columns=["p_lo","p_hi","n","p_mean","hit_rate"])

def main():
    ensure_dir(OUT_DIR)
    pack = load(V2_PATH)
    model = pack["model"]
    num_cols = pack["num_cols"]
    cat_cols = pack["cat_cols"]

    files = sorted(glob.glob(FEATURES_GLOB))
    df = pd.read_parquet(files[-1])
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.sort_values(["ts","symbol"]).reset_index(drop=True)
    df["hit"] = df["hit"].astype(int)
    df = df.dropna(subset=num_cols + cat_cols + ["hit"]).reset_index(drop=True)

    train_df, calib_df, test_df = three_way_time_split(df, 0.7, 0.15, 0.15)

    X_calib, y_calib = calib_df[num_cols+cat_cols], calib_df["hit"]
    X_test, y_test = test_df[num_cols+cat_cols], test_df["hit"]

    p_calib_raw = model.predict_proba(X_calib)[:,1]
    p_test_raw  = model.predict_proba(X_test)[:,1]

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(p_calib_raw, y_calib)

    p_test_cal = iso.transform(p_test_raw)

    b_raw = brier_score_loss(y_test, p_test_raw)
    b_cal = brier_score_loss(y_test, p_test_cal)
    ll_raw = log_loss(y_test, p_test_raw, labels=[0,1])
    ll_cal = log_loss(y_test, p_test_cal, labels=[0,1])

    print(f"[cal-v2] TEST brier raw={b_raw:.6f} cal={b_cal:.6f}")
    print(f"[cal-v2] TEST logloss raw={ll_raw:.6f} cal={ll_cal:.6f}")

    print("\n[cal-v2] reliability (TEST calibrated):")
    print(reliability_table(y_test, p_test_cal, bins=10).to_string(index=False))

    out_path = os.path.join(OUT_DIR, "calibrator_isotonic.joblib")
    dump({"calibrator": iso}, out_path)
    print(f"\n[cal-v2] saved -> {out_path}")

if __name__ == "__main__":
    main()

