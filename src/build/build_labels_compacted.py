import os
from datetime import datetime, timezone
from typing import List

import numpy as np
import pandas as pd

IN_PATH = "data/derived/quotes_compacted_20251227.parquet"
OUT_DIR = "data/labels/hit_labels"

DELTAS = [0.0005, 0.0010, 0.0015, 0.0020]
T_MINUTES_SET = [5, 10, 20, 30]
SAMPLE_EVERY_SECONDS = 1



def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def utc_now():
    return datetime.now(timezone.utc)


def forward_rolling_max(a: np.ndarray, window: int) -> np.ndarray:
    s = pd.Series(a[::-1])
    return s.rolling(window=window, min_periods=window).max().to_numpy()[::-1]


def forward_rolling_min(a: np.ndarray, window: int) -> np.ndarray:
    s = pd.Series(a[::-1])
    return s.rolling(window=window, min_periods=window).min().to_numpy()[::-1]


def main():
    df = pd.read_parquet(IN_PATH, columns=["ts", "symbol", "mid"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.sort_values(["symbol", "ts"]).reset_index(drop=True)

    outputs: List[pd.DataFrame] = []

    for sym, g in df.groupby("symbol", sort=False):
        g = g.sort_values("ts").reset_index(drop=True)

        # 估算原始步长（秒），用于把T换成window_points
        # 如果你的数据非常稀疏，这里会提醒你
        dt = g["ts"].diff().dt.total_seconds()
        step_est = int(round(dt.median())) if dt.notna().any() else 1
        if step_est <= 0:
            step_est = 1

        # 采样：按秒对齐后再取每N秒一个点
        # 更稳：先把ts对齐到秒
        g["ts"] = g["ts"].dt.floor("s")
        g = g.drop_duplicates(["ts"], keep="last").reset_index(drop=True)

        if SAMPLE_EVERY_SECONDS > 1:
            g = g.iloc[::SAMPLE_EVERY_SECONDS, :].reset_index(drop=True)

        step_sec = max(SAMPLE_EVERY_SECONDS, step_est)

        if len(g) < 500:
            print(f"[labels] warning: {sym} rows={len(g)} (may be too little for long windows)")

        mid = g["mid"].to_numpy(dtype=np.float64)
        ts = g["ts"].to_numpy()

        for T in T_MINUTES_SET:
            window_points = int((T * 60) / step_sec)
            if window_points < 2 or len(mid) < window_points:
                continue

            fmax = forward_rolling_max(mid, window_points)
            fmin = forward_rolling_min(mid, window_points)
            valid = ~np.isnan(fmax) & ~np.isnan(fmin)
            if valid.sum() == 0:
                continue

            ts_v = ts[valid]
            S0_v = mid[valid]
            fmax_v = fmax[valid]
            fmin_v = fmin[valid]

            for d in DELTAS:
                strike_up = S0_v * (1.0 + d)
                hit_up = fmax_v >= strike_up
                outputs.append(pd.DataFrame({
                    "ts": ts_v,
                    "symbol": sym,
                    "side": "UP",
                    "T_minutes": T,
                    "delta": d,
                    "S0": S0_v,
                    "strike": strike_up,
                    "hit": hit_up.astype(bool),
                }))

                strike_dn = S0_v * (1.0 - d)
                hit_dn = fmin_v <= strike_dn
                outputs.append(pd.DataFrame({
                    "ts": ts_v,
                    "symbol": sym,
                    "side": "DOWN",
                    "T_minutes": T,
                    "delta": d,
                    "S0": S0_v,
                    "strike": strike_dn,
                    "hit": hit_dn.astype(bool),
                }))

        print(f"[labels] {sym} done")

    if not outputs:
        print("[labels] no outputs generated")
        return

    out = pd.concat(outputs, ignore_index=True)
    ensure_dir(OUT_DIR)
    out_path = os.path.join(OUT_DIR, f"hit_labels_20251227_compacted.parquet")
    out.to_parquet(out_path, index=False)
    print(f"[labels] wrote {len(out):,} rows -> {out_path}")

    # quick positives
    pos = int(out["hit"].sum())
    print(f"[labels] positives={pos} / {len(out)}")


if __name__ == "__main__":
    main()
