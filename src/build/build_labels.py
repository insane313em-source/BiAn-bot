import os
import glob
from datetime import datetime, timezone
from typing import List

import numpy as np
import pandas as pd

# ---------- 标签配置 ----------
DELTAS = [0.001, 0.002, 0.003, 0.005, 0.008, 0.010]  # 加了 0.1%
T_MINUTES_SET = [1, 3, 5, 10, 15, 30]
SAMPLE_EVERY_SECONDS = 2

QUOTES_GLOB = "data/raw/spot_perp/perp_quotes_*.parquet"
OUT_DIR = "data/labels/hit_labels"
MIN_FILE_AGE_SECONDS = 20

# 关键：每个 symbol 至少要有多少点（采样后）
MIN_POINTS_PER_SYMBOL = 200  # 先设大一点，保证能覆盖至少几分钟窗口


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def forward_rolling_max(a: np.ndarray, window: int) -> np.ndarray:
    s = pd.Series(a[::-1])
    return s.rolling(window=window, min_periods=window).max().to_numpy()[::-1]


def forward_rolling_min(a: np.ndarray, window: int) -> np.ndarray:
    s = pd.Series(a[::-1])
    return s.rolling(window=window, min_periods=window).min().to_numpy()[::-1]


def day_from_path(path: str) -> str:
    base = os.path.basename(path)
    import re
    m = re.search(r"perp_quotes_(\d{8})", base)
    if not m:
        raise ValueError(f"cannot parse date from filename: {base}")
    return m.group(1)


def file_is_stable(path: str) -> bool:
    mtime = os.path.getmtime(path)
    age = datetime.now().timestamp() - mtime
    return age >= MIN_FILE_AGE_SECONDS


def list_stable_files() -> List[str]:
    files = sorted(glob.glob(QUOTES_GLOB))
    return [p for p in files if file_is_stable(p)]


def file_size_mb(path: str) -> float:
    return os.path.getsize(path) / (1024 * 1024)


def pick_best_file(files: List[str]) -> str:
    """
    选一个“更可能包含足够数据”的文件：
    - 优先选择文件体积最大的（通常行数最多）
    """
    files2 = [(p, file_size_mb(p)) for p in files]
    files2.sort(key=lambda x: x[1], reverse=True)
    best = files2[0][0]
    print(f"[labels] picked file: {best} ({files2[0][1]:.2f} MB)")
    return best


def build_labels_for_file(path: str):
    print(f"[labels] reading {path}")

    df = pd.read_parquet(path, columns=["ts", "symbol", "mid"])
    if df.empty:
        print("[labels] empty file, skip")
        return

    # ts -> UTC datetime
    if not pd.api.types.is_datetime64_any_dtype(df["ts"]):
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
    else:
        if df["ts"].dt.tz is None:
            df["ts"] = df["ts"].dt.tz_localize("UTC")

    df = df.sort_values(["symbol", "ts"]).reset_index(drop=True)

    outputs: List[pd.DataFrame] = []

    for sym, g in df.groupby("symbol", sort=False):
        g = g.sort_values("ts").reset_index(drop=True)

        # 采样
        if SAMPLE_EVERY_SECONDS > 1:
            g = g.iloc[::SAMPLE_EVERY_SECONDS, :].reset_index(drop=True)

        if len(g) < MIN_POINTS_PER_SYMBOL:
            print(f"[labels] {sym} too few rows after sampling ({len(g)}<{MIN_POINTS_PER_SYMBOL}), skip")
            continue

        step_sec = SAMPLE_EVERY_SECONDS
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
                # UP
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

                # DOWN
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
        print("[labels] no outputs generated, skip write")
        return

    out = pd.concat(outputs, ignore_index=True)

    ymd = day_from_path(path)
    ensure_dir(OUT_DIR)
    out_path = os.path.join(OUT_DIR, f"hit_labels_{ymd}.parquet")

    if os.path.exists(out_path):
        stamp = utc_now().strftime("%H%M%S")
        base, ext = os.path.splitext(out_path)
        out_path = f"{base}_{stamp}{ext}"

    out.to_parquet(out_path, index=False)
    print(f"[labels] wrote {len(out):,} rows -> {out_path}")


def main():
    files = list_stable_files()
    if not files:
        print(f"[labels] no STABLE files found. Wait a bit or reduce MIN_FILE_AGE_SECONDS.")
        return

    # 选最大的那份（最可能包含完整序列）
    p = pick_best_file(files)
    build_labels_for_file(p)


if __name__ == "__main__":
    main()
