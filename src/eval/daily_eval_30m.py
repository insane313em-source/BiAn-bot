# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import datetime as dt
import pandas as pd

from src.app.signal_log import read_jsonl_last

SIGNALS_PATH = "data/logs/event_signals_30m.jsonl"
OUTCOMES_PATH = "data/logs/event_outcomes_30m.jsonl"
REPORT_DIR = "data/reports"

def _abs(p: str) -> str:
    return os.path.join(os.getcwd(), p)

def _parse_iso(s: str):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))

def main():
    sig = read_jsonl_last(_abs(SIGNALS_PATH), n=500000)
    out = read_jsonl_last(_abs(OUTCOMES_PATH), n=500000)

    if not sig:
        print("[eval] no signals.")
        return
    if not out:
        print("[eval] no outcomes yet.")
        return

    df_s = pd.DataFrame(sig)
    df_o = pd.DataFrame(out)

    df = df_s.merge(df_o[["signal_id", "hit"]], on="signal_id", how="inner")
    if len(df) == 0:
        print("[eval] no matched rows.")
        return

    # 只看 EXECUTE 的实际效果（SKIP 不算）
    df = df[df["final_status"] == "EXECUTE"].copy()
    if len(df) == 0:
        print("[eval] no EXECUTE rows matched outcomes yet.")
        return

    df["hit"] = df["hit"].astype(int)
    df["t0_dt"] = df["t0_utc"].map(_parse_iso)

    # 当天（UTC）日报
    day = dt.datetime.now(dt.timezone.utc).date()
    day0 = dt.datetime.combine(day, dt.time(0, 0), tzinfo=dt.timezone.utc)
    day1 = day0 + dt.timedelta(days=1)
    dfd = df[(df["t0_dt"] >= day0) & (df["t0_dt"] < day1)].copy()
    if len(dfd) == 0:
        # 没有当天，就输出最近一天
        last_day = df["t0_dt"].dt.date.max()
        day = last_day
        dfd = df[df["t0_dt"].dt.date == last_day].copy()

    # EV 复核（按你当前 payout 逻辑）
    payout = dfd["payout"].astype(float) if "payout" in dfd.columns else 1.85
    dfd["unit_pnl"] = dfd["hit"] * payout - 1.0

    # 分桶
    dfd["volshock_bin"] = pd.cut(
        dfd["volshock"].astype(float),
        bins=[0, 1.2, 2.0, 5.0, 999],
        labels=["<=1.2", "1.2-2", "2-5", "5+"],
        right=False
    )
    dfd["strength_bin"] = pd.cut(
        dfd["strength"].astype(int),
        bins=[0, 70, 80, 90, 101],
        labels=["<70", "70-79", "80-89", "90+"],
        right=False
    )

    def table_by(cols):
        g = dfd.groupby(cols).agg(
            n=("hit", "size"),
            hit_rate=("hit", "mean"),
            avg_unit_pnl=("unit_pnl", "mean"),
            avg_volshock=("volshock", "mean"),
        ).reset_index()
        g["hit_rate"] = g["hit_rate"].round(4)
        g["avg_unit_pnl"] = g["avg_unit_pnl"].round(4)
        g["avg_volshock"] = g["avg_volshock"].round(2)
        return g.sort_values("n", ascending=False)

    overall = {
        "date_utc": str(day),
        "n": int(len(dfd)),
        "hit_rate": float(dfd["hit"].mean()),
        "avg_unit_pnl": float(dfd["unit_pnl"].mean()),
    }

    by_symbol = table_by(["symbol"])
    by_side = table_by(["chosen_side"])
    by_vol = table_by(["volshock_bin"])
    by_strength = table_by(["strength_bin"])
    by_cross = table_by(["volshock_bin", "strength_bin"])

    os.makedirs(_abs(REPORT_DIR), exist_ok=True)
    out_path = _abs(os.path.join(REPORT_DIR, f"daily_eval_{day.strftime('%Y%m%d')}.md"))

    def md_table(df: pd.DataFrame) -> str:
        return df.to_markdown(index=False)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# 30m 事件合约信号日报（UTC {overall['date_utc']}）\n\n")
        f.write("## 总览\n")
        f.write(f"- EXECUTE 笔数：{overall['n']}\n")
        f.write(f"- 命中率：{overall['hit_rate']:.2%}\n")
        f.write(f"- 平均单位收益（payout命中否则-1）：{overall['avg_unit_pnl']:+.4f}\n\n")

        f.write("## 分标的\n")
        f.write(md_table(by_symbol) + "\n\n")

        f.write("## 分方向\n")
        f.write(md_table(by_side) + "\n\n")

        f.write("## 分 VolShock（量能冲击）\n")
        f.write(md_table(by_vol) + "\n\n")

        f.write("## 分 Strength（方向强度）\n")
        f.write(md_table(by_strength) + "\n\n")

        f.write("## 交叉（VolShock × Strength）\n")
        f.write(md_table(by_cross) + "\n\n")

    print(f"[eval] wrote report -> {out_path}")

if __name__ == "__main__":
    main()
