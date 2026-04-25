import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from src.core.config import load_settings
from src.exch.binance_futures import BinanceFutures
from src.core.model_gate import ModelGate
from src.core.strategy_breakout import breakout_signal
from src.core.risk import calc_qty_from_risk

def _now_utc():
    return datetime.now(timezone.utc).isoformat()

def require_yes(require_confirm: bool) -> bool:
    if not require_confirm:
        return True
    x = input('Type "YES" to place orders, anything else abort: ').strip()
    return x.lower() == "yes"

def main():
    load_dotenv(override=True)
    s = load_settings()

    testnet = os.getenv("BINANCE_FUTURES_TESTNET", "0").strip() in ("1","true","True")
    ex = BinanceFutures(s.api_key, s.api_secret, testnet=testnet)
    gate = ModelGate(s.model_path, s.calibrator_path)

    print(f"[run] time_utc={_now_utc()} symbols={s.symbols} lev={s.leverage} dry_run={s.dry_run} confirm={s.require_confirm}")

    for sym in s.symbols:
        # 1) fetch market
        q = ex.get_quote(sym)
        kl = ex.fetch_klines_1m(sym, limit=500)

        # 2) compute simple features row for model (你用你项目的特征更好，这里给最小可跑)
        # 这里用：rv_5m, rv_15m, delta_over_sqrtT (占位)
        closes = np.array([float(k[4]) for k in kl], dtype=float)
        rets = np.diff(np.log(closes + 1e-12))
        rv_5m = float(np.sqrt(np.mean((rets[-5:] ** 2))) if len(rets) >= 5 else 0.0)
        rv_15m = float(np.sqrt(np.mean((rets[-15:] ** 2))) if len(rets) >= 15 else 0.0)

        # 事件门控的 (T,delta) 你可以固定为 30m/0.1% 作为“波动是否足够”的 proxy
        # 未来：你会把 p_up/p_down/CI/n_samples 直接从你 bayes 表里查
        T_minutes = 30
        delta = 0.001
        delta_over_sqrtT = delta / np.sqrt(float(T_minutes))

        # 方向相关列先做占位：两边用同一个模型概率（你后续要换成 bayes/hist 输出）
        X = pd.DataFrame([{
            "rv_5m": rv_5m,
            "rv_15m": rv_15m,
            "delta_over_sqrtT": delta_over_sqrtT,
            # 下面这些列如果你的 pipeline 需要，就补上（你之前缺列报错就来自这里）
            "symbol": sym,
            "side": "UP",
            "T_minutes": T_minutes,
            "delta": delta,
        }])

        p_up = gate.predict_p_cal(X)
        # DOWN：同样输入 side=DOWN（若 pipeline 用 side one-hot）
        X.loc[0, "side"] = "DOWN"
        p_down = gate.predict_p_cal(X)

        p_wave = min(1.0, p_up + p_down)
        # CI / n_samples：这里先用占位（你后续接你 bayes 统计）
        ci_width = 0.20
        n_samples = 9999

        allow = gate.allow_trade(
            p_wave=p_wave, ci_width=ci_width, n_samples=n_samples,
            min_p_wave=s.min_p_wave, max_ci_width=s.max_ci_wave_width, min_samples=s.min_samples
        )

        print(f"\n[{sym}] mark={q.mark:.2f} rv5={rv_5m:.6f} rv15={rv_15m:.6f} p_up={p_up:.3f} p_down={p_down:.3f} p_wave={p_wave:.3f} allow={allow}")

        if not allow:
            continue

        # 3) strategy: breakout gives direction + entry_ref + stop/tp
        sig = breakout_signal(
            symbol=sym,
            klines_1m=kl,
            quote_mark=q.mark,
            lookback_min=s.lookback_min,
            atr_len=s.atr_len,
            sl_mult=s.sl_atr_mult,
            tp_r_mult=s.tp_r_mult,
        )

        if sig is None:
            print(f"[{sym}] allowed by model, but no breakout signal.")
            continue

        # 4) position sizing
        qty = calc_qty_from_risk(sig.entry_ref, sig.stop, s.risk_budget_usdt, s.notional_cap_usdt)
        if qty <= 0:
            print(f"[{sym}] qty<=0, skip")
            continue

        side_entry = "BUY" if sig.direction == "LONG" else "SELL"
        side_exit = "SELL" if sig.direction == "LONG" else "BUY"

        print("============= ORDER PREVIEW =============")
        print(f"time_utc:  {_now_utc()}")
        print(f"symbol:    {sym}")
        print(f"dir:       {sig.direction} ({side_entry})")
        print(f"reason:    {sig.reason}")
        print(f"mark:      {q.mark:.4f}")
        print(f"entry_ref: {sig.entry_ref:.4f}")
        print(f"stop:      {sig.stop:.4f}")
        print(f"tp:        {sig.take_profit:.4f}")
        print(f"qty:       {qty}")
        print(f"notional~: {qty * sig.entry_ref:.2f} USDT")
        print(f"riskBudg~: {abs(sig.entry_ref - sig.stop) * qty:.2f} USDT")
        print(f"p_wave:    {p_wave:.3f}  (p_up={p_up:.3f}, p_down={p_down:.3f})")
        print(f"DRY_RUN={s.dry_run} REQUIRE_CONFIRM={s.require_confirm}")
        print("========================================")

        if not require_yes(s.require_confirm):
            print("[abort] user aborted")
            continue

        if s.dry_run:
            print("[dry_run] confirmed. No orders sent.")
            continue

        # 5) execution
        try:
            ex.set_leverage(sym, s.leverage)
            ex.market_order(sym, side_entry, qty)
            # bracket orders (示例：止损/止盈)
            ex.stop_market(sym, side_exit, stop_price=sig.stop, qty=qty)
            ex.take_profit_market(sym, side_exit, tp_price=sig.take_profit, qty=qty)
            print(f"[ok] orders placed: entry {side_entry} qty={qty}")
        except Exception as e:
            print(f"[error] place order failed: {e}")

        time.sleep(1)

if __name__ == "__main__":
    main()
