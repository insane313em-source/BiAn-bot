from market_snapshot_binance import volume_stats_from_parquet

sym = "BTCUSDT"
recent, ema = volume_stats_from_parquet(sym, parquet_glob=r"data/raw/spot_perp/perp_klines_1m_*.parquet")
print("symbol:", sym)
print("recent_vol:", recent)
print("ema_vol   :", ema)
print("shock     :", recent / max(ema, 1e-9))
