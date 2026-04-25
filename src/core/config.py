from dataclasses import dataclass
import os

def _get_bool(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip() in ("1", "true", "True", "YES", "yes")

@dataclass
class Settings:
    api_key: str
    api_secret: str

    symbols: list[str]
    leverage: int

    risk_budget_usdt: float
    notional_cap_usdt: float

    require_confirm: bool
    dry_run: bool

    # model paths
    model_path: str
    calibrator_path: str

    # strategy params
    lookback_min: int = 15           # breakout lookback window (minutes)
    atr_len: int = 14                # ATR length on 1m bars
    sl_atr_mult: float = 1.2         # stop-loss distance = ATR * mult
    tp_r_mult: float = 1.5           # take-profit distance = R * mult (R = entry-stop)
    cooldown_sec: int = 60           # do not re-enter too frequently

    # model-gate params (example)
    min_p_wave: float = 0.70
    max_ci_wave_width: float = 0.18
    min_samples: int = 500

def load_settings() -> Settings:
    api_key = os.environ["BINANCE_API_KEY"].strip()
    api_secret = os.environ["BINANCE_API_SECRET"].strip()

    # 防止你之前遇到的 header 带换行
    api_key = api_key.replace("\n", "").replace("\r", "")
    api_secret = api_secret.replace("\n", "").replace("\r", "")

    symbols = [s.strip() for s in os.getenv("SYMBOLS", "BTCUSDT,ETHUSDT").split(",") if s.strip()]

    model_path = os.getenv("MODEL_PATH", r"data/models/v2/model_v2.joblib")
    calibrator_path = os.getenv("CALIBRATOR_PATH", r"data/models/v2/calibrator_isotonic.joblib")

    return Settings(
        api_key=api_key,
        api_secret=api_secret,
        symbols=symbols,
        leverage=int(os.getenv("LEVERAGE", "3")),
        risk_budget_usdt=float(os.getenv("RISK_BUDGET_USDT", "5")),
        notional_cap_usdt=float(os.getenv("NOTIONAL_CAP_USDT", "200")),
        require_confirm=_get_bool("REQUIRE_CONFIRM", "1"),
        dry_run=_get_bool("DRY_RUN", "1"),
        model_path=model_path,
        calibrator_path=calibrator_path,
    )
