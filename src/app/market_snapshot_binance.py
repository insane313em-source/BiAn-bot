from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import time
import os
import glob
import requests

try:
    import duckdb
except Exception:
    duckdb = None


@dataclass
class MarketSnapshot:
    symbol: str
    ts_utc: float
    price: float                 # mark price
    orderbook: Dict[str, Any]    # {"bids":[[p,q],...], "asks":[[p,q],...]}
    recent_vol: float            # recent window volume sum
    ema_vol: float               # EMA baseline volume
    vol_note: str                # 解释信息：是否找到文件/列名等


BINANCE_FAPI = "https://fapi.binance.com"


def _http_get_json(url: str, params: dict | None = None, timeout: float = 5.0):
    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()


def get_mark_price(symbol: str) -> float:
    j = _http_get_json(f"{BINANCE_FAPI}/fapi/v1/premiumIndex", params={"symbol": symbol})
    return float(j["markPrice"])


def get_depth(symbol: str, limit: int = 5) -> Dict[str, Any]:
    j = _http_get_json(f"{BINANCE_FAPI}/fapi/v1/depth", params={"symbol": symbol, "limit": limit})
    return {"bids": j["bids"], "asks": j["asks"]}


def project_root() -> str:
    """
    自动定位项目根目录（含 data/ 的那层）
    从当前文件位置向上找 data 目录。
    """
    here = os.path.abspath(os.path.dirname(__file__))
    cur = here
    for _ in range(6):
        if os.path.isdir(os.path.join(cur, "data")):
            return cur
        cur = os.path.dirname(cur)
    # 找不到就退回当前工作目录
    return os.path.abspath(os.getcwd())


def _abs_glob(glob_path: str) -> str:
    """
    把相对 glob 转为基于项目根目录的绝对 glob。
    """
    if os.path.isabs(glob_path):
        return glob_path
    root = project_root()
    return os.path.join(root, glob_path).replace("\\", "/")


def _list_files(glob_path: str) -> List[str]:
    return sorted(glob.glob(glob_path))


def _detect_columns_from_parquet(glob_path: str) -> List[str]:
    """
    安全检测 parquet 列名：
    - 找不到文件 -> 返回空列表（不抛异常）
    """
    files = _list_files(glob_path)
    if not files:
        return []

    if duckdb is None:
        return []

    con = duckdb.connect()
    try:
        df0 = con.execute(f"SELECT * FROM read_parquet('{glob_path}') LIMIT 0").df()
        return list(df0.columns)
    except Exception:
        return []
    finally:
        con.close()


def _pick_first_existing(cols: List[str], candidates: List[str]) -> Optional[str]:
    s = set(cols)
    for c in candidates:
        if c in s:
            return c
    return None


def volume_stats_from_parquet(
    symbol: str,
    parquet_glob: str,
    recent_minutes: int = 5,
    ema_minutes: int = 60,
) -> Tuple[float, float, str]:
    """
    从 1m K线 parquet 计算成交量冲击所需的 recent_vol / ema_vol。
    如果文件不存在或列名不匹配，会退化为 (1.0, 1.0) 并附带 note。
    """
    parquet_glob_abs = _abs_glob(parquet_glob)
    files = _list_files(parquet_glob_abs)
    if not files:
        return 1.0, 1.0, f"no_files(glob={parquet_glob_abs})->fallback(1.0)"

    if duckdb is None:
        return 1.0, 1.0, "duckdb_missing->fallback(1.0)"

    cols = _detect_columns_from_parquet(parquet_glob_abs)
    if not cols:
        return 1.0, 1.0, "empty_schema->fallback(1.0)"

    ts_candidates = ["ts", "open_time", "openTime", "timestamp", "time"]
    sym_candidates = ["symbol", "sym"]
    vol_candidates = ["volume", "vol", "base_volume", "baseVolume", "quote_volume", "quoteVolume", "qav", "v"]

    ts_col = _pick_first_existing(cols, ts_candidates)
    sym_col = _pick_first_existing(cols, sym_candidates)
    vol_col = _pick_first_existing(cols, vol_candidates)

    if ts_col is None or sym_col is None or vol_col is None:
        return 1.0, 1.0, f"col_detect_failed(ts={ts_col},sym={sym_col},vol={vol_col})->fallback(1.0)"

    con = duckdb.connect()
    try:
        # recent volume
        q_recent = f"""
        SELECT SUM(CAST({vol_col} AS DOUBLE)) AS v_recent
        FROM read_parquet('{parquet_glob_abs}')
        WHERE {sym_col} = '{symbol}'
          AND {ts_col} >= now() - INTERVAL '{recent_minutes} minutes'
        """
        recent = con.execute(q_recent).fetchone()[0]
        recent_vol = float(recent) if recent is not None else 0.0

        # last ema_minutes series
        df = con.execute(
            f"""
            SELECT {ts_col} AS ts, CAST({vol_col} AS DOUBLE) AS v
            FROM read_parquet('{parquet_glob_abs}')
            WHERE {sym_col} = '{symbol}'
              AND {ts_col} >= now() - INTERVAL '{ema_minutes} minutes'
            ORDER BY ts
            """
        ).df()

        if len(df) < 10:
            return 1.0, 1.0, f"too_few_rows(n={len(df)}) col={vol_col} ->fallback(1.0)"

        # EMA in python
        N = max(10, min(ema_minutes, len(df)))
        alpha = 2.0 / (N + 1.0)
        ema = float(df["v"].iloc[0])
        for x in df["v"].iloc[1:]:
            ema = alpha * float(x) + (1.0 - alpha) * ema

        ema_vol = max(float(ema), 1e-9)

        note = f"ok(glob={os.path.basename(parquet_glob_abs)}, vol={vol_col}, rows={len(df)})"
        return float(recent_vol), float(ema_vol), note

    except Exception as e:
        return 1.0, 1.0, f"duckdb_error({type(e).__name__})->fallback(1.0)"
    finally:
        con.close()


def get_market_snapshot(
    symbol: str,
    depth_limit: int = 5,
    use_local_kline_volume: bool = True,
    kline_glob: str = "data/raw/spot_perp/perp_klines_1m_*.parquet",
) -> MarketSnapshot:
    ts = time.time()
    price = get_mark_price(symbol)
    ob = get_depth(symbol, limit=depth_limit)

    if use_local_kline_volume:
        recent, ema, note = volume_stats_from_parquet(symbol, kline_glob)
    else:
        recent, ema, note = 1.0, 1.0, "disabled->(1.0)"

    return MarketSnapshot(
        symbol=symbol,
        ts_utc=ts,
        price=float(price),
        orderbook=ob,
        recent_vol=float(recent),
        ema_vol=float(ema),
        vol_note=str(note),
    )
