# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import json
import hashlib
import datetime as dt
from typing import Any, Dict, Optional

def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def append_jsonl(path: str, obj: Dict[str, Any]):
    ensure_dir(os.path.dirname(path))
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")

def stable_signal_id(
    symbol: str,
    t0_utc_iso: str,
    window_min: int,
    delta: float,
    chosen_side: str,
) -> str:
    raw = f"{symbol}|{t0_utc_iso}|{window_min}|{delta:.6f}|{chosen_side}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]

def read_jsonl_last(path: str, n: int = 2000):
    if not os.path.exists(path):
        return []
    # 简单实现：读全文件尾部（文件不大时 OK）
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    out = []
    for ln in lines[-n:]:
        ln = ln.strip()
        if not ln:
            continue
        try:
            out.append(json.loads(ln))
        except Exception:
            pass
    return out

def load_indexed_by_id(path: str) -> Dict[str, Dict[str, Any]]:
    m = {}
    for row in read_jsonl_last(path, n=200000):
        sid = row.get("signal_id")
        if sid:
            m[sid] = row
    return m
