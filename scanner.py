"""
NSE A-Z Market Radar AI Scanner (All 20 Patterns + Technicals + News + ML)
Outputs:
  - docs/market_data.json        (full A-Z scan + 20 patterns + ML swing forecast)
  - docs/fundamentals_cache.json (cached fundamentals)
  - docs/intraday_watchlist.json (5m VWAP intraday candidates)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import math
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

try:
    from sklearn.ensemble import HistGradientBoostingClassifier  # type: ignore
    HAS_SKLEARN = True
except Exception:
    HAS_SKLEARN = False

ROOT_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT_DIR / "docs"
CACHE_PATH = DOCS_DIR / "fundamentals_cache.json"
OUT_PATH = DOCS_DIR / "market_data.json"
INTRA_OUT_PATH = DOCS_DIR / "intraday_watchlist.json"

DEFAULT_WATCHLIST = [
    "ADANIPOWER", "TRUALT", "HPCL", "ZYDUSLIFE", "IDEA",
    "JUSTDIAL", "LICI", "RELIANCE", "TCS", "HDFCBANK", "SBIN",
    "ICICIBANK", "INFY", "LT", "SUNPHARMA", "AXISBANK",
]

BULLISH_20_NAMES = {
    "Hammer",
    "Inverse Hammer",
    "Bullish Engulfing",
    "Piercing Line",
    "Tweezer Bottoms",
    "Morning Star",
    "Three White Soldiers",
    "Bullish Marubozu",
    "Bullish Harami",
    "Rising Three Methods",
}

BEARISH_20_NAMES = {
    "Hanging Man",
    "Shooting Star",
    "Bearish Engulfing",
    "Tweezer Tops",
    "Dark Cloud Cover",
    "Evening Star",
    "Three Black Crows",
    "Bearish Marubozu",
    "Bearish Harami",
    "Falling Three Methods",
}

ALL_20_PATTERNS = sorted(BULLISH_20_NAMES | BEARISH_20_NAMES)

POS_WORDS = {
    "surge", "soar", "rally", "jump", "gain", "beat", "profit", "order",
    "contract", "upgrade", "bullish", "expansion", "record", "approval",
    "dividend", "buyback", "strong", "win", "growth",
}
NEG_WORDS = {
    "fall", "drop", "plunge", "slump", "loss", "miss", "downgrade", "probe",
    "penalty", "fine", "fraud", "default", "ban", "weak", "cut", "bearish",
    "warning", "layoff", "litigation",
}


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(x) for x in obj]
    return obj


def compute_rsi_series(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def compute_atr_series(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=5).mean().bfill()


def detect_all_20_patterns_at(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, i: int
) -> list[str]:
    """Detect all 10 bearish + 10 bullish candlestick patterns at bar index i."""
    if i < 4:
        return []

    hits: list[str] = []
    body_i = abs(c[i] - o[i])
    rng_i = max(1e-9, h[i] - l[i])
    upper_i = h[i] - max(o[i], c[i])
    lower_i = min(o[i], c[i]) - l[i]

    def body_at(k: int) -> float:
        return abs(c[k] - o[k])

    def rng_at(k: int) -> float:
        return max(1e-9, h[k] - l[k])

    def tol_match(a: float, b: float, pct: float = 0.0025) -> bool:
        denom = max(1e-9, (abs(a) + abs(b)) / 2.0)
        return abs(a - b) / denom <= pct

    # Context for reversal vs continuation
    prev_trend_up = c[i - 1] > c[max(0, i - 5)]
    prev_trend_dn = c[i - 1] < c[max(0, i - 5)]

    # --- BULLISH (10) ---
    # 1. Hammer
    if lower_i >= 2.0 * body_i and upper_i <= 0.4 * rng_i and body_i >= 0.08 * rng_i and prev_trend_dn:
        hits.append("Hammer")

    # 2. Inverse Hammer
    if upper_i >= 2.0 * body_i and lower_i <= 0.4 * rng_i and body_i >= 0.08 * rng_i and prev_trend_dn:
        hits.append("Inverse Hammer")

    # 3. Bullish Engulfing
    if c[i - 1] < o[i - 1] and c[i] > o[i] and o[i] <= c[i - 1] and c[i] >= o[i - 1]:
        hits.append("Bullish Engulfing")

    # 4. Piercing Line
    mid_prev = (o[i - 1] + c[i - 1]) / 2.0
    if c[i - 1] < o[i - 1] and c[i] > o[i] and o[i] < l[i - 1] and mid_prev < c[i] < o[i - 1]:
        hits.append("Piercing Line")

    # 5. Tweezer Bottoms
    if c[i - 1] < o[i - 1] and c[i] > o[i] and tol_match(l[i], l[i - 1]):
        hits.append("Tweezer Bottoms")

    # 6. Morning Star
    if (
        c[i - 2] < o[i - 2]
        and body_at(i - 1) <= 0.45 * body_at(i - 2)
        and c[i] > o[i]
        and c[i] >= (o[i - 2] + c[i - 2]) / 2.0
    ):
        hits.append("Morning Star")

    # 7. Three White Soldiers
    if (
        c[i - 2] > o[i - 2] and c[i - 1] > o[i - 1] and c[i] > o[i]
        and c[i - 1] > c[i - 2] and c[i] > c[i - 1]
        and o[i - 1] >= o[i - 2] * 0.99 and o[i] >= o[i - 1] * 0.99
    ):
        hits.append("Three White Soldiers")

    # 8. Bullish Marubozu
    if c[i] > o[i] and upper_i <= 0.03 * rng_i and lower_i <= 0.03 * rng_i:
        hits.append("Bullish Marubozu")

    # 9. Bullish Harami
    if c[i - 1] < o[i - 1] and c[i] > o[i] and o[i] >= c[i - 1] and c[i] <= o[i - 1] and body_i < body_at(i - 1):
        hits.append("Bullish Harami")

    # 10. Rising Three Methods
    if i >= 4 and c[i - 4] > o[i - 4] and c[i] > o[i] and c[i] > c[i - 4]:
        hi_4, lo_4 = h[i - 4], l[i - 4]
        if all(
            c[k] < o[k] and h[k] <= hi_4 and l[k] >= lo_4
            for k in (i - 3, i - 2, i - 1)
        ):
            hits.append("Rising Three Methods")

    # --- BEARISH (10) ---
    # 1. Hanging Man
    if lower_i >= 2.0 * body_i and upper_i <= 0.4 * rng_i and body_i >= 0.08 * rng_i and prev_trend_up:
        hits.append("Hanging Man")

    # 2. Shooting Star
    if upper_i >= 2.0 * body_i and lower_i <= 0.4 * rng_i and body_i >= 0.08 * rng_i and prev_trend_up:
        hits.append("Shooting Star")

    # 3. Bearish Engulfing
    if c[i - 1] > o[i - 1] and c[i] < o[i] and o[i] >= c[i - 1] and c[i] <= o[i - 1]:
        hits.append("Bearish Engulfing")

    # 4. Tweezer Tops
    if c[i - 1] > o[i - 1] and c[i] < o[i] and tol_match(h[i], h[i - 1]):
        hits.append("Tweezer Tops")

    # 5. Dark Cloud Cover
    if c[i - 1] > o[i - 1] and c[i] < o[i] and o[i] > h[i - 1] and o[i - 1] > c[i] > mid_prev:
        hits.append("Dark Cloud Cover")

    # 6. Evening Star
    if (
        c[i - 2] > o[i - 2]
        and body_at(i - 1) <= 0.45 * body_at(i - 2)
        and c[i] < o[i]
        and c[i] <= (o[i - 2] + c[i - 2]) / 2.0
    ):
        hits.append("Evening Star")

    # 7. Three Black Crows
    if (
        c[i - 2] < o[i - 2] and c[i - 1] < o[i - 1] and c[i] < o[i]
        and c[i - 1] < c[i - 2] and c[i] < c[i - 1]
        and o[i - 1] <= o[i - 2] * 1.01 and o[i] <= o[i - 1] * 1.01
    ):
        hits.append("Three Black Crows")

    # 8. Bearish Marubozu
    if c[i] < o[i] and upper_i <= 0.03 * rng_i and lower_i <= 0.03 * rng_i:
        hits.append("Bearish Marubozu")

    # 9. Bearish Harami
    if c[i - 1] > o[i - 1] and c[i] < o[i] and o[i] <= c[i - 1] and c[i] >= o[i - 1] and body_i < body_at(i - 1):
        hits.append("Bearish Harami")

    # 10. Falling Three Methods
    if i >= 4 and c[i - 4] < o[i - 4] and c[i] < o[i] and c[i] < c[i - 4]:
        hi_4, lo_4 = h[i - 4], l[i - 4]
        if all(
            c[k] > o[k] and h[k] <= hi_4 and l[k] >= lo_4
            for k in (i - 3, i - 2, i - 1)
        ):
            hits.append("Falling Three Methods")

    return hits


def fetch_news_sentiment(symbol: str, timeout: float = 5.0) -> dict[str, Any]:
    """Fetch recent Google News RSS headlines for NSE symbol and score -1..+1."""
    query = urllib.parse.quote(f"{symbol} NSE share OR stock India")
    url = f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    headlines: list[str] = []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            xml_data = resp.read()
        root = ET.fromstring(xml_data)
        for item in root.findall(".//item")[:8]:
            title_el = item.find("title")
            if title_el is not None and title_el.text:
                headlines.append(title_el.text.strip())
    except Exception:
        return {"score": 0.0, "label": "Neutral", "headlines": []}

    if not headlines:
        return {"score": 0.0, "label": "Neutral", "headlines": []}

    pos_hits = 0
    neg_hits = 0
    for h_txt in headlines:
        tokens = set(re.findall(r"[a-z]+", h_txt.lower()))
        pos_hits += len(tokens & POS_WORDS)
        neg_hits += len(tokens & NEG_WORDS)

    total = pos_hits + neg_hits
    score = round((pos_hits - neg_hits) / total, 2) if total > 0 else 0.0
    label = "Bullish News" if score >= 0.25 else ("Bearish News" if score <= -0.25 else "Neutral")
    return {"score": score, "label": label, "headlines": headlines[:3]}


def load_symbols() -> list[str]:
    env_syms = os.getenv("NSE_SYMBOLS", "").strip()
    if env_syms:
        return [s.strip().upper().replace(".NS", "") for s in env_syms.split(",") if s.strip()]
    for path in (ROOT_DIR / "nse_symbols.txt", DOCS_DIR / "nse_symbols.txt", ROOT_DIR / "EQUITY_L.csv"):
        if path.exists():
            if path.suffix.lower() == ".csv":
                df = pd.read_csv(path)
                col = "SYMBOL" if "SYMBOL" in df.columns else df.columns[0]
                return sorted({str(x).strip().upper() for x in df[col].dropna()})
            lines = [ln.strip().upper().replace(".NS", "") for ln in path.read_text(encoding="utf-8").splitlines()]
            syms = [ln for ln in lines if ln and not ln.startswith("#")]
            if syms:
                return sorted(set(syms))
    return DEFAULT_WATCHLIST


def load_fundamentals_cache() -> dict[str, dict[str, Any]]:
    if not CACHE_PATH.exists():
        return {}
    try:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def fetch_fundamental_info(symbol: str) -> tuple[str, dict[str, Any]]:
    info = yf.Ticker(f"{symbol}.NS").info or {}
    mcap = info.get("marketCap")
    pe = info.get("trailingPE")
    growth = info.get("earningsGrowth")
    roe = info.get("returnOnEquity")
    return symbol, {
        "sector": info.get("sector") or "Other",
        "industry": info.get("industry") or "Other",
        "pe": round(float(pe), 2) if isinstance(pe, (int, float)) else None,
        "profitGrowth": round(float(growth) * 100.0, 1) if isinstance(growth, (int, float)) else None,
        "roe": round(float(roe) * 100.0, 1) if isinstance(roe, (int, float)) else None,
        "mcapCr": round(float(mcap) / 1e7, 1) if isinstance(mcap, (int, float)) and mcap else None,
    }


def backfill_fundamentals(symbols: list[str], cache: dict[str, dict[str, Any]], max_refresh: int = 120) -> dict[str, dict[str, Any]]:
    targets = [s for s in symbols if s not in cache or cache[s].get("sector") in (None, "", "Other")][:max_refresh]
    if not targets:
        return cache
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(fetch_fundamental_info, s): s for s in targets}
        for fut in concurrent.futures.as_completed(futs):
            sym = futs[fut]
            try:
                _, meta = fut.result(timeout=12)
                cache[sym] = meta
            except Exception:
                cache.setdefault(sym, {"sector": "Other", "industry": "Other"})
    return cache


def download_daily_batches(symbols: list[str], chunk_size: int = 250) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for idx in range(0, len(symbols), chunk_size):
        chunk = symbols[idx : idx + chunk_size]
        tickers = [f"{s}.NS" for s in chunk]
        try:
            df = yf.download(
                tickers=tickers, period="1y", interval="1d",
                group_by="ticker", auto_adjust=True, threads=True, progress=False,
            )
        except Exception:
            continue
        if df is None or df.empty:
            continue
        multi = isinstance(df.columns, pd.MultiIndex)
        for sym in chunk:
            tk = f"{sym}.NS"
            try:
                sub = df[tk] if multi else df
                if sub is not None and not sub.empty:
                    frames[sym] = sub
            except Exception:
                continue
    return frames


def build_ml_dataset(
    stock_dfs: dict[str, pd.DataFrame],
    cache: dict[str, dict[str, Any]],
    horizon: int = 5,
    max_stocks_for_train: int = 600,
) -> tuple[np.ndarray, np.ndarray]:
    """Build leakage-free training samples (X, y) from historical 1D bars only (news=0)."""
    X_rows: list[list[float]] = []
    y_rows: list[int] = []

    for sym in list(stock_dfs.keys())[:max_stocks_for_train]:
        df = stock_dfs[sym].dropna(subset=["Open", "High", "Low", "Close"]).copy()
        if len(df) < 60 + horizon:
            continue
        o = df["Open"].to_numpy(dtype=float)
        h = df["High"].to_numpy(dtype=float)
        l = df["Low"].to_numpy(dtype=float)
        c = df["Close"].to_numpy(dtype=float)
        v = df["Volume"].fillna(0.0).to_numpy(dtype=float)

        rsi_s = compute_rsi_series(pd.Series(c)).to_numpy(dtype=float)
        atr_s = compute_atr_series(pd.Series(h), pd.Series(l), pd.Series(c)).to_numpy(dtype=float)
        ema20 = pd.Series(c).ewm(span=20, adjust=False).mean().to_numpy(dtype=float)
        ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().to_numpy(dtype=float)
        ema200 = pd.Series(c).ewm(span=200, adjust=False).mean().to_numpy(dtype=float)

        meta = cache.get(sym, {})
        pe = float(meta.get("pe") or 0.0)
        growth = float(meta.get("profitGrowth") or 0.0)
        roe = float(meta.get("roe") or 0.0)

        for i in range(30, len(df) - horizon, 3):
            if c[i] <= 0 or atr_s[i] <= 0:
                continue
            pats = detect_all_20_patterns_at(o, h, l, c, i)
            bull_cnt = sum(1 for p in pats if p in BULLISH_20_NAMES)
            bear_cnt = sum(1 for p in pats if p in BEARISH_20_NAMES)
            vol_avg = max(1e-9, float(np.mean(v[max(0, i - 20) : i])))
            vol_ratio = v[i] / vol_avg
            chg_1d = (c[i] - c[i - 1]) / max(1e-9, c[i - 1]) * 100.0
            atr_pct = atr_s[i] / c[i] * 100.0

            future_ret_pct = (c[i + horizon] - c[i]) / c[i] * 100.0
            target_thresh = max(1.5, atr_pct * 0.8)
            y = 1 if future_ret_pct >= target_thresh else 0

            X_rows.append([
                rsi_s[i],
                vol_ratio,
                chg_1d,
                atr_pct,
                1.0 if c[i] >= ema20[i] else 0.0,
                1.0 if c[i] >= ema50[i] else 0.0,
                1.0 if c[i] >= ema200[i] else 0.0,
                float(bull_cnt - bear_cnt),
                0.0,  # Keep news feature at 0 during historical training to avoid leakage
                pe,
                growth,
                roe,
            ])
            y_rows.append(y)

    if len(X_rows) < 200:
        return np.empty((0, 12)), np.empty((0,))
    return np.asarray(X_rows, dtype=float), np.asarray(y_rows, dtype=int)


def scan_intraday_candidates(candidates: list[str], batch_size: int = 40) -> list[dict[str, Any]]:
    if not candidates:
        return []
    tickers = [f"{s}.NS" for s in candidates[:batch_size]]
    try:
        df_all = yf.download(
            tickers=tickers, period="5d", interval="5m",
            group_by="ticker", auto_adjust=True, threads=True, progress=False,
        )
    except Exception:
        return []
    rows: list[dict[str, Any]] = []
    multi = isinstance(df_all.columns, pd.MultiIndex)
    for sym in candidates[:batch_size]:
        tk = f"{sym}.NS"
        try:
            sub = df_all[tk] if multi else df_all
            if sub is None or sub.empty:
                continue
            sub = sub.dropna(subset=["Close", "High", "Low"])
            if len(sub) < 15:
                continue
            close = sub["Close"].astype(float)
            high = sub["High"].astype(float)
            low = sub["Low"].astype(float)
            vol = sub["Volume"].fillna(0.0).astype(float)
            ltp = float(close.iloc[-1])
            vwap = float(((high + low + close) / 3.0 * vol).sum() / max(1.0, vol.sum()))
            rsi_5m = float(compute_rsi_series(close).iloc[-1])
            vol_burst = float(vol.iloc[-1]) / max(1e-9, float(vol.tail(20).mean()))
            atr_5m = float(compute_atr_series(high, low, close, period=10).iloc[-1])
            bias = "LONG_INTRADAY" if (ltp >= vwap and rsi_5m >= 52) else ("SHORT_INTRADAY" if ltp < vwap else "WAIT")
            rows.append({
                "symbol": sym, "mode": "INTRADAY", "timeframe": "5m",
                "ltp": round(ltp, 2), "vwap": round(vwap, 2), "aboveVwap": bool(ltp >= vwap),
                "rsi5m": round(rsi_5m, 1), "volBurst": round(vol_burst, 2), "bias": bias,
                "sl": round(max(0.01, ltp - 1.2 * atr_5m), 2),
                "target1": round(ltp + 1.8 * atr_5m, 2),
                "target2": round(ltp + 3.0 * atr_5m, 2),
            })
        except Exception:
            continue
    rows.sort(key=lambda r: (r["aboveVwap"], r["volBurst"], r["rsi5m"]), reverse=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="NSE Market Radar AI (20 Patterns + News + ML)")
    parser.add_argument("--mode", choices=["all", "swing", "intraday"], default="all")
    parser.add_argument("--fundamentals-refresh", type=int, default=120)
    parser.add_argument("--news-limit", type=int, default=50)
    parser.add_argument("--intraday-limit", type=int, default=40)
    args = parser.parse_args()

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    symbols = load_symbols()
    cache = load_fundamentals_cache()
    stocks: list[dict[str, Any]] = []

    if args.mode in ("all", "swing"):
        cache = backfill_fundamentals(symbols, cache, max_refresh=args.fundamentals_refresh)
        CACHE_PATH.write_text(json.dumps(sanitize_json(cache), indent=2), encoding="utf-8")

        frames = download_daily_batches(symbols)
        pending_records: list[tuple[str, dict[str, Any], np.ndarray]] = []

        for sym in symbols:
            df = frames.get(sym)
            if df is None:
                continue
            clean_df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
            if len(clean_df) < 25:
                continue
            o = clean_df["Open"].to_numpy(dtype=float)
            h = clean_df["High"].to_numpy(dtype=float)
            l = clean_df["Low"].to_numpy(dtype=float)
            c = clean_df["Close"].to_numpy(dtype=float)
            v = clean_df["Volume"].fillna(0.0).to_numpy(dtype=float)
            i = len(clean_df) - 1

            ltp = float(c[i])
            prev_c = float(c[i - 1]) if i >= 1 else ltp
            if ltp <= 0:
                continue
            chg_pct = (ltp - prev_c) / prev_c * 100.0 if prev_c > 0 else 0.0
            vol_avg = float(np.mean(v[max(0, i - 20) : i])) if i >= 20 else float(np.mean(v))
            vol_ratio = (float(v[i]) / vol_avg) if vol_avg > 0 else 0.0

            rsi_s = compute_rsi_series(pd.Series(c))
            atr_s = compute_atr_series(pd.Series(h), pd.Series(l), pd.Series(c))
            rsi = float(rsi_s.iloc[-1])
            atr = float(atr_s.iloc[-1])
            atr_pct = atr / ltp * 100.0

            ema20 = float(pd.Series(c).ewm(span=20, adjust=False).mean().iloc[-1])
            ema50 = float(pd.Series(c).ewm(span=50, adjust=False).mean().iloc[-1])
            ema200 = float(pd.Series(c).ewm(span=200, adjust=False).mean().iloc[-1])
            above_20, above_50, above_200 = ltp >= ema20, ltp >= ema50, ltp >= ema200

            high_52w = float(np.max(h[max(0, i - 251) : i + 1]))
            low_52w = float(np.min(l[max(0, i - 251) : i + 1]))
            dist_52h = (ltp - high_52w) / high_52w * 100.0 if high_52w > 0 else 0.0
            dist_52l = (ltp - low_52w) / low_52w * 100.0 if low_52w > 0 else 0.0
            high_20d = float(np.max(h[max(0, i - 20) : i])) if i >= 20 else high_52w
            breakout = bool(ltp > high_20d and vol_ratio >= 1.4)

            patterns = detect_all_20_patterns_at(o, h, l, c, i)
            bull_cnt = sum(1 for p in patterns if p in BULLISH_20_NAMES)
            bear_cnt = sum(1 for p in patterns if p in BEARISH_20_NAMES)

            meta = cache.get(sym, {})
            pe, growth, roe = meta.get("pe"), meta.get("profitGrowth"), meta.get("roe")

            score = min(100, int(
                (10 if above_200 else 0) + (10 if above_50 else 0) + (8 if above_20 else 0)
                + (15 if breakout else 0) + (12 if vol_ratio >= 2.0 else (6 if vol_ratio >= 1.5 else 0))
                + (12 if bull_cnt > 0 else 0) + (10 if 45 <= rsi <= 70 else 0) + (8 if dist_52h >= -10 else 0)
                + (6 if (growth is not None and growth > 15) else 0)
                + (7 if (pe is not None and 5 < pe < 45 and (roe is None or roe >= 12)) else 0)
            ))

            row = {
                "symbol": sym, "ltp": round(ltp, 2), "chgPct": round(chg_pct, 2),
                "volRatio": round(vol_ratio, 2), "rsi": round(rsi, 1), "atrPct": round(atr_pct, 2),
                "aboveEma20": above_20, "aboveEma50": above_50, "aboveEma200": above_200,
                "high52w": round(high_52w, 2), "low52w": round(low_52w, 2),
                "dist52h": round(dist_52h, 2), "dist52l": round(dist_52l, 2),
                "breakout": breakout, "patterns": patterns,
                "patternBias": bull_cnt - bear_cnt,
                "sector": meta.get("sector") or "Other", "industry": meta.get("industry") or "Other",
                "pe": pe, "profitGrowth": growth, "roe": roe, "mcapCr": meta.get("mcapCr"),
                "score": score, "mode": "SWING",
                "news": {"score": 0.0, "label": "Neutral", "headlines": []},
                "ml": {"probUp5d": None, "signal": "Rule-Only", "model": "None"},
                "swing": {
                    "score": score,
                    "tag": "Strong Swing" if score >= 72 else ("Accumulate" if score >= 55 else "Watch"),
                    "horizon": "5–15 sessions",
                    "stopLoss": round(max(0.01, ltp - 1.5 * atr), 2),
                    "target1": round(ltp + 2.2 * atr, 2),
                    "target2": round(ltp + 3.8 * atr, 2),
                    "rr1": round((2.2 * atr) / max(0.01, 1.5 * atr), 1),
                },
            }
            feat = np.array([
                rsi, vol_ratio, chg_pct, atr_pct,
                float(above_20), float(above_50), float(above_200),
                float(bull_cnt - bear_cnt), 0.0,
                float(pe or 0.0), float(growth or 0.0), float(roe or 0.0),
            ], dtype=float)
            stocks.append(row)
            pending_records.append((sym, row, feat))

        # Train ML model on historical 1D features and score current rows
        ml_model = None
        if HAS_SKLEARN:
            X_tr, y_tr = build_ml_dataset(frames, cache)
            if len(X_tr) >= 200 and len(np.unique(y_tr)) == 2:
                ml_model = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.06, max_depth=6, random_state=42)
                ml_model.fit(X_tr, y_tr)

        # Fetch news sentiment for top candidates + watchlist
        stocks.sort(key=lambda x: x["score"], reverse=True)
        news_targets = list(dict.fromkeys(DEFAULT_WATCHLIST + [s["symbol"] for s in stocks[: args.news_limit]]))
        news_map: dict[str, dict[str, Any]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = {pool.submit(fetch_news_sentiment, sym): sym for sym in news_targets}
            for fut in concurrent.futures.as_completed(futs):
                sym = futs[fut]
                try:
                    news_map[sym] = fut.result(timeout=8)
                except Exception:
                    news_map[sym] = {"score": 0.0, "label": "Neutral", "headlines": []}

        # Apply ML probability + news adjustment to swing score
        feat_lookup = {sym: feat for sym, _, feat in pending_records}
        probs = (
            ml_model.predict_proba(np.vstack([feat_lookup[s["symbol"]] for s in stocks]))[:, 1]
            if ml_model is not None
            else None
        )
        for idx, s in enumerate(stocks):
            n = news_map.get(s["symbol"], {"score": 0.0, "label": "Neutral", "headlines": []})
            s["news"] = n
            prob = float(probs[idx]) if probs is not None else None
            ml_sig = "ML Buy" if (prob is not None and prob >= 0.62) else ("ML Caution" if (prob is not None and prob <= 0.38) else ("ML Neutral" if prob is not None else "Rule-Only"))
            s["ml"] = {"probUp5d": round(prob, 3) if prob is not None else None, "signal": ml_sig, "model": "HistGB-5d" if ml_model else "Fallback"}

            ml_bonus = (prob - 0.5) * 30.0 if prob is not None else 0.0
            news_bonus = float(n.get("score") or 0.0) * 10.0
            pat_bonus = s["patternBias"] * 2.5
            final_swing = max(0, min(100, int(round(s["score"] * 0.65 + 35 * 0.0 + ml_bonus + news_bonus + pat_bonus))))
            s["swing"]["score"] = final_swing
            s["swing"]["tag"] = "Strong Swing" if (final_swing >= 72 and s["rsi"] <= 78) else ("Accumulate" if final_swing >= 55 else ("Overbought Watch" if s["rsi"] > 78 else "Skip / Weak"))

        stocks.sort(key=lambda x: (x["swing"]["score"], x["score"]), reverse=True)
        now_ist = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30)))
        OUT_PATH.write_text(
            json.dumps(sanitize_json({
                "updatedAt": now_ist.strftime("%d %b %Y, %I:%M %p IST"),
                "totalScanned": len(stocks),
                "patternCatalogCount": len(ALL_20_PATTERNS),
                "sectorBoosts": [],
                "stocks": stocks,
            })),
            encoding="utf-8",
        )
        print(f"Saved {len(stocks)} stocks with 20 patterns + ML + news to {OUT_PATH}")
    elif OUT_PATH.exists():
        stocks = json.loads(OUT_PATH.read_text(encoding="utf-8")).get("stocks", [])

    if args.mode in ("all", "intraday"):
        intra_syms = list(dict.fromkeys(DEFAULT_WATCHLIST + [s["symbol"] for s in stocks[:25]]))[: args.intraday_limit]
        intra_rows = scan_intraday_candidates(intra_syms, batch_size=args.intraday_limit)
        now_ist = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30)))
        INTRA_OUT_PATH.write_text(
            json.dumps(sanitize_json({
                "updatedAt": now_ist.strftime("%d %b %Y, %I:%M %p IST"),
                "timeframe": "5m",
                "totalScanned": len(intra_rows),
                "stocks": intra_rows,
            })),
            encoding="utf-8",
        )
        print(f"Saved {len(intra_rows)} intraday rows to {INTRA_OUT_PATH}")


if __name__ == "__main__":
    main()
