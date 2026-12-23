"""
NSE A-Z Market Radar AI Scanner (Final Complete Edition)
- Root/scripts-safe docs/ resolution
- Daily 1y batch + start/end 5d refresh + per-ticker .history() fallback
- asOfDate stamped on every swing & intraday row + dataQuality guard
- All 20 candlestick patterns (10 bullish + 10 bearish)
- Technicals: RSI(14), EMA20/50/200, ATR(14), volRatio, 52W range, 20D breakout
- Fundamentals cache (sector, industry, PE, profitGrowth, ROE, mcapCr)
- Uncapped sectorBoosts (all sectors present) + NSE broad & sectoral indices
- Leakage-free HistGradientBoostingClassifier 5d probability + Google News RSS sentiment
- Walk-forward 70/30 OOS pattern audit vs flat & buy-and-hold baselines
- Data-backed BUY / SELL / WAIT verdicts + explicit reasons[] + NSE risk/sizing plans
- Directional Intraday VWAP/ATR plans (5m -> 15m -> 1d-fallback) + health telemetry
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

_HERE = Path(__file__).resolve().parent
ROOT_DIR = _HERE if ((_HERE / "docs").exists() or (_HERE / ".git").exists()) else _HERE.parent
DOCS_DIR = ROOT_DIR / "docs"
CACHE_PATH = DOCS_DIR / "fundamentals_cache.json"
OUT_PATH = DOCS_DIR / "market_data.json"
INTRA_OUT_PATH = DOCS_DIR / "intraday_watchlist.json"

DEFAULT_WATCHLIST = [
    "ADANIPOWER", "TRUALT", "HPCL", "ZYDUSLIFE", "IDEA",
    "JUSTDIAL", "LICI", "RELIANCE", "TCS", "HDFCBANK", "SBIN",
    "ICICIBANK", "INFY", "LT", "SUNPHARMA", "AXISBANK",
]

NSE_INDICES_MAP = {
    "Nifty 50": "^NSEI",
    "Sensex": "^BSESN",
    "Nifty Bank": "^NSEBANK",
    "Nifty IT": "^CNXIT",
    "Nifty Auto": "^CNXAUTO",
    "Nifty Pharma": "^CNXPHARMA",
    "Nifty FMCG": "^CNXFMCG",
    "Nifty Metal": "^CNXMETAL",
    "Nifty Energy": "^CNXENERGY",
    "Nifty Realty": "^CNXREALTY",
    "Nifty Media": "^CNXMEDIA",
    "Nifty PSU Bank": "^CNXPSUBANK",
    "Nifty Infra": "^CNXINFRA",
    "Nifty Commodities": "^CNXCOMMODITIES",
    "Nifty Financial Services": "^CNXFIN",
}

BULLISH_20_NAMES = {
    "Hammer", "Inverse Hammer", "Bullish Engulfing", "Piercing Line",
    "Tweezer Bottoms", "Morning Star", "Three White Soldiers",
    "Bullish Marubozu", "Bullish Harami", "Rising Three Methods",
}

BEARISH_20_NAMES = {
    "Hanging Man", "Shooting Star", "Bearish Engulfing", "Tweezer Tops",
    "Dark Cloud Cover", "Evening Star", "Three Black Crows",
    "Bearish Marubozu", "Bearish Harami", "Falling Three Methods",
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
    min_p = min(period, max(1, len(close)))
    avg_gain = gain.ewm(alpha=1 / period, min_periods=min_p, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=min_p, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def compute_atr_series(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(max(2, period), min_periods=2).mean().bfill()


def directional_levels(ltp: float, atr: float, is_short: bool) -> tuple[float, float, float, float]:
    atr_safe = max(0.01, float(atr))
    ltp_safe = max(0.01, float(ltp))
    if is_short:
        sl = round(ltp_safe + 1.5 * atr_safe, 2)
        t1 = round(max(0.01, ltp_safe - 2.2 * atr_safe), 2)
        t2 = round(max(0.01, ltp_safe - 3.8 * atr_safe), 2)
        rr1 = round((ltp_safe - t1) / max(0.01, sl - ltp_safe), 1)
    else:
        sl = round(max(0.01, ltp_safe - 1.5 * atr_safe), 2)
        t1 = round(ltp_safe + 2.2 * atr_safe, 2)
        t2 = round(ltp_safe + 3.8 * atr_safe, 2)
        rr1 = round((t1 - ltp_safe) / max(0.01, ltp_safe - sl), 1)
    return sl, t1, t2, rr1


def build_position_sizing(
    ltp: float,
    stop_loss: float,
    is_short: bool,
    capital: float = 150000.0,
    risk_pct: float = 1.0,
    slippage_bps: float = 15.0,
) -> dict[str, Any]:
    price = max(0.01, float(ltp))
    stop_dist = max(0.05, abs(price - float(stop_loss)))
    risk_rupees = round(capital * (risk_pct / 100.0), 2)
    qty = int(math.floor(risk_rupees / stop_dist))
    notional = round(qty * price, 2)
    drag_pct = round((2.0 * slippage_bps / 100.0) + 0.12, 2)
    return {
        "capital": capital,
        "riskPct": risk_pct,
        "riskRupees": risk_rupees,
        "stopDistance": round(stop_dist, 2),
        "suggestedQty": qty,
        "estNotional": notional,
        "slippageBps": slippage_bps,
        "estRoundTripCostPct": drag_pct,
        "executionNote": (
            "NSE cash shorting is intraday-only; overnight gaps can skip past stopLoss."
            if is_short
            else "Watch opening gap risk vs SL; verify circuit filters & liquidity before entry."
        ),
    }


def build_trade_reasons(s: dict[str, Any], is_short: bool) -> list[str]:
    reasons: list[str] = []
    rsi = float(s.get("rsi") or 50.0)
    vol_r = float(s.get("volRatio") or 0.0)
    chg = float(s.get("chgPct") or 0.0)
    dist_52h = float(s.get("dist52h") or 0.0)
    pe = s.get("pe")
    roe = s.get("roe")
    growth = s.get("profitGrowth")
    ml_prob = (s.get("ml") or {}).get("probUp5d")
    news = s.get("news") or {}
    pats = s.get("patterns") or []

    if is_short:
        if not s.get("aboveEma200"):
            reasons.append("Trading below EMA 200 (long-term downtrend)")
        if not s.get("aboveEma50") and not s.get("aboveEma20"):
            reasons.append("Below both EMA 20 & EMA 50 (weak momentum)")
        if vol_r >= 1.8 and chg < 0:
            reasons.append(f"Heavy selling volume ({vol_r:.1f}x avg) on down day ({chg:.1f}%)")
        bear_pats = [p for p in pats if p in BEARISH_20_NAMES]
        if bear_pats:
            reasons.append(f"Bearish pattern: {', '.join(bear_pats)}")
        if rsi >= 65:
            reasons.append(f"Overbought RSI ({rsi:.1f}) prone to pullback")
        elif 30 <= rsi <= 48 and chg < 0:
            reasons.append(f"Weak RSI ({rsi:.1f}) with negative price action")
        if dist_52h <= -25:
            reasons.append(f"Deep drawdown ({dist_52h:.1f}% off 52W high)")
        if growth is not None and growth < 0:
            reasons.append(f"Negative profit growth ({growth:.1f}%)")
        if ml_prob is not None and ml_prob <= 0.38:
            reasons.append(f"ML 5d model cautious ({ml_prob * 100:.0f}% up-prob)")
        if (news.get("score") or 0) <= -0.25:
            reasons.append(f"Bearish news sentiment ({news.get('score')})")
    else:
        if s.get("aboveEma200"):
            reasons.append("Trading above EMA 200 (long-term uptrend)")
        if s.get("aboveEma50") and s.get("aboveEma20"):
            reasons.append("Above both EMA 20 & EMA 50 (bullish stack)")
        if s.get("breakout"):
            reasons.append(f"20-day high breakout on {vol_r:.1f}x volume")
        elif vol_r >= 1.5 and chg > 0:
            reasons.append(f"Strong accumulation volume ({vol_r:.1f}x avg)")
        bull_pats = [p for p in pats if p in BULLISH_20_NAMES]
        if bull_pats:
            reasons.append(f"Bullish pattern: {', '.join(bull_pats)}")
        if 45 <= rsi <= 70:
            reasons.append(f"Healthy RSI momentum ({rsi:.1f})")
        if dist_52h >= -10:
            reasons.append(f"Near 52W high ({dist_52h:.1f}% away)")
        if growth is not None and growth > 15:
            reasons.append(f"Strong profit growth (+{growth:.1f}%)")
        if pe is not None and 5 < pe < 45 and (roe is None or roe >= 12):
            reasons.append(f"Reasonable P/E ({pe}) & ROE ({roe if roe is not None else '—'}%)")
        if ml_prob is not None and ml_prob >= 0.62:
            reasons.append(f"ML 5d model bullish ({ml_prob * 100:.0f}% up-prob)")
        if (news.get("score") or 0) >= 0.25:
            reasons.append(f"Bullish news sentiment ({news.get('score')})")

    return reasons if reasons else ["No strong directional trigger — wait for confirmation"]


def detect_all_20_patterns_at(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, i: int
) -> list[str]:
    if i < 4:
        return []

    hits: list[str] = []
    body_i = abs(c[i] - o[i])
    rng_i = max(1e-9, h[i] - l[i])
    upper_i = h[i] - max(o[i], c[i])
    lower_i = min(o[i], c[i]) - l[i]

    def body_at(k: int) -> float:
        return abs(c[k] - o[k])

    def tol_match(a: float, b: float, pct: float = 0.0025) -> bool:
        denom = max(1e-9, (abs(a) + abs(b)) / 2.0)
        return abs(a - b) / denom <= pct

    prev_trend_up = c[i - 1] > c[max(0, i - 5)]
    prev_trend_dn = c[i - 1] < c[max(0, i - 5)]
    mid_prev = (o[i - 1] + c[i - 1]) / 2.0

    # Bullish (10)
    if lower_i >= 2.0 * body_i and upper_i <= 0.4 * rng_i and body_i >= 0.08 * rng_i and prev_trend_dn:
        hits.append("Hammer")
    if upper_i >= 2.0 * body_i and lower_i <= 0.4 * rng_i and body_i >= 0.08 * rng_i and prev_trend_dn:
        hits.append("Inverse Hammer")
    if c[i - 1] < o[i - 1] and c[i] > o[i] and o[i] <= c[i - 1] and c[i] >= o[i - 1]:
        hits.append("Bullish Engulfing")
    if c[i - 1] < o[i - 1] and c[i] > o[i] and o[i] < l[i - 1] and mid_prev < c[i] < o[i - 1]:
        hits.append("Piercing Line")
    if c[i - 1] < o[i - 1] and c[i] > o[i] and tol_match(l[i], l[i - 1]):
        hits.append("Tweezer Bottoms")
    if (
        c[i - 2] < o[i - 2]
        and body_at(i - 1) <= 0.45 * body_at(i - 2)
        and c[i] > o[i]
        and c[i] >= (o[i - 2] + c[i - 2]) / 2.0
    ):
        hits.append("Morning Star")
    if (
        c[i - 2] > o[i - 2] and c[i - 1] > o[i - 1] and c[i] > o[i]
        and c[i - 1] > c[i - 2] and c[i] > c[i - 1]
        and o[i - 1] >= o[i - 2] * 0.99 and o[i] >= o[i - 1] * 0.99
    ):
        hits.append("Three White Soldiers")
    if c[i] > o[i] and upper_i <= 0.03 * rng_i and lower_i <= 0.03 * rng_i:
        hits.append("Bullish Marubozu")
    if c[i - 1] < o[i - 1] and c[i] > o[i] and o[i] >= c[i - 1] and c[i] <= o[i - 1] and body_i < body_at(i - 1):
        hits.append("Bullish Harami")
    if i >= 4 and c[i - 4] > o[i - 4] and c[i] > o[i] and c[i] > c[i - 4]:
        hi_4, lo_4 = h[i - 4], l[i - 4]
        if all(c[k] < o[k] and h[k] <= hi_4 and l[k] >= lo_4 for k in (i - 3, i - 2, i - 1)):
            hits.append("Rising Three Methods")

    # Bearish (10)
    if lower_i >= 2.0 * body_i and upper_i <= 0.4 * rng_i and body_i >= 0.08 * rng_i and prev_trend_up:
        hits.append("Hanging Man")
    if upper_i >= 2.0 * body_i and lower_i <= 0.4 * rng_i and body_i >= 0.08 * rng_i and prev_trend_up:
        hits.append("Shooting Star")
    if c[i - 1] > o[i - 1] and c[i] < o[i] and o[i] >= c[i - 1] and c[i] <= o[i - 1]:
        hits.append("Bearish Engulfing")
    if c[i - 1] > o[i - 1] and c[i] < o[i] and tol_match(h[i], h[i - 1]):
        hits.append("Tweezer Tops")
    if c[i - 1] > o[i - 1] and c[i] < o[i] and o[i] > h[i - 1] and o[i - 1] > c[i] > mid_prev:
        hits.append("Dark Cloud Cover")
    if (
        c[i - 2] > o[i - 2]
        and body_at(i - 1) <= 0.45 * body_at(i - 2)
        and c[i] < o[i]
        and c[i] <= (o[i - 2] + c[i - 2]) / 2.0
    ):
        hits.append("Evening Star")
    if (
        c[i - 2] < o[i - 2] and c[i - 1] < o[i - 1] and c[i] < o[i]
        and c[i - 1] < c[i - 2] and c[i] < c[i - 1]
        and o[i - 1] <= o[i - 2] * 1.01 and o[i] <= o[i - 1] * 1.01
    ):
        hits.append("Three Black Crows")
    if c[i] < o[i] and upper_i <= 0.03 * rng_i and lower_i <= 0.03 * rng_i:
        hits.append("Bearish Marubozu")
    if c[i - 1] > o[i - 1] and c[i] < o[i] and o[i] <= c[i - 1] and c[i] >= o[i - 1] and body_i < body_at(i - 1):
        hits.append("Bearish Harami")
    if i >= 4 and c[i - 4] < o[i - 4] and c[i] < o[i] and c[i] < c[i - 4]:
        hi_4, lo_4 = h[i - 4], l[i - 4]
        if all(c[k] > o[k] and h[k] <= hi_4 and l[k] >= lo_4 for k in (i - 3, i - 2, i - 1)):
            hits.append("Falling Three Methods")

    return hits


def audit_pattern_edge_oos(
    frames: dict[str, pd.DataFrame], horizon: int = 5, max_syms: int = 250
) -> dict[str, dict[str, Any]]:
    is_stats: dict[str, list[float]] = {p: [] for p in ALL_20_PATTERNS}
    oos_stats: dict[str, list[float]] = {p: [] for p in ALL_20_PATTERNS}
    oos_bh_stats: dict[str, list[float]] = {p: [] for p in ALL_20_PATTERNS}

    for sym in list(frames.keys())[:max_syms]:
        df = frames[sym].dropna(subset=["Open", "High", "Low", "Close"])
        n_rows = len(df)
        if n_rows < 50 + horizon:
            continue
        split_idx = int(n_rows * 0.70)
        h = df["High"].to_numpy(dtype=float)
        l = df["Low"].to_numpy(dtype=float)
        c = df["Close"].to_numpy(dtype=float)
        o = df["Open"].to_numpy(dtype=float)
        atr_s = compute_atr_series(pd.Series(h), pd.Series(l), pd.Series(c)).to_numpy(dtype=float)

        for i in range(10, n_rows - horizon, 2):
            pats = detect_all_20_patterns_at(o, h, l, c, i)
            if not pats or c[i] <= 0 or atr_s[i] <= 0:
                continue
            risk = max(1e-6, 1.5 * atr_s[i])
            ret_move = c[i + horizon] - c[i]
            bh_r = float(np.clip(ret_move / risk, -3.0, 4.0))
            is_oos = i >= (split_idx + horizon)

            for p in pats:
                signed_r = float(np.clip((-ret_move if p in BEARISH_20_NAMES else ret_move) / risk, -3.0, 4.0))
                if is_oos:
                    oos_stats[p].append(signed_r)
                    oos_bh_stats[p].append(bh_r)
                else:
                    is_stats[p].append(signed_r)

    out: dict[str, dict[str, Any]] = {}
    for p in ALL_20_PATTERNS:
        oos_arr = np.asarray(oos_stats[p], dtype=float)
        if len(oos_arr) < 8:
            continue
        bh_arr = np.asarray(oos_bh_stats[p], dtype=float)
        is_arr = np.asarray(is_stats[p], dtype=float)
        oos_avg = float(np.mean(oos_arr))
        bh_avg = float(np.mean(bh_arr)) if len(bh_arr) else 0.0
        out[p] = {
            "samples": int(len(oos_arr)),
            "oosWinRatePct": round(float(np.mean(oos_arr > 0) * 100.0), 1),
            "oosAvgR": round(oos_avg, 2),
            "oosBhAvgR": round(bh_avg, 2),
            "oosEdgeVsBhR": round(oos_avg - bh_avg, 2),
            "inSampleAvgR": round(float(np.mean(is_arr)), 2) if len(is_arr) else None,
        }
    return out


def fetch_news_sentiment(symbol: str, timeout: float = 5.0) -> tuple[dict[str, Any], bool]:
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
        return {"score": 0.0, "label": "Neutral", "headlines": []}, True

    if not headlines:
        return {"score": 0.0, "label": "Neutral", "headlines": []}, False

    pos_hits = neg_hits = 0
    for h_txt in headlines:
        tokens = set(re.findall(r"[a-z]+", h_txt.lower()))
        pos_hits += len(tokens & POS_WORDS)
        neg_hits += len(tokens & NEG_WORDS)

    total = pos_hits + neg_hits
    score = round((pos_hits - neg_hits) / total, 2) if total > 0 else 0.0
    label = "Bullish News" if score >= 0.25 else ("Bearish News" if score <= -0.25 else "Neutral")
    return {"score": score, "label": label, "headlines": headlines[:3]}, False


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


def backfill_fundamentals(
    symbols: list[str], cache: dict[str, dict[str, Any]], max_refresh: int = 120
) -> tuple[dict[str, dict[str, Any]], int]:
    targets = [s for s in symbols if s not in cache or cache[s].get("sector") in (None, "", "Other")][:max_refresh]
    if not targets:
        return cache, 0
    errors = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(fetch_fundamental_info, s): s for s in targets}
        for fut in concurrent.futures.as_completed(futs):
            sym = futs[fut]
            try:
                _, meta = fut.result(timeout=12)
                cache[sym] = meta
            except Exception:
                errors += 1
                cache.setdefault(sym, {"sector": "Other", "industry": "Other"})
    return cache, errors


def _extract_ticker_df(df: pd.DataFrame, tk: str) -> pd.DataFrame | None:
    if df is None or df.empty:
        return None
    if not isinstance(df.columns, pd.MultiIndex):
        return df
    lvl0 = set(df.columns.get_level_values(0))
    lvl1 = set(df.columns.get_level_values(1))
    if tk in lvl0:
        return df[tk]
    if tk in lvl1:
        return df.xs(tk, level=1, axis=1)
    return None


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
        for sym in chunk:
            sub = _extract_ticker_df(df, f"{sym}.NS")
            if sub is not None and not sub.empty:
                frames[sym] = sub
    return frames


def refresh_latest_daily_bars(symbols: list[str], frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    latest_dates = [
        str(df.dropna(subset=["Close"]).index[-1])[:10]
        for df in frames.values()
        if df is not None and not df.dropna(subset=["Close"]).empty
    ]
    target_date = max(latest_dates) if latest_dates else ""
    end_dt = (dt.date.today() + dt.timedelta(days=1)).isoformat()
    start_dt = (dt.date.today() - dt.timedelta(days=7)).isoformat()

    stale_or_missing = [
        s for s in symbols
        if s not in frames
        or frames[s].dropna(subset=["Close"]).empty
        or str(frames[s].dropna(subset=["Close"]).index[-1])[:10] < target_date
    ]
    targets = stale_or_missing if stale_or_missing else symbols[:60]

    for idx in range(0, len(targets), 25):
        chunk = targets[idx : idx + 25]
        tickers = [f"{s}.NS" for s in chunk]
        try:
            recent = yf.download(
                tickers=tickers, start=start_dt, end=end_dt, interval="1d",
                group_by="ticker", auto_adjust=True, threads=False, progress=False, timeout=15,
            )
        except Exception:
            continue
        for sym in chunk:
            sub = _extract_ticker_df(recent, f"{sym}.NS")
            if sub is None or sub.empty:
                continue
            sub = sub.dropna(subset=["Open", "High", "Low", "Close"])
            if sub.empty:
                continue
            if sym in frames and not frames[sym].empty:
                combined = pd.concat([frames[sym], sub])
                frames[sym] = combined[~combined.index.duplicated(keep="last")].sort_index()
            else:
                frames[sym] = sub

    for sym in targets[:60]:
        cur = frames.get(sym)
        cur_date = str(cur.dropna(subset=["Close"]).index[-1])[:10] if (cur is not None and not cur.dropna(subset=["Close"]).empty) else ""
        if target_date and cur_date >= target_date:
            continue
        try:
            hist = yf.Ticker(f"{sym}.NS").history(period="5d", interval="1d", auto_adjust=True)
            if hist is None or hist.empty:
                continue
            hist = hist.dropna(subset=["Open", "High", "Low", "Close"])
            if hist.empty:
                continue
            if cur is not None and not cur.empty:
                combined = pd.concat([cur, hist])
                frames[sym] = combined[~combined.index.duplicated(keep="last")].sort_index()
            else:
                frames[sym] = hist
        except Exception:
            continue

    print(f"[DAILY_REFRESH] target_date={target_date} refreshed={len(targets)}")
    return frames


def build_ml_dataset(
    stock_dfs: dict[str, pd.DataFrame],
    horizon: int = 5,
    max_stocks_for_train: int = 600,
) -> tuple[np.ndarray, np.ndarray]:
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
            y = 1 if future_ret_pct >= max(1.5, atr_pct * 0.8) else 0
            X_rows.append([
                rsi_s[i], vol_ratio, chg_1d, atr_pct,
                1.0 if c[i] >= ema20[i] else 0.0,
                1.0 if c[i] >= ema50[i] else 0.0,
                1.0 if c[i] >= ema200[i] else 0.0,
                float(bull_cnt - bear_cnt), float(bull_cnt), float(bear_cnt),
            ])
            y_rows.append(y)
    if len(X_rows) < 200:
        return np.empty((0, 10)), np.empty((0,))
    return np.asarray(X_rows, dtype=float), np.asarray(y_rows, dtype=int)


def compute_sector_boosts(stocks: list[dict[str, Any]], top_n: int = 0) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for s in stocks:
        sec = s.get("sector") or "Other"
        buckets.setdefault(sec, []).append(s)

    boosts: list[dict[str, Any]] = []
    for sec, rows in buckets.items():
        if not rows:
            continue
        avg_chg = round(sum(float(r.get("chgPct") or 0.0) for r in rows) / len(rows), 2)
        avg_swing = round(sum(float((r.get("swing") or {}).get("score") or 0.0) for r in rows) / len(rows), 1)
        adv_pct = round(sum(1 for r in rows if float(r.get("chgPct") or 0.0) > 0) / len(rows) * 100.0, 1)
        boosts.append({
            "sector": sec, "count": len(rows),
            "avgChgPct": avg_chg, "avgSwingScore": avg_swing, "advancePct": adv_pct,
        })

    boosts.sort(key=lambda x: (x["avgSwingScore"], x["avgChgPct"]), reverse=True)
    return boosts[:top_n] if top_n > 0 else boosts


def fetch_nse_indices() -> list[dict[str, Any]]:
    tickers = list(NSE_INDICES_MAP.values())
    try:
        df = yf.download(
            tickers=tickers, period="1mo", interval="1d",
            group_by="ticker", auto_adjust=True, threads=True, progress=False,
        )
    except Exception as exc:
        print(f"[INDICES] batch download error: {exc}")
        return []

    rows: list[dict[str, Any]] = []
    for name, tk in NSE_INDICES_MAP.items():
        sub = _extract_ticker_df(df, tk)
        if sub is None or sub.empty:
            continue
        clean = sub.dropna(subset=["Close"])
        if len(clean) < 2:
            continue
        ltp = float(clean["Close"].iloc[-1])
        prev = float(clean["Close"].iloc[-2])
        chg_pct = round((ltp - prev) / prev * 100.0, 2) if prev > 0 else 0.0
        rows.append({
            "name": name,
            "ticker": tk,
            "asOfDate": str(clean.index[-1])[:10],
            "ltp": round(ltp, 2),
            "chgPct": chg_pct,
        })
    print(f"[INDICES] Populated {len(rows)} indices")
    return rows


def scan_intraday_candidates(
    candidates: list[str],
    swing_fallback: list[dict[str, Any]],
    batch_size: int = 40,
) -> tuple[list[dict[str, Any]], str, list[str]]:
    symbols = [c.strip().upper().replace(".NS", "") for c in candidates[:batch_size] if c]
    for interval in ("5m", "15m"):
        frames: dict[str, pd.DataFrame] = {}
        for idx in range(0, len(symbols), 15):
            chunk = symbols[idx : idx + 15]
            tickers = [f"{s}.NS" for s in chunk]
            try:
                df_all = yf.download(
                    tickers=tickers, period="5d", interval=interval,
                    group_by="ticker", auto_adjust=True, threads=False, progress=False, timeout=15,
                )
            except Exception as exc:
                print(f"[INTRADAY {interval}] batch error: {exc}")
                continue
            for sym in chunk:
                sub = _extract_ticker_df(df_all, f"{sym}.NS")
                if sub is not None and not sub.empty:
                    frames[sym] = sub

        rows: list[dict[str, Any]] = []
        missing: list[str] = []
        for sym in symbols:
            sub = frames.get(sym)
            if sub is None or sub.empty:
                missing.append(sym)
                continue
            try:
                sub = sub.dropna(subset=["Open", "High", "Low", "Close"])
                if len(sub) < 8:
                    missing.append(sym)
                    continue
                o = sub["Open"].to_numpy(dtype=float)
                h_arr = sub["High"].to_numpy(dtype=float)
                l_arr = sub["Low"].to_numpy(dtype=float)
                c_arr = sub["Close"].to_numpy(dtype=float)
                close = sub["Close"].astype(float)
                high = sub["High"].astype(float)
                low = sub["Low"].astype(float)
                vol = sub["Volume"].fillna(0.0).astype(float) if "Volume" in sub.columns else pd.Series(0.0, index=sub.index)
                ltp = float(close.iloc[-1])
                vol_sum = float(vol.sum())
                vwap = float((((high + low + close) / 3.0) * vol).sum() / max(1.0, vol_sum)) if vol_sum > 0 else ltp
                rsi_iv = float(compute_rsi_series(close).iloc[-1])
                vol_avg = float(vol.tail(20).mean())
                vol_burst = (float(vol.iloc[-1]) / vol_avg) if vol_avg > 0 else 0.0
                atr_iv = float(compute_atr_series(high, low, close, period=min(10, max(2, len(sub) - 1))).iloc[-1])
                pats = detect_all_20_patterns_at(o, h_arr, l_arr, c_arr, len(sub) - 1)
                bias = "LONG_INTRADAY" if (ltp >= vwap and rsi_iv >= 52) else ("SHORT_INTRADAY" if ltp < vwap else "WAIT")
                is_short = bias == "SHORT_INTRADAY"
                sl, t1, t2, _ = directional_levels(ltp, atr_iv, is_short=is_short)

                reasons: list[str] = []
                if bias == "LONG_INTRADAY":
                    reasons.extend([f"LTP ₹{ltp:.2f} above VWAP ₹{vwap:.2f}", f"Intraday RSI strong ({rsi_iv:.1f} >= 52)"])
                    if vol_burst >= 1.5:
                        reasons.append(f"Volume burst ({vol_burst:.1f}x avg)")
                elif bias == "SHORT_INTRADAY":
                    reasons.extend([f"LTP ₹{ltp:.2f} below VWAP ₹{vwap:.2f}", f"Intraday RSI weak ({rsi_iv:.1f})"])
                    if vol_burst >= 1.5:
                        reasons.append(f"Heavy sell volume ({vol_burst:.1f}x avg)")
                else:
                    reasons.append(f"Sideways near VWAP (RSI {rsi_iv:.1f}) — wait for trigger")
                if pats:
                    reasons.append(f"Candle pattern: {', '.join(pats)}")

                rows.append({
                    "symbol": sym, "mode": "INTRADAY", "timeframe": interval,
                    "asOfDate": str(sub.index[-1])[:10],
                    "ltp": round(ltp, 2), "vwap": round(vwap, 2), "aboveVwap": bool(ltp >= vwap),
                    "rsi5m": round(rsi_iv, 1), "volBurst": round(vol_burst, 2),
                    "patterns": pats, "bias": bias, "reasons": reasons,
                    "sl": sl, "target1": t1, "target2": t2,
                })
            except Exception as exc:
                missing.append(sym)
                print(f"[INTRADAY {interval}] calc error {sym}: {exc}")

        if rows:
            rows.sort(key=lambda r: (r["aboveVwap"], r["volBurst"], r["rsi5m"]), reverse=True)
            print(f"[INTRADAY] Populated {len(rows)} rows using {interval} (missing={len(missing)})")
            return rows, interval, missing

    fallback_rows: list[dict[str, Any]] = []
    for s in swing_fallback[:batch_size]:
        ltp = float(s.get("ltp") or 0.0)
        if ltp <= 0:
            continue
        atr_est = max(0.01, ltp * (float(s.get("atrPct") or 2.5) / 100.0))
        rsi = float(s.get("rsi") or 50.0)
        bias = "LONG_INTRADAY" if (s.get("aboveEma20") and rsi >= 52) else ("SHORT_INTRADAY" if not s.get("aboveEma20") else "WAIT")
        sl, t1, t2, _ = directional_levels(ltp, atr_est, is_short=(bias == "SHORT_INTRADAY"))
        fallback_rows.append({
            "symbol": s["symbol"], "mode": "INTRADAY", "timeframe": "1d-fallback",
            "asOfDate": s.get("asOfDate"),
            "ltp": round(ltp, 2), "vwap": round(ltp, 2), "aboveVwap": bool(s.get("aboveEma20")),
            "rsi5m": round(rsi, 1), "volBurst": float(s.get("volRatio") or 0.0),
            "patterns": s.get("patterns") or [], "bias": bias,
            "reasons": ["1D fallback mode (5m/15m unavailable)", f"RSI {rsi:.1f}"],
            "sl": sl, "target1": t1, "target2": t2,
        })
    print(f"[INTRADAY] 5m/15m empty; wrote {len(fallback_rows)} 1d-fallback rows")
    return fallback_rows, "1d-fallback", symbols


def main() -> None:
    parser = argparse.ArgumentParser(description="NSE Market Radar AI (Final Complete Edition)")
    parser.add_argument("--mode", choices=["all", "swing", "intraday"], default="all")
    parser.add_argument("--fundamentals-refresh", type=int, default=120)
    parser.add_argument("--news-limit", type=int, default=50)
    parser.add_argument("--intraday-limit", type=int, default=40)
    parser.add_argument("--capital", type=float, default=150000.0)
    parser.add_argument("--risk-pct", type=float, default=1.0)
    parser.add_argument("--slippage-bps", type=float, default=15.0)
    args = parser.parse_args()

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[PATHS] ROOT_DIR={ROOT_DIR} DOCS_DIR={DOCS_DIR}")

    symbols = load_symbols()
    cache = load_fundamentals_cache()
    stocks: list[dict[str, Any]] = []
    pattern_audit: dict[str, dict[str, Any]] = {}
    swing_health: dict[str, Any] = {}
    indices_data: list[dict[str, Any]] = []

    if args.mode in ("all", "swing"):
        cache, fund_errors = backfill_fundamentals(symbols, cache, max_refresh=args.fundamentals_refresh)
        CACHE_PATH.write_text(json.dumps(sanitize_json(cache), indent=2), encoding="utf-8")

        frames = download_daily_batches(symbols)
        frames = refresh_latest_daily_bars(symbols, frames)
        pattern_audit = audit_pattern_edge_oos(frames)
        indices_data = fetch_nse_indices()
        latest_dates = [str(df.dropna(subset=["Close"]).index[-1])[:10] for df in frames.values() if not df.dropna(subset=["Close"]).empty]
        batch_max_date = max(latest_dates) if latest_dates else ""

        pending_records: list[tuple[str, dict[str, Any], np.ndarray]] = []
        missing_symbols: list[str] = []
        stale_bar_count = 0

        for sym in symbols:
            df = frames.get(sym)
            if df is None:
                missing_symbols.append(sym)
                continue
            clean_df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
            if len(clean_df) < 25:
                missing_symbols.append(sym)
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
                missing_symbols.append(sym)
                continue
            as_of = str(clean_df.index[-1])[:10]
            chg_pct = (ltp - prev_c) / prev_c * 100.0 if prev_c > 0 else 0.0
            vol_avg = float(np.mean(v[max(0, i - 20) : i])) if i >= 20 else float(np.mean(v))
            vol_ratio = (float(v[i]) / vol_avg) if vol_avg > 0 else 0.0
            rsi = float(compute_rsi_series(pd.Series(c)).iloc[-1])
            atr = float(compute_atr_series(pd.Series(h), pd.Series(l), pd.Series(c)).iloc[-1])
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

            flags: list[str] = []
            if batch_max_date and as_of < batch_max_date:
                flags.append("STALE_BAR")
                stale_bar_count += 1
            if vol_avg < 25000:
                flags.append("LOW_LIQUIDITY")
            if abs(chg_pct) >= 12.0:
                flags.append("GAP_ALERT")

            score = min(100, int(
                (10 if above_200 else 0) + (10 if above_50 else 0) + (8 if above_20 else 0)
                + (15 if breakout else 0) + (12 if vol_ratio >= 2.0 else (6 if vol_ratio >= 1.5 else 0))
                + (12 if bull_cnt > 0 else 0) + (10 if 45 <= rsi <= 70 else 0) + (8 if dist_52h >= -10 else 0)
                + (6 if (growth is not None and growth > 15) else 0)
                + (7 if (pe is not None and 5 < pe < 45 and (roe is None or roe >= 12)) else 0)
            ))
            bear_score = min(100, int(
                (10 if not above_200 else 0) + (10 if not above_50 else 0) + (8 if not above_20 else 0)
                + (12 if vol_ratio >= 1.8 and chg_pct < 0 else 0)
                + (14 if bear_cnt > 0 else 0)
                + (10 if rsi >= 65 or (30 <= rsi <= 48 and chg_pct < 0) else 0)
                + (10 if dist_52h <= -25 else 0)
                + (8 if (growth is not None and growth < 0) else 0)
                + (8 if chg_pct <= -2.5 else 0)
            ))

            bull_sl, bull_t1, bull_t2, bull_rr1 = directional_levels(ltp, atr, is_short=False)
            bear_sl, bear_t1, bear_t2, bear_rr1 = directional_levels(ltp, atr, is_short=True)

            row = {
                "symbol": sym, "asOfDate": as_of, "dataQuality": flags,
                "ltp": round(ltp, 2), "chgPct": round(chg_pct, 2),
                "volRatio": round(vol_ratio, 2), "rsi": round(rsi, 1), "atrPct": round(atr_pct, 2),
                "ema20": round(ema20, 2), "ema50": round(ema50, 2), "ema200": round(ema200, 2),
                "aboveEma20": above_20, "aboveEma50": above_50, "aboveEma200": above_200,
                "high52w": round(high_52w, 2), "low52w": round(low_52w, 2),
                "dist52h": round(dist_52h, 2), "dist52l": round(dist_52l, 2),
                "breakout": breakout, "patterns": patterns,
                "bullPatternCount": bull_cnt, "bearPatternCount": bear_cnt,
                "patternBias": bull_cnt - bear_cnt,
                "sector": meta.get("sector") or "Other", "industry": meta.get("industry") or "Other",
                "pe": pe, "profitGrowth": growth, "roe": roe, "mcapCr": meta.get("mcapCr"),
                "score": score, "bearScore": bear_score, "mode": "SWING",
                "news": {"score": 0.0, "label": "Neutral", "headlines": []},
                "ml": {"probUp5d": None, "signal": "Rule-Only", "model": "None"},
                "swing": {
                    "side": "LONG_SWING", "verdict": "WAIT", "score": score, "bullScore": score, "bearScore": bear_score,
                    "tag": "Watch", "horizon": "5-15 sessions",
                    "stopLoss": bull_sl, "target1": bull_t1, "target2": bull_t2, "rr1": bull_rr1,
                    "reasons": [],
                },
                "swingPlans": {
                    "bull": {
                        "stopLoss": bull_sl, "target1": bull_t1, "target2": bull_t2, "rr1": bull_rr1, "score": score, "reasons": [],
                        "positionSizing": build_position_sizing(ltp, bull_sl, False, args.capital, args.risk_pct, args.slippage_bps),
                    },
                    "bear": {
                        "stopLoss": bear_sl, "target1": bear_t1, "target2": bear_t2, "rr1": bear_rr1, "score": bear_score, "reasons": [],
                        "positionSizing": build_position_sizing(ltp, bear_sl, True, args.capital, args.risk_pct, args.slippage_bps),
                    },
                },
            }
            feat = np.array([
                rsi, vol_ratio, chg_pct, atr_pct, float(above_20), float(above_50), float(above_200),
                float(bull_cnt - bear_cnt), float(bull_cnt), float(bear_cnt),
            ], dtype=float)
            stocks.append(row)
            pending_records.append((sym, row, feat))

        ml_model = None
        if HAS_SKLEARN:
            X_tr, y_tr = build_ml_dataset(frames)
            if len(X_tr) >= 200 and len(np.unique(y_tr)) == 2:
                ml_model = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.06, max_depth=6, random_state=42)
                ml_model.fit(X_tr, y_tr)

        stocks.sort(key=lambda x: max(x["score"], x["bearScore"]), reverse=True)
        news_targets = list(dict.fromkeys(DEFAULT_WATCHLIST + [s["symbol"] for s in stocks[: args.news_limit]]))
        news_map: dict[str, dict[str, Any]] = {}
        news_errors = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = {pool.submit(fetch_news_sentiment, sym): sym for sym in news_targets}
            for fut in concurrent.futures.as_completed(futs):
                sym = futs[fut]
                try:
                    n_val, n_err = fut.result(timeout=8)
                    news_map[sym] = n_val
                    if n_err:
                        news_errors += 1
                except Exception:
                    news_errors += 1
                    news_map[sym] = {"score": 0.0, "label": "Neutral", "headlines": []}

        feat_lookup = {sym: feat for sym, _, feat in pending_records}
        probs = (
            ml_model.predict_proba(np.vstack([feat_lookup[s["symbol"]] for s in stocks]))[:, 1]
            if ml_model is not None else None
        )
        for idx, s in enumerate(stocks):
            n = news_map.get(s["symbol"], {"score": 0.0, "label": "Neutral", "headlines": []})
            s["news"] = n
            prob = float(probs[idx]) if probs is not None else None
            ml_prob = prob if prob is not None else 0.5
            ml_sig = "ML Buy" if (prob is not None and prob >= 0.62) else ("ML Caution" if (prob is not None and prob <= 0.38) else ("ML Neutral" if prob is not None else "Rule-Only"))
            s["ml"] = {"probUp5d": round(prob, 3) if prob is not None else None, "signal": ml_sig, "model": "HistGB-5d-PIT" if ml_model else "Fallback"}

            news_score = float(n.get("score") or 0.0)
            bull_score = max(0, min(100, int(round(
                s["score"] * 0.65 + (ml_prob - 0.5) * 30.0 + news_score * 10.0 + s["patternBias"] * 2.5
            ))))
            bear_score = max(0, min(100, int(round(
                s["bearScore"] * 0.65 + (0.5 - ml_prob) * 30.0 - news_score * 10.0 - s["patternBias"] * 2.5
            ))))

            is_short = (bear_score >= bull_score + 8) and (bear_score >= 55)
            side = "SHORT_SWING" if is_short else "LONG_SWING"
            active_score = bear_score if is_short else bull_score
            plan = s["swingPlans"]["bear"] if is_short else s["swingPlans"]["bull"]
            plan["score"] = active_score

            bull_reasons = build_trade_reasons(s, is_short=False)
            bear_reasons = build_trade_reasons(s, is_short=True)

            if is_short:
                verdict = "SELL"
                tag = "Strong Short Swing" if active_score >= 72 else "Breakdown Watch"
            elif bull_score >= 60 and (bull_score - bear_score) >= 8:
                verdict = "BUY"
                tag = "Strong Swing" if active_score >= 72 and s["rsi"] <= 78 else "Accumulate"
            else:
                verdict = "WAIT"
                tag = "Overbought Watch" if s["rsi"] > 78 else "Skip / Weak"

            s["swingPlans"]["bull"]["score"] = bull_score
            s["swingPlans"]["bull"]["reasons"] = bull_reasons
            s["swingPlans"]["bear"]["score"] = bear_score
            s["swingPlans"]["bear"]["reasons"] = bear_reasons
            s["swing"] = {
                "side": side, "verdict": verdict, "score": active_score,
                "bullScore": bull_score, "bearScore": bear_score,
                "tag": tag, "horizon": "5-15 sessions",
                "stopLoss": plan["stopLoss"], "target1": plan["target1"], "target2": plan["target2"], "rr1": plan["rr1"],
                "reasons": bear_reasons if is_short else bull_reasons,
                "positionSizing": plan["positionSizing"],
            }

        stocks.sort(key=lambda x: (x["swing"]["score"], x["score"]), reverse=True)
        sector_boosts = compute_sector_boosts(stocks, top_n=0)
        swing_health = {
            "requestedSymbols": len(symbols),
            "downloadedCount": len(stocks),
            "droppedCount": len(missing_symbols),
            "missingSymbols": missing_symbols[:50],
            "staleBarCount": stale_bar_count,
            "batchMaxDate": batch_max_date,
            "fundamentalsErrors": fund_errors,
            "newsErrors": news_errors,
            "mlTrained": bool(ml_model is not None),
            "survivorshipNote": "Current NSE symbol list only (no delisted constituents); fundamentals cached as latest snapshot.",
        }
        now_ist = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30)))
        OUT_PATH.write_text(
            json.dumps(sanitize_json({
                "updatedAt": now_ist.strftime("%d %b %Y, %I:%M %p IST"),
                "totalScanned": len(stocks),
                "patternCatalogCount": len(ALL_20_PATTERNS),
                "patternAudit": pattern_audit,
                "sectorBoosts": sector_boosts,
                "indices": indices_data,
                "health": swing_health,
                "stocks": stocks,
            })),
            encoding="utf-8",
        )
        print(f"Saved {len(stocks)} swing stocks ({len(sector_boosts)} sectors, {len(indices_data)} indices) to {OUT_PATH}")
    elif OUT_PATH.exists():
        raw = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        stocks = raw.get("stocks", [])
        pattern_audit = raw.get("patternAudit", {})
        swing_health = raw.get("health", {})
        indices_data = raw.get("indices", [])

    if args.mode in ("all", "intraday"):
        intra_syms = list(dict.fromkeys(DEFAULT_WATCHLIST + [s["symbol"] for s in stocks[:25]]))[: args.intraday_limit]
        intra_rows, used_tf, intra_missing = scan_intraday_candidates(intra_syms, stocks, batch_size=args.intraday_limit)
        now_ist = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30)))
        INTRA_OUT_PATH.write_text(
            json.dumps(sanitize_json({
                "updatedAt": now_ist.strftime("%d %b %Y, %I:%M %p IST"),
                "timeframe": used_tf,
                "totalScanned": len(intra_rows),
                "health": {
                    "requestedSymbols": len(intra_syms),
                    "downloadedCount": len(intra_rows),
                    "droppedCount": len(intra_missing),
                    "missingSymbols": intra_missing[:50],
                    "fallbackUsed": used_tf == "1d-fallback",
                },
                "stocks": intra_rows,
            })),
            encoding="utf-8",
        )
        print(f"Saved {len(intra_rows)} intraday rows ({used_tf}) to {INTRA_OUT_PATH}")


if __name__ == "__main__":
    main()
