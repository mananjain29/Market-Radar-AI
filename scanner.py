"""
NSE A-Z Market Radar AI Scanner (Swing vs Intraday Split)
Outputs:
  - docs/market_data.json       (full A-Z scan + swing predictions + sector boosts)
  - docs/fundamentals_cache.json (cached sector/industry/PE/growth/ROE/MCap)
  - docs/intraday_watchlist.json (fast intraday 5m/15m candidates + watchlist overlay)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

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

BULLISH_PATTERNS = {
    "Morning Star",
    "Bullish Engulfing",
    "Hammer",
    "Piercing Line",
    "Three White Soldiers",
}


def sanitize_json(obj: Any) -> Any:
    """Recursively replace NaN/Inf floats with None so json.dump never emits NaN."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(x) for x in obj]
    return obj


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def compute_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_series = tr.rolling(period, min_periods=5).mean()
    val = float(atr_series.iloc[-1]) if len(atr_series) else 0.0
    if math.isnan(val) or math.isinf(val) or val <= 0:
        last_close = float(close.iloc[-1]) if len(close) else 0.0
        return max(0.01, last_close * 0.025)
    return val


def detect_patterns(df: pd.DataFrame) -> list[str]:
    if len(df) < 3:
        return []
    o = df["Open"].to_numpy(dtype=float)
    h = df["High"].to_numpy(dtype=float)
    l = df["Low"].to_numpy(dtype=float)
    c = df["Close"].to_numpy(dtype=float)
    i = len(df) - 1

    patterns: list[str] = []
    body = abs(c[i] - o[i])
    rng = max(1e-9, h[i] - l[i])
    lower_wick = min(o[i], c[i]) - l[i]
    upper_wick = h[i] - max(o[i], c[i])

    # Doji
    if body <= rng * 0.12:
        patterns.append("Doji")

    # Hammer
    if lower_wick >= body * 2.0 and upper_wick <= body * 0.6 and c[i] >= o[i]:
        patterns.append("Hammer")

    # Inside Bar
    if h[i] <= h[i - 1] and l[i] >= l[i - 1]:
        patterns.append("Inside Bar")

    # Bullish Engulfing
    if c[i - 1] < o[i - 1] and c[i] > o[i] and o[i] <= c[i - 1] and c[i] >= o[i - 1]:
        patterns.append("Bullish Engulfing")

    # Piercing Line
    mid_prev = (o[i - 1] + c[i - 1]) / 2.0
    if c[i - 1] < o[i - 1] and c[i] > o[i] and o[i] < l[i - 1] and c[i] > mid_prev:
        patterns.append("Piercing Line")

    # Morning Star
    prev_body = abs(c[i - 1] - o[i - 1])
    prev2_body = abs(c[i - 2] - o[i - 2])
    if (
        c[i - 2] < o[i - 2]
        and prev_body < prev2_body * 0.45
        and c[i] > o[i]
        and c[i] > (o[i - 2] + c[i - 2]) / 2.0
    ):
        patterns.append("Morning Star")

    # Three White Soldiers
    if len(df) >= 4:
        ok_3 = True
        for k in (i - 2, i - 1, i):
            if not (c[k] > o[k] and c[k] > c[k - 1] and o[k] >= o[k - 1] * 0.99):
                ok_3 = False
                break
        if ok_3:
            patterns.append("Three White Soldiers")

    return patterns


def load_symbols() -> list[str]:
    env_syms = os.getenv("NSE_SYMBOLS", "").strip()
    if env_syms:
        return [s.strip().upper().replace(".NS", "") for s in env_syms.split(",") if s.strip()]

    candidates = [
        ROOT_DIR / "nse_symbols.txt",
        DOCS_DIR / "nse_symbols.txt",
        ROOT_DIR / "EQUITY_L.csv",
    ]
    for path in candidates:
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
    ticker = yf.Ticker(f"{symbol}.NS")
    info = ticker.info or {}
    mcap = info.get("marketCap")
    mcap_cr = round(float(mcap) / 1e7, 1) if isinstance(mcap, (int, float)) and mcap else None
    pe = info.get("trailingPE")
    growth = info.get("earningsGrowth")
    roe = info.get("returnOnEquity")
    return symbol, {
        "sector": info.get("sector") or "Other",
        "industry": info.get("industry") or "Other",
        "pe": round(float(pe), 2) if isinstance(pe, (int, float)) else None,
        "profitGrowth": round(float(growth) * 100.0, 1) if isinstance(growth, (int, float)) else None,
        "roe": round(float(roe) * 100.0, 1) if isinstance(roe, (int, float)) else None,
        "mcapCr": mcap_cr,
        "cachedAt": dt.datetime.now().isoformat(timespec="seconds"),
    }


def backfill_fundamentals(
    symbols: list[str],
    cache: dict[str, dict[str, Any]],
    max_refresh: int = 120,
    workers: int = 8,
) -> dict[str, dict[str, Any]]:
    missing_or_stale = [s for s in symbols if s not in cache or cache[s].get("sector") in (None, "", "Other")]
    targets = missing_or_stale[:max_refresh]
    if not targets:
        return cache

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_fundamental_info, sym): sym for sym in targets}
        for fut in concurrent.futures.as_completed(futures):
            sym = futures[fut]
            try:
                _, meta = fut.result(timeout=12)
                cache[sym] = meta
            except Exception:
                cache.setdefault(sym, {"sector": "Other", "industry": "Other"})
    return cache


def analyze_daily_stock(symbol: str, df: pd.DataFrame, meta: dict[str, Any]) -> dict[str, Any] | None:
    df = df.dropna(subset=["Close", "High", "Low"]).copy()
    if len(df) < 25:
        return None

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    vol = df["Volume"].fillna(0.0).astype(float)

    ltp = float(close.iloc[-1])
    prev_close = float(close.iloc[-2]) if len(close) >= 2 else ltp
    if ltp <= 0:
        return None

    chg_pct = ((ltp - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
    vol_20 = float(vol.tail(21).iloc[:-1].mean()) if len(vol) >= 21 else float(vol.mean())
    vol_ratio = (float(vol.iloc[-1]) / vol_20) if vol_20 > 0 else 0.0

    rsi = float(compute_rsi(close).iloc[-1])
    atr = compute_atr(high, low, close)
    atr_pct = (atr / ltp) * 100.0

    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
    ema200 = float(close.ewm(span=200, adjust=False).mean().iloc[-1])

    above_20 = ltp >= ema20
    above_50 = ltp >= ema50
    above_200 = ltp >= ema200

    high_52w = float(high.tail(252).max())
    low_52w = float(low.tail(252).min())
    dist_52h = ((ltp - high_52w) / high_52w * 100.0) if high_52w > 0 else 0.0
    dist_52l = ((ltp - low_52w) / low_52w * 100.0) if low_52w > 0 else 0.0

    high_20d = float(high.tail(21).iloc[:-1].max()) if len(high) >= 21 else high_52w
    breakout = bool(ltp > high_20d and vol_ratio >= 1.4)
    patterns = detect_patterns(df)

    # Base conviction score (0-100)
    score = 0
    if above_200: score += 10
    if above_50: score += 10
    if above_20: score += 8
    if breakout: score += 15
    if vol_ratio >= 2.0: score += 12
    elif vol_ratio >= 1.5: score += 6
    if any(p in BULLISH_PATTERNS for p in patterns): score += 12
    if 45 <= rsi <= 70: score += 10
    if dist_52h >= -10: score += 8
    pe = meta.get("pe")
    growth = meta.get("profitGrowth")
    roe = meta.get("roe")
    if growth is not None and growth > 15: score += 6
    if pe is not None and 5 < pe < 45 and (roe is None or roe >= 12): score += 7
    score = min(100, score)

    # Swing forecast (1-3 week / 5-15 session horizon)
    swing_pts = 0
    reasons: list[str] = []
    if above_200: swing_pts += 10
    if above_50: swing_pts += 10
    if above_20: swing_pts += 10

    if 48 <= rsi <= 68:
        swing_pts += 20
        reasons.append("RSI sweet spot")
    elif 38 <= rsi < 48 or 68 < rsi <= 75:
        swing_pts += 12
        reasons.append("Active momentum")
    elif rsi > 78:
        swing_pts += 4
        reasons.append("Overbought risk")

    if breakout:
        swing_pts += 12
        reasons.append("20D breakout")
    if vol_ratio >= 1.8:
        swing_pts += 8
        reasons.append(f"Vol {vol_ratio:.1f}x")
    if dist_52h >= -12:
        swing_pts += 5
    if any(p in BULLISH_PATTERNS for p in patterns):
        swing_pts += 10
        reasons.append(patterns[0])
    if growth is not None and growth > 15:
        swing_pts += 5
    if pe is not None and 5 < pe < 40 and (roe is None or roe >= 12):
        swing_pts += 5

    swing_score = min(100, swing_pts)
    if swing_score >= 72 and rsi <= 78:
        swing_tag = "Strong Swing"
    elif swing_score >= 55:
        swing_tag = "Accumulate"
    elif rsi > 78:
        swing_tag = "Overbought Watch"
    else:
        swing_tag = "Skip / Weak"

    swing_sl = round(max(0.01, ltp - 1.5 * atr), 2)
    swing_t1 = round(ltp + 2.2 * atr, 2)
    swing_t2 = round(ltp + 3.8 * atr, 2)
    swing_rr = round((swing_t1 - ltp) / max(0.01, ltp - swing_sl), 1)

    return {
        "symbol": symbol,
        "ltp": round(ltp, 2),
        "chgPct": round(chg_pct, 2),
        "volRatio": round(vol_ratio, 2),
        "rsi": round(rsi, 1),
        "atrPct": round(atr_pct, 2),
        "aboveEma20": above_20,
        "aboveEma50": above_50,
        "aboveEma200": above_200,
        "high52w": round(high_52w, 2),
        "low52w": round(low_52w, 2),
        "dist52h": round(dist_52h, 2),
        "dist52l": round(dist_52l, 2),
        "breakout": breakout,
        "patterns": patterns,
        "sector": meta.get("sector") or "Other",
        "industry": meta.get("industry") or "Other",
        "pe": pe,
        "profitGrowth": growth,
        "roe": roe,
        "mcapCr": meta.get("mcapCr"),
        "score": score,
        "mode": "SWING",
        "swing": {
            "score": swing_score,
            "tag": swing_tag,
            "horizon": "5–15 sessions",
            "entryZone": [round(ltp - 0.35 * atr, 2), round(ltp, 2)],
            "stopLoss": swing_sl,
            "target1": swing_t1,
            "target2": swing_t2,
            "rr1": swing_rr,
            "reasons": reasons[:4],
        },
    }


def compute_sector_boosts(stocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_sector: dict[str, list[dict[str, Any]]] = {}
    for s in stocks:
        sec = s.get("sector") or "Other"
        if sec == "Other":
            continue
        by_sector.setdefault(sec, []).append(s)

    boosts: list[dict[str, Any]] = []
    for sec, rows in by_sector.items():
        if len(rows) < 4:
            continue
        movers = [r for r in rows if (r.get("chgPct") or 0) >= 2.0 and (r.get("volRatio") or 0) >= 1.5]
        avg_chg = float(np.mean([r.get("chgPct") or 0.0 for r in rows]))
        if len(movers) >= 3 or avg_chg >= 1.5:
            leaders = [r["symbol"] for r in sorted(movers, key=lambda x: x["chgPct"], reverse=True)[:5]]
            laggards = [
                r["symbol"]
                for r in rows
                if r.get("aboveEma50") and (r.get("chgPct") or 0) <= 1.2
            ][:4]
            boosts.append(
                {
                    "sector": sec,
                    "avgChg": round(avg_chg, 2),
                    "moverCount": len(movers),
                    "totalTracked": len(rows),
                    "leaders": leaders,
                    "laggards": laggards,
                }
            )

    boosts.sort(key=lambda b: (b["moverCount"], b["avgChg"]), reverse=True)
    return boosts


def scan_intraday_candidates(candidates: list[str], batch_size: int = 40) -> list[dict[str, Any]]:
    """Fast 5m intraday scan for top swing/watchlist stocks only (keeps GitHub Actions fast)."""
    if not candidates:
        return []
    tickers = [f"{s}.NS" for s in candidates[:batch_size]]
    try:
        df_all = yf.download(
            tickers=tickers,
            period="5d",
            interval="5m",
            group_by="ticker",
            auto_adjust=True,
            threads=True,
            progress=False,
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
            open_px = float(close.iloc[0])
            chg_5d = ((ltp - open_px) / open_px * 100.0) if open_px > 0 else 0.0

            typical = (high + low + close) / 3.0
            vwap = float((typical * vol).sum() / max(1.0, vol.sum()))
            rsi_5m = float(compute_rsi(close).iloc[-1])
            vol_avg = float(vol.tail(20).mean())
            vol_burst = (float(vol.iloc[-1]) / vol_avg) if vol_avg > 0 else 0.0

            atr_5m = compute_atr(high, low, close, period=10)
            bias = "LONG_INTRADAY" if (ltp >= vwap and rsi_5m >= 52) else ("SHORT_INTRADAY" if ltp < vwap else "WAIT")
            rows.append(
                {
                    "symbol": sym,
                    "mode": "INTRADAY",
                    "timeframe": "5m",
                    "ltp": round(ltp, 2),
                    "vwap": round(vwap, 2),
                    "aboveVwap": bool(ltp >= vwap),
                    "rsi5m": round(rsi_5m, 1),
                    "volBurst": round(vol_burst, 2),
                    "chg5dPct": round(chg_5d, 2),
                    "bias": bias,
                    "sl": round(max(0.01, ltp - 1.2 * atr_5m), 2),
                    "target1": round(ltp + 1.8 * atr_5m, 2),
                    "target2": round(ltp + 3.0 * atr_5m, 2),
                }
            )
        except Exception:
            continue

    rows.sort(key=lambda r: (r["aboveVwap"], r["volBurst"], r["rsi5m"]), reverse=True)
    return rows


def download_daily_batches(symbols: list[str], chunk_size: int = 250) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for idx in range(0, len(symbols), chunk_size):
        chunk = symbols[idx : idx + chunk_size]
        tickers = [f"{s}.NS" for s in chunk]
        try:
            df = yf.download(
                tickers=tickers,
                period="1y",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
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


def main() -> None:
    parser = argparse.ArgumentParser(description="NSE Radar AI Scanner (Swing vs Intraday)")
    parser.add_argument("--mode", choices=["all", "swing", "intraday"], default="all")
    parser.add_argument("--fundamentals-refresh", type=int, default=120)
    parser.add_argument("--intraday-limit", type=int, default=40)
    args = parser.parse_args()

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    symbols = load_symbols()
    cache = load_fundamentals_cache()

    stocks: list[dict[str, Any]] = []
    sector_boosts: list[dict[str, Any]] = []

    if args.mode in ("all", "swing"):
        cache = backfill_fundamentals(symbols, cache, max_refresh=args.fundamentals_refresh)
        CACHE_PATH.write_text(json.dumps(sanitize_json(cache), indent=2), encoding="utf-8")

        frames = download_daily_batches(symbols)
        for sym in symbols:
            df = frames.get(sym)
            if df is None:
                continue
            row = analyze_daily_stock(sym, df, cache.get(sym, {}))
            if row:
                stocks.append(row)

        sector_boosts = compute_sector_boosts(stocks)
        hot_sectors = {b["sector"] for b in sector_boosts}
        for s in stocks:
            if s["sector"] in hot_sectors:
                s["swing"]["score"] = min(100, s["swing"]["score"] + 5)
                if "Sector boost" not in s["swing"]["reasons"]:
                    s["swing"]["reasons"] = (s["swing"]["reasons"] + ["Sector boost"])[:4]

        stocks.sort(key=lambda x: (x["swing"]["score"], x["score"], x["volRatio"]), reverse=True)

        now_ist = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30)))
        payload = sanitize_json(
            {
                "updatedAt": now_ist.strftime("%d %b %Y, %I:%M %p IST"),
                "totalScanned": len(stocks),
                "sectorBoosts": sector_boosts,
                "stocks": stocks,
            }
        )
        OUT_PATH.write_text(json.dumps(payload), encoding="utf-8")
        print(f"Saved {len(stocks)} swing stocks to {OUT_PATH}")
    elif OUT_PATH.exists():
        existing = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        stocks = existing.get("stocks", [])

    if args.mode in ("all", "intraday"):
        top_swing_syms = [s["symbol"] for s in stocks[:25]]
        intra_symbols = list(dict.fromkeys(DEFAULT_WATCHLIST + top_swing_syms))[: args.intraday_limit]
        intraday_rows = scan_intraday_candidates(intra_symbols, batch_size=args.intraday_limit)
        now_ist = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30)))
        intra_payload = sanitize_json(
            {
                "updatedAt": now_ist.strftime("%d %b %Y, %I:%M %p IST"),
                "timeframe": "5m",
                "totalScanned": len(intraday_rows),
                "stocks": intraday_rows,
            }
        )
        INTRA_OUT_PATH.write_text(json.dumps(intra_payload), encoding="utf-8")
        print(f"Saved {len(intraday_rows)} intraday candidates to {INTRA_OUT_PATH}")


if __name__ == "__main__":
    main()
