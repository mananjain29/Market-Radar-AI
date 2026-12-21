import io
import json
import os
import time
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import requests
import yfinance as yf

IST = timezone(timedelta(hours=5, minutes=30))
os.makedirs("docs", exist_ok=True)
CACHE_FILE = "docs/fundamentals_cache.json"
OUTPUT_FILE = "docs/market_data.json"


def fetch_nse_symbols():
    """Fetch all active NSE A-Z equity symbols from NSE official CSV."""
    url = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }
    try:
        r = requests.get(url, headers=headers, timeout=20)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        symbols = df["SYMBOL"].dropna().astype(str).str.strip().tolist()
        print(f"Loaded {len(symbols)} NSE A-Z symbols.")
        return sorted(list(set(symbols)))
    except Exception as e:
        print(f"NSE CSV fetch failed ({e}), using fallback NIFTY 50 list.")
        return [
            "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "SBIN", "BHARTIARTL",
            "ITC", "LT", "BAJFINANCE", "HCLTECH", "MARUTI", "SUNPHARMA", "ADANIENT",
            "ADANIPOWER", "TATAMOTORS", "TATASTEEL", "NTPC", "ONGC", "HAL", "BEL",
            "HPCL", "ZYDUSLIFE", "TRENT", "ZOMATO", "JIOFIN", "PFC", "RECLTD", "IRFC"
        ]


def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def detect_patterns(df):
    """Detect major bullish/reversal candlestick patterns on the latest daily candles."""
    patterns = []
    if len(df) < 4:
        return patterns

    o = df["Open"].values
    h = df["High"].values
    l = df["Low"].values
    c = df["Close"].values

    # Latest candle (-1), previous (-2), two days ago (-3)
    body1 = abs(c[-1] - o[-1])
    range1 = max(h[-1] - l[-1], 1e-6)
    upper_wick1 = h[-1] - max(o[-1], c[-1])
    lower_wick1 = min(o[-1], c[-1]) - l[-1]

    body2 = abs(c[-2] - o[-2])
    body3 = abs(c[-3] - o[-3])

    # 1. Hammer (long lower wick, small body near top)
    if lower_wick1 >= 2.0 * body1 and upper_wick1 <= 0.3 * body1 and body1 / range1 < 0.35:
        patterns.append("Hammer")

    # 2. Doji (indecision / reversal)
    if body1 / range1 <= 0.10:
        patterns.append("Doji")

    # 3. Bullish Engulfing
    if c[-2] < o[-2] and c[-1] > o[-1] and o[-1] <= c[-2] and c[-1] >= o[-2] and body1 > body2:
        patterns.append("Bullish Engulfing")

    # 4. Piercing Line
    mid2 = (o[-2] + c[-2]) / 2
    if c[-2] < o[-2] and c[-1] > o[-1] and o[-1] < l[-2] and c[-1] > mid2 and c[-1] < o[-2]:
        patterns.append("Piercing Line")

    # 5. Morning Star (3-candle bullish reversal)
    if (
        c[-3] < o[-3]
        and body2 < body3 * 0.4
        and c[-1] > o[-1]
        and c[-1] > (o[-3] + c[-3]) / 2
    ):
        patterns.append("Morning Star")

    # 6. Three White Soldiers
    if (
        c[-3] > o[-3] and c[-2] > o[-2] and c[-1] > o[-1]
        and c[-1] > c[-2] > c[-3]
        and o[-1] > o[-2] > o[-3]
    ):
        patterns.append("Three White Soldiers")

    # 7. Inside Bar (volatility squeeze)
    if h[-1] < h[-2] and l[-1] > l[-2]:
        patterns.append("Inside Bar")

    return patterns


def load_cache():
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_cache(cache):
    with open(CACHE_FILE, "w") as f:
        json.dump(cache, f)


def get_fundamentals(symbol, cache):
    """Fetch P/E, Profit Growth, ROE, Sector, Market Cap with 7-day caching."""
    now_ts = time.time()
    cached = cache.get(symbol)
    if cached and (now_ts - cached.get("ts", 0) < 7 * 86400):
        return cached

    try:
        info = yf.Ticker(f"{symbol}.NS").info
        data = {
            "sector": info.get("sector") or "Other",
            "industry": info.get("industry") or "Other",
            "pe": round(info["trailingPE"], 2) if info.get("trailingPE") else None,
            "profitGrowth": round(info["earningsGrowth"] * 100, 1) if info.get("earningsGrowth") is not None else None,
            "roe": round(info["returnOnEquity"] * 100, 1) if info.get("returnOnEquity") is not None else None,
            "mcapCr": round(info["marketCap"] / 1e7, 1) if info.get("marketCap") else None,
            "ts": now_ts,
        }
        cache[symbol] = data
        return data
    except Exception:
        return {"sector": "Other", "industry": "Other", "pe": None, "profitGrowth": None, "roe": None, "mcapCr": None}


def analyze_batch(symbols, batch_size=150):
    results = []
    for i in range(0, len(symbols), batch_size):
        batch = symbols[i : i + batch_size]
        tickers = [f"{s}.NS" for s in batch]
        print(f"Downloading batch {i // batch_size + 1}/{(len(symbols) - 1) // batch_size + 1}...")
        try:
            raw = yf.download(
                tickers,
                period="1y",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
        except Exception as e:
            print(f"Batch error: {e}")
            continue

        for sym in batch:
            tkr = f"{sym}.NS"
            try:
                df = raw[tkr].dropna() if len(batch) > 1 else raw.dropna()
                if len(df) < 30:
                    continue

                close = df["Close"]
                vol = df["Volume"]
                ltp = float(close.iloc[-1])
                prev_close = float(close.iloc[-2])
                if ltp <= 1 or prev_close <= 0:
                    continue

                chg_pct = round(((ltp - prev_close) / prev_close) * 100, 2)
                avg_vol20 = float(vol.iloc[-21:-1].mean()) if len(vol) >= 21 else float(vol.mean())
                vol_ratio = round(float(vol.iloc[-1]) / max(avg_vol20, 1), 2)

                rsi = round(float(compute_rsi(close).iloc[-1]), 1)
                ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
                ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
                ema200 = float(close.ewm(span=200, adjust=False).mean().iloc[-1]) if len(close) >= 200 else ema50

                high_52w = float(df["High"].max())
                low_52w = float(df["Low"].min())
                dist_52h = round(((ltp - high_52w) / high_52w) * 100, 2)
                dist_52l = round(((ltp - low_52w) / max(low_52w, 1e-6)) * 100, 2)

                high_20d = float(df["High"].iloc[-21:-1].max()) if len(df) >= 21 else high_52w
                is_breakout = ltp > high_20d and vol_ratio >= 1.5
                patterns = detect_patterns(df)

                results.append({
                    "symbol": sym,
                    "ltp": round(ltp, 2),
                    "chgPct": chg_pct,
                    "volRatio": vol_ratio,
                    "rsi": rsi,
                    "aboveEma20": ltp > ema20,
                    "aboveEma50": ltp > ema50,
                    "aboveEma200": ltp > ema200,
                    "high52w": round(high_52w, 2),
                    "low52w": round(low_52w, 2),
                    "dist52h": dist_52h,
                    "dist52l": dist_52l,
                    "breakout": is_breakout,
                    "patterns": patterns,
                })
            except Exception:
                continue
    return results


def main():
    symbols = fetch_nse_symbols()
    stocks = analyze_batch(symbols)
    cache = load_cache()

    # Enrich top movers, breakouts, and pattern hits with fresh fundamentals (caps runtime)
    priority = [
        s for s in stocks
        if s["breakout"] or len(s["patterns"]) > 0 or s["volRatio"] >= 2.0 or abs(s["chgPct"]) >= 3.0
    ]
    print(f"Fetching fundamentals for {min(len(priority), 180)} priority stocks...")
    for s in priority[:180]:
        f = get_fundamentals(s["symbol"], cache)
        s.update({k: f.get(k) for k in ("sector", "industry", "pe", "profitGrowth", "roe", "mcapCr")})

    # Attach cached fundamentals to all remaining stocks
    for s in stocks:
        if "sector" not in s:
            f = cache.get(s["symbol"], {})
            s["sector"] = f.get("sector", "Other")
            s["industry"] = f.get("industry", "Other")
            s["pe"] = f.get("pe")
            s["profitGrowth"] = f.get("profitGrowth")
            s["roe"] = f.get("roe")
            s["mcapCr"] = f.get("mcapCr")

    save_cache(cache)

    # Sector Boost Anomaly Radar
    sector_map = {}
    for s in stocks:
        sec = s["sector"]
        if sec == "Other":
            continue
        sector_map.setdefault(sec, []).append(s)

    sector_boosts = []
    hot_sectors = set()
    for sec, items in sector_map.items():
        if len(items) < 3:
            continue
        movers = [x for x in items if x["chgPct"] >= 2.5 and x["volRatio"] >= 1.5]
        avg_chg = round(sum(x["chgPct"] for x in items) / len(items), 2)
        if len(movers) >= 3 or (len(movers) >= 2 and avg_chg >= 1.8):
            hot_sectors.add(sec)
            leaders = sorted(movers, key=lambda x: x["chgPct"], reverse=True)[:5]
            laggards = [
                x for x in items
                if -1.0 <= x["chgPct"] <= 1.5 and x["aboveEma50"]
            ][:5]
            sector_boosts.append({
                "sector": sec,
                "avgChg": avg_chg,
                "moverCount": len(movers),
                "totalTracked": len(items),
                "leaders": [x["symbol"] for x in leaders],
                "laggards": [x["symbol"] for x in laggards],
            })

    sector_boosts.sort(key=lambda x: (x["moverCount"], x["avgChg"]), reverse=True)

    # Calculate 0-100 Conviction Score
    for s in stocks:
        score = 0
        # Technicals (30 pts)
        if s["aboveEma20"]: score += 6
        if s["aboveEma50"]: score += 7
        if s["aboveEma200"]: score += 7
        if 45 <= s["rsi"] <= 68: score += 5
        if s["breakout"]: score += 5

        # Volume & 52W Position (20 pts)
        if s["volRatio"] >= 2.0: score += 10
        elif s["volRatio"] >= 1.4: score += 5
        if s["dist52h"] >= -10: score += 10
        elif s["dist52h"] >= -20: score += 5

        # Candlestick Patterns (20 pts)
        if s["patterns"]:
            score += min(20, 12 + (len(s["patterns"]) - 1) * 4)

        # Fundamentals (15 pts)
        if s["profitGrowth"] is not None and s["profitGrowth"] > 15: score += 8
        if s["pe"] is not None and 5 < s["pe"] < 35: score += 7

        # Sector Boost Tailwind (15 pts)
        if s["sector"] in hot_sectors:
            score += 15

        s["score"] = min(100, score)

    stocks.sort(key=lambda x: (x["score"], x["volRatio"]), reverse=True)

    payload = {
        "updatedAt": datetime.now(IST).strftime("%d %b %Y, %I:%M %p IST"),
        "totalScanned": len(stocks),
        "sectorBoosts": sector_boosts,
        "stocks": stocks,
    }

    with open(OUTPUT_FILE, "w") as f:
        json.dump(payload, f)
    print(f"Saved {len(stocks)} stocks and {len(sector_boosts)} sector boosts to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
