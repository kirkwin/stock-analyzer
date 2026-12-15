#!/usr/bin/env python3
"""
Stock Analyzer – Mobile-Friendly Web App
Run with: streamlit run stock_analyzer_app.py
"""

import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Stock Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ──────────────────────────────────────────────
# Core analysis functions (same logic as before)
# ──────────────────────────────────────────────

def fetch_data(ticker: str, period: str = "2y", interval: str = "1d"):
    try:
        stock = yf.Ticker(ticker.upper())
        df = stock.history(period=period, interval=interval, auto_adjust=True)
        return df if not df.empty else None
    except Exception:
        return None


def get_info(ticker: str):
    try:
        stock = yf.Ticker(ticker.upper())
        info = stock.info or {}
        # Try to get recent earnings surprise if available
        earnings_surprise = None
        try:
            ed = stock.earnings_dates
            if ed is not None and not ed.empty:
                recent = ed.dropna(subset=["Surprise(%)"]).head(1)
                if not recent.empty:
                    earnings_surprise = float(recent["Surprise(%)"].iloc[0])
        except Exception:
            pass

        return {
            "name": info.get("shortName") or info.get("longName", ticker),
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "pe": info.get("trailingPE"),
            "forward_pe": info.get("forwardPE"),
            "market_cap": info.get("marketCap"),
            "beta": info.get("beta"),
            "52w_high": info.get("fiftyTwoWeekHigh"),
            "52w_low": info.get("fiftyTwoWeekLow"),
            "revenue_growth": info.get("revenueGrowth"),
            "earnings_growth": info.get("earningsGrowth"),
            "debt_to_equity": info.get("debtToEquity"),
            "profit_margins": info.get("profitMargins"),
            "operating_margins": info.get("operatingMargins"),
            "return_on_equity": info.get("returnOnEquity"),
            "total_debt": info.get("totalDebt"),
            "total_cash": info.get("totalCash"),
            "earnings_surprise": earnings_surprise,
            "recommendation": info.get("recommendationKey"),
            "target_mean": info.get("targetMeanPrice"),
            "float_shares": info.get("floatShares"),
            "shares_outstanding": info.get("sharesOutstanding"),
            "average_volume": info.get("averageVolume"),
            "average_volume_10d": info.get("averageVolume10days"),
            "total_revenue": info.get("totalRevenue"),
            "book_value": info.get("bookValue"),
            "price_to_book": info.get("priceToBook"),
        }
    except Exception:
        return {"name": ticker}


def screen_by_price(low: float, high: float, max_results: int = 100, include_crypto: bool = True):
    """Reliable price-range filter using a curated list of tickers (Yahoo screener often returns 401)."""
    results = []
    seen = set()

    # Curated list covering many price ranges
    tickers = [
        # Lower priced
        "F", "SOFI", "PLUG", "NIO", "FCEL", "BLNK", "AMC", "GME", "BB", "NOK",
        "AAL", "UAL", "DAL", "CCL", "NCLH", "RCL", "PENN", "DKNG", "WISH", "CLOV",
        # Mid
        "GM", "BAC", "WFC", "C", "INTC", "CSCO", "KO", "PEP", "WMT", "TGT",
        "SBUX", "NKE", "DIS", "VZ", "T", "PFE", "MRK", "JNJ", "ABBV",
        # Higher
        "AAPL", "MSFT", "TSLA", "NVDA", "AMZN", "META", "GOOGL", "GOOG", "BRK-B",
        "UNH", "JPM", "V", "MA", "HD", "COST", "LLY", "AVGO", "ORCL", "NFLX",
        # Crypto
        "BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "DOGE-USD", "ADA-USD"
    ] if include_crypto else [
        "F", "SOFI", "PLUG", "NIO", "FCEL", "BLNK", "AMC", "GME", "BB", "NOK",
        "AAL", "UAL", "DAL", "CCL", "NCLH", "RCL", "PENN", "DKNG", "WISH", "CLOV",
        "GM", "BAC", "WFC", "C", "INTC", "CSCO", "KO", "PEP", "WMT", "TGT",
        "SBUX", "NKE", "DIS", "VZ", "T", "PFE", "MRK", "JNJ", "ABBV",
        "AAPL", "MSFT", "TSLA", "NVDA", "AMZN", "META", "GOOGL", "GOOG", "BRK-B",
        "UNH", "JPM", "V", "MA", "HD", "COST", "LLY", "AVGO", "ORCL", "NFLX"
    ]

    for t in tickers:
        if t in seen or len(results) >= max_results:
            continue
        try:
            info = yf.Ticker(t).fast_info
            p = getattr(info, "last_price", None) or getattr(info, "previous_close", None)
            if p is None:
                info2 = yf.Ticker(t).info
                p = info2.get("regularMarketPrice") or info2.get("currentPrice")
            if p and low <= float(p) <= high:
                results.append({
                    "symbol": t,
                    "name": t,
                    "price": float(p),
                    "change_pct": None,
                    "exchange": "Crypto" if "-USD" in t else "US",
                    "type": "Crypto" if "-USD" in t else "Stock"
                })
                seen.add(t)
        except Exception:
            continue

    return results


def create_candlestick_chart(df: pd.DataFrame, ticker: str, title_suffix: str = "",
                             entry_levels: dict = None, exit_levels: dict = None,
                             is_long: bool = True, show_sma_dots: bool = True):
    """Create candlestick chart with optional entry/exit dots on the SMAs."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        vertical_spacing=0.05, row_heights=[0.7, 0.3])

    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        name="Price"
    ), row=1, col=1)

    if "sma_20" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["sma_20"], name="SMA 20", line=dict(color="orange", width=1.5)), row=1, col=1)
    if "sma_50" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["sma_50"], name="SMA 50", line=dict(color="blue", width=1.5)), row=1, col=1)
    if "sma_200" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["sma_200"], name="SMA 200", line=dict(color="red", width=1.5)), row=1, col=1)

    # Place dots on the SMAs only if requested
    if show_sma_dots and len(df) > 0:
        last_time = df.index[-1]
        dir_color = "pink" if is_long else "gold"
        dir_text = "GO LONG" if is_long else "GO SHORT"

        sma_map = {
            "20": df["sma_20"].iloc[-1] if "sma_20" in df.columns else None,
            "50": df["sma_50"].iloc[-1] if "sma_50" in df.columns else None,
            "200": df["sma_200"].iloc[-1] if "sma_200" in df.columns else None,
        }
        for name, val in sma_map.items():
            if val and not pd.isna(val):
                fig.add_trace(go.Scatter(
                    x=[last_time], y=[val],
                    mode="markers+text",
                    marker=dict(color="limegreen", size=16, symbol="circle", line=dict(width=2, color="black")),
                    text=[f"ENTRY {name}"],
                    textposition="bottom center",
                    name=f"Entry SMA{name}",
                    showlegend=True
                ), row=1, col=1)
                fig.add_trace(go.Scatter(
                    x=[last_time], y=[val * 1.015],
                    mode="markers+text",
                    marker=dict(color=dir_color, size=12, symbol="circle"),
                    text=[dir_text],
                    textposition="top center",
                    name=dir_text,
                    showlegend=False
                ), row=1, col=1)

                fig.add_trace(go.Scatter(
                    x=[last_time], y=[val * 0.99],
                    mode="markers+text",
                    marker=dict(color="red", size=14, symbol="circle", line=dict(width=2, color="black")),
                    text=[f"EXIT {name}"],
                    textposition="top center",
                    name=f"Exit SMA{name}",
                    showlegend=True
                ), row=1, col=1)

    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume", marker_color="lightblue"), row=2, col=1)

    fig.update_layout(
        title=f"{ticker} Candlestick {title_suffix}",
        xaxis_rangeslider_visible=False,
        height=750,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig


def create_rsi_chart(df: pd.DataFrame, ticker: str, title_suffix: str = "",
                     is_long: bool = True, show_dots: bool = True):
    """Create RSI chart with optional historical entry/exit dots."""
    fig = go.Figure()
    if "rsi" not in df.columns or df["rsi"].isna().all():
        fig.update_layout(title=f"{ticker} RSI (14) {title_suffix} — no RSI data", height=300)
        return fig

    fig.add_trace(go.Scatter(x=df.index, y=df["rsi"], name="RSI", line=dict(color="purple")))
    fig.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought")
    fig.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold")

    if show_dots:
        # Place historical dots where RSI suggests entries/exits
        rsi = df["rsi"].dropna()
        if len(rsi) > 5:
            entry_mask = (rsi.shift(1) < 35) & (rsi >= 35) & (rsi < 60)
            exit_mask = (rsi.shift(1) > 65) & (rsi <= 65) & (rsi > 40)

            entry_times = rsi[entry_mask].index
            exit_times = rsi[exit_mask].index
            entry_vals = rsi[entry_mask]
            exit_vals = rsi[exit_mask]

            if len(entry_times) > 0:
                fig.add_trace(go.Scatter(
                    x=entry_times, y=entry_vals,
                    mode="markers",
                    marker=dict(color="limegreen", size=10, symbol="circle", line=dict(width=1, color="black")),
                    name="Entry zones"
                ))
                dir_color = "pink" if is_long else "gold"
                fig.add_trace(go.Scatter(
                    x=entry_times, y=entry_vals + 8,
                    mode="markers+text",
                    marker=dict(color=dir_color, size=8, symbol="circle"),
                    text=["LONG" if is_long else "SHORT"] * len(entry_times),
                    textposition="top center",
                    name="Direction",
                    showlegend=False
                ))

            if len(exit_times) > 0:
                fig.add_trace(go.Scatter(
                    x=exit_times, y=exit_vals,
                    mode="markers",
                    marker=dict(color="red", size=10, symbol="circle", line=dict(width=1, color="black")),
                    name="Exit zones"
                ))

    fig.update_layout(
        title=f"{ticker} RSI (14) {title_suffix}",
        yaxis_title="RSI",
        height=350,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close = df["Close"]
    volume = df["Volume"]

    df["log_return"] = np.log(close / close.shift(1))
    df["hist_vol_20"] = df["log_return"].rolling(20).std() * np.sqrt(252)
    df["hist_vol_60"] = df["log_return"].rolling(60).std() * np.sqrt(252)

    df["sma_20"] = close.rolling(20).mean()
    df["sma_50"] = close.rolling(50).mean()
    df["sma_200"] = close.rolling(200).mean()

    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - close.shift()).abs()
    low_close = (df["Low"] - close.shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    df["natr"] = (df["atr"] / close) * 100  # Normalized ATR

    direction = np.sign(close.diff()).fillna(0)
    df["obv"] = (volume * direction).cumsum()
    df["obv_sma"] = df["obv"].rolling(20).mean()

    df["vol_sma_20"] = volume.rolling(20).mean()
    df["rel_volume"] = volume / df["vol_sma_20"]

    typical_price = (df["High"] + df["Low"] + close) / 3
    money_flow = typical_price * volume
    positive_mf = money_flow.where(close > close.shift(1), 0).rolling(14).sum()
    negative_mf = money_flow.where(close < close.shift(1), 0).rolling(14).sum()
    mfr = positive_mf / negative_mf.replace(0, np.nan)
    df["mfi"] = 100 - (100 / (1 + mfr))

    return df


def classify_trend(df: pd.DataFrame) -> dict:
    last = df.iloc[-1]
    price = last["Close"]
    sma50 = last["sma_50"]
    sma200 = last["sma_200"]
    macd_hist = last["macd_hist"]
    rsi = last["rsi"]

    if pd.notna(sma200) and price > sma50 > sma200 and macd_hist > 0:
        trend = "strong_uptrend"
    elif pd.notna(sma50) and price > sma50 and macd_hist > 0:
        trend = "uptrend"
    elif pd.notna(sma200) and price < sma50 < sma200 and macd_hist < 0:
        trend = "strong_downtrend"
    elif pd.notna(sma50) and price < sma50 and macd_hist < 0:
        trend = "downtrend"
    else:
        trend = "sideways / mixed"

    strength = "neutral"
    if pd.notna(rsi):
        if rsi > 70:
            strength = "overbought"
        elif rsi < 30:
            strength = "oversold"
        elif 40 <= rsi <= 60:
            strength = "neutral"

    return {
        "trend": trend,
        "price": price,
        "sma20": last["sma_20"],
        "sma50": sma50,
        "sma200": sma200,
        "rsi": rsi,
        "macd_hist": macd_hist,
        "strength": strength,
        "atr": last["atr"],
        "hist_vol_20": last["hist_vol_20"],
        "hist_vol_60": last["hist_vol_60"],
        "rel_volume": last["rel_volume"],
        "obv_above_sma": last["obv"] > last["obv_sma"] if pd.notna(last["obv_sma"]) else None,
        "mfi": last["mfi"],
    }


def pricing_and_vol_model(df: pd.DataFrame, info: dict) -> dict:
    last = df.iloc[-1]
    price = last["Close"]
    vol = last["hist_vol_20"] if pd.notna(last["hist_vol_20"]) else last["hist_vol_60"]
    atr = last["atr"]

    expected_move_1m = price * vol * np.sqrt(20 / 252) if pd.notna(vol) else None
    sma200 = last["sma_200"]
    deviation_pct = ((price - sma200) / sma200 * 100) if pd.notna(sma200) else None

    vol_regime = "normal"
    if pd.notna(vol):
        if vol > 0.40:
            vol_regime = "high"
        elif vol < 0.15:
            vol_regime = "low"

    return {
        "current_price": price,
        "annualized_vol_20d": vol,
        "expected_move_1m_pct": (expected_move_1m / price * 100) if expected_move_1m else None,
        "expected_move_1m_points": expected_move_1m,
        "distance_from_sma200_pct": deviation_pct,
        "vol_regime": vol_regime,
        "atr": atr,
        "beta": info.get("beta"),
        "pe": info.get("pe"),
    }


def analyze_drop_reasons(df: pd.DataFrame, info: dict, trend_data: dict) -> dict:
    """Look for possible reasons the stock fell, with clearer explanations."""
    reasons = []
    alerts = []
    price = trend_data["price"]
    recent_high = df["Close"].tail(60).max()
    drop_pct = ((recent_high - price) / recent_high * 100) if recent_high else 0

    if drop_pct > 15:
        reasons.append(
            f"Heavy selling pressure: Price is down ~{drop_pct:.0f}% from the recent high. "
            "This often reflects profit-taking, negative news, or reduced risk appetite rather than a confirmed bottom."
        )

    # Earnings surprise
    es = info.get("earnings_surprise")
    if es is not None and es < -5:
        reasons.append(f"Recent earnings missed estimates by {abs(es):.1f}% — a common catalyst for sharp selling.")
        alerts.append("Earnings miss detected")

    # Debt issues
    dte = info.get("debt_to_equity")
    if dte is not None and dte > 150:
        reasons.append(f"High debt-to-equity ({dte:.0f}) can amplify downside when sentiment turns negative.")
        alerts.append("Elevated debt levels")

    # Growth concerns
    rev_g = info.get("revenue_growth")
    earn_g = info.get("earnings_growth")
    if rev_g is not None and rev_g < 0:
        reasons.append("Negative revenue growth suggests the business may be contracting.")
    if earn_g is not None and earn_g < -10:
        reasons.append("Declining earnings add fundamental pressure.")

    # Broader market pressure
    beta = info.get("beta")
    vol = trend_data.get("hist_vol_20")
    if beta and beta > 1.3 and vol and vol > 0.35:
        reasons.append(
            "Likely influenced by broader market pressure: High beta combined with elevated volatility "
            "means the stock tends to fall more than the overall market during risk-off periods."
        )

    if not reasons:
        reasons.append("No clear fundamental red flags in available data. The drop may be technical or temporary.")

    return {"reasons": reasons, "alerts": alerts, "drop_pct": drop_pct}


def analyze_support(df: pd.DataFrame, trend_data: dict) -> dict:
    """Check support, stabilization, distance to bottom, and 50-day SMA reclaim potential."""
    price = trend_data["price"]
    sma20 = trend_data["sma20"]
    sma50 = trend_data["sma50"]
    sma200 = trend_data["sma200"]
    atr = trend_data["atr"]
    rsi = trend_data.get("rsi")

    notes = []
    holding = False
    rebound_signals = 0
    retreat_signals = 0

    # Distance to recent low (proxy for "how close to bottom")
    recent_low = df["Low"].tail(30).min()
    distance_to_low_pct = ((price - recent_low) / price * 100) if price else 0
    notes.append(f"Price is {distance_to_low_pct:.1f}% above the recent 30-day low (~${recent_low:.2f}).")

    if distance_to_low_pct < 5:
        notes.append("Very close to the recent low — possible early stabilization zone, but not confirmed.")
        rebound_signals += 1
    elif distance_to_low_pct < 10:
        notes.append("Moderately close to the recent low — watch for signs of base-building.")

    # 50-day SMA reclaim alert
    if pd.notna(sma50):
        dist_to_sma50 = ((sma50 - price) / price * 100)
        if price >= sma50 * 0.98 and price <= sma50 * 1.02:
            notes.append(f"ALERT: Price is at or very close to the 50-day SMA (~${sma50:.2f}). Watch for a reclaim or rejection.")
        elif price < sma50 and dist_to_sma50 < 5:
            notes.append(f"Price is close to reclaiming the 50-day SMA (currently {dist_to_sma50:.1f}% below ~${sma50:.2f}).")
        elif price > sma50:
            notes.append(f"Price is above the 50-day SMA (~${sma50:.2f}) — short-term strength.")
            rebound_signals += 1

    # Support holding
    if pd.notna(sma200) and price > sma200 * 0.97:
        notes.append(f"Holding near or above the 200-day SMA (~${sma200:.2f}) — key long-term support.")
        holding = True
        rebound_signals += 1
    elif pd.notna(sma50) and price > sma50 * 0.98:
        notes.append(f"Testing the 50-day SMA (~${sma50:.2f}).")
    else:
        notes.append("Price is below major moving averages — support not yet confirmed.")
        retreat_signals += 1

    # Stabilization (tight range)
    last5 = df["Close"].tail(5)
    if atr and (last5.max() - last5.min()) < (atr * 1.5):
        notes.append("Recent price action is tightening — early signs of possible stabilization.")
        holding = True
        rebound_signals += 1

    # RSI oversold as rebound clue
    if rsi is not None and rsi < 35:
        notes.append(f"RSI is oversold ({rsi:.0f}) — can support a rebound, but confirmation is still needed.")
        rebound_signals += 1

    # Simple rebound vs retreat bias
    if rebound_signals > retreat_signals + 1:
        bias = "Leaning toward possible rebound (still needs confirmation)"
    elif retreat_signals > rebound_signals:
        bias = "Leaning toward further retreat / continued weakness"
    else:
        bias = "Mixed — no clear rebound or retreat confirmation yet"

    return {
        "notes": notes,
        "holding_support": holding,
        "recent_low": recent_low,
        "distance_to_low_pct": distance_to_low_pct,
        "bias": bias,
        "rebound_signals": rebound_signals,
        "retreat_signals": retreat_signals,
    }


def assess_fundamentals(info: dict) -> dict:
    """Assess if fundamentals look solid for a potential rebound setup."""
    positives = []
    concerns = []

    pe = info.get("pe")
    fpe = info.get("forward_pe")
    rev_g = info.get("revenue_growth")
    earn_g = info.get("earnings_growth")
    roe = info.get("return_on_equity")
    margins = info.get("profit_margins")
    dte = info.get("debt_to_equity")

    # Safe numeric checks
    def is_num(x):
        return isinstance(x, (int, float)) and not isinstance(x, bool)

    if is_num(pe) and 10 < pe < 35:
        positives.append(f"Reasonable valuation (P/E {pe:.1f})")
    if is_num(fpe) and is_num(pe) and fpe < pe:
        positives.append("Forward P/E lower than trailing — growth expected")
    if is_num(rev_g) and rev_g > 0.05:
        positives.append(f"Positive revenue growth ({rev_g*100:.1f}%)")
    if is_num(earn_g) and earn_g > 0:
        positives.append(f"Positive earnings growth ({earn_g*100:.1f}%)")
    if is_num(roe) and roe > 0.15:
        positives.append(f"Strong ROE ({roe*100:.1f}%)")
    if is_num(margins) and margins > 0.10:
        positives.append(f"Healthy profit margins ({margins*100:.1f}%)")
    if is_num(dte) and dte < 100:
        positives.append("Moderate debt levels")

    if is_num(pe) and pe > 50:
        concerns.append("High valuation")
    if is_num(rev_g) and rev_g < 0:
        concerns.append("Revenue declining")
    if is_num(dte) and dte > 200:
        concerns.append("High leverage")

    solid = len(positives) >= 3 and len(concerns) <= 1
    return {"positives": positives, "concerns": concerns, "solid": solid}


def generate_alerts(trend_data: dict, drop_analysis: dict, support: dict, fundamentals: dict) -> list:
    """Generate alert-style messages (not buy signals)."""
    alerts = []
    if drop_analysis["drop_pct"] > 10:
        alerts.append(f"ALERT: Selling has been heavy (~{drop_analysis['drop_pct']:.0f}% off recent high). This does NOT mean the bottom is in.")
    if "downtrend" in trend_data["trend"]:
        alerts.append("ALERT: Downtrend is active. Wait for confirmation of stabilization before assuming a rebound.")
    if support.get("holding_support"):
        alerts.append("NOTE: Price is testing or holding a key support area — watch for stabilization, not an automatic entry.")
    # 50-day SMA reclaim alert
    for note in support.get("notes", []):
        if "ALERT" in note or "reclaiming the 50-day" in note:
            alerts.append(note)
    if fundamentals["solid"] and drop_analysis["drop_pct"] > 10:
        alerts.append("CONTEXT: Fundamentals appear solid. A sharp pullback with healthy underlying business can sometimes set up a rebound — but confirmation is still required.")
    if support.get("bias", "").startswith("Leaning toward possible rebound"):
        alerts.append("NOTE: Some early rebound signals are present, but confirmation is still required.")
    if not alerts:
        alerts.append("No major selling alerts at this time.")
    return alerts


def generate_recommendations(trend_data: dict, model: dict) -> dict:
    """Produce clear long/short, entry/exit price levels, and hold guidance."""
    trend = trend_data["trend"]
    rsi = trend_data["rsi"]
    atr = trend_data.get("atr") or 0
    vol = model["annualized_vol_20d"]
    price = model["current_price"]
    sma20 = trend_data.get("sma20")
    sma50 = trend_data.get("sma50")
    sma200 = trend_data.get("sma200")
    dist_sma200 = model["distance_from_sma200_pct"]

    # Overall stance
    if "uptrend" in trend and (rsi is None or rsi < 70):
        overall = "Good potential long (buy) candidate in uptrend"
        action = "Prefer LONG"
    elif "downtrend" in trend and (rsi is None or rsi > 30):
        overall = "Good potential short candidate in downtrend"
        action = "Prefer SHORT"
    elif "uptrend" in trend:
        overall = "Uptrend but extended — cautious long or wait for pullback"
        action = "Cautious LONG or WAIT"
    elif "downtrend" in trend:
        overall = "Downtrend — avoid long, short only on rallies"
        action = "Prefer SHORT or AVOID"
    else:
        overall = "Mixed / sideways — no clear edge"
        action = "WAIT"

    # Shorting specific
    short_signals = 0
    reasons_short = []
    reasons_no_short = []

    if "downtrend" in trend:
        short_signals += 2
        reasons_short.append("Price is in a downtrend")
    if rsi is not None and rsi > 65:
        short_signals += 1
        reasons_short.append("RSI elevated (potential overbought)")
    if dist_sma200 is not None and dist_sma200 > 15:
        short_signals += 1
        reasons_short.append("Price extended above 200-day SMA")
    if vol is not None and vol > 0.35:
        short_signals += 1
        reasons_short.append("High volatility")

    if "uptrend" in trend:
        reasons_no_short.append("Uptrend present — shorting is higher risk")
    if rsi is not None and rsi < 40:
        reasons_no_short.append("RSI low — may be oversold")

    if short_signals >= 3 and "uptrend" not in trend:
        short_advice = "Strong short candidate"
    elif short_signals >= 2 and "uptrend" not in trend:
        short_advice = "Cautious short candidate"
    else:
        short_advice = "Not an attractive short"

    # Hold duration
    if "strong_uptrend" in trend or "strong_downtrend" in trend:
        hold_style = "Longer-term"
        duration = "Weeks to months"
    elif vol is not None and vol > 0.30:
        hold_style = "Short-term / tactical"
        duration = "Days to a few weeks"
    else:
        hold_style = "Medium-term"
        duration = "2–6 weeks"

    # Specific price levels
    entry_price_long = None
    exit_price_long = None
    entry_price_short = None
    exit_price_short = None

    if sma20 and atr:
        entry_price_long = round(sma20, 2)
        exit_price_long = round(price - 1.5 * atr, 2)  # trailing style
    if sma50 and atr:
        entry_price_short = round(sma50, 2)
        exit_price_short = round(price + 1.5 * atr, 2)

    entry_exit = {
        "uptrend_entry": (
            f"Enter LONG on pullback toward 20-day SMA (~${sma20:.2f}) or 50-day SMA (~${sma50:.2f}). "
            f"Prefer RSI 40–60 on the dip with rising volume."
        ) if "uptrend" in trend else "No clear uptrend — wait for price to reclaim the 50-day SMA.",
        "uptrend_exit": (
            f"Exit LONG / trail stop near ${exit_price_long:.2f} (≈1.5× ATR below price) or if price closes below 20-day SMA. "
            f"Take partial profits if RSI > 75."
        ) if "uptrend" in trend and exit_price_long else "N/A",
        "downtrend_entry": (
            f"Enter SHORT on failed rally toward 20-day SMA (~${sma20:.2f}) or 50-day SMA (~${sma50:.2f}). "
            f"Prefer RSI > 55 and light volume on the bounce."
        ) if "downtrend" in trend else "No clear downtrend — avoid shorting until breakdown below 50-day SMA.",
        "downtrend_exit": (
            f"Cover SHORT if price closes above 20-day SMA or near ${exit_price_short:.2f} (≈1.5× ATR above). "
            f"Also cover if RSI drops below 30."
        ) if "downtrend" in trend and exit_price_short else "N/A",
    }

    return {
        "overall": overall,
        "action": action,
        "short_advice": short_advice,
        "reasons_short": reasons_short,
        "reasons_no_short": reasons_no_short,
        "hold_style": hold_style,
        "duration": duration,
        "entry_exit": entry_exit,
        "entry_price_long": entry_price_long,
        "exit_price_long": exit_price_long,
        "entry_price_short": entry_price_short,
        "exit_price_short": exit_price_short,
        "order_flow_notes": [],  # keep structure
    }



def analyze_otc_penny(ticker: str, df: pd.DataFrame, info: dict) -> dict:
    """Enhanced analysis for OTC / penny stocks and crypto: spikes vs history, low float, unusual size, previously dead, outsize interest."""
    flags = {
        "volume_price_explosion": [],
        "tiny_float_liquidity": [],
        "sharp_reversal": [],
        "hype_promotion": [],
        "company_filing": [],
        "spike_vs_history": [],
        "unusual_buy_pattern": [],
        "was_dead_before": [],
        "outsize_interest_small_cap": [],
        "overall_risk": "high",
        "notes": []
    }

    if df is None or len(df) < 10:
        flags["notes"].append("Insufficient price history for full analysis.")
        return flags

    last = df.iloc[-1]
    price = last["Close"]
    volume = last["Volume"]
    avg_vol_20 = df["Volume"].tail(20).mean() if len(df) >= 20 else df["Volume"].mean()
    avg_vol_long = df["Volume"].mean() if len(df) > 0 else 1
    rel_vol = volume / avg_vol_20 if avg_vol_20 and avg_vol_20 > 0 else 1

    # Spike vs multi-month/year history
    if len(df) >= 60:
        vol_percentile = (df["Volume"].tail(60) < volume).mean() * 100
        price_percentile = (df["Close"].tail(60) < price).mean() * 100
        if rel_vol > 5 or volume > avg_vol_long * 4:
            flags["spike_vs_history"].append(
                f"Today’s volume is in the top {100-vol_percentile:.0f}% of the last 60 periods (rel vol {rel_vol:.1f}×)."
            )
        if price > df["Close"].tail(60).quantile(0.9):
            flags["spike_vs_history"].append(
                f"Price is near the high end of the last 60 periods (≈{price_percentile:.0f}th percentile)."
            )

    # Was dead before the spike?
    if len(df) >= 30:
        prior_vol = df["Volume"].iloc[-30:-5].mean() if len(df) >= 30 else avg_vol_long
        prior_range = (df["Close"].iloc[-30:-5].max() - df["Close"].iloc[-30:-5].min()) / df["Close"].iloc[-30:-5].mean() if len(df) >= 30 else 0
        if prior_vol < avg_vol_long * 0.4 and prior_range < 0.15:
            flags["was_dead_before"].append(
                "Stock was relatively quiet / low-volume for the prior month before the recent move (classic “dead then spiked” pattern)."
            )

    # Unusual buy size pattern (proxy: large volume bars)
    large_bars = df[df["Volume"] > 10000].tail(10)
    if len(large_bars) >= 2:
        flags["unusual_buy_pattern"].append(
            f"Multiple bars with volume >10k shares in recent history — possible coordinated or larger-lot interest."
        )
    if volume > 20000:
        flags["unusual_buy_pattern"].append(
            f"Current bar volume {volume:,.0f} shares — large relative to typical OTC activity."
        )

    # Outsize interest in small market cap
    mcap = info.get("market_cap") or 0
    if mcap and mcap < 100_000_000 and rel_vol > 3:
        flags["outsize_interest_small_cap"].append(
            f"Small market cap (${mcap/1e6:.1f}M) with elevated volume ({rel_vol:.1f}×) — outsize interest relative to size."
        )

    # Existing explosion logic
    if len(df) >= 6:
        recent_return = (df["Close"].iloc[-1] / df["Close"].iloc[-6] - 1) * 100
        if recent_return > 30 and rel_vol > 5:
            flags["volume_price_explosion"].append(
                f"Sudden explosion: ~{recent_return:.0f}% move in last 5 bars with volume {rel_vol:.1f}× average."
            )
        elif recent_return > 50 or rel_vol > 10:
            flags["volume_price_explosion"].append(
                f"Extreme volume/price spike ({recent_return:+.0f}% recent, {rel_vol:.1f}× volume)."
            )

    # Illiquid shares detection
    float_shares = info.get("float_shares") or info.get("shares_outstanding")
    if float_shares and float_shares < 20_000_000:
        flags["tiny_float_liquidity"].append(
            f"Illiquid / tiny float (~{float_shares/1e6:.1f}M shares) — very few shares available to trade; easy to move price and hard to exit."
        )
    if avg_vol_20 and avg_vol_20 < 50_000:
        flags["tiny_float_liquidity"].append(
            f"Illiquid shares: average volume only {avg_vol_20:,.0f} — thin order book, wide spreads likely, difficult to buy or sell size."
        )
    elif avg_vol_20 and avg_vol_20 < 100_000:
        flags["tiny_float_liquidity"].append(
            f"Low liquidity: average volume {avg_vol_20:,.0f} — limited shares changing hands."
        )
    if price and price < 1 and "-USD" not in ticker:
        flags["tiny_float_liquidity"].append(f"True penny stock (price ${price:.4f}) — often illiquid.")
    # Check for many zero or near-zero volume days (illiquid history)
    if len(df) >= 20:
        zero_vol_days = (df["Volume"].tail(20) < 1000).sum()
        if zero_vol_days >= 5:
            flags["tiny_float_liquidity"].append(
                f"Illiquid history: {zero_vol_days} of the last 20 periods had near-zero volume — shares rarely trade."
            )

    # Sharp reversal
    if len(df) >= 5:
        recent_closes = df["Close"].tail(5)
        recent_return = (df["Close"].iloc[-1] / df["Close"].iloc[-6] - 1) * 100 if len(df) >= 6 else 0
        if recent_closes.iloc[-1] < recent_closes.iloc[-2] and recent_return > 20:
            flags["sharp_reversal"].append(
                "Possible first red day after a strong run — potential unloading."
            )

    # Hype / company flags
    flags["hype_promotion"].append(
        "Social hype detection is limited. Manually check X, Reddit, Telegram, Discord for coordinated pushes or undisclosed promoters."
    )
    if rel_vol > 8:
        flags["hype_promotion"].append("Volume spike with limited fundamental data — classic hype pattern.")

    revenue = info.get("total_revenue")
    if (revenue is None or revenue < 1_000_000) and "-USD" not in ticker:
        flags["company_filing"].append("Weak or missing revenue data.")
    if mcap and mcap < 50_000_000:
        flags["company_filing"].append("Very small market cap — higher dilution / manipulation risk.")
    flags["company_filing"].append(
        "Verify filings on OTC Markets / EDGAR (or whitepaper / on-chain data for crypto). Look for reverse mergers or frequent identity changes."
    )

    # Overall risk
    risk_count = sum(len(v) for k, v in flags.items() if isinstance(v, list) and k != "notes")
    if risk_count >= 5:
        flags["overall_risk"] = "extreme"
    elif risk_count >= 3:
        flags["overall_risk"] = "high"
    else:
        flags["overall_risk"] = "elevated"

    flags["notes"].append("OTC/penny and speculative crypto are extremely high risk. Most spikes reverse. Size tiny or avoid.")
    return flags


# ──────────────────────────────────────────────
# Search helper
# ──────────────────────────────────────────────

def search_tickers(query: str, max_results: int = 10):
    """Search Yahoo Finance by company name or ticker (includes crypto)."""
    if not query or len(query.strip()) < 2:
        return []
    try:
        results = yf.Search(query.strip(), max_results=max_results)
        quotes = results.quotes or []
        # Prefer equities and cryptocurrencies
        preferred = []
        others = []
        for q in quotes:
            qt = q.get("quoteType", "")
            if qt in ("EQUITY", "CRYPTOCURRENCY", "ETF"):
                preferred.append(q)
            else:
                others.append(q)
        return (preferred + others)[:max_results]
    except Exception:
        return []


# ──────────────────────────────────────────────
# UI
# ──────────────────────────────────────────────

st.title("📈 Stock & Crypto Analyzer")
st.caption("Search by name or ticker • Price filter • Charts with entry/exit • Alerts • Fundamentals • OTC analysis")

tab_main, tab_price, tab_otc, tab_pnd = st.tabs(["Main Analyzer", "Price Filter", "OTC / Penny Stocks", "Pump & Dump Detector"])

with tab_price:
    st.subheader("Price Range Filter")
    st.caption("Find symbols from NYSE, NASDAQ, OTC, Dow components, and major crypto currently trading between your low and high price.")
    col_low, col_high = st.columns(2)
    low_price = col_low.number_input("Low price", min_value=0.0, value=10.0, step=1.0, key="pf_low")
    high_price = col_high.number_input("High price", min_value=0.0, value=50.0, step=1.0, key="pf_high")
    include_crypto = st.checkbox("Include common cryptos", value=True, key="pf_crypto")

    if st.button("Find Symbols in Range", type="primary", key="pf_btn"):
        if low_price >= high_price:
            st.error("Low price must be less than high price.")
        else:
            with st.spinner("Screening..."):
                filtered = screen_by_price(low_price, high_price, max_results=100, include_crypto=include_crypto)
            st.write(f"Debug: checked range ${low_price}–${high_price}, got {len(filtered)} results")
            if filtered:
                st.success(f"Found {len(filtered)} symbols between ${low_price:.2f} and ${high_price:.2f}")
                df_filter = pd.DataFrame(filtered)
                # Make exchange names clearer
                exch_map = {
                    "NMS": "NASDAQ",
                    "NYQ": "NYSE",
                    "PCX": "NYSE Arca",
                    "PNK": "OTC Pink",
                    "OTC": "OTC",
                    "Crypto": "Crypto",
                    "NYSE/NASDAQ": "NYSE/NASDAQ"
                }
                if "exchange" in df_filter.columns:
                    df_filter["exchange"] = df_filter["exchange"].replace(exch_map)
                # Reorder columns for clarity
                cols = ["symbol", "name", "price", "change_pct", "exchange", "type"]
                df_filter = df_filter[[c for c in cols if c in df_filter.columns]]
                df_filter = df_filter.rename(columns={"change_pct": "% Change", "exchange": "Exchange"})
                st.dataframe(df_filter, use_container_width=True, hide_index=True)

                # Clickable symbols that load into Main Analyzer
                st.markdown("**Click a symbol to load it in the Main Analyzer:**")
                symbols = df_filter["symbol"].tolist()
                cols_per_row = 5
                for i in range(0, len(symbols), cols_per_row):
                    cols = st.columns(cols_per_row)
                    for j, sym in enumerate(symbols[i:i+cols_per_row]):
                        if cols[j].button(sym, key=f"pf_{sym}_{i}_{j}"):
                            st.session_state["load_ticker"] = sym
                            st.session_state["main_query"] = sym
                            st.session_state["current_ticker"] = sym
                            st.session_state["auto_analyze"] = True
                            st.rerun()
            else:
                st.info("No symbols found in that range. Try a wider range or different values.")

with tab_main:
    # Persist ticker across reruns and price filter clicks
    if "current_ticker" not in st.session_state:
        st.session_state["current_ticker"] = ""

    # Force update the search box when a ticker is loaded from Price Filter
    if "load_ticker" in st.session_state and st.session_state.get("load_ticker"):
        loaded = st.session_state["load_ticker"]
        st.session_state["current_ticker"] = loaded
        st.session_state["main_query"] = loaded  # force the widget value
        st.session_state["load_ticker"] = None
        st.session_state["auto_analyze"] = True

    # Use the widget key so Streamlit keeps the value
    if "main_query" not in st.session_state:
        st.session_state["main_query"] = st.session_state.get("current_ticker", "")

    query = st.text_input(
        "Search by company name, crypto, or ticker",
        placeholder="Apple, Tesla, Bitcoin, Ethereum, AAPL, BTC…",
        help="Type a name or symbol, then pick from the results. Or click a symbol from the Price Filter tab.",
        key="main_query"
    ).strip()

    if query and query != st.session_state.get("current_ticker"):
        st.session_state["current_ticker"] = query

    # Timeframe selection
    tf_col1, tf_col2 = st.columns(2)
    if "tf_select" not in st.session_state:
        st.session_state["tf_select"] = "1d (Daily)"
    timeframe = tf_col1.selectbox(
        "Chart timeframe",
        ["1d (Daily)", "1h (Hourly)", "15m", "5m", "1wk", "1mo", "5y Daily"],
        index=["1d (Daily)", "1h (Hourly)", "15m", "5m", "1wk", "1mo", "5y Daily"].index(st.session_state.get("tf_select", "1d (Daily)")),
        key="tf_select"
    )
    period_map = {
        "1d (Daily)": ("1y", "1d"),
        "1h (Hourly)": ("60d", "1h"),
        "15m": ("30d", "15m"),
        "5m": ("7d", "5m"),
        "1wk": ("5y", "1wk"),
        "1mo": ("10y", "1mo"),
        "5y Daily": ("5y", "1d")
    }
    period, interval = period_map[timeframe]

    selected_ticker = None

    if query:
        with st.spinner("Searching…"):
            quotes = search_tickers(query, max_results=12)

        if quotes:
            options = []
            ticker_map = {}
            for q in quotes:
                symbol = q.get("symbol", "")
                name = q.get("shortname") or q.get("longname") or symbol
                qtype = q.get("typeDisp") or q.get("quoteType", "")
                exch = q.get("exchDisp") or q.get("exchange", "")
                label = f"{symbol} — {name}"
                if qtype:
                    label += f" ({qtype})"
                if exch and exch not in ("CCC", "NMS"):
                    label += f" · {exch}"
                options.append(label)
                ticker_map[label] = symbol

            choice = st.selectbox(
                "Select the correct match",
                options=options,
                index=0,
                help="Crypto appears as BTC-USD, ETH-USD, etc.",
                key="main_select"
            )
            selected_ticker = ticker_map.get(choice)
            if selected_ticker:
                st.success(f"Selected: **{selected_ticker}**")
        else:
            st.warning("No matches found. Try a different name or ticker.")

    analyze = st.button("Analyze", type="primary", use_container_width=True, key="main_analyze")
    auto = st.session_state.pop("auto_analyze", False)

    ticker = selected_ticker or st.session_state.get("current_ticker")

    if (analyze or auto) and ticker:
        with st.spinner(f"Analyzing {ticker} on {timeframe}…"):
            df = fetch_data(ticker, period=period, interval=interval)
            if df is None or len(df) < 20:
                st.error(f"No usable data for {ticker} on this timeframe. Try another selection or longer period.")
            else:
                info = get_info(ticker)
                df = calculate_indicators(df)
                trend_data = classify_trend(df)
                model = pricing_and_vol_model(df, info)
                recs = generate_recommendations(trend_data, model)

                drop_analysis = analyze_drop_reasons(df, info, trend_data)
                support = analyze_support(df, trend_data)
                fundamentals = assess_fundamentals(info)
                alerts = generate_alerts(trend_data, drop_analysis, support, fundamentals)

                # Header
                name = info.get("name", ticker)
                st.subheader(f"{ticker} — {name}")
                sector = info.get("sector", "")
                industry = info.get("industry", "")
                if sector and sector != "N/A":
                    st.caption(f"{sector} • {industry} • {timeframe}")
                else:
                    st.caption(("Cryptocurrency" if "-USD" in ticker else "") + f" • {timeframe}")

                # Entry/exit levels from recommendations
                entry_long = {"Long": recs.get("entry_price_long")}
                exit_long = {"Long": recs.get("exit_price_long")}
                entry_short = {"Short": recs.get("entry_price_short")}
                exit_short = {"Short": recs.get("exit_price_short")}

                # Charts section with scenario tabs
                st.markdown("### Charts with Entry / Exit Levels")
                st.caption("Green = Entry • Red = Exit • Pink = GO LONG • Yellow = GO SHORT. Historical dots are based on price/SMA interaction.")

                # In-chart timeframe switcher
                chart_tf = st.selectbox(
                    "Change chart timeframe (updates charts)",
                    ["1d (Daily)", "1h (Hourly)", "15m", "5m", "1wk", "1mo", "5y Daily"],
                    index=["1d (Daily)", "1h (Hourly)", "15m", "5m", "1wk", "1mo", "5y Daily"].index(timeframe),
                    key="chart_tf_switch"
                )
                if chart_tf != timeframe:
                    st.session_state["tf_select"] = chart_tf
                    st.session_state["auto_analyze"] = True
                    st.rerun()

                chart_tab1, chart_tab2, chart_tab3, chart_tab4 = st.tabs([
                    "Uptrend Long", "Uptrend Short", "Downtrend Long", "Downtrend Short"
                ])

                with chart_tab1:
                    st.caption("Entry and exit for long positions in an uptrend")
                    st.plotly_chart(
                        create_candlestick_chart(df, ticker, "– Uptrend Long", entry_long, exit_long, is_long=True),
                        use_container_width=True
                    )
                    st.plotly_chart(
                        create_rsi_chart(df, ticker, "– Uptrend Long", is_long=True),
                        use_container_width=True
                    )

                with chart_tab2:
                    st.caption("Entry and exit for short positions in an uptrend")
                    st.plotly_chart(
                        create_candlestick_chart(df, ticker, "– Uptrend Short", entry_short, exit_short, is_long=False),
                        use_container_width=True
                    )
                    st.plotly_chart(
                        create_rsi_chart(df, ticker, "– Uptrend Short", is_long=False),
                        use_container_width=True
                    )

                with chart_tab3:
                    st.caption("Entry and exit for long positions in a downtrend")
                    st.plotly_chart(
                        create_candlestick_chart(df, ticker, "– Downtrend Long", entry_long, exit_long, is_long=True),
                        use_container_width=True
                    )
                    st.plotly_chart(
                        create_rsi_chart(df, ticker, "– Downtrend Long", is_long=True),
                        use_container_width=True
                    )

                with chart_tab4:
                    st.caption("Entry and exit for short positions in a downtrend")
                    st.plotly_chart(
                        create_candlestick_chart(df, ticker, "– Downtrend Short", entry_short, exit_short, is_long=False),
                        use_container_width=True
                    )
                    st.plotly_chart(
                        create_rsi_chart(df, ticker, "– Downtrend Short", is_long=False),
                        use_container_width=True
                    )

                # Opposite view button
                if st.button("Show Opposite Signals", key="opposite_btn"):
                    st.info("**Opposite View** — Inverted interpretation of the current signals")
                    opposite_action = "Prefer SHORT" if "LONG" in recs.get("action", "") else "Prefer LONG"
                    opposite_overall = recs.get("overall", "").replace("long", "short").replace("short", "long").replace("uptrend", "downtrend").replace("downtrend", "uptrend")
                    st.write(f"**Opposite Action:** {opposite_action}")
                    st.write(f"**Opposite Interpretation:** {opposite_overall}")
                    st.caption("This is a simple inversion for contrast. Always verify with the main analysis.")

                # Alerts first
                st.markdown("### Alerts")
                for alert in alerts:
                    if "ALERT" in alert:
                        st.error(alert)
                    elif "CONTEXT" in alert or "NOTE" in alert:
                        st.info(alert)
                    else:
                        st.write(alert)

                # Rest of the original analysis display continues below...
                # (Why it fell, support, fundamentals, overall recommendation, etc. remain)

                # Support & trend confirmation
                support_dot = "🟢 Holding support" if support["holding_support"] else "🔴 Not holding support"
                st.markdown(f"### {support_dot}")
                st.caption("Trend & Support Confirmation")
                st.markdown(f"**Rebound vs Retreat Bias:** {support.get('bias', 'N/A')}")
                st.write(f"**Distance to recent low:** {support.get('distance_to_low_pct', 0):.1f}% above ~${support.get('recent_low', 0):.2f}")
                for n in support["notes"]:
                    if "ALERT" in n:
                        st.error(n)
                    else:
                        st.write(f"• {n}")
                if support["holding_support"]:
                    st.success("Showing signs of holding support or stabilizing — still requires confirmation.")
                else:
                    st.warning("Not clearly holding major support yet.")

                # Fundamentals health
                fund_dot = "🟢 Solid fundamentals" if fundamentals["solid"] else "🔴 Mixed / weak fundamentals"
                st.markdown(f"### {fund_dot}")
                st.caption("Fundamentals Snapshot")
                if fundamentals["positives"]:
                    st.write("**Positives:**")
                    for p in fundamentals["positives"]:
                        st.write(f"- {p}")
                if fundamentals["concerns"]:
                    st.write("**Concerns:**")
                    for c in fundamentals["concerns"]:
                        st.write(f"- {c}")
                if fundamentals["solid"]:
                    st.success("Fundamentals look relatively solid. A sharp pullback with healthy business metrics can sometimes set up a rebound — but only after confirmation.")
                else:
                    st.info("Fundamentals are mixed or limited data available.")

                # Key metrics
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Price", f"${model['current_price']:.2f}")
                if model["annualized_vol_20d"] is not None:
                    col2.metric("20d Vol", f"{model['annualized_vol_20d']*100:.1f}%", model["vol_regime"])
                if model["expected_move_1m_pct"] is not None:
                    col3.metric("1-mo Expected Move", f"±{model['expected_move_1m_pct']:.1f}%")
                if model["distance_from_sma200_pct"] is not None:
                    col4.metric("vs 200 SMA", f"{model['distance_from_sma200_pct']:+.1f}%")

                # Clear overall recommendation
                st.markdown("---")
                st.markdown("### Overall Recommendation")
                if "Good potential long" in recs.get("overall", ""):
                    st.success(f"**{recs['overall']}**")
                elif "Good potential short" in recs.get("overall", ""):
                    st.error(f"**{recs['overall']}**")
                elif "Cautious" in recs.get("overall", "") or "Mixed" in recs.get("overall", ""):
                    st.warning(f"**{recs['overall']}**")
                else:
                    st.info(f"**{recs['overall']}**")

                st.markdown(f"**Suggested Action:** {recs.get('action', 'WAIT')}")

                # Specific price levels
                st.markdown("#### Suggested Price Levels")
                if recs.get("entry_price_long"):
                    st.write(f"**Long Entry Zone:** around ${recs['entry_price_long']:.2f} (near 20-day SMA)")
                if recs.get("exit_price_long"):
                    st.write(f"**Long Exit / Stop:** near ${recs['exit_price_long']:.2f} or if closes below 20-day SMA")
                if recs.get("entry_price_short"):
                    st.write(f"**Short Entry Zone:** around ${recs['entry_price_short']:.2f} (failed rally to 50-day SMA)")
                if recs.get("exit_price_short"):
                    st.write(f"**Short Cover / Stop:** near ${recs['exit_price_short']:.2f} or if closes above 20-day SMA")

                st.markdown(f"**Hold Duration if Long:** {recs['hold_style']} — {recs['duration']}")

                # Trend & shorting
                st.markdown("---")
                c1, c2 = st.columns(2)
                with c1:
                    if "uptrend" in trend_data["trend"]:
                        trend_dot = "🟢 Favorable uptrend"
                    elif "downtrend" in trend_data["trend"]:
                        trend_dot = "🔴 Unfavorable downtrend"
                    else:
                        trend_dot = "⚪ Mixed / sideways"
                    st.markdown(f"### {trend_dot}")
                    st.caption("Trend")
                    trend_label = trend_data["trend"].replace("_", " ").title()
                    if "up" in trend_data["trend"]:
                        st.success(f"**{trend_label}**")
                    elif "down" in trend_data["trend"]:
                        st.error(f"**{trend_label}**")
                    else:
                        st.warning(f"**{trend_label}**")
                    if trend_data["rsi"] is not None:
                        st.write(f"RSI: **{trend_data['rsi']:.1f}** ({trend_data['strength']})")
                    st.write(f"SMA 20/50/200: {trend_data['sma20']:.1f} / {trend_data['sma50']:.1f} / {trend_data['sma200']:.1f}")

                with c2:
                    if "Consider" in recs["short_advice"] or "Cautious" in recs["short_advice"]:
                        short_dot = "🔴 Higher short risk / caution"
                    else:
                        short_dot = "🟢 Not attractive to short"
                    st.markdown(f"### {short_dot}")
                    st.caption("Shorting")
                    advice = recs["short_advice"]
                    if "Consider" in advice:
                        st.error(f"**{advice}**")
                    elif "Cautious" in advice:
                        st.warning(f"**{advice}**")
                    else:
                        st.success(f"**{advice}**")

                    if recs["reasons_short"]:
                        st.write("**Supporting:**")
                        for r in recs["reasons_short"]:
                            st.write(f"- {r}")
                    if recs["reasons_no_short"]:
                        st.write("**Caution:**")
                        for r in recs["reasons_no_short"]:
                            st.write(f"- {r}")

                # Holding period
                if "Long-term" in recs["hold_style"]:
                    hold_dot = "🟢 Longer-term hold more suitable"
                elif "Short-term" in recs["hold_style"]:
                    hold_dot = "🔴 Shorter-term / higher risk"
                else:
                    hold_dot = "⚪ Medium-term"
                st.markdown("---")
                st.markdown(f"### {hold_dot}")
                st.caption("Holding Period")
                st.info(f"**{recs['hold_style']}** — {recs['duration']}")

                # Order flow
                if recs["order_flow_notes"]:
                    st.markdown("### Order-Flow Proxies")
                    for note in recs["order_flow_notes"]:
                        st.write(f"• {note}")

                # Entry / Exit (reframed as guidance, not signals)
                if "uptrend" in trend_data["trend"] and support["holding_support"]:
                    entry_dot = "🟢 Better conditions for long entry"
                elif "downtrend" in trend_data["trend"]:
                    entry_dot = "🔴 Better conditions for short / avoid long"
                else:
                    entry_dot = "⚪ Wait for clearer setup"
                st.markdown("---")
                st.markdown(f"### {entry_dot}")
                st.caption("Entry & Exit Guidance (Alerts Only — Not Buy Signals)")
                ee = recs["entry_exit"]

                tab1, tab2 = st.tabs(["Uptrend", "Downtrend"])
                with tab1:
                    st.markdown("**Potential Entry Conditions**")
                    st.write(ee["uptrend_entry"])
                    st.markdown("**Exit / Risk Management**")
                    st.write(ee["uptrend_exit"])
                with tab2:
                    st.markdown("**Potential Short Entry Conditions**")
                    st.write(ee["downtrend_entry"])
                    st.markdown("**Cover / Risk Management**")
                    st.write(ee["downtrend_exit"])

                # Sizing guidance
                if model.get("vol_regime") != "high":
                    size_dot = "🟢 Normal position sizing OK"
                else:
                    size_dot = "🔴 Reduce size (high volatility)"
                st.markdown("---")
                st.markdown(f"### {size_dot}")
                st.caption("Position Sizing Guidance")
                atr = trend_data.get("atr")
                if atr:
                    st.write(f"• Use clear risk limits. Example: risk 0.5–1% of capital per trade.")
                    st.write(f"• ATR ≈ ${atr:.2f}. A 1.5–2× ATR stop is roughly ${1.5*atr:.2f}–${2*atr:.2f} away.")
                    st.write("• Consider scaling in (e.g. 1/3 position) rather than all-in on a single signal.")
                    st.write("• Size smaller in high-volatility names.")
                else:
                    st.write("• Always use defined risk limits and avoid all-in positions based on one indicator.")

                # Extra info
                with st.expander("More details"):
                    if info.get("pe"):
                        pe_str = f"Trailing P/E: {info['pe']:.1f}"
                        if info.get("forward_pe"):
                            pe_str += f" (Forward: {info['forward_pe']:.1f})"
                        st.write(pe_str)
                    if info.get("beta"):
                        st.write(f"Beta: {info['beta']:.2f}")
                    if info.get("52w_high") and info.get("52w_low"):
                        st.write(f"52-week range: ${info['52w_low']:.2f} – ${info['52w_high']:.2f}")
                    if model["atr"] is not None:
                        st.write(f"14-day ATR: ${model['atr']:.2f}")
                    if info.get("earnings_surprise") is not None:
                        st.write(f"Most recent earnings surprise: {info['earnings_surprise']:+.1f}%")
                    if info.get("debt_to_equity"):
                        st.write(f"Debt-to-Equity: {info['debt_to_equity']:.1f}")

with tab_otc:
    st.subheader("Over the Counter (OTC) / Penny Stock Analyzer")
    st.warning(
        "**Extreme risk warning**: Most OTC penny stocks are speculative, often driven by hype rather than fundamentals. "
        "Sudden spikes frequently reverse sharply. This tool flags red flags — it is **not** a buy signal. "
        "Never risk more than you can afford to lose completely."
    )

    st.markdown("### Top Performing OTC / Penny Stocks")
    st.info(
        "Live top-20 lists change constantly. Check Yahoo Finance’s "
        "[Most Active Penny Stocks screener](https://finance.yahoo.com/research-hub/screener/most_active_penny_stocks) "
        "for current high-volume movers under $5. Enter any ticker below for detailed analysis."
    )

    # Example tickers (user can type any)
    example_otc = ["SNDL", "TLRY", "ACB", "CGC", "HEXO", "APHA", "OGI", "CRON", "VFF", "GRWG"]
    st.caption("Example liquid OTC/penny-style names (not a live ranking): " + ", ".join(example_otc))

    otc_ticker = st.text_input(
        "Enter OTC, penny stock, or crypto ticker",
        placeholder="e.g. SNDL, PLUG, BTC-USD, DOGE-USD",
        key="otc_input"
    ).strip().upper()

    otc_tf = st.selectbox(
        "Chart timeframe",
        ["1y Daily", "5m", "10m"],
        index=0,
        key="otc_tf"
    )
    tf_map = {
        "1y Daily": ("1y", "1d"),
        "5m": ("5d", "5m"),
        "10m": ("5d", "10m") if False else ("7d", "5m")  # yfinance max for 10m is limited; use 5m as close proxy
    }
    period, interval = tf_map.get(otc_tf, ("1y", "1d"))
    if otc_tf == "10m":
        interval = "5m"  # closest reliable interval
        st.caption("Note: 10-minute data uses 5-minute bars (Yahoo limit).")

    if st.button("Analyze OTC / Crypto Ticker", type="primary", key="otc_btn") and otc_ticker:
        with st.spinner(f"Analyzing {otc_ticker} on {otc_tf}…"):
            df_otc = fetch_data(otc_ticker, period=period, interval=interval)
            info_otc = get_info(otc_ticker)
            if df_otc is not None and not df_otc.empty:
                df_otc = calculate_indicators(df_otc)
            otc_flags = analyze_otc_penny(otc_ticker, df_otc, info_otc)

        st.subheader(f"{otc_ticker} — {info_otc.get('name', otc_ticker)}")
        risk = otc_flags["overall_risk"].upper()
        if risk == "EXTREME":
            st.error(f"**Overall Risk: {risk}** — Multiple classic speculative red flags detected.")
        elif risk == "HIGH":
            st.error(f"**Overall Risk: {risk}**")
        else:
            st.warning(f"**Overall Risk: {risk}**")

        # Charts (1y daily or short-term)
        if df_otc is not None and not df_otc.empty and len(df_otc) > 5:
            st.markdown("### Charts (with volume)")
            st.plotly_chart(
                create_candlestick_chart(df_otc, otc_ticker, f"– {otc_tf}", is_long=False, show_sma_dots=False),
                use_container_width=True
            )
            st.plotly_chart(
                create_rsi_chart(df_otc, otc_ticker, f"– {otc_tf}", is_long=False),
                use_container_width=True
            )
        else:
            st.info("Not enough price history to draw charts for this ticker/timeframe.")

        # New sections
        st.markdown("#### Spike vs History")
        if otc_flags["spike_vs_history"]:
            for item in otc_flags["spike_vs_history"]:
                st.error(f"🔴 {item}")
        else:
            st.write("No extreme spike relative to recent history detected.")

        st.markdown("#### Was Dead Before Spike?")
        if otc_flags["was_dead_before"]:
            for item in otc_flags["was_dead_before"]:
                st.error(f"🔴 {item}")
        else:
            st.write("No clear “dead then spiked” pattern in the data.")

        st.markdown("#### Unusual Buy Size / Pattern (10k–20k+ shares)")
        if otc_flags["unusual_buy_pattern"]:
            for item in otc_flags["unusual_buy_pattern"]:
                st.warning(f"⚠️ {item}")
        else:
            st.write("No clear large-lot pattern detected in available bars.")

        st.markdown("#### Outsize Interest in Small Market Cap")
        if otc_flags["outsize_interest_small_cap"]:
            for item in otc_flags["outsize_interest_small_cap"]:
                st.error(f"🔴 {item}")
        else:
            st.write("No clear outsize interest relative to market cap.")

        # Existing sections
        st.markdown("#### Sudden Volume & Price Explosions")
        if otc_flags["volume_price_explosion"]:
            for item in otc_flags["volume_price_explosion"]:
                st.error(f"🔴 {item}")
        else:
            st.success("🟢 No extreme recent volume/price explosion detected.")

        st.markdown("#### Illiquid Shares / Tiny Float & Low Liquidity")
        if otc_flags["tiny_float_liquidity"]:
            for item in otc_flags["tiny_float_liquidity"]:
                st.error(f"🔴 {item}")
        else:
            st.info("No strong illiquidity signals in available data (float and volume appear more normal).")

        st.markdown("#### Sharp Reversals ('First Red Day')")
        if otc_flags["sharp_reversal"]:
            for item in otc_flags["sharp_reversal"]:
                st.error(f"🔴 {item}")
        else:
            st.write("No clear first-red-day pattern in recent data.")

        st.markdown("#### Promotion and Hype Red Flags")
        st.markdown("""
        - **Coordinated social media or chat pushes**: Sudden buzz across X, Reddit, Telegram, Discord for a rarely heard ticker.
        - **Urgency and “insider” claims**: Pressure to buy before you miss out, “guaranteed” returns, secret catalysts with no proof.
        - **Paid or undisclosed promoters**: Hypers who do not disclose if paid or already holding shares.
        """)
        for item in otc_flags["hype_promotion"]:
            st.warning(f"⚠️ {item}")

        st.markdown("#### Company and Filing Red Flags")
        st.markdown("""
        - **No verifiable catalyst**: Price running without a real press release, contract, product milestone, or regulatory update.
        - **Weak or missing financials**: Little real revenue, cash burn, reverse-merger histories, or missing filings.
        - **Frequent identity shifts**: Repeatedly changing names, tickers, or business lines.
        """)
        for item in otc_flags["company_filing"]:
            st.error(f"🔴 {item}")

        for note in otc_flags["notes"]:
            st.caption(note)

        if df_otc is not None and not df_otc.empty:
            st.markdown("#### Quick Metrics")
            col1, col2, col3 = st.columns(3)
            col1.metric("Price", f"${df_otc['Close'].iloc[-1]:.4f}")
            if info_otc.get("average_volume"):
                col2.metric("Avg Volume", f"{info_otc['average_volume']:,.0f}")
            if info_otc.get("float_shares"):
                col3.metric("Float Shares", f"{info_otc['float_shares']/1e6:.1f}M")
            if info_otc.get("market_cap"):
                st.metric("Market Cap", f"${info_otc['market_cap']/1e6:.1f}M")

    # ── Separate Screener Section ──
    st.markdown("---")
    st.subheader("OTC / Penny / Crypto Spike & Low-Float Screener")
    st.caption("Screens a curated list for unexplained price/volume spikes vs history, low float, and unusual 10k–20k+ share buy patterns. Charts show small orange dots on spikes.")

    # Timeframe selector always visible at the top of the screener
    screener_tf = st.selectbox(
        "Chart timeframe (changes the charts below)",
        ["1y Daily", "5m", "10m"],
        index=0,
        key="screener_tf"
    )
    tf_map_s = {"1y Daily": ("1y", "1d"), "5m": ("5d", "5m"), "10m": ("7d", "5m")}
    period_s, interval_s = tf_map_s.get(screener_tf, ("1y", "1d"))
    if screener_tf == "10m":
        st.caption("10-minute view uses 5-minute bars (Yahoo limit).")

    if st.button("Run Spike / Low-Float Screener", type="primary", key="otc_screener_btn") or st.session_state.get("screener_ran"):
        st.session_state["screener_ran"] = True
        screener_tickers = [
            "SNDL", "TLRY", "PLUG", "FCEL", "NIO", "SOFI", "HOOD", "MARA", "RIOT",
            "F", "AMC", "GME", "BB", "NOK", "AAL", "CCL", "BTC-USD", "ETH-USD", "DOGE-USD", "SOL-USD"
        ]

        with st.spinner(f"Scanning for spikes and low-float patterns on {screener_tf}…"):
            hits = []
            for t in screener_tickers:
                try:
                    df_s = fetch_data(t, period=period_s, interval=interval_s)
                    info_s = get_info(t)
                    if df_s is None or len(df_s) < 20:
                        continue
                    df_s = calculate_indicators(df_s)
                    flags = analyze_otc_penny(t, df_s, info_s)
                    if flags["spike_vs_history"] or flags["unusual_buy_pattern"] or flags["tiny_float_liquidity"]:
                        hits.append((t, df_s, info_s, flags))
                except Exception:
                    continue

        if hits:
            st.success(f"Found {len(hits)} symbols with notable spikes or low-float / unusual-buy signals ({screener_tf}).")
            for t, df_s, info_s, flags in hits:
                with st.expander(f"{t} — {info_s.get('name', t)}"):
                    # Pump-and-dump detection
                    is_potential_pnd = False
                    pnd_reasons = []
                    if flags.get("spike_vs_history") and flags.get("was_dead_before"):
                        is_potential_pnd = True
                        pnd_reasons.append("Was quiet then spiked hard vs history")
                    if flags.get("unusual_buy_pattern") and flags.get("tiny_float_liquidity"):
                        is_potential_pnd = True
                        pnd_reasons.append("Unusual large buys + low float")
                    if flags.get("volume_price_explosion") and flags.get("sharp_reversal"):
                        is_potential_pnd = True
                        pnd_reasons.append("Volume/price explosion followed by reversal")

                    if is_potential_pnd:
                        st.error("🚨 **POTENTIAL PUMP & DUMP ALERT** 🚨")
                        for r in pnd_reasons:
                            st.warning(f"⚠️ {r}")
                        st.caption("Check marks on the chart mark areas of unusual share purchasing.")
                    else:
                        st.write(f"**Risk:** {flags['overall_risk'].upper()}")

                    if flags["spike_vs_history"]:
                        for item in flags["spike_vs_history"]:
                            st.error(item)
                    if flags["unusual_buy_pattern"]:
                        for item in flags["unusual_buy_pattern"]:
                            st.warning(item)
                    if flags["tiny_float_liquidity"]:
                        for item in flags["tiny_float_liquidity"]:
                            st.error(item)
                    if flags["was_dead_before"]:
                        for item in flags["was_dead_before"]:
                            st.info(item)

                    # Candlestick + volume with buy/accumulation dots
                    fig = create_candlestick_chart(df_s, t, f"– {screener_tf}", is_long=False, show_sma_dots=False)
                    if len(df_s) > 10:
                        # Detect accumulation / buy bars (volume well above average)
                        vol_ma = df_s["Volume"].rolling(20).mean()
                        buy_mask = df_s["Volume"] > vol_ma * 2.5
                        buy_df = df_s[buy_mask].dropna(subset=["Close", "Volume"])

                        if not buy_df.empty:
                            # Dots on candlestick (price)
                            fig.add_trace(go.Scatter(
                                x=buy_df.index, y=buy_df["Close"],
                                mode="markers",
                                marker=dict(color="limegreen", size=8, symbol="circle", line=dict(width=1, color="black")),
                                name="Buy / Accumulation (price)",
                                showlegend=True
                            ), row=1, col=1)
                            # Dots on volume
                            fig.add_trace(go.Scatter(
                                x=buy_df.index, y=buy_df["Volume"],
                                mode="markers",
                                marker=dict(color="limegreen", size=7, symbol="circle", line=dict(width=1, color="black")),
                                name="Buy / Accumulation (volume)",
                                showlegend=True
                            ), row=2, col=1)

                        # Keep small orange spike dots as well
                        vol_thresh = df_s["Volume"].quantile(0.95)
                        spike_mask = df_s["Volume"] > vol_thresh
                        spike_df = df_s[spike_mask]
                        if not spike_df.empty:
                            fig.add_trace(go.Scatter(
                                x=spike_df.index, y=spike_df["Close"],
                                mode="markers",
                                marker=dict(color="orange", size=5, symbol="circle"),
                                name="Spike dots (price)",
                                showlegend=True
                            ), row=1, col=1)
                    st.plotly_chart(fig, use_container_width=True)

                    # RSI with buy/accumulation dots
                    rsi_fig = create_rsi_chart(df_s, t, f"– {screener_tf}", is_long=False, show_dots=False)
                    if len(df_s) > 10 and "rsi" in df_s.columns:
                        vol_ma = df_s["Volume"].rolling(20).mean()
                        buy_mask = df_s["Volume"] > vol_ma * 2.5
                        buy_rsi = df_s.loc[buy_mask, "rsi"].dropna()
                        if not buy_rsi.empty:
                            rsi_fig.add_trace(go.Scatter(
                                x=buy_rsi.index, y=buy_rsi,
                                mode="markers",
                                marker=dict(color="limegreen", size=8, symbol="circle", line=dict(width=1, color="black")),
                                name="Buy / Accumulation",
                                showlegend=True
                            ))
                        # Small orange spike dots on RSI too
                        vol_thresh = df_s["Volume"].quantile(0.95)
                        spike_rsi = df_s.loc[df_s["Volume"] > vol_thresh, "rsi"].dropna()
                        if not spike_rsi.empty:
                            rsi_fig.add_trace(go.Scatter(
                                x=spike_rsi.index, y=spike_rsi,
                                mode="markers",
                                marker=dict(color="orange", size=5, symbol="circle"),
                                name="Spike dots",
                                showlegend=True
                            ))
                    st.plotly_chart(rsi_fig, use_container_width=True)
        else:
            st.info("No strong spike or low-float patterns found in the current curated list.")

with tab_pnd:
    st.subheader("Pump & Dump Detector")
    st.caption("Volatility and volume-based impulse scanner. Detects early and confirmed signs of high-impact moves (pumps and dumps).")

    st.markdown("""
    ### Why it is useful
    This is not a mashup of random indicators, but a thoughtfully engineered system where each filter strengthens the signal validity.  
    It allows you to spot explosive moves before they fully unfold, making it ideal for:
    - Intraday scalping
    - Altcoin and stock watchlists
    - Flash crash detection
    - Early reversal or breakout trades

    ### How to Use
    1. Add the indicator to any stock or crypto chart (search or enter a ticker below).
    2. Choose your timeframe (5-minute is especially useful for short-term impulses).
    3. Enable alerts for: **Early Pump**, **Confirmed Pump**, **Early Dump**, **Confirmed Dump**.
    4. React to confirmed signals using your preferred strategy — Breakout, Fade, or Continuation.
    5. Use in combination with key levels, orderbook data, or trend filters for best results.

    **Example Use Case**  
    On a 5-minute chart of a low-cap altcoin or stock, the indicator may issue an early signal when:
    1. Price increases by more than 2.5%.
    2. Volume is 2× the average.
    3. Bar range is significantly larger than the recent average.
    4. NATR is above its smoothed average × 1.2.

    **Components used**
    - **Price Change (%)** — current close vs previous close (main trigger for confirmed moves).
    - **Volume Spike** — current volume vs moving average (default 1.8×).
    - **Volatility Spike (High–Low)** — bar range expansion.
    - **NATR** — Normalized ATR = (ATR / Close) × 100.
    - **Min Volume Filter** — ignores low-liquidity names to reduce noise.
    """)

    # Search bar for stock and crypto
    pnd_query = st.text_input(
        "Search by company name, crypto, or ticker",
        placeholder="Apple, Bitcoin, AAPL, BTC-USD, SNDL…",
        key="pnd_query"
    ).strip()

    selected_pnd = None
    if pnd_query:
        with st.spinner("Searching…"):
            quotes = search_tickers(pnd_query, max_results=8)
        if quotes:
            options = []
            ticker_map = {}
            for q in quotes:
                symbol = q.get("symbol", "")
                name = q.get("shortname") or q.get("longname") or symbol
                label = f"{symbol} — {name}"
                options.append(label)
                ticker_map[label] = symbol
            choice = st.selectbox("Select match", options=options, index=0, key="pnd_select")
            selected_pnd = ticker_map.get(choice)
            if selected_pnd:
                st.success(f"Selected: **{selected_pnd}**")
        else:
            selected_pnd = pnd_query.upper()
            st.info(f"Using ticker: **{selected_pnd}**")

    pnd_ticker = selected_pnd or pnd_query.upper()

    col_tf, col_mult, col_minvol = st.columns(3)
    pnd_tf = col_tf.selectbox(
        "Timeframe",
        ["1y Daily", "5m", "10m"],
        index=0,
        key="pnd_tf"
    )
    vol_multiplier = col_mult.number_input(
        "Volume Spike Multiplier",
        min_value=1.2, max_value=5.0, value=1.8, step=0.1,
        key="pnd_vol_mult"
    )
    min_volume = col_minvol.number_input(
        "Min Volume Filter",
        min_value=0, value=50000, step=10000,
        key="pnd_min_vol"
    )

    tf_map_pnd = {"1y Daily": ("1y", "1d"), "5m": ("5d", "5m"), "10m": ("7d", "5m")}
    period_p, interval_p = tf_map_pnd.get(pnd_tf, ("1y", "1d"))
    if pnd_tf == "10m":
        st.caption("10-minute view uses 5-minute bars.")

    if st.button("Scan for Impulses", type="primary", key="pnd_scan") and pnd_ticker:
        with st.spinner(f"Scanning {pnd_ticker} on {pnd_tf}…"):
            df_p = fetch_data(pnd_ticker, period=period_p, interval=interval_p)
            info_p = get_info(pnd_ticker)
            if df_p is None or len(df_p) < 20:
                st.error("Not enough data for this ticker/timeframe.")
            else:
                df_p = calculate_indicators(df_p)
                flags = analyze_otc_penny(pnd_ticker, df_p, info_p)

                last = df_p.iloc[-1]
                prev = df_p.iloc[-2] if len(df_p) > 1 else last
                vol_ma = df_p["Volume"].rolling(20).mean().iloc[-1]
                rel_vol = last["Volume"] / vol_ma if vol_ma and vol_ma > 0 else 1
                price_change_pct = (last["Close"] / prev["Close"] - 1) * 100 if prev["Close"] else 0
                bar_range = last["High"] - last["Low"]
                avg_range = (df_p["High"] - df_p["Low"]).rolling(20).mean().iloc[-1]
                range_spike = bar_range / avg_range if avg_range and avg_range > 0 else 1
                natr = last.get("natr", 0) or 0
                hist_vol = last.get("hist_vol_20", 0) or 0

                # Min volume filter
                passes_min_vol = last["Volume"] >= min_volume

                # Component flags
                volume_spike = rel_vol >= vol_multiplier
                volatility_spike = range_spike >= 1.5
                confirmed_pump = price_change_pct > 2.5 and volume_spike
                confirmed_dump = price_change_pct < -2.5 and volume_spike

                impulse_score = 0
                if volume_spike:
                    impulse_score += 2
                if abs(price_change_pct) > 3:
                    impulse_score += 2
                if volatility_spike:
                    impulse_score += 1
                if natr > 3:
                    impulse_score += 1
                if flags.get("was_dead_before"):
                    impulse_score += 1

                st.subheader(f"{pnd_ticker} — Impulse Scan")
                if not passes_min_vol:
                    st.warning(f"Volume ({last['Volume']:,.0f}) is below the Min Volume Filter ({min_volume:,.0f}). Signal filtered as low-liquidity noise.")
                elif impulse_score >= 5 or confirmed_pump or confirmed_dump:
                    if confirmed_pump:
                        st.error("🚨 **CONFIRMED PUMP DETECTED** 🚨")
                    elif confirmed_dump:
                        st.error("🚨 **CONFIRMED DUMP DETECTED** 🚨")
                    else:
                        st.error("🚨 **HIGH-IMPACT IMPULSE DETECTED** 🚨")
                    st.warning("Possible pump or dump in progress. Extreme caution.")
                elif impulse_score >= 3:
                    st.warning("⚠️ **Early / Developing Impulse**")
                    st.info("Volume or volatility rising. Watch for confirmation.")
                else:
                    st.success("No strong impulse detected right now.")

                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Price Change", f"{price_change_pct:+.2f}%")
                col2.metric("Volume Spike", f"{rel_vol:.1f}×", help=f"vs {vol_multiplier}× threshold")
                col3.metric("Range Spike", f"{range_spike:.1f}×")
                col4.metric("NATR", f"{natr:.2f}%")

                # Charts with pump (green) and dump (red) highlighting + volume early spikes
                fig = create_candlestick_chart(df_p, pnd_ticker, f"– {pnd_tf}", is_long=False, show_sma_dots=False)

                # Detect early and confirmed pump/dump bars
                price_chg = df_p["Close"].pct_change() * 100
                vol_ma_series = df_p["Volume"].rolling(20).mean()
                rel_vol_series = df_p["Volume"] / vol_ma_series.replace(0, np.nan)
                range_series = df_p["High"] - df_p["Low"]
                avg_range_series = range_series.rolling(20).mean()
                range_spike_series = range_series / avg_range_series.replace(0, np.nan)

                # Early pump: rising price + rising volume (before full confirmation)
                early_pump_mask = (price_chg > 1.0) & (rel_vol_series > 1.3) & (price_chg < 2.5)
                # Confirmed pump
                confirmed_pump_mask = (price_chg > 2.5) & (rel_vol_series >= vol_multiplier)
                # Early dump
                early_dump_mask = (price_chg < -1.0) & (rel_vol_series > 1.3) & (price_chg > -2.5)
                # Confirmed dump
                confirmed_dump_mask = (price_chg < -2.5) & (rel_vol_series >= vol_multiplier)

                # Early volume spikes (volume rising before big price move)
                early_vol_spike_mask = (rel_vol_series > 1.5) & (abs(price_chg) < 1.5)

                # Highlight on candlesticks
                if early_pump_mask.any():
                    fig.add_trace(go.Scatter(
                        x=df_p[early_pump_mask].index, y=df_p[early_pump_mask]["Close"],
                        mode="markers",
                        marker=dict(color="lightgreen", size=7, symbol="circle"),
                        name="Early Pump",
                        showlegend=True
                    ), row=1, col=1)
                if confirmed_pump_mask.any():
                    fig.add_trace(go.Scatter(
                        x=df_p[confirmed_pump_mask].index, y=df_p[confirmed_pump_mask]["Close"],
                        mode="markers",
                        marker=dict(color="limegreen", size=10, symbol="circle", line=dict(width=1, color="black")),
                        name="Confirmed Pump",
                        showlegend=True
                    ), row=1, col=1)
                if early_dump_mask.any():
                    fig.add_trace(go.Scatter(
                        x=df_p[early_dump_mask].index, y=df_p[early_dump_mask]["Close"],
                        mode="markers",
                        marker=dict(color="lightcoral", size=7, symbol="circle"),
                        name="Early Dump",
                        showlegend=True
                    ), row=1, col=1)
                if confirmed_dump_mask.any():
                    fig.add_trace(go.Scatter(
                        x=df_p[confirmed_dump_mask].index, y=df_p[confirmed_dump_mask]["Close"],
                        mode="markers",
                        marker=dict(color="red", size=10, symbol="circle", line=dict(width=1, color="black")),
                        name="Confirmed Dump",
                        showlegend=True
                    ), row=1, col=1)

                # Early detection spikes on volume chart
                if early_vol_spike_mask.any():
                    fig.add_trace(go.Scatter(
                        x=df_p[early_vol_spike_mask].index, y=df_p[early_vol_spike_mask]["Volume"],
                        mode="markers",
                        marker=dict(color="orange", size=8, symbol="triangle-up"),
                        name="Early Volume Spike",
                        showlegend=True
                    ), row=2, col=1)

                st.plotly_chart(fig, use_container_width=True)

                # Strategy-specific charts (same signals)
                st.markdown("### Strategy Charts (same signals)")
                strategy_options = [
                    "Going Long / Long-only Investing",
                    "Long-term Investing / Buy-and-Hold",
                    "Cash Trading / Non-margin",
                    "Short Selling (betting prices will drop)"
                ]
                selected_strategies = st.multiselect(
                    "Select strategy charts to display",
                    options=strategy_options,
                    default=strategy_options[:2],
                    key="pnd_strategies"
                )

                for strategy in selected_strategies:
                    st.markdown(f"#### {strategy}")
                    strat_fig = create_candlestick_chart(
                        df_p, pnd_ticker, f"– {strategy}", is_long=False, show_sma_dots=False
                    )
                    # Re-apply the same pump/dump signals
                    if early_pump_mask.any():
                        strat_fig.add_trace(go.Scatter(
                            x=df_p[early_pump_mask].index, y=df_p[early_pump_mask]["Close"],
                            mode="markers",
                            marker=dict(color="lightgreen", size=7, symbol="circle"),
                            name="Early Pump", showlegend=True
                        ), row=1, col=1)
                    if confirmed_pump_mask.any():
                        strat_fig.add_trace(go.Scatter(
                            x=df_p[confirmed_pump_mask].index, y=df_p[confirmed_pump_mask]["Close"],
                            mode="markers",
                            marker=dict(color="limegreen", size=10, symbol="circle", line=dict(width=1, color="black")),
                            name="Confirmed Pump", showlegend=True
                        ), row=1, col=1)
                    if early_dump_mask.any():
                        strat_fig.add_trace(go.Scatter(
                            x=df_p[early_dump_mask].index, y=df_p[early_dump_mask]["Close"],
                            mode="markers",
                            marker=dict(color="lightcoral", size=7, symbol="circle"),
                            name="Early Dump", showlegend=True
                        ), row=1, col=1)
                    if confirmed_dump_mask.any():
                        strat_fig.add_trace(go.Scatter(
                            x=df_p[confirmed_dump_mask].index, y=df_p[confirmed_dump_mask]["Close"],
                            mode="markers",
                            marker=dict(color="red", size=10, symbol="circle", line=dict(width=1, color="black")),
                            name="Confirmed Dump", showlegend=True
                        ), row=1, col=1)
                    if early_vol_spike_mask.any():
                        strat_fig.add_trace(go.Scatter(
                            x=df_p[early_vol_spike_mask].index, y=df_p[early_vol_spike_mask]["Volume"],
                            mode="markers",
                            marker=dict(color="orange", size=8, symbol="triangle-up"),
                            name="Early Volume Spike", showlegend=True
                        ), row=2, col=1)
                    st.plotly_chart(strat_fig, use_container_width=True)
                    st.caption(f"Same early/confirmed pump (green) and dump (red) signals applied to the {strategy} view.")

                # Slow accumulation detection
                lookback = min(20, len(df_p))
                recent_vol = df_p["Volume"].tail(lookback)
                above_avg = recent_vol > vol_ma_series.tail(lookback) * 1.2
                accumulation_bars = above_avg.sum()
                accumulated_shares = recent_vol[above_avg].sum() if above_avg.any() else 0

                if accumulation_bars >= 5 and accumulated_shares > 0:
                    st.warning(f"📊 **Slow Accumulation Detected**")
                    st.info(
                        f"Approximately **{accumulated_shares:,.0f} shares** accumulated over the last {lookback} bars "
                        f"({accumulation_bars} bars with elevated volume)."
                    )

                # RSI chart (clean, no extra dots)
                rsi_fig = create_rsi_chart(df_p, pnd_ticker, f"– {pnd_tf}", is_long=False, show_dots=False)
                st.plotly_chart(rsi_fig, use_container_width=True)

                if flags["spike_vs_history"] or flags["volume_price_explosion"]:
                    st.markdown("#### Supporting signals")
                    for item in flags.get("spike_vs_history", []) + flags.get("volume_price_explosion", []):
                        st.error(item)

st.markdown("---")
st.caption(
    "Educational tool only — not financial advice. Provides alerts and context, not buy/sell recommendations. "
    "Models use historical price, volume, and available fundamentals. "
    "Past performance does not guarantee future results. Always manage risk and do your own research. "
    "OTC/penny stocks carry extreme risk of total loss."
)
st.caption(f"Data via Yahoo Finance • Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}")

