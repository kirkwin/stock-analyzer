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

def fetch_data(ticker: str, period: str = "2y"):
    try:
        stock = yf.Ticker(ticker.upper())
        df = stock.history(period=period, auto_adjust=True)
        return df if not df.empty else None
    except Exception:
        return None


def get_info(ticker: str):
    try:
        info = yf.Ticker(ticker.upper()).info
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
        }
    except Exception:
        return {"name": ticker}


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


def generate_recommendations(trend_data: dict, model: dict) -> dict:
    trend = trend_data["trend"]
    rsi = trend_data["rsi"]
    atr = trend_data["atr"]
    vol = model["annualized_vol_20d"]
    rel_vol = trend_data["rel_volume"]
    mfi = trend_data["mfi"]
    obv_bullish = trend_data["obv_above_sma"]
    dist_sma200 = model["distance_from_sma200_pct"]

    short_signals = 0
    reasons_short = []
    reasons_no_short = []

    if "downtrend" in trend:
        short_signals += 2
        reasons_short.append("Price is in a downtrend")
    if rsi is not None and rsi > 65:
        short_signals += 1
        reasons_short.append("RSI is elevated (potential overbought)")
    if dist_sma200 is not None and dist_sma200 > 15:
        short_signals += 1
        reasons_short.append("Price is extended well above the 200-day SMA")
    if vol is not None and vol > 0.35:
        short_signals += 1
        reasons_short.append("Elevated volatility increases downside risk")
    if mfi is not None and mfi > 70:
        short_signals += 1
        reasons_short.append("Money Flow Index is high (possible distribution)")

    if "uptrend" in trend:
        reasons_no_short.append("Strong uptrend present — shorting is higher risk")
    if rsi is not None and rsi < 40:
        reasons_no_short.append("RSI is low — stock may be oversold")
    if dist_sma200 is not None and dist_sma200 < -10:
        reasons_no_short.append("Price is already well below the 200-day SMA")

    if short_signals >= 3 and "uptrend" not in trend:
        short_advice = "Consider short (or avoid long)"
    elif short_signals >= 2 and "uptrend" not in trend:
        short_advice = "Cautious short candidate"
    else:
        short_advice = "Not an attractive short"

    if "strong_uptrend" in trend or "strong_downtrend" in trend:
        hold_style = "Long-term oriented"
        duration = "Weeks to months"
    elif vol is not None and vol > 0.30:
        hold_style = "Short-term / tactical"
        duration = "Days to a few weeks"
    else:
        hold_style = "Medium-term"
        duration = "2–6 weeks"

    entry_exit = {}
    if "uptrend" in trend:
        entry_exit["uptrend_entry"] = (
            f"Prefer pullbacks toward the 20-day SMA (~{trend_data['sma20']:.2f}) "
            f"or 50-day SMA (~{trend_data['sma50']:.2f}) with rising volume. "
            f"RSI ideally 40–60 on the dip."
        )
        entry_exit["uptrend_exit"] = (
            f"Trail stops using ~1.5–2× ATR below recent swing lows "
            f"(ATR ≈ {atr:.2f}). Take partial profits if RSI > 75 or price closes below 20-day SMA."
        )
    else:
        entry_exit["uptrend_entry"] = "No clear uptrend — wait for price to reclaim the 50-day SMA with positive MACD."
        entry_exit["uptrend_exit"] = "N/A"

    if "downtrend" in trend:
        entry_exit["downtrend_entry"] = (
            f"Look for failed rallies toward the 20-day SMA (~{trend_data['sma20']:.2f}) "
            f"or 50-day SMA. Prefer entries when RSI > 55 and volume is light on the bounce."
        )
        entry_exit["downtrend_exit"] = (
            f"Cover if price closes above the 20-day SMA or RSI drops below 30. "
            f"Use ~1.5–2× ATR above recent swing highs as a stop."
        )
    else:
        entry_exit["downtrend_entry"] = "No clear downtrend — avoid shorting until price breaks below the 50-day SMA."
        entry_exit["downtrend_exit"] = "N/A"

    order_flow_note = []
    if rel_vol is not None and rel_vol > 1.5:
        order_flow_note.append(f"Volume is elevated ({rel_vol:.1f}× average)")
    if obv_bullish is True:
        order_flow_note.append("OBV above its average → accumulation bias")
    elif obv_bullish is False:
        order_flow_note.append("OBV below its average → distribution bias")
    if mfi is not None:
        if mfi > 70:
            order_flow_note.append(f"MFI high ({mfi:.0f}) — possible overbought flow")
        elif mfi < 30:
            order_flow_note.append(f"MFI low ({mfi:.0f}) — possible oversold flow")

    return {
        "short_advice": short_advice,
        "reasons_short": reasons_short,
        "reasons_no_short": reasons_no_short,
        "hold_style": hold_style,
        "duration": duration,
        "entry_exit": entry_exit,
        "order_flow_notes": order_flow_note,
    }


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
st.caption("Search by company name or ticker • Volatility • Trends • Entry/Exit • Shorting guidance")

query = st.text_input(
    "Search by company name, crypto, or ticker",
    placeholder="Apple, Tesla, Bitcoin, Ethereum, AAPL, BTC…",
    help="Type a name or symbol, then pick from the results",
).strip()

selected_ticker = None

if query:
    with st.spinner("Searching…"):
        quotes = search_tickers(query, max_results=12)

    if quotes:
        # Build nice labels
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
        )
        selected_ticker = ticker_map.get(choice)
        if selected_ticker:
            st.success(f"Selected: **{selected_ticker}**")
    else:
        st.warning("No matches found. Try a different name or ticker.")

analyze = st.button("Analyze", type="primary", use_container_width=True)

ticker = selected_ticker

if analyze and ticker:
    with st.spinner(f"Analyzing {ticker}…"):
        df = fetch_data(ticker)
        if df is None or len(df) < 30:
            st.error(f"No usable data for {ticker}. Try another selection.")
        else:
            info = get_info(ticker)
            df = calculate_indicators(df)
            trend_data = classify_trend(df)
            model = pricing_and_vol_model(df, info)
            recs = generate_recommendations(trend_data, model)

            # Header
            name = info.get("name", ticker)
            st.subheader(f"{ticker} — {name}")
            sector = info.get("sector", "")
            industry = info.get("industry", "")
            if sector and sector != "N/A":
                st.caption(f"{sector} • {industry}")
            else:
                st.caption("Cryptocurrency" if "-USD" in ticker else "")

            # Key metrics
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Price", f"${model['current_price']:.2f}")
            if model["annualized_vol_20d"] is not None:
                col2.metric("20d Vol", f"{model['annualized_vol_20d']*100:.1f}%", model["vol_regime"])
            if model["expected_move_1m_pct"] is not None:
                col3.metric("1-mo Expected Move", f"±{model['expected_move_1m_pct']:.1f}%")
            if model["distance_from_sma200_pct"] is not None:
                col4.metric("vs 200 SMA", f"{model['distance_from_sma200_pct']:+.1f}%")

            # Trend & shorting
            st.markdown("---")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("### Trend")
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
                st.markdown("### Shorting")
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
            st.markdown("---")
            st.markdown("### Holding Period")
            st.info(f"**{recs['hold_style']}** — {recs['duration']}")

            # Order flow
            if recs["order_flow_notes"]:
                st.markdown("### Order-Flow Proxies")
                for note in recs["order_flow_notes"]:
                    st.write(f"• {note}")

            # Entry / Exit
            st.markdown("---")
            st.markdown("### Entry & Exit Guidance")
            ee = recs["entry_exit"]

            tab1, tab2 = st.tabs(["Uptrend", "Downtrend"])
            with tab1:
                st.markdown("**Entry**")
                st.write(ee["uptrend_entry"])
                st.markdown("**Exit**")
                st.write(ee["uptrend_exit"])
            with tab2:
                st.markdown("**Entry (short)**")
                st.write(ee["downtrend_entry"])
                st.markdown("**Exit (cover)**")
                st.write(ee["downtrend_exit"])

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

elif analyze and not ticker:
    st.info("Search for a company or crypto and select a result first.")

st.markdown("---")
st.caption(
    "Educational tool only — not financial advice. Models use historical price & volume. "
    "Past performance does not guarantee future results. Always manage risk. "
    "Crypto uses Yahoo Finance symbols (e.g. BTC-USD)."
)
st.caption(f"Data via Yahoo Finance • Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}")

