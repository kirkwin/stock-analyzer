# Stock & Crypto Analyzer – Mobile Web App

A mobile-friendly web app that analyzes stocks and cryptocurrencies. It focuses on **alerts and context** rather than buy/sell buttons — highlighting heavy selling pressure, possible reasons for a drop, support levels, fundamental health, and careful position sizing.

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the app:
   ```bash
   streamlit run stock_analyzer_app.py
   ```

3. Open the URL shown in the terminal (usually `http://localhost:8501`).

## Use on Your Phone

- **Same Wi-Fi**: After starting the app, look for the “Network URL” in the terminal (e.g. `http://192.168.x.x:8501`). Open that address in your phone’s browser.
- **Anywhere**: Deploy free on [Streamlit Community Cloud](https://share.streamlit.io) by pushing the files to a public GitHub repo and connecting it. Then add the link to your phone’s home screen.

## Features

- **Search by name or ticker** — type a company name (Apple, Tesla) or crypto name (Bitcoin, Ethereum) and pick the correct match
- **Full crypto support** — Bitcoin, Ethereum, Solana, and thousands of other cryptos via Yahoo Finance symbols (BTC-USD, ETH-USD, etc.)
- **Alerts, not buy signals** — explicitly warns when selling has been heavy and that a drop does **not** mean the bottom is in
- **Why it may have fallen** — checks for earnings misses, high debt, declining growth, and broader market pressure (high beta + high volatility)
- **Trend & support confirmation** — sees if price is holding key levels (200-day / 50-day SMA) or showing early signs of stabilization
- **Fundamentals snapshot** — reviews valuation, growth, margins, ROE, and debt; notes when solid fundamentals + temporary selling can set up a rebound (still requires confirmation)
- **Volatility-adjusted expected move** and volatility regime
- **Order-flow proxies** — On-Balance Volume, relative volume, Money Flow Index
- **Shorting guidance** with supporting and caution factors
- **Suggested holding period** (short-term / medium-term / long-term)
- **Entry & exit guidance** for uptrends and downtrends (framed as conditions, not signals)
- **Position sizing guidance** — risk limits, ATR-based stops, and advice to scale in rather than go all-in

## Disclaimer

Educational tool only — not financial advice.  
Provides alerts and context, not buy or sell recommendations.  
Models use historical price, volume, and available fundamentals.  
Past performance does not guarantee future results. Always manage risk and do your own research.
