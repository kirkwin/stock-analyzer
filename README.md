# Stock Analyzer – Mobile Web App

A simple, mobile-friendly web interface for the stock analysis tool.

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
- **Anywhere**: Deploy free on [Streamlit Community Cloud](https://share.streamlit.io) by pushing the files to a public GitHub repo and connecting it.

## Features

- Search by company name, crypto name, or ticker symbol
- Full crypto support (Bitcoin, Ethereum, Solana, etc. via BTC-USD style symbols)
- Volatility-adjusted expected move
- Trend classification (uptrend / downtrend / sideways)
- Order-flow proxies (OBV, relative volume, Money Flow Index)
- Shorting recommendation with reasons
- Suggested holding period
- Entry & exit guidance for both uptrends and downtrends

**Disclaimer**: Educational only. Not financial advice.
