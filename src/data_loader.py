"""
Data loader: downloads Nifty 50 index and constituent stock price history via yfinance.

If yfinance is unavailable or rate-limited, falls back to a synthetic dataset
so the rest of the pipeline still runs for demo purposes.
"""

import warnings
import numpy as np
import pandas as pd

# Nifty 50 constituents (NSE tickers with .NS suffix for yfinance)
NIFTY50_TICKERS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "ASIANPAINT.NS", "MARUTI.NS", "TITAN.NS",
    "SUNPHARMA.NS", "ULTRACEMCO.NS", "BAJFINANCE.NS", "WIPRO.NS", "NESTLEIND.NS",
]
NIFTY_INDEX = "^NSEI"


def download_prices(tickers: list, index_ticker: str,
                    start: str = "2022-01-01", end: str = "2024-12-31") -> tuple:
    """Download adjusted close prices for tickers and the index.

    Returns
    -------
    stock_prices : DataFrame, columns = tickers, index = dates
    index_prices : Series, index = dates
    """
    try:
        import yfinance as yf
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = yf.download(
                tickers + [index_ticker],
                start=start, end=end,
                auto_adjust=True, progress=False
            )
        if isinstance(raw.columns, pd.MultiIndex):
            close = raw["Close"]
        else:
            close = raw[["Close"]].rename(columns={"Close": tickers[0]})

        index_prices = close[index_ticker].dropna()
        stock_prices = close[[t for t in tickers if t in close.columns]].dropna(how="all")
        return stock_prices, index_prices

    except Exception as e:
        warnings.warn(f"yfinance download failed ({e}). Using synthetic data.")
        return _synthetic_data(tickers, start, end)


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute daily log returns."""
    return np.log(prices / prices.shift(1)).dropna()


def _synthetic_data(tickers: list, start: str, end: str) -> tuple:
    """Generate synthetic correlated price series for offline demo."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(start, end)
    n = len(dates)
    # Market factor
    market_ret = rng.normal(0.0003, 0.012, n)
    index_prices = pd.Series(100 * np.exp(market_ret.cumsum()), index=dates, name=NIFTY_INDEX)
    stock_data = {}
    for i, t in enumerate(tickers):
        beta = rng.uniform(0.6, 1.4)
        idio = rng.normal(0, 0.008, n)
        ret = beta * market_ret + idio
        stock_data[t] = 100 * np.exp(ret.cumsum())
    stock_prices = pd.DataFrame(stock_data, index=dates)
    return stock_prices, index_prices
