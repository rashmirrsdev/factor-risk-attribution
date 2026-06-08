"""
Factor Risk Attribution Engine — Demo Script

Pipeline:
  1. Download (or synthesise) Nifty 50 price data
  2. Compute rolling Beta for each stock
  3. Build a sample portfolio and compute daily returns
  4. Decompose returns: market factor + idiosyncratic
  5. Compute concentration metrics (HHI, sector exposure)
  6. Generate 5 charts saved to ./output/

Usage:
    pip install -r requirements.txt
    python run_demo.py
"""

import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

from src.data_loader import (download_prices, compute_returns,
                              NIFTY50_TICKERS, NIFTY_INDEX)
from src.factors import compute_all_betas, hedge_ratio, rolling_beta
from src.attribution import (portfolio_returns, attribute_returns,
                              cumulative_attribution, attribution_summary)
from src.concentration import (herfindahl_index, effective_n,
                                concentration_report, sector_exposure)
from src.report import (plot_cumulative_attribution, plot_rolling_beta,
                        plot_attribution_bars, plot_beta_heatmap,
                        plot_idiosyncratic_distribution)

# ── 1. Load price data ───────────────────────────────────────────────────────
print("Downloading price data (Nifty 50 constituents, 2022–2024)...")
stock_prices, index_prices = download_prices(
    NIFTY50_TICKERS, NIFTY_INDEX, start="2022-01-01", end="2024-12-31"
)
stock_returns = compute_returns(stock_prices)
market_returns = compute_returns(index_prices.to_frame()).iloc[:, 0]

# Align on common dates
common_dates = stock_returns.index.intersection(market_returns.index)
stock_returns = stock_returns.loc[common_dates]
market_returns = market_returns.loc[common_dates]

print(f"  Data loaded: {len(stock_returns)} trading days, "
      f"{stock_returns.shape[1]} stocks\n")

# ── 2. Sample portfolio weights ──────────────────────────────────────────────
# Equal-weight across available stocks for demo
available = stock_returns.columns.tolist()
weights = pd.Series(
    {t: 1.0 / len(available) for t in available},
    name="weight"
)

# ── 3. Rolling Betas ─────────────────────────────────────────────────────────
print("Computing rolling 60-day Betas...")
all_betas = compute_all_betas(stock_returns, market_returns, window=60)
latest_betas = all_betas.iloc[-1].dropna()

print("  Latest individual stock Betas:")
for ticker, beta in latest_betas.sort_values(ascending=False).items():
    print(f"    {ticker:<20} {beta:.3f}")

# Portfolio Beta (weighted average)
port_beta = hedge_ratio(weights, latest_betas)
print(f"\n  Portfolio Beta (weighted avg): {port_beta:.3f}")

# Rolling portfolio Beta
port_rolling_beta = (
    all_betas[weights.index.intersection(all_betas.columns)]
    .mul(weights[weights.index.intersection(all_betas.columns)], axis=1)
    .sum(axis=1)
    .replace(0, np.nan)
    .dropna()
)

# ── 4. Return attribution ────────────────────────────────────────────────────
print("\nDecomposing portfolio returns into market + idiosyncratic...")
port_ret = portfolio_returns(stock_returns, weights)
attr = attribute_returns(port_ret, market_returns, portfolio_beta=port_beta)
cum_attr = cumulative_attribution(attr)
summary = attribution_summary(attr)

print("\n  Attribution Summary:")
print(summary.round(2).to_string())

# ── 5. Concentration metrics ─────────────────────────────────────────────────
SECTOR_MAP = {
    "RELIANCE.NS": "Energy", "TCS.NS": "IT", "HDFCBANK.NS": "Financials",
    "INFY.NS": "IT", "ICICIBANK.NS": "Financials", "HINDUNILVR.NS": "FMCG",
    "ITC.NS": "FMCG", "SBIN.NS": "Financials", "BHARTIARTL.NS": "Telecom",
    "KOTAKBANK.NS": "Financials", "LT.NS": "Industrials", "AXISBANK.NS": "Financials",
    "ASIANPAINT.NS": "Materials", "MARUTI.NS": "Auto", "TITAN.NS": "Consumer",
    "SUNPHARMA.NS": "Healthcare", "ULTRACEMCO.NS": "Materials",
    "BAJFINANCE.NS": "Financials", "WIPRO.NS": "IT", "NESTLEIND.NS": "FMCG",
}
concentration_report(weights, SECTOR_MAP)

# ── 6. Generate charts ───────────────────────────────────────────────────────
print("Generating charts...")
p1 = plot_cumulative_attribution(cum_attr)
p2 = plot_rolling_beta(port_rolling_beta)
p3 = plot_attribution_bars(summary)
p4 = plot_beta_heatmap(all_betas)
p5 = plot_idiosyncratic_distribution(attr["idiosyncratic"])

print("\nCharts saved to:")
for p in [p1, p2, p3, p4, p5]:
    print(f"  {p}")

print("\nDone.")
