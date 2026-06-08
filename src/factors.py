"""
Factor computation: rolling Beta, momentum, and hedge ratio.

All functions operate on return Series / DataFrames with DatetimeIndex.
"""

import numpy as np
import pandas as pd
from statsmodels.regression.rolling import RollingOLS
import statsmodels.api as sm


def rolling_beta(stock_returns: pd.Series, market_returns: pd.Series,
                 window: int = 60) -> pd.Series:
    """Estimate rolling market Beta via OLS over a trailing window.

    Beta = Cov(r_stock, r_market) / Var(r_market)

    Parameters
    ----------
    stock_returns  : daily log returns of the stock
    market_returns : daily log returns of the market index
    window         : rolling window in trading days (default 60 ≈ 3 months)
    """
    aligned = pd.concat([stock_returns, market_returns], axis=1).dropna()
    aligned.columns = ["stock", "market"]
    X = sm.add_constant(aligned["market"])
    model = RollingOLS(aligned["stock"], X, window=window)
    result = model.fit()
    return result.params["market"].rename(f"beta_{window}d")


def momentum_signal(prices: pd.Series, lookback: int = 252,
                    skip_recent: int = 21) -> pd.Series:
    """12-1 month momentum: total return over [lookback - skip_recent] days.

    Skips the most recent `skip_recent` days to avoid short-term reversal.
    """
    return prices.shift(skip_recent).pct_change(lookback - skip_recent)


def compute_all_betas(stock_returns: pd.DataFrame, market_returns: pd.Series,
                      window: int = 60) -> pd.DataFrame:
    """Rolling Beta for every stock in the DataFrame."""
    betas = {}
    for ticker in stock_returns.columns:
        try:
            betas[ticker] = rolling_beta(stock_returns[ticker], market_returns, window)
        except Exception:
            betas[ticker] = pd.Series(np.nan, index=stock_returns.index)
    return pd.DataFrame(betas)


def hedge_ratio(portfolio_weights: pd.Series, stock_betas: pd.Series) -> float:
    """Portfolio-level Beta (weighted average of position Betas).

    hedge_ratio = sum(w_i * beta_i)
    A value of 1.0 means the portfolio moves 1-for-1 with the market.
    A value of 0.5 means the portfolio is 50% market-hedged.
    """
    aligned = portfolio_weights.align(stock_betas, join="inner")
    w, b = aligned
    w = w / w.sum()          # normalise to sum to 1
    return float((w * b).sum())
