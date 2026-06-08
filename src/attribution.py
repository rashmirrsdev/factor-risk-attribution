"""
Return attribution: decompose daily portfolio P&L into factor contributions.

Model:  r_portfolio = Beta * r_market  +  r_idiosyncratic

For a multi-stock portfolio:
  r_p(t)    = sum_i [ w_i * r_i(t) ]
  r_mkt(t)  = portfolio_beta * r_market(t)
  r_idio(t) = r_p(t) - r_mkt(t)
"""

import numpy as np
import pandas as pd


def portfolio_returns(stock_returns: pd.DataFrame,
                      weights: pd.Series) -> pd.Series:
    """Compute weighted daily portfolio returns.

    Parameters
    ----------
    stock_returns : DataFrame of daily log returns, columns = tickers
    weights       : Series of portfolio weights (will be normalised to sum=1)
    """
    tickers = weights.index.intersection(stock_returns.columns)
    w = weights[tickers]
    w = w / w.sum()
    return stock_returns[tickers].dot(w).rename("portfolio")


def attribute_returns(port_returns: pd.Series, market_returns: pd.Series,
                      portfolio_beta: float) -> pd.DataFrame:
    """Decompose portfolio returns into market and idiosyncratic components.

    Returns a DataFrame with columns:
      portfolio      — total portfolio daily return
      market_factor  — beta × market return (systematic component)
      idiosyncratic  — residual (alpha + noise)
    """
    aligned = pd.concat([port_returns, market_returns], axis=1).dropna()
    aligned.columns = ["portfolio", "market"]
    aligned["market_factor"] = portfolio_beta * aligned["market"]
    aligned["idiosyncratic"] = aligned["portfolio"] - aligned["market_factor"]
    return aligned[["portfolio", "market_factor", "idiosyncratic"]]


def cumulative_attribution(attr_df: pd.DataFrame) -> pd.DataFrame:
    """Cumulative (compounded) returns for each attribution component."""
    return (1 + attr_df).cumprod() - 1


def attribution_summary(attr_df: pd.DataFrame) -> pd.DataFrame:
    """Summary statistics per factor over the full period."""
    rows = []
    for col in attr_df.columns:
        s = attr_df[col]
        rows.append({
            "Component": col,
            "Total Return (%)": round((1 + s).prod() - 1, 4) * 100,
            "Ann. Vol (%)":     round(s.std() * np.sqrt(252), 4) * 100,
            "Sharpe":           round(s.mean() / s.std() * np.sqrt(252), 3),
            "Max Drawdown (%)": round(_max_drawdown(s), 4) * 100,
        })
    return pd.DataFrame(rows).set_index("Component")


def _max_drawdown(returns: pd.Series) -> float:
    cum = (1 + returns).cumprod()
    roll_max = cum.cummax()
    drawdown = (cum - roll_max) / roll_max
    return float(drawdown.min())
