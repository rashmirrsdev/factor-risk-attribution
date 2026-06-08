"""
Portfolio concentration metrics: HHI, top-N holdings, sector exposure.
"""

import pandas as pd
import numpy as np


def herfindahl_index(weights: pd.Series) -> float:
    """Herfindahl-Hirschman Index — measure of position concentration.

    HHI = sum(w_i^2), where weights are normalised to sum=1.
    HHI = 1/N for a perfectly equal-weight portfolio of N stocks.
    HHI → 1 for a single-stock portfolio (maximum concentration).

    Interpretation:
      HHI < 0.10  — well diversified
      HHI 0.10–0.18 — moderate concentration
      HHI > 0.18  — high concentration
    """
    w = weights.abs() / weights.abs().sum()
    return float((w ** 2).sum())


def effective_n(weights: pd.Series) -> float:
    """Effective number of positions = 1 / HHI.
    Intuition: a portfolio with HHI=0.05 behaves like ~20 equal-weight stocks.
    """
    return 1.0 / herfindahl_index(weights)


def top_n_holdings(weights: pd.Series, n: int = 5) -> pd.DataFrame:
    """Return the top N positions by absolute weight."""
    w = (weights / weights.sum()).rename("weight")
    return w.abs().nlargest(n).to_frame().assign(weight=lambda df: weights[df.index] / weights.sum())


def sector_exposure(weights: pd.Series, sector_map: dict) -> pd.DataFrame:
    """Aggregate portfolio weights by sector.

    Parameters
    ----------
    weights    : Series of portfolio weights, index = tickers
    sector_map : dict mapping ticker → sector string

    Returns
    -------
    DataFrame with columns [sector, weight, n_stocks]
    """
    df = weights.rename("weight").to_frame()
    df["sector"] = df.index.map(sector_map).fillna("Unknown")
    df["weight"] = df["weight"] / df["weight"].sum()
    summary = (
        df.groupby("sector")
          .agg(weight=("weight", "sum"), n_stocks=("weight", "count"))
          .sort_values("weight", ascending=False)
    )
    return summary


def concentration_report(weights: pd.Series, sector_map: dict = None) -> None:
    """Print a formatted concentration summary to stdout."""
    hhi = herfindahl_index(weights)
    eff = effective_n(weights)
    top5 = top_n_holdings(weights, n=5)

    sep = "─" * 45
    print(f"\n{sep}")
    print("  PORTFOLIO CONCENTRATION REPORT")
    print(sep)
    print(f"  Positions       : {len(weights)}")
    print(f"  HHI             : {hhi:.4f}   (1/N = {1/len(weights):.4f})")
    print(f"  Effective N     : {eff:.1f}")
    print(sep)
    print("  Top 5 Holdings:")
    for ticker, row in top5.iterrows():
        print(f"    {ticker:<20} {row['weight']*100:>6.2f}%")
    if sector_map:
        print(sep)
        print("  Sector Exposure:")
        for sector, row in sector_exposure(weights, sector_map).iterrows():
            print(f"    {sector:<20} {row['weight']*100:>6.2f}%  ({row['n_stocks']} stocks)")
    print(f"{sep}\n")
