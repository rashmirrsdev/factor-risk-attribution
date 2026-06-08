"""Unit tests for factor attribution and concentration modules."""

import pytest
import numpy as np
import pandas as pd
from src.attribution import (portfolio_returns, attribute_returns,
                              attribution_summary, _max_drawdown)
from src.concentration import herfindahl_index, effective_n, top_n_holdings


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def synthetic_returns():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2023-01-01", periods=252, freq="B")
    market = pd.Series(rng.normal(0.0003, 0.012, 252), index=dates, name="market")
    stocks = pd.DataFrame({
        "A": 0.9 * market + rng.normal(0, 0.006, 252),
        "B": 1.2 * market + rng.normal(0, 0.008, 252),
        "C": 0.7 * market + rng.normal(0, 0.005, 252),
    }, index=dates)
    weights = pd.Series({"A": 0.4, "B": 0.35, "C": 0.25})
    return stocks, market, weights


# ── portfolio_returns ─────────────────────────────────────────────────────────

def test_portfolio_returns_shape(synthetic_returns):
    stocks, market, weights = synthetic_returns
    pr = portfolio_returns(stocks, weights)
    assert len(pr) == len(stocks)


def test_portfolio_returns_bounded(synthetic_returns):
    stocks, market, weights = synthetic_returns
    pr = portfolio_returns(stocks, weights)
    assert pr.abs().max() < 0.20  # sanity: no single day >20%


# ── attribute_returns ─────────────────────────────────────────────────────────

def test_attribution_columns(synthetic_returns):
    stocks, market, weights = synthetic_returns
    pr = portfolio_returns(stocks, weights)
    attr = attribute_returns(pr, market, portfolio_beta=1.0)
    assert set(attr.columns) == {"portfolio", "market_factor", "idiosyncratic"}


def test_attribution_identity(synthetic_returns):
    """portfolio = market_factor + idiosyncratic by construction."""
    stocks, market, weights = synthetic_returns
    pr = portfolio_returns(stocks, weights)
    attr = attribute_returns(pr, market, portfolio_beta=0.95)
    residual = attr["portfolio"] - attr["market_factor"] - attr["idiosyncratic"]
    assert residual.abs().max() < 1e-10


def test_zero_beta_full_idio(synthetic_returns):
    """Beta=0 → market_factor=0, portfolio=idiosyncratic."""
    stocks, market, weights = synthetic_returns
    pr = portfolio_returns(stocks, weights)
    attr = attribute_returns(pr, market, portfolio_beta=0.0)
    assert attr["market_factor"].abs().max() < 1e-10


# ── max_drawdown ─────────────────────────────────────────────────────────────

def test_max_drawdown_negative():
    returns = pd.Series([-0.01, -0.02, 0.01, -0.03, 0.02])
    dd = _max_drawdown(returns)
    assert dd < 0


def test_max_drawdown_all_positive():
    returns = pd.Series([0.01, 0.02, 0.01])
    dd = _max_drawdown(returns)
    assert dd == pytest.approx(0.0, abs=1e-6)


# ── HHI and concentration ─────────────────────────────────────────────────────

def test_hhi_equal_weight():
    n = 10
    w = pd.Series([1.0 / n] * n)
    hhi = herfindahl_index(w)
    assert abs(hhi - 1.0 / n) < 1e-8


def test_hhi_single_stock():
    w = pd.Series([1.0, 0.0, 0.0])
    assert herfindahl_index(w) == pytest.approx(1.0)


def test_effective_n_equal_weight():
    n = 20
    w = pd.Series([1.0 / n] * n)
    assert abs(effective_n(w) - n) < 1e-6


def test_top_n_length():
    w = pd.Series({"A": 0.5, "B": 0.3, "C": 0.1, "D": 0.1})
    top = top_n_holdings(w, n=2)
    assert len(top) == 2


def test_top_n_largest_first():
    w = pd.Series({"A": 0.5, "B": 0.3, "C": 0.2})
    top = top_n_holdings(w, n=3)
    assert top.index[0] == "A"
