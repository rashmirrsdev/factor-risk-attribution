# Factor Risk Attribution Engine

A quantitative framework that decomposes daily portfolio returns into systematic (market beta) and idiosyncratic components, with rolling Beta estimation, concentration metrics, and sector exposure reporting.

Built on real Nifty 50 constituent data via `yfinance`.

---

## What It Does

| Module | Capability |
|---|---|
| `src/data_loader.py` | Downloads Nifty 50 price history via yfinance; synthetic fallback for offline use |
| `src/factors.py` | Rolling 60-day OLS Beta per stock; portfolio-level hedge ratio |
| `src/attribution.py` | Decomposes P&L into market factor + idiosyncratic; Sharpe, drawdown, vol per component |
| `src/concentration.py` | HHI concentration index, effective N, top-N holdings, sector exposure |
| `src/report.py` | 5 charts: cumulative attribution, rolling Beta, attribution bars, Beta heatmap, idio distribution |

---

## Sample Output

**Real Nifty 50 data (Jan 2022 – Dec 2024), 20-stock equal-weight portfolio:**

```
Portfolio Beta (weighted avg): 0.933

Attribution Summary:
                  Total Return (%)  Ann. Vol (%)  Sharpe  Max Drawdown (%)
portfolio                    30.97         13.20    0.76            -17.91
market_factor                28.22         13.15    0.71            -16.16
idiosyncratic                 1.98          3.45    0.21             -4.47

Sector Exposure:
  Financials     30.00%   (6 stocks)
  FMCG           15.00%   (3 stocks)
  IT             15.00%   (3 stocks)
  Materials      10.00%   (2 stocks)

HHI: 0.050  |  Effective N: 20.0
```

**Key insight:** 91% of portfolio return was market-driven. Idiosyncratic (alpha) return = +1.98% over 3 years, with a Sharpe of 0.21 — the portfolio is largely a market tracker, consistent with equal-weight construction.

---

## Methodology

**Rolling Beta** (OLS, 60-day window):

```
r_stock(t) = alpha + Beta × r_market(t) + epsilon(t)
```

Estimated via `statsmodels.regression.rolling.RollingOLS`.

**Return Decomposition:**

```
r_portfolio(t)  =  Beta_portfolio × r_market(t)  +  r_idiosyncratic(t)
```

Where `Beta_portfolio = sum_i [ w_i × Beta_i ]` (weighted average of position Betas).

**Concentration (HHI):**

```
HHI = sum(w_i²)    where w_i are normalised position weights
Effective N = 1 / HHI
```

---

## Quick Start

```bash
git clone https://github.com/rashmirrsdev/factor-risk-attribution.git
cd factor-risk-attribution
pip install -r requirements.txt
python run_demo.py
```

Charts saved to `./output/`. Works offline — falls back to synthetic data if yfinance is rate-limited.

---

## Run Tests

```bash
python -m pytest tests/ -v
```

12 tests covering portfolio returns, attribution identity, max drawdown, HHI, effective N.

---

## Extend It

**Add a custom portfolio:** edit the `weights` dict in `run_demo.py` — any subset of the 20 tickers, any weights.

**Add more factors:** extend `src/factors.py` with momentum, value, or quality signals and include them in the attribution regression via `statsmodels.OLS`.

**Change the universe:** swap `NIFTY50_TICKERS` in `data_loader.py` for any set of `yfinance`-compatible tickers.

---

## Tech Stack

`Python 3.9+` · `NumPy` · `Pandas` · `SciPy` · `Statsmodels` · `Scikit-learn` · `yfinance` · `Matplotlib` · `Seaborn`
