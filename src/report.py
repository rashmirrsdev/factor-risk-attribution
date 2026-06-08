"""
Visualisation for factor risk attribution.
All charts saved to ./output/ as PNG files.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style='whitegrid', palette='muted')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'output')


def _ensure_output():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot_cumulative_attribution(cum_attr: pd.DataFrame,
                                filename: str = 'cumulative_attribution.png'):
    """Line chart: cumulative returns for portfolio, market factor, idiosyncratic."""
    _ensure_output()
    colors = {'portfolio': '#2c3e50', 'market_factor': '#3498db', 'idiosyncratic': '#e67e22'}
    labels = {'portfolio': 'Total Portfolio', 'market_factor': 'Market Factor (Beta)',
              'idiosyncratic': 'Idiosyncratic (Alpha)'}

    fig, ax = plt.subplots(figsize=(11, 5))
    for col in cum_attr.columns:
        ax.plot(cum_attr.index, cum_attr[col] * 100,
                label=labels.get(col, col),
                color=colors.get(col, None),
                linewidth=1.8)
    ax.axhline(0, color='black', linewidth=0.6, linestyle='--')
    ax.set_ylabel('Cumulative Return (%)')
    ax.set_title('Return Attribution: Portfolio vs Market Factor vs Idiosyncratic',
                 fontweight='bold', pad=12)
    ax.legend()
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_rolling_beta(rolling_beta: pd.Series, filename: str = 'rolling_beta.png'):
    """Line chart: rolling 60-day portfolio Beta over time."""
    _ensure_output()
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(rolling_beta.index, rolling_beta.values, color='#8e44ad', linewidth=1.6)
    ax.axhline(1.0, color='#e74c3c', linewidth=1, linestyle='--', label='Beta = 1 (market)')
    ax.axhline(0.0, color='black', linewidth=0.6, linestyle=':')
    ax.fill_between(rolling_beta.index, rolling_beta.values, 1.0,
                    where=(rolling_beta.values > 1), alpha=0.15, color='#e74c3c',
                    label='High beta (>1)')
    ax.fill_between(rolling_beta.index, rolling_beta.values, 1.0,
                    where=(rolling_beta.values < 1), alpha=0.15, color='#2ecc71',
                    label='Defensive beta (<1)')
    ax.set_ylabel('Portfolio Beta (60-day rolling)')
    ax.set_title('Rolling Portfolio Beta vs Nifty 50', fontweight='bold', pad=12)
    ax.legend(fontsize=8)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_attribution_bars(summary: pd.DataFrame, filename: str = 'attribution_summary.png'):
    """Grouped bar chart: Total Return, Annualised Vol, Sharpe per component."""
    _ensure_output()
    metrics = ['Total Return (%)', 'Ann. Vol (%)', 'Sharpe']
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    colors = ['#2c3e50', '#3498db', '#e67e22']

    for ax, metric, color in zip(axes, metrics, colors):
        vals = summary[metric]
        bars = ax.bar(vals.index, vals.values, color=color, alpha=0.8, edgecolor='white')
        ax.set_title(metric, fontweight='bold')
        ax.axhline(0, color='black', linewidth=0.6)
        for bar, v in zip(bars, vals.values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + abs(vals.values).max() * 0.03,
                    f'{v:.2f}', ha='center', fontsize=8)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(vals.index, rotation=15, fontsize=8)

    fig.suptitle('Attribution Summary by Component', fontweight='bold', y=1.01)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


def plot_beta_heatmap(all_betas: pd.DataFrame,
                      filename: str = 'beta_heatmap.png'):
    """Heatmap of latest rolling Beta for all stocks."""
    _ensure_output()
    latest_betas = all_betas.iloc[-1].dropna().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(max(6, len(latest_betas) * 0.5), 3))
    data = latest_betas.values.reshape(1, -1)
    sns.heatmap(data, annot=True, fmt='.2f', cmap='RdYlGn_r', center=1.0,
                xticklabels=latest_betas.index, yticklabels=['Beta'],
                ax=ax, cbar_kws={'label': 'Beta'}, linewidths=0.5)
    ax.set_title('Stock-Level Beta Heatmap (latest 60-day estimate)',
                 fontweight='bold', pad=12)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_idiosyncratic_distribution(idio_returns: pd.Series,
                                    filename: str = 'idio_distribution.png'):
    """Histogram of daily idiosyncratic returns."""
    _ensure_output()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(idio_returns * 100, bins=50, color='#e67e22', alpha=0.75, edgecolor='white')
    ax.axvline(0, color='black', linewidth=0.8)
    ax.axvline(idio_returns.mean() * 100, color='#e74c3c', linewidth=1.5,
               linestyle='--', label=f'Mean: {idio_returns.mean()*100:.3f}%')
    ax.set_xlabel('Daily Idiosyncratic Return (%)')
    ax.set_ylabel('Frequency')
    ax.set_title('Idiosyncratic Return Distribution', fontweight='bold', pad=12)
    ax.legend()
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    return path
