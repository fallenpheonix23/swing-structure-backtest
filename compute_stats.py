#!/usr/bin/env python3
"""Compute alpha, beta, Sharpe and full stats for both strategies vs their benchmarks."""
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta

INITIAL_NYSE   = 100_000.0
INITIAL_INDIA  = 1_000_000.0
RF_ANNUAL      = 0.045   # 4.5% risk-free rate (approx 5-yr US T-bill / India repo)

def daily_equity(trades_csv, initial_capital):
    df = pd.read_csv(trades_csv, parse_dates=['entry_date', 'exit_date'])
    df['entry_date'] = pd.to_datetime(df['entry_date']).dt.normalize()
    df['exit_date']  = pd.to_datetime(df['exit_date']).dt.normalize()

    start = df['entry_date'].min()
    end   = df['exit_date'].max()
    dates = pd.date_range(start, end, freq='B')

    equity = pd.Series(index=dates, dtype=float)
    equity.iloc[0] = initial_capital

    cumulative_pnl = 0.0
    for d in dates[1:]:
        day_pnl = df[df['exit_date'] == d]['pnl'].sum()
        cumulative_pnl += day_pnl
        equity[d] = initial_capital + cumulative_pnl

    equity.ffill(inplace=True)
    return equity.dropna()

def compute_stats(equity, benchmark_ticker, initial_capital, currency='$', country='US'):
    daily_ret = equity.pct_change().dropna()

    # ── Download benchmark ────────────────────────────────────────────────────
    start = equity.index[0].strftime('%Y-%m-%d')
    end   = equity.index[-1].strftime('%Y-%m-%d')
    bm    = yf.download(benchmark_ticker, start=start, end=end, auto_adjust=True,
                        progress=False)['Close'].squeeze()
    bm    = bm.reindex(equity.index).ffill().dropna()
    bm_ret = bm.pct_change().dropna()

    # Align
    common = daily_ret.index.intersection(bm_ret.index)
    r  = daily_ret.reindex(common).fillna(0)
    rb = bm_ret.reindex(common).fillna(0)

    # ── Alpha / Beta (OLS regression) ────────────────────────────────────────
    X  = np.vstack([np.ones(len(rb)), rb.values]).T
    coef, _, _, _ = np.linalg.lstsq(X, r.values, rcond=None)
    alpha_daily, beta = coef
    alpha_annual = (1 + alpha_daily) ** 252 - 1

    # ── Returns ───────────────────────────────────────────────────────────────
    total_ret    = (equity.iloc[-1] / equity.iloc[0] - 1) * 100
    n_years      = (equity.index[-1] - equity.index[0]).days / 365.25
    cagr         = ((equity.iloc[-1] / equity.iloc[0]) ** (1 / n_years) - 1) * 100

    # ── Risk metrics ─────────────────────────────────────────────────────────
    rf_daily     = (1 + RF_ANNUAL) ** (1/252) - 1
    excess_ret   = r - rf_daily
    sharpe       = excess_ret.mean() / excess_ret.std() * np.sqrt(252) if excess_ret.std() > 0 else 0

    rolling_max  = equity.cummax()
    drawdowns    = (equity - rolling_max) / rolling_max
    max_dd       = drawdowns.min() * 100
    calmar       = (cagr / abs(max_dd)) if max_dd != 0 else 0

    # Sortino
    downside     = r[r < rf_daily] - rf_daily
    sortino      = excess_ret.mean() / downside.std() * np.sqrt(252) if downside.std() > 0 else 0

    # ── Benchmark stats ───────────────────────────────────────────────────────
    bm_total     = (bm.iloc[-1] / bm.iloc[0] - 1) * 100
    bm_cagr      = ((bm.iloc[-1] / bm.iloc[0]) ** (1 / n_years) - 1) * 100
    bm_excess    = rb - rf_daily
    bm_sharpe    = bm_excess.mean() / bm_excess.std() * np.sqrt(252) if bm_excess.std() > 0 else 0

    bm_roll_max  = bm.cummax()
    bm_dd_series = (bm - bm_roll_max) / bm_roll_max
    bm_max_dd    = bm_dd_series.min() * 100
    bm_calmar    = (bm_cagr / abs(bm_max_dd)) if bm_max_dd != 0 else 0

    # ── Correlation ───────────────────────────────────────────────────────────
    corr         = float(np.corrcoef(r.values, rb.values)[0, 1])

    # ── Print ─────────────────────────────────────────────────────────────────
    w = 58
    print('\n' + '═' * w)
    print(f'  STRATEGY STATISTICS ({currency}  vs  {benchmark_ticker})')
    print('═' * w)
    print(f'  {"Period":<28} {equity.index[0].date()} → {equity.index[-1].date()}')
    print(f'  {"Years":<28} {n_years:.2f}')
    print('─' * w)
    print(f'  {"RETURN":<28}  Strategy      Benchmark')
    print(f'  {"Total Return":<28}  {total_ret:>+8.2f}%     {bm_total:>+8.2f}%')
    print(f'  {"CAGR (Annualised)":<28}  {cagr:>+8.2f}%     {bm_cagr:>+8.2f}%')
    print(f'  {"Outperformance (total)":<28}  {total_ret - bm_total:>+8.2f}%')
    print('─' * w)
    print(f'  {"RISK":<28}  Strategy      Benchmark')
    print(f'  {"Sharpe Ratio":<28}  {sharpe:>8.3f}       {bm_sharpe:>8.3f}')
    print(f'  {"Sortino Ratio":<28}  {sortino:>8.3f}')
    print(f'  {"Max Drawdown":<28}  {max_dd:>+8.2f}%     {bm_max_dd:>+8.2f}%')
    print(f'  {"Calmar Ratio":<28}  {calmar:>8.3f}       {bm_calmar:>8.3f}')
    print('─' * w)
    print(f'  {"MARKET RELATIONSHIP":<28}')
    print(f'  {"Alpha (Jensen, annualised)":<28}  {alpha_annual:>+8.2%}')
    print(f'  {"Beta (market sensitivity)":<28}  {beta:>8.4f}')
    print(f'  {"Correlation with benchmark":<28}  {corr:>8.4f}')
    print('═' * w)
    print()

print("Downloading benchmarks and computing stats …")
nyse_eq   = daily_equity('/Users/arav/swing_nyse_trades.csv',   INITIAL_NYSE)
india_eq  = daily_equity('/Users/arav/swing_india_trades.csv',  INITIAL_INDIA)

compute_stats(nyse_eq,  'SPY',   INITIAL_NYSE,  currency='$   (NYSE)',  country='US')
compute_stats(india_eq, '^NSEI', INITIAL_INDIA, currency='₹   (India)', country='IN')
