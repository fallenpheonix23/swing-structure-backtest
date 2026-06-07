# Swing Structure Backtest — NYSE & India

A systematic swing-trading strategy backtested across two universes:
- **NYSE** (`swing_sp500.py`) — ~1,600 US equities, 5-year backtest
- **NSE + BSE** (`swing_india.py`) — ~2,100 Indian equities, 5-year backtest

---

## Strategy Overview

The strategy is built on **classic Dow Theory swing structure**:

1. **Swing detection** — identify pivot highs/lows using an N-bar rule (high[i] > all N bars on each side)
2. **Classification** — label swings as HH / HL (bullish) or LH / LL (bearish)
3. **Trend state** — Uptrend requires HH + HL sequence; Downtrend requires LH + LL
4. **Entry** — long on confirmed HL in Uptrend; short on confirmed LH in Downtrend
5. **Target** — prior confirmed swing high (long) / swing low (short)
6. **Stop** — the HL price (long) / LH price (short)
7. **Sizing** — half-Kelly, with p_win estimated from trend strength, RR, stop distance, MA50 cushion

Capital is always fully deployed via normalised Kelly weights across simultaneous positions.

---

## Results (5-year backtest, 2021–2026)

### NYSE

| Metric | Strategy | SPY B&H |
|--------|----------|---------|
| Total Return | ~+70% | ~+80% |
| CAGR | ~+11.2% | ~+13.0% |
| Sharpe | 1.08 | 0.52 |
| Max Drawdown | -12.5% | -24.5% |
| Calmar Ratio | 0.90 | 0.53 |
| **Alpha (Jensen)** | **+10.6%/yr** | — |
| **Beta** | **0.077** | 1.000 |
| Win Rate | 34% | — |
| Avg Hold | 5.3 days | — |

### India (NSE + BSE)

| Metric | Strategy | Nifty 50 B&H |
|--------|----------|-------------|
| Total Return | ~+67% | ~+47% |
| CAGR | ~+10.5% | ~+8.4% |
| Sharpe | 0.59 | 0.32 |
| Max Drawdown | -30% | -17% |
| **Alpha (Jensen)** | **+9.1%/yr** | — |
| **Beta** | **0.118** | 1.000 |
| Win Rate | 25% | — |
| Avg Hold | 7.6 days | — |

Both strategies generate **near-zero beta** — returns are largely independent of market direction.

---

## Key Design Decisions

| Decision | NYSE | India | Reason |
|----------|------|-------|--------|
| N (pivot lookback) | 3 | 5 | India needs slower, cleaner pivots |
| Max entry risk | 5% | 10% | Indian stocks need more volatility room |
| Direction | Long only | Long + short | NYSE is 5yr bull; India captures both |
| Short sizing | — | 0.3× Kelly | Regime-filtered shorts need reduced size |
| Regime filter | — | Nifty MA200 | 81% bull regime — gate shorts to bear dates |
| Signal ranking | RR | EV (p_win × RR) | EV better for mixed L/S book |
| Trailing stop | None | Break-even | NYSE: exits winners early; India: essential |
| Base win rate prior | 0.35 | 0.20 | Matched to each market's empirical WR |

---

## Files

| File | Description |
|------|-------------|
| `swing_sp500.py` | NYSE backtest — main strategy file |
| `swing_india.py` | India (NSE + BSE) backtest — main strategy file |
| `compute_stats.py` | Standalone: loads trade CSVs, computes Jensen alpha/beta/Sharpe vs benchmark |
| `swing_trading_record.md` | Full project record — every decision, variable, result, and lesson learned |
| `swing_nyse_trades.csv` | NYSE trade log |
| `swing_india_trades.csv` | India trade log |
| `swing_nyse_equity.png` | NYSE equity curve vs SPY |
| `swing_india_equity.png` | India equity curve vs Nifty 50 |

---

## Usage

```bash
# Run NYSE backtest
python3 swing_sp500.py

# Run India backtest
python3 swing_india.py

# Sweep BASE_WIN_RATE parameter (NYSE)
python3 swing_sp500.py --sweep

# Sweep BASE_WIN_RATE parameter (India)
python3 swing_india.py --sweep-bwr

# Sweep short Kelly multiplier (India)
python3 swing_india.py --sweep-kelly

# Compute alpha/beta vs benchmarks
python3 compute_stats.py
```

---

## Dependencies

```bash
pip install numpy pandas yfinance matplotlib
```

---

## Disclaimers

- Uses **current** exchange listings — survivorship bias is present
- India results assume **zero transaction costs** (theoretical ceiling); real STT + brokerage ~0.3%/side reduces returns significantly
- Past backtest performance does not guarantee future results
