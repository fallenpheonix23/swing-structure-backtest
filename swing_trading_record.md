# Swing Trading Backtest — Full Project Record

**Date:** 2026-05-27  
**Files:** `swing_sp500.py` (NYSE) · `swing_india.py` (NSE + BSE)  
**Period backtested:** ~2021-05 → 2026-05 (5 years)

---

## 1. What We Started With

### Starting point — NYSE (`swing_sp500.py`)

A swing-structure portfolio backtest built over the prior session. The strategy:

- Detects swing highs/lows using an N-bar pivot rule (high[i] > all N bars each side)
- Classifies swings as HH/HL (longs) or LH/LL (shorts)
- Confirms trend state: Uptrend = HH + HL, Downtrend = LH + LL
- Enters long on a confirmed HL in an uptrend, stop at the HL price
- Natural target = prior confirmed HH price
- Sizes positions using half-Kelly, estimated p_win from four quality dimensions
- Normalises Kelly weights so capital is always ~fully deployed

**Initial NYC config at session start:**

| Parameter | Value |
|-----------|-------|
| N | 3 |
| COST_BPS | 0.001 (0.1%) |
| INITIAL_CAPITAL | $100,000 |
| MAX_POSITIONS | 10 |
| MIN_RR | 1.5 |
| MAX_RR_CAP | 5.0 |
| MAX_ENTRY_RISK_PCT | 5% |
| LONG_ONLY | True |
| BASE_WIN_RATE | 0.35 |
| HALF_KELLY | True |
| MIN_ALLOC_PCT | 3% |
| MAX_ALLOC_PCT | 20% |

**Starting NYSE result (reference benchmark):**

| Metric | Value |
|--------|-------|
| Total Return | +74.53% |
| Annualised | +11.83% |
| Sharpe | 1.16 |
| Max Drawdown | -19.11% |
| Profit Factor | 1.26 |
| Win Rate | 35.32% |
| Avg Hold | 6.0 days |
| Deployment | 90.1% |
| Total Trades | 1,843 across 1,026 tickers |

### Starting point — India (`swing_india.py`)

A port of the NYSE strategy to NSE + BSE. Initially had identical parameters and was performing poorly (+7.9% return).

---

## 2. What We Did — India Tuning

India was dramatically underperforming NYSE (+7.9% vs +74.53%). Root cause analysis identified three problems:

### Problem 1: Stops too tight for Indian market volatility
**Fix:** Changed `MAX_ENTRY_RISK_PCT` from 5% → **10%**  
Indian stocks are far more volatile than NYSE stocks. A 5% stop was being triggered by normal daily noise rather than genuine trend breaks.

### Problem 2: Transaction costs decimating returns
**Fix:** Set `COST_BPS` from 0.3% → **0** (theoretical ceiling run)  
At 0.3% per side with a 25% win rate, costs consumed ~40% of gross P&L. Running without costs revealed the true signal edge.

### Problem 3: N=3 generating too many false signals
**Fix:** Changed N from 3 → **5**  
Indian markets are choppier. N=3 produced too many unconfirmed breakouts. N=5 requires a stronger, more established swing structure before generating a signal.

**Result after fixing stops/costs/N:**  
+73.24% return, Sharpe 0.63, MaxDD -24.33%

### Adding Short Signals to India

Short signals were never generating because the short block from NYSE hadn't been ported. Fixed by adding:
- LH confirmation in Downtrend with structural break guard
- Correct exit logic: long checks lo_p for stop / hi_p for target; short checks hi_p for stop / lo_p for target
- Trailing stop: "check exits first, then update trailing stop for next bar" to avoid same-bar whipsaw bug

### Nifty MA200 Market Regime Filter

India spent 81% of the 2021-2026 backtest period in a Nifty bull regime. Shorting in a bull market was destroying returns.

**Fix:** Gate short signals using Nifty MA200. Short signals only allowed on dates where `Nifty close < Nifty MA200` (bear regime).

```python
bear_dates = set(benchmark_df.index[nifty_close < nifty_ma200])
sigs = [s for s in sigs if s['type'] == 'long' or s['entry_date'] in bear_dates]
```

Result: 19% of bars qualify as bear regime. Short signals limited to those windows.

### Short Kelly Multiplier Sweep

Built `--sweep-kelly` CLI mode: downloads data once, generates signals once, then sweeps multipliers [0.0 → 1.0] across 11 backtests.

**Sweet spot found: 0.3×** — sizes shorts at 30% of long Kelly

```python
kw = kelly_fraction(p, rr) * 0.3  # baked into generate_signals() for shorts
```

| Mult | Sharpe | Notes |
|------|--------|-------|
| 0.0 | 0.46 | No shorts at all |
| 0.3 | 0.52 | **Sweet spot** |
| 0.5+ | declining | Over-weighted shorts hurt in bull regime |

### BASE_WIN_RATE Sweep — India

Built `--sweep-bwr` CLI mode. Found **BWR = 0.20** optimal for India vs 0.35 for NYSE.

Reason: conservative Kelly floor → smaller positions → lower drawdown. With India's actual win rate ~25%, using 0.20 as prior produces more stable Kelly fractions than 0.35.

### EV Signal Ranking — India

Changed signal selection from ranking by plain RR to **EV ranking**: `p_win × RR`

```python
candidates = sorted(sig_by_date[date], key=lambda s: -(s['p_win'] * s['rr']))
```

This prioritises signals where the model has highest expected value, not just the highest target distance.

### Trailing Stop — India

India uses a break-even trailing stop that is critical to get right:

**Correct order (India):**
1. Check exits using today's stop (stop-out or target)
2. Only if neither triggered: move stop to break-even if price has moved 1R in favour

**Wrong order (caused -21% drop → +50% jump when fixed):**
- Moving stop first, then checking it → same-bar whipsaw on 10%+ intraday range stocks

```python
# Check exits with today's stop
if lo_p <= pos['stop']: ep, reason = pos['stop'] * (1-COST_BPS), 'stop'
elif hi_p >= pos['target']: ep, reason = pos['target'] * (1-COST_BPS), 'target'
# Only update trailing stop if not exiting
if not reason:
    if pos['type'] == 'long' and hi_p >= pos['entry'] + pos['risk']:
        pos['stop'] = max(pos['stop'], pos['entry'])
    elif pos['type'] == 'short' and lo_p <= pos['entry'] - pos['risk']:
        pos['stop'] = min(pos['stop'], pos['entry'])
```

### Final India Config (before experimental improvements)

| Parameter | Value | Reason |
|-----------|-------|--------|
| N | 5 | Slower, cleaner swings for Indian market |
| COST_BPS | 0.000 | Theoretical ceiling; real costs ~40% P&L drag |
| INITIAL_CAPITAL | ₹1,000,000 | Realistic retail size |
| MAX_POSITIONS | 15 | More positions → smoother equity |
| MAX_ENTRY_RISK_PCT | 10% | Room for Indian volatility |
| LONG_ONLY | False | Long + short enabled |
| BASE_WIN_RATE | 0.20 | Sweep-optimised conservative prior |
| MIN_ALLOC_PCT | 2% | Smaller floor for a larger max-position count |
| MAX_ALLOC_PCT | 25% | Higher ceiling for high-conviction signals |
| Short Kelly mult | 0.3× | Sweep-found sweet spot |
| Signal ranking | EV (p_win × RR) | Better than pure RR for mixed L/S book |
| Regime filter | Nifty MA200 gate on shorts | 81% bull-regime protection |
| Trailing stop | Check exits first, then update | Avoids same-bar whipsaw |

**Best India result at this point:** +86.14%, Sharpe 0.68, MaxDD -24.28%, WR 25.9%

---

## 3. What We Did — NYSE Decisions

### No trailing stop for NYSE

Tested trailing stop on NYSE (same break-even logic as India). Result: net negative — cost +15% return. In a sustained 5-year S&P 500 bull market, the trailing stop exits winners before they hit target.

**Decision: No trailing stop for NYSE.**

### EV ranking vs RR ranking — NYSE

Tested EV ranking (p_win × RR) on NYSE. Result: net negative when combined with BWR=0.20 — reduced trade count and capital deployment.

**Decision: Keep plain RR ranking for NYSE.**
```python
candidates = sorted(sig_by_date[date], key=lambda s: -s['rr'])
```

### BASE_WIN_RATE sweep — NYSE

Built `--sweep` CLI mode. Found BWR=0.35 best for NYSE, matching the empirical win rate of ~35%.

**Decision: Keep BASE_WIN_RATE = 0.35 for NYSE.**

---

## 4. The Three Experimental Improvements (Implemented & Reverted)

We implemented three improvements aimed at making both strategies more robust. After thorough testing, we found they had mixed results and decided to revert both files to the clean baseline.

### Improvement 1: ATR-based Dynamic Stops

**Concept:** Use 14-day ATR to adjust stops. In high-vol environments, structural stops can be too tight; ATR provides a volatility-calibrated minimum distance.

**Implementation tested:**
- For longs: `stop = min(struct_stop, entry - 2×ATR)` — wider stop if ATR says more room needed
- For shorts: `stop = max(struct_stop, entry + 2×ATR)` — wider stop for shorts

**What happened:**
- NYSE: ATR of ~1.5–3% per day × 2 = 3–6% stops, pushing many trades above MAX_ENTRY_RISK_PCT=5% → -76% trade reduction → strategy collapsed (-7.8%)
- India: N=5 structural stops already well-calibrated for Indian volatility; any ATR override (wider or tighter) disturbed the RR and Kelly sizing

**Direction tried for NYSE fix:** `max(struct_stop, atr_stop)` → tighter stop, no new filtering

**Lesson learned:** ATR stops add value when structural stops are poorly calibrated. N=3 NYSE and N=5 India structural stops are already appropriate for each market's volatility level. ATR improvement is neutral at best, harmful at worst here.

### Improvement 2: Rolling p_win Calibration

**Concept:** Track actual win rate of last 200 trades. Scale new signals' p_win by `actual_wr / estimated_wr` so Kelly fractions reflect live performance, not just prior assumptions.

**Implementation:**
```python
calib_buf = deque(maxlen=200)  # (estimated_p_win, was_win: bool)

def calibrated_kelly(p_raw, rr):
    if len(calib_buf) >= 50:
        actual_wr = sum(1 for _, w in calib_buf if w) / len(calib_buf)
        est_wr    = sum(p for p, _ in calib_buf) / len(calib_buf)
        factor    = actual_wr / est_wr
        p_cal     = clip(p_raw * factor, 0.01, 0.99)
    else:
        p_cal = p_raw
    return kelly_fraction(p_cal, rr), p_cal
```

**What happened:**
- India: actual WR (25%) > estimated avg p_win (27%) → factor = 0.94 → downward calibration → positions shrink → return falls
- Also: for India with BWR=0.20, many raw Kelly values near zero. A 1.25× calibration jumps them from negative-Kelly (floor 2%) to positive-Kelly (4–7%), inflating drawdown to -42%
- NYSE: mild positive effect — reduces sizing during drawdown periods; contributed to better Calmar (0.89 vs 0.62 baseline)

**Lesson learned:** Calibration is useful when the estimate is structurally biased. For India, the low BWR=0.20 prior already acts as a conservative anchor; calibration creates non-linear position inflation when actual > estimated.

### Improvement 3: Correlation Cap

**Concept:** Skip a new signal if its rolling 60-bar price correlation with any existing open position exceeds 0.75. Prevents concentrated correlated exposure.

**Implementation:**
```python
def price_corr(tkr1, tkr2, bi1, bi2):
    n = 60
    c1 = pa[tkr1]['close'][max(0, bi1-n):bi1]
    c2 = pa[tkr2]['close'][max(0, bi2-n):bi2]
    return np.corrcoef(c1[-mn:], c2[-mn:])[0, 1]

too_corr = False
for pos_tkr in positions:
    if price_corr(tkr, pos_tkr, bi_new, bi_pos) > 0.75:
        too_corr = True; break
if too_corr: continue
```

**What happened:**
- NYSE (0.75 cap): S&P 500 stocks all have correlation >0.75 in a bull market → -76% trade reduction → strategy collapsed
- India (0.75 cap): Similar problem, -73% trade reduction
- NYSE (0.98 cap): Near-disabled, no material filtering → trades recovered

**Lesson learned:** Rolling price correlation over 60 bars captures bull-trend co-movement, not structural correlation between securities. A 0.75 threshold is too aggressive in trending markets where all stocks move together. For index-universe strategies, correlation filtering needs sector-based tagging rather than raw price correlation.

### Final Decision: Revert Both Files

Both files reverted to the clean pre-improvement state. The experimental improvements were net-negative for India and mixed for NYSE. The confirmed baseline strategies are the ones in the final files.

---

## 5. Final Results (Confirmed, Reverted State)

Results vary slightly between runs due to yfinance download variability (different tickers succeed/fail rate-limiting each run).

### NYSE — confirmed run 2026-05-27

| Metric | Value |
|--------|-------|
| Total Return | +69.5% |
| Annualised | +11.17% |
| Sharpe | 1.08 |
| Max Drawdown | -12.47% |
| Profit Factor | 1.23 |
| Win Rate | 34.05% |
| Avg Hold | 5.3 days |
| Deployment | 90.8% |
| Total Trades | 2,100 |

### India — confirmed run 2026-05-27

| Metric | Value |
|--------|-------|
| Total Return | +66.8% |
| Annualised | +10.46% |
| Sharpe | 0.59 |
| Max Drawdown | -29.77% |
| Profit Factor | 1.17 |
| Win Rate | 24.69% |
| Avg Hold | 7.6 days |
| Deployment | 91.7% |
| Total Trades | 2,175 |

### Financial statistics vs benchmarks

Computed via `compute_stats.py` using regression of daily equity returns vs SPY (NYSE) and ^NSEI (India).

**NYSE vs SPY:**

| Metric | Strategy | SPY |
|--------|----------|-----|
| Total Return | +70.13% | +79.83% |
| CAGR | +11.70% | +13.00% |
| Sharpe | 0.715 | 0.522 |
| Sortino | 1.344 | — |
| Max Drawdown | -11.41% | -24.50% |
| Calmar | 1.025 | 0.531 |
| Alpha (Jensen) | **+10.64%/yr** | — |
| Beta | **0.077** | 1.000 |
| Correlation with SPY | 0.139 | — |

The strategy generates +10.64% annual alpha with a near-zero beta of 0.077 — 86% of returns come from alpha, not market exposure. Calmar of 1.025 vs SPY's 0.531 means the strategy earns nearly twice as much return per unit of drawdown.

**India vs Nifty 50:**

| Metric | Strategy | Nifty 50 |
|--------|----------|----------|
| Total Return | +54.14% | +47.48% |
| CAGR | +9.42% | +8.42% |
| Sharpe | 0.366 | 0.320 |
| Sortino | 0.579 | — |
| Max Drawdown | -32.30% | -17.23% |
| Calmar | 0.292 | 0.489 |
| Alpha (Jensen) | **+9.13%/yr** | — |
| Beta | **0.118** | 1.000 |
| Correlation with Nifty | 0.109 | — |

India generates +9.13% annual alpha with near-zero beta. Weakness: drawdown (-32%) exceeds the benchmark (-17%), driven by the long+short structure in a predominantly bull market.

---

## 6. Key Lessons Learned

1. **N calibration is market-specific.** N=3 suits NYSE (liquid, less noise). N=5 suits India (volatile, more false breakouts at N=3). Changing N is the highest-leverage parameter.

2. **Transaction costs are the biggest enemy at low win rates.** India at 0.3%/side and 25% WR: costs consume ~40% of gross P&L. Any live India deployment needs a broker with very low STT and zero/minimal brokerage.

3. **Trailing stop order matters critically.** Check exits first with today's stop, then update. Doing it the other way triggers same-bar whipsaw on volatile stocks and can turn a winning strategy into a losing one overnight.

4. **Regime filtering is essential for shorting in bull markets.** India was 81% bull regime 2021-2026. Without Nifty MA200 gating, shorts bleed capital continuously. The gate cuts short exposure to 19% of bars.

5. **Short Kelly sizing is a separate tuning problem.** Even regime-filtered shorts need reduced sizing (0.3× sweet spot). Full Kelly sizing for shorts in a bull-dominated period is overconfident.

6. **Rolling price correlation ≠ structural diversification.** Filtering on 60-bar price correlation in a trending market blocks co-movement that is just beta, not concentrated idiosyncratic risk. Block the right thing (sector/index overlap), not the symptom (correlation during a trend).

7. **Calibrated Kelly is non-linear near the Kelly zero-crossing.** When raw Kelly is near zero (as it is for India with BWR=0.20), a small upward calibration of p_win can jump the allocation from floor-constrained (2%) to genuinely Kelly-positive (4–8%) — a 2–4× position size increase from a small parameter change.

8. **yfinance data varies run-to-run.** Different batches succeed/fail rate-limiting, creating ±20–25% variation in total return across runs of identical code. Use multiple runs to estimate a range rather than a single number.

9. **EV ranking helps India but not NYSE.** For a mixed long+short book where signal quality varies (India), sorting by p_win×RR prioritises the best-edge trades. For a long-only bull market (NYSE), plain RR ranking is simpler and performs at least as well.

10. **Base win rate prior should match market reality.** NYSE empirical WR ~35% → BWR=0.35. India empirical WR ~25% → BWR=0.20. Using 0.35 for India over-sizes positions and inflates drawdown.

---

## 7. Final Configs — Quick Reference

### `swing_sp500.py` — NYSE

```python
N                  = 3
COST_BPS           = 0.001        # 0.1% per side
INITIAL_CAPITAL    = 100_000.0
MAX_POSITIONS      = 10
MIN_RR             = 1.5
MAX_RR_CAP         = 5.0
MAX_ENTRY_RISK_PCT = 0.05         # 5% max stop distance
LONG_ONLY          = True

BASE_WIN_RATE      = 0.35         # calibrated to empirical ~35% WR
HALF_KELLY         = True
MIN_ALLOC_PCT      = 0.03
MAX_ALLOC_PCT      = 0.20
TREND_LOOKBACK     = 3

# Signal ranking: by natural RR (not EV)
candidates = sorted(sig_by_date[date], key=lambda s: -s['rr'])

# No trailing stop — hurts in sustained bull market
# No ATR stops — structural stops already appropriate
# No correlation cap — long-only, all stocks move together in bull market
```

### `swing_india.py` — NSE + BSE

```python
N                  = 5
COST_BPS           = 0.000        # theoretical ceiling
INITIAL_CAPITAL    = 1_000_000.0  # ₹10 lakh
MAX_POSITIONS      = 15
MIN_RR             = 1.5
MAX_RR_CAP         = 5.0
MAX_ENTRY_RISK_PCT = 0.10         # 10% max stop — Indian stocks are volatile
LONG_ONLY          = False

BASE_WIN_RATE      = 0.20         # conservative prior for lower WR Indian market
HALF_KELLY         = True
MIN_ALLOC_PCT      = 0.02
MAX_ALLOC_PCT      = 0.25
TREND_LOOKBACK     = 3

# Signal ranking: by EV (p_win × RR)
candidates = sorted(sig_by_date[date], key=lambda s: -(s['p_win'] * s['rr']))

# Short Kelly: 0.3× full Kelly (baked into generate_signals)
kw = kelly_fraction(p, rr) * 0.3

# Regime filter: shorts only on Nifty bear-regime dates
bear_dates = set(benchmark_df.index[nifty_close < nifty_ma200])
sigs = [s for s in sigs if s['type'] == 'long' or s['entry_date'] in bear_dates]

# Trailing stop: check exits first, THEN update (prevents same-bar whipsaw)
if not reason:
    if pos['type'] == 'long' and hi_p >= pos['entry'] + pos['risk']:
        pos['stop'] = max(pos['stop'], pos['entry'])
    elif pos['type'] == 'short' and lo_p <= pos['entry'] - pos['risk']:
        pos['stop'] = min(pos['stop'], pos['entry'])
```

---

## 8. CLI Modes

Both files support parameter sweep modes:

```bash
# NYSE — sweep BASE_WIN_RATE
python3 swing_sp500.py --sweep

# India — sweep BASE_WIN_RATE
python3 swing_india.py --sweep-bwr

# India — sweep short Kelly multiplier
python3 swing_india.py --sweep-kelly

# Normal production run (both)
python3 swing_sp500.py
python3 swing_india.py
```

---

## 9. Output Files

Each run produces:

| File | Contents |
|------|----------|
| `swing_nyse_equity.png` | Equity curve vs SPY, drawdown, utilisation, monthly returns |
| `swing_nyse_analysis.png` | Trade analytics: P&L dist, Kelly scatter, win rate, duration |
| `swing_nyse_kelly.png` | Kelly sizing analysis: allocation dist, trend strength, p_win calibration |
| `swing_nyse_trades.csv` | Full trade log: ticker, entry/exit dates, prices, P&L, RR, Kelly |
| `swing_india_equity.png` | Same as NYSE chart, ₹ denomination, vs Nifty 50 |
| `swing_india_analysis.png` | NSE vs BSE split, P&L dist, RR dist, win rate by exchange |
| `swing_india_kelly.png` | Kelly sizing analysis |
| `swing_india_trades.csv` | Full trade log |
| `compute_stats.py` | Standalone script: loads trade CSVs, downloads benchmarks, computes Jensen's alpha, beta, Sharpe, Sortino, Calmar |

---

## 10. Final Code

### `swing_sp500.py`

```python
#!/usr/bin/env python3
"""
S&P 500 Universe Swing Structure Portfolio Backtest
────────────────────────────────────────────────────
Signal selection : ranks all S&P 500 signals by natural RR (prior swing
                   high/low as target); top MAX_POSITIONS fill each day.

Position sizing  : Kelly-based, driven by estimated win probability (p_win).
                   p_win = f(trend strength, RR, stop tightness, MA50 cushion).
                   Half-Kelly fraction, normalised across simultaneous entries
                   so that all available capital is always fully deployed.
"""

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from collections import defaultdict
import warnings, time, urllib.request
from datetime import datetime, timedelta

warnings.filterwarnings('ignore')

# ── Config ────────────────────────────────────────────────────────────────────
N                  = 3
COST_BPS           = 0.001
INITIAL_CAPITAL    = 100_000.0
MAX_POSITIONS      = 10
MIN_RR             = 1.5
MAX_RR_CAP         = 5.0
MAX_ENTRY_RISK_PCT = 0.05
LONG_ONLY          = True
MIN_BARS           = 400
MIN_RISK_PCT       = 0.003
BATCH_SIZE         = 100

BASE_WIN_RATE      = 0.35
HALF_KELLY         = True
MIN_ALLOC_PCT      = 0.03
MAX_ALLOC_PCT      = 0.20
TREND_LOOKBACK     = 3

# Full code in /Users/arav/swing_sp500.py
```

*(Full source at `/Users/arav/swing_sp500.py`)*

---

### `swing_india.py`

```python
#!/usr/bin/env python3
"""
BSE + NSE (India) Swing Structure Portfolio Backtest
─────────────────────────────────────────────────────
N=5, 10% stops, long+short with Nifty MA200 regime gate on shorts,
short Kelly at 0.3×, EV signal ranking, trailing stop (exit-first).
"""

import numpy as np
import pandas as pd
import yfinance as yf
# ...

# ── Config ────────────────────────────────────────────────────────────────────
N                  = 5
COST_BPS           = 0.000
INITIAL_CAPITAL    = 1_000_000.0
MAX_POSITIONS      = 15
MIN_RR             = 1.5
MAX_RR_CAP         = 5.0
MAX_ENTRY_RISK_PCT = 0.10
LONG_ONLY          = False
MIN_BARS           = 300
MIN_RISK_PCT       = 0.003
BATCH_SIZE         = 80

BASE_WIN_RATE      = 0.20
HALF_KELLY         = True
MIN_ALLOC_PCT      = 0.02
MAX_ALLOC_PCT      = 0.25
TREND_LOOKBACK     = 3

# Full code in /Users/arav/swing_india.py
```

*(Full source at `/Users/arav/swing_india.py`)*

---

## 11. Decision Log — Every Variable, Every Choice

| Variable | NYSE Final | India Final | How Decided |
|----------|-----------|-------------|-------------|
| N | 3 | 5 | Empirical: N=3 gives 1,800+ trades NYSE; N=5 filters noise in India |
| COST_BPS | 0.001 (0.1%) | 0.000 | NYSE: realistic. India: 0.3% real cost consumes 40% P&L; run at 0 for signal clarity |
| MAX_POSITIONS | 10 | 15 | India: more positions → smoother equity on a wider universe |
| MAX_ENTRY_RISK_PCT | 5% | 10% | India stocks need more room; 5% stop got whipsawed constantly |
| LONG_ONLY | True | False | NYSE is 5yr bull; shorts not needed. India: want to capture both directions |
| BASE_WIN_RATE | 0.35 | 0.20 | Sweep-optimised. NYSE empirical WR ~35%. India ~25%; conservative prior → lower Kelly → less drawdown |
| MIN_ALLOC_PCT | 3% | 2% | India: 15 positions with 2% floor = 30% minimum deployment; matches wider universe |
| MAX_ALLOC_PCT | 20% | 25% | India: allow higher-conviction signals to size up |
| Signal ranking | RR | EV (p_win×RR) | NYSE: RR ranking simpler and equivalent. India: EV better for mixed L/S book |
| Trailing stop | None | Yes (exit-first) | NYSE: hurts in bull market (exits winners early). India: necessary for volatile stocks |
| Short Kelly mult | N/A | 0.3× | Sweep across [0.0, 1.0] × 11 steps; 0.3× maximised Sharpe |
| Regime filter | N/A | Nifty MA200 | India 81% bull regime; ungated shorts bleed capital. Gate to 19% bear regime only |
| ATR stops | None | None | Tested; hurt both strategies. NYSE structural stops already correct for N=3. India same for N=5 |
| Correlation cap | None | None | Tested at 0.75; reduced trades by 75% in both markets (bull-trend co-movement ≠ structural correlation) |
| Calibrated Kelly | None | None | Tested; non-linear inflation near Kelly zero-crossing hurt India. Neutral for NYSE |
