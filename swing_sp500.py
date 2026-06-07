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

N = 5, MAX_ENTRY_RISK_PCT = 3 %  →  slow, clean swings, tight stop filter.

WARNING: uses current S&P 500 composition — survivorship bias present.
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

# ── Benchmark (NYSE run completed 2026-05-27) ─────────────────────────────────
BENCHMARK = {
    'Universe':           'NYSE — 1,634 valid stocks',
    'Period':             '2021-05-26 → 2026-05-27  (5 years)',
    'N / MaxEntryRisk':   'N=3 / 5 %',
    'Total Return':       '+74.53 %',
    'Annualised Return':  '+11.83 %',
    'Sharpe Ratio':       '1.16',
    'Calmar Ratio':       '0.62',
    'Max Drawdown':       '-19.11 %',
    'Profit Factor':      '1.26',
    'Win Rate':           '35.32 %',
    'Avg Hold':           '6.0 days',
    'Avg Deployment':     '90.1 %',
    'Total Trades':       '1,843  across 1,026 unique tickers',
    'Avg Kelly Alloc':    '14.3 % of equity per trade',
    'Avg p_win (est)':    '0.454',
    'vs SPY B&H':         'SPY +~39 %  →  strategy 1.9× outperformance',
}

def print_benchmark():
    w = 55
    print('\n' + '═' * w)
    print('  PRIOR NYSE BACKTEST RESULTS (benchmark)')
    print('═' * w)
    for k, v in BENCHMARK.items():
        print(f'  {k:<24} {v}')
    print('═' * w + '\n')

# ── Config ────────────────────────────────────────────────────────────────────
N                  = 3
COST_BPS           = 0.001
INITIAL_CAPITAL    = 100_000.0
MAX_POSITIONS      = 10           # max concurrent holdings
MIN_RR             = 1.5          # minimum natural RR to consider
MAX_RR_CAP         = 5.0          # cap prior-HH target at 5R
MAX_ENTRY_RISK_PCT = 0.05         # skip signal if stop > 5 % from entry est
LONG_ONLY          = True
MIN_BARS           = 400
HL_ZONE_PCT        = 0.10
LH_ZONE_PCT        = 0.10
MIN_RISK_PCT       = 0.003        # minimum stop = 0.3 % of price
BATCH_SIZE         = 100

# Kelly sizing knobs
BASE_WIN_RATE      = 0.35         # prior from empirical backtest
HALF_KELLY         = True         # use half-Kelly for conservatism
MIN_ALLOC_PCT      = 0.03         # floor: 3 % of equity per position
MAX_ALLOC_PCT      = 0.20         # cap:  20 % of equity per position
TREND_LOOKBACK     = 3            # how many prior swings to score trend strength

END_DATE   = datetime.today().strftime('%Y-%m-%d')
START_DATE = (datetime.today() - timedelta(days=5*365+2)).strftime('%Y-%m-%d')


# ── Universe ──────────────────────────────────────────────────────────────────

def get_nyse_tickers(min_price=2.0):
    """
    Fetch all NYSE-listed common stocks from NASDAQ's public screener API.
    Filters: price ≥ min_price, US-listed, clean symbol (no warrants/rights).
    """
    import requests
    url = ('https://api.nasdaq.com/api/screener/stocks'
           '?tableonly=true&limit=10000&exchange=NYSE&download=true')
    headers = {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) '
                      'AppleWebKit/537.36 (KHTML, like Gecko) '
                      'Chrome/120.0.0.0 Safari/537.36',
        'Accept': 'application/json, text/plain, */*',
        'Referer': 'https://www.nasdaq.com/',
    }
    try:
        resp = requests.get(url, headers=headers, timeout=25)
        resp.raise_for_status()
        rows = resp.json()['data']['rows']
        tickers = []
        for row in rows:
            sym = row.get('symbol', '').strip()
            # Skip symbols with special characters (warrants, rights, preferred)
            if not sym or any(c in sym for c in ['^', '/', '.', '+', ' ', 'W', 'R'
                                                  ] if sym.endswith(c)):
                continue
            # Skip symbols longer than 5 chars (usually structured products)
            if len(sym) > 5:
                continue
            # Price filter – strip the leading '$'
            raw_price = row.get('lastsale', '$0').replace('$', '').replace(',', '')
            try:
                price = float(raw_price)
            except ValueError:
                continue
            if price < min_price:
                continue
            tickers.append(sym)
        print(f"  Loaded {len(tickers)} NYSE tickers "
              f"(≥${min_price:.0f}, clean symbols) from NASDAQ screener")
        return tickers
    except Exception as e:
        print(f"  NASDAQ API failed ({e}), using large-cap NYSE fallback")
        return [
            'JPM','BAC','WFC','GS','MS','C','AXP','BLK','SCHW','USB','PNC','TFC',
            'XOM','CVX','COP','SLB','EOG','PSX','VLO','MPC','OXY','HES','DVN',
            'JNJ','PFE','ABT','TMO','DHR','MDT','SYK','BSX','EW','ISRG','BDX',
            'UNH','CVS','CI','HUM','MOH','ELV','CNC','HCA','THC','UHS',
            'PG','KO','PEP','PM','MO','CL','KMB','GIS','K','CPB','HSY','MKC',
            'WMT','TGT','COST','HD','LOW','TJX','NKE','RL','PVH','VFC','HBI',
            'GE','HON','MMM','RTX','LMT','NOC','GD','BA','CAT','DE','EMR','ITW',
            'T','VZ','CMCSA','DIS','NFLX','WBD','FOX','NYT','IPG','OMC',
            'JPM','V','MA','AXP','COF','DFS','SYF','AIG','MET','PRU','AFL',
            'SPY','DIA','IWM','XLF','XLE','XLK','XLV','XLI','XLP','XLU',
        ]


def download_batch(tickers, start, end):
    data    = {}
    batches = [tickers[i:i+BATCH_SIZE] for i in range(0, len(tickers), BATCH_SIZE)]
    for bi, batch in enumerate(batches):
        print(f"  Batch {bi+1}/{len(batches)} ({len(batch)} tickers) ...",
              end=' ', flush=True)
        try:
            raw = yf.download(batch, start=start, end=end, auto_adjust=True,
                              progress=False, threads=True)
            ok = 0
            if isinstance(raw.columns, pd.MultiIndex):
                for tkr in batch:
                    try:
                        df = pd.DataFrame({
                            'open':   raw['Open'][tkr],
                            'high':   raw['High'][tkr],
                            'low':    raw['Low'][tkr],
                            'close':  raw['Close'][tkr],
                            'volume': raw['Volume'][tkr],
                        }).dropna()
                        if len(df) >= MIN_BARS:
                            data[tkr] = df; ok += 1
                    except Exception:
                        pass
            else:
                df = raw.rename(columns=str.lower).dropna()
                if len(df) >= MIN_BARS and batch:
                    data[batch[0]] = df; ok = 1
            print(f"OK ({ok} valid)")
        except Exception as e:
            print(f"FAILED: {e}")
        time.sleep(0.25)
    print(f"  Total valid tickers: {len(data)}")
    return data


# ── Swing Detection & Classification ─────────────────────────────────────────

def _dedup(indices, prices, keep):
    if not indices: return indices
    result = [indices[0]]
    for idx in indices[1:]:
        if idx - result[-1] < N:
            if (keep == 'max' and prices[idx] > prices[result[-1]]) or \
               (keep == 'min' and prices[idx] < prices[result[-1]]):
                result[-1] = idx
        else:
            result.append(idx)
    return result


def detect_swings(df, n=N):
    h, l = df['high'].values, df['low'].values
    nb   = len(df)
    shi, sli = [], []
    for i in range(n, nb - n):
        if h[i] > max(h[i-n:i]) and h[i] > max(h[i+1:i+n+1]): shi.append(i)
        if l[i] < min(l[i-n:i]) and l[i] < min(l[i+1:i+n+1]): sli.append(i)
    return _dedup(shi, h, 'max'), _dedup(sli, l, 'min')


def classify_swings(df, sh_idx, sl_idx, n=N):
    h, l = df['high'].values, df['low'].values
    nb   = len(df)
    sh_recs, prev_h = [], None
    for p in sh_idx:
        lbl = 'HH' if prev_h is None or h[p] > prev_h else 'LH'
        sh_recs.append({'pivot_idx': p, 'confirm_idx': min(p+n, nb-1),
                        'price': h[p], 'label': lbl})
        prev_h = h[p]
    sl_recs, prev_l = [], None
    for p in sl_idx:
        lbl = 'HL' if prev_l is None or l[p] > prev_l else 'LL'
        sl_recs.append({'pivot_idx': p, 'confirm_idx': min(p+n, nb-1),
                        'price': l[p], 'label': lbl})
        prev_l = l[p]
    return pd.DataFrame(sh_recs), pd.DataFrame(sl_recs)


def assign_trend(df, sh_df, sl_df):
    nb    = len(df)
    trend = np.full(nb, 'Ranging', dtype=object)
    events = []
    for _, r in (sh_df.iterrows() if not sh_df.empty else []):
        events.append((int(r['confirm_idx']), 'SH', r['label']))
    for _, r in (sl_df.iterrows() if not sl_df.empty else []):
        events.append((int(r['confirm_idx']), 'SL', r['label']))
    events.sort()
    last_sh = last_sl = None; ei = 0
    for i in range(nb):
        while ei < len(events) and events[ei][0] <= i:
            _, t, l = events[ei]
            if t == 'SH': last_sh = l
            else:         last_sl = l
            ei += 1
        if   last_sh == 'HH' and last_sl == 'HL': trend[i] = 'Uptrend'
        elif last_sh == 'LH' and last_sl == 'LL': trend[i] = 'Downtrend'
    df = df.copy(); df['trend'] = trend
    return df


def detect_breaks(df, sh_df, sl_df):
    closes, trend, nb = df['close'].values, df['trend'].values, len(df)
    hl_ev = sorted([(int(r['confirm_idx']), r['price'])
                    for _, r in sl_df[sl_df['label']=='HL'].iterrows()]) \
            if not sl_df.empty else []
    lh_ev = sorted([(int(r['confirm_idx']), r['price'])
                    for _, r in sh_df[sh_df['label']=='LH'].iterrows()]) \
            if not sh_df.empty else []
    sb = np.zeros(nb, dtype=bool)
    hp = lp = 0; last_hl = last_lh = None
    for i in range(nb):
        while hp < len(hl_ev) and hl_ev[hp][0] <= i: last_hl = hl_ev[hp][1]; hp += 1
        while lp < len(lh_ev) and lh_ev[lp][0] <= i: last_lh = lh_ev[lp][1]; lp += 1
        if trend[i] == 'Uptrend'   and last_hl and closes[i] < last_hl: sb[i] = True
        if trend[i] == 'Downtrend' and last_lh and closes[i] > last_lh: sb[i] = True
    df = df.copy(); df['struct_break'] = sb
    return df


# ── Kelly Position Sizing ─────────────────────────────────────────────────────

def estimate_p_win(rr, trend_strength, stop_pct, ma50_buffer_pct):
    """
    Estimate win probability for a signal from four quality dimensions.

    trend_strength : 0–1  (proportion of recent TREND_LOOKBACK swings that
                           are HH/HL — 1.0 = perfectly clean uptrend)
    stop_pct       : stop distance as fraction of price (smaller = tighter)
    ma50_buffer_pct: (close - MA50) / MA50  (how far above the MA we are)
    rr             : natural risk-reward ratio of the signal
    """
    p = BASE_WIN_RATE
    p += 0.05 * trend_strength                                     # up to +5 %
    p += min(0.04, max(0.0, (rr - MIN_RR) * 0.015))               # up to +4 %
    p += min(0.04, max(0.0, (MAX_ENTRY_RISK_PCT - stop_pct)
                            / MAX_ENTRY_RISK_PCT * 0.04))          # up to +4 %
    p += min(0.03, max(0.0, ma50_buffer_pct * 0.4))                # up to +3 %
    return float(np.clip(p, 0.20, 0.65))


def kelly_fraction(p_win, rr):
    """Half-Kelly fraction of capital to allocate to this trade."""
    raw = max(0.0, (p_win * rr - (1.0 - p_win)) / rr)
    if HALF_KELLY:
        raw *= 0.5
    return float(np.clip(raw, MIN_ALLOC_PCT, MAX_ALLOC_PCT))


# ── Signal Generation ─────────────────────────────────────────────────────────

def generate_signals(df, sh_df, sl_df):
    """
    Generates long (and optionally short) signals with:
      rr             — natural risk-reward
      trend_strength — fraction of last TREND_LOOKBACK swings in trend direction
      p_win          — estimated win probability
      kelly_w        — half-Kelly allocation fraction
    """
    trend, sb, closes = df['trend'].values, df['struct_break'].values, df['close'].values
    nb   = len(df)
    ma50 = pd.Series(closes).rolling(50, min_periods=50).mean().values

    # Running prior-HH / prior-LL levels (for natural targets)
    hh_at = np.full(nb, np.nan); ll_at = np.full(nb, np.nan)
    hh_ev = sorted([(int(r['confirm_idx']), r['price'])
                    for _, r in sh_df[sh_df['label']=='HH'].iterrows()]) \
            if not sh_df.empty else []
    ll_ev = sorted([(int(r['confirm_idx']), r['price'])
                    for _, r in sl_df[sl_df['label']=='LL'].iterrows()]) \
            if not sl_df.empty else []
    hi = li = 0; last_hh = last_ll = np.nan
    for i in range(nb):
        while hi < len(hh_ev) and hh_ev[hi][0] <= i: last_hh = hh_ev[hi][1]; hi += 1
        while li < len(ll_ev) and ll_ev[li][0] <= i: last_ll = ll_ev[li][1]; li += 1
        hh_at[i] = last_hh; ll_at[i] = last_ll

    # Per-signal trend strength: look back at last TREND_LOOKBACK swings of each type
    sl_list = sl_df.to_dict('records') if not sl_df.empty else []
    sh_list = sh_df.to_dict('records') if not sh_df.empty else []
    signals = []

    # ── Long signals ──────────────────────────────────────────────────────────
    for i in range(1, len(sl_list)):
        row, prev = sl_list[i], sl_list[i-1]
        if row['label'] != 'HL': continue
        c = int(row['confirm_idx']); e_idx = c + 1
        if e_idx >= nb: continue
        if trend[c] != 'Uptrend' or sb[c]: continue
        if row['price'] > prev['price'] * (1 + HL_ZONE_PCT): continue

        entry_est  = closes[c]
        stop       = row['price']
        stop_pct   = (entry_est - stop) / entry_est
        risk       = max(entry_est - stop, entry_est * MIN_RISK_PCT)

        if stop_pct > MAX_ENTRY_RISK_PCT: continue          # stop too wide
        if np.isnan(ma50[c]) or closes[c] < ma50[c]: continue  # below MA50

        tgt = hh_at[c]
        if not np.isnan(tgt) and tgt > entry_est:
            rr  = min((tgt - entry_est) / risk, MAX_RR_CAP)
            tgt = min(tgt, entry_est + MAX_RR_CAP * risk)
        else:
            rr = 2.0; tgt = entry_est + 2 * risk
        if rr < MIN_RR: continue

        # Trend strength: what fraction of last K SL labels before this one are HL?
        k = TREND_LOOKBACK
        prior_sl_labels = [sl_list[j]['label'] for j in range(max(0, i-k), i)]
        prior_sh_labels = [sh_list[j]['label']
                           for j in range(max(0, len([s for s in sh_list
                                if s['confirm_idx'] <= c]) - k),
                                          len([s for s in sh_list
                                if s['confirm_idx'] <= c]))]
        hl_score = prior_sl_labels.count('HL') / max(len(prior_sl_labels), 1)
        hh_score = prior_sh_labels.count('HH') / max(len(prior_sh_labels), 1) \
                   if prior_sh_labels else 0.5
        ts = (hl_score + hh_score) / 2.0

        ma50_buf  = (closes[c] - ma50[c]) / ma50[c] if not np.isnan(ma50[c]) else 0.0
        p         = estimate_p_win(rr, ts, stop_pct, ma50_buf)
        kw        = kelly_fraction(p, rr)

        signals.append({
            'type': 'long', 'pivot_idx': int(row['pivot_idx']),
            'confirm_idx': c, 'entry_idx': e_idx,
            'entry_date': df.index[e_idx], 'stop': stop,
            'natural_target': float(tgt), 'rr': float(rr),
            'trend_strength': float(ts), 'p_win': float(p),
            'kelly_w': float(kw),
        })

    # ── Short signals (only if not LONG_ONLY) ────────────────────────────────
    if not LONG_ONLY:
        for i in range(1, len(sh_list)):
            row, prev = sh_list[i], sh_list[i-1]
            if row['label'] != 'LH': continue
            c = int(row['confirm_idx']); e_idx = c + 1
            if e_idx >= nb: continue
            if trend[c] != 'Downtrend' or sb[c]: continue
            if row['price'] < prev['price'] * (1 - LH_ZONE_PCT): continue

            entry_est = closes[c]
            stop      = row['price']
            stop_pct  = (stop - entry_est) / entry_est
            risk      = max(stop - entry_est, entry_est * MIN_RISK_PCT)

            if stop_pct > MAX_ENTRY_RISK_PCT: continue
            if not np.isnan(ma50[c]) and closes[c] > ma50[c]: continue

            tgt = ll_at[c]
            if not np.isnan(tgt) and tgt < entry_est:
                rr  = min((entry_est - tgt) / risk, MAX_RR_CAP)
                tgt = max(tgt, entry_est - MAX_RR_CAP * risk)
            else:
                rr = 2.0; tgt = entry_est - 2 * risk
            if rr < MIN_RR: continue

            k = TREND_LOOKBACK
            prior_sh_labels = [sh_list[j]['label'] for j in range(max(0, i-k), i)]
            lh_score  = prior_sh_labels.count('LH') / max(len(prior_sh_labels), 1)
            ts        = lh_score
            ma50_buf  = (ma50[c] - closes[c]) / ma50[c] if not np.isnan(ma50[c]) else 0.0
            p         = estimate_p_win(rr, ts, stop_pct, ma50_buf)
            kw        = kelly_fraction(p, rr)

            signals.append({
                'type': 'short', 'pivot_idx': int(row['pivot_idx']),
                'confirm_idx': c, 'entry_idx': e_idx,
                'entry_date': df.index[e_idx], 'stop': stop,
                'natural_target': float(tgt), 'rr': float(rr),
                'trend_strength': float(ts), 'p_win': float(p),
                'kelly_w': float(kw),
            })

    return signals


# ── Portfolio Backtest ────────────────────────────────────────────────────────

def run_portfolio_backtest(all_signals, all_data):
    """
    Kelly-weighted, fully-deployed portfolio backtest.

    Sizing:
      • Each day, new signals are selected (by RR) to fill open slots.
      • Their kelly_w values are normalised so the sum of new allocations
        equals exactly the currently undeployed equity → 100 % deployment.
      • Hard caps: MIN_ALLOC_PCT ≤ each position ≤ MAX_ALLOC_PCT of total equity.

    Equity = INITIAL + realised_pnl + sum(unrealised_pnl of open positions).
    """
    all_dates = sorted(set.union(*[set(df.index) for df in all_data.values()]))
    nd        = len(all_dates)

    pa    = {}; d_to_b = {}
    for tkr, df in all_data.items():
        pa[tkr]     = {'open': df['open'].values, 'high': df['high'].values,
                       'low':  df['low'].values,  'close': df['close'].values}
        d_to_b[tkr] = {d: i for i, d in enumerate(df.index)}

    sig_by_date = defaultdict(list)
    for s in all_signals:
        sig_by_date[s['entry_date']].append(s)

    realized_pnl = 0.0
    positions    = {}       # {ticker: pos_dict}
    trades       = []
    equity_curve = np.full(nd, INITIAL_CAPITAL)
    util_curve   = np.zeros(nd)   # deployed fraction each day

    def current_equity(date):
        eq = INITIAL_CAPITAL + realized_pnl
        for tkr, pos in positions.items():
            bi = d_to_b[tkr].get(date)
            if bi is None: continue
            cp = pa[tkr]['close'][bi]
            eq += (cp - pos['entry']) * pos['shares'] if pos['type'] == 'long' \
                  else (pos['entry'] - cp) * pos['shares']
        return eq

    def deployed_value(date):
        """Mark-to-market value of all open positions."""
        val = 0.0
        for tkr, pos in positions.items():
            bi = d_to_b[tkr].get(date)
            if bi is None:
                val += pos['entry'] * pos['shares']
                continue
            cp = pa[tkr]['close'][bi]
            val += cp * pos['shares']
        return val

    for di, date in enumerate(all_dates):

        # ── Exits ──
        to_close = []
        for tkr, pos in positions.items():
            bi = d_to_b[tkr].get(date)
            if bi is None: continue
            hi_p, lo_p = pa[tkr]['high'][bi], pa[tkr]['low'][bi]

            ep = reason = None
            if pos['type'] == 'long':
                if lo_p <= pos['stop']:     ep, reason = pos['stop']   * (1-COST_BPS), 'stop'
                elif hi_p >= pos['target']: ep, reason = pos['target'] * (1-COST_BPS), 'target'
            else:
                if hi_p >= pos['stop']:     ep, reason = pos['stop']   * (1+COST_BPS), 'stop'
                elif lo_p <= pos['target']: ep, reason = pos['target'] * (1+COST_BPS), 'target'
            if reason:
                pnl = (ep - pos['entry']) * pos['shares'] if pos['type'] == 'long' \
                      else (pos['entry'] - ep) * pos['shares']
                realized_pnl += pnl
                trades.append({**pos, 'exit_date': date, 'exit_price': ep,
                               'exit_di': di, 'pnl': pnl, 'exit_reason': reason})
                to_close.append(tkr)
        for tkr in to_close:
            del positions[tkr]

        eq = current_equity(date)
        equity_curve[di] = eq

        # ── Entries ──
        if date in sig_by_date:
            n_slots     = MAX_POSITIONS - len(positions)
            candidates  = sorted(sig_by_date[date], key=lambda s: -s['rr'])
            valid = [s for s in candidates
                     if s['ticker'] not in positions
                     and d_to_b[s['ticker']].get(date) is not None][:n_slots]

            if valid:
                dep   = deployed_value(date)
                avail = max(0.0, eq - dep)

                kws    = np.array([s['kelly_w'] for s in valid], dtype=float)
                if kws.sum() > 0: kws /= kws.sum()
                allocs = kws * avail

                min_abs = eq * MIN_ALLOC_PCT
                max_abs = eq * MAX_ALLOC_PCT
                allocs  = np.clip(allocs, min_abs, max_abs)
                if allocs.sum() > 0:
                    allocs = allocs / allocs.sum() * min(avail, allocs.sum())

                for sig, alloc in zip(valid, allocs):
                    if alloc < eq * MIN_ALLOC_PCT * 0.5: continue
                    tkr      = sig['ticker']
                    bi       = d_to_b[tkr][date]
                    raw_open = pa[tkr]['open'][bi]
                    ep       = raw_open * (1 + COST_BPS) if sig['type'] == 'long' \
                               else raw_open * (1 - COST_BPS)
                    risk     = max(abs(ep - sig['stop']), ep * MIN_RISK_PCT)
                    tgt      = sig['natural_target']

                    if sig['type'] == 'long':
                        if tgt <= ep: tgt = ep + 2 * risk
                        if (tgt - ep) / risk < 1.0: continue
                    else:
                        if tgt >= ep: tgt = ep - 2 * risk
                        if (ep - tgt) / risk < 1.0: continue

                    shares = alloc / ep
                    positions[tkr] = {
                        'ticker':    tkr,       'type':    sig['type'],
                        'entry_date': date,     'entry_di': di,
                        'entry':     ep,        'stop':    sig['stop'],
                        'target':    tgt,       'shares':  shares,
                        'alloc_pct': alloc / eq,'rr':      sig['rr'],
                        'p_win':     sig['p_win'], 'kelly_w': alloc / eq,
                        'trend_str': sig['trend_strength'],
                    }

        # Utilisation = deployed / equity
        dep = deployed_value(date)
        util_curve[di] = dep / max(eq, 1)

    # Force-close remaining positions at end
    last_date = all_dates[-1]
    for tkr, pos in list(positions.items()):
        bi = d_to_b[tkr].get(last_date)
        if bi is None: continue
        ep  = pa[tkr]['close'][bi]
        pnl = (ep * (1-COST_BPS) - pos['entry']) * pos['shares'] if pos['type']=='long' \
              else (pos['entry'] - ep * (1+COST_BPS)) * pos['shares']
        realized_pnl += pnl
        trades.append({**pos, 'exit_date': last_date, 'exit_price': ep,
                       'exit_di': nd-1, 'pnl': pnl, 'exit_reason': 'eod'})
    equity_curve[-1] = INITIAL_CAPITAL + realized_pnl

    return pd.DataFrame(trades) if trades else pd.DataFrame(), \
           equity_curve, util_curve, all_dates


# ── Stats ─────────────────────────────────────────────────────────────────────

def compute_stats(trades_df, equity_curve, util_curve):
    if trades_df.empty: return {'Note': 'No trades generated'}
    final   = equity_curve[-1]
    total_r = (final - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
    n       = len(trades_df)
    wins    = trades_df[trades_df['pnl'] > 0]
    losses  = trades_df[trades_df['pnl'] <= 0]
    wr      = len(wins) / n * 100
    gp      = wins['pnl'].sum(); gl = abs(losses['pnl'].sum()) if not losses.empty else 1e-9
    pf      = gp / gl
    peak    = np.maximum.accumulate(equity_curve)
    dd      = (equity_curve - peak) / peak * 100; max_dd = dd.min()
    rets    = pd.Series(equity_curve).pct_change().dropna()
    sharpe  = rets.mean() / rets.std() * np.sqrt(252) if rets.std() > 0 else 0
    years   = len(equity_curve) / 252
    ann_ret = ((final / INITIAL_CAPITAL) ** (1/years) - 1) * 100
    calmar  = ann_ret / abs(max_dd) if max_dd != 0 else 0
    hold    = (trades_df['exit_di'] - trades_df['entry_di']).mean() \
              if 'entry_di' in trades_df.columns else 0
    return {
        'Total Return %':       round(total_r, 2),
        'Annualised Return %':  round(ann_ret, 2),
        'Final Equity $':       round(final, 2),
        'Total Trades':         n,
        'Win Rate %':           round(wr, 2),
        'Avg Win $':            round(wins['pnl'].mean(), 2)   if not wins.empty   else 0,
        'Avg Loss $':           round(losses['pnl'].mean(), 2) if not losses.empty else 0,
        'Profit Factor':        round(pf, 2),
        'Max Drawdown %':       round(max_dd, 2),
        'Sharpe Ratio':         round(sharpe, 2),
        'Calmar Ratio':         round(calmar, 2),
        'Long Trades':          int((trades_df['type'] == 'long').sum()),
        'Short Trades':         int((trades_df['type'] == 'short').sum()),
        'Targets Hit':          int((trades_df['exit_reason'] == 'target').sum()),
        'Stops Hit':            int((trades_df['exit_reason'] == 'stop').sum()),
        'Avg Hold (days)':      round(hold, 1),
        'Avg RR at signal':     round(trades_df['rr'].mean(), 2),
        'Avg p_win (est)':      round(trades_df['p_win'].mean(), 3) \
                                if 'p_win' in trades_df.columns else 'N/A',
        'Avg Kelly alloc %':    round(trades_df['kelly_w'].mean()*100, 1) \
                                if 'kelly_w' in trades_df.columns else 'N/A',
        'Avg Deployment %':     round(util_curve.mean()*100, 1),
        'Unique Tickers':       trades_df['ticker'].nunique(),
    }


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_results(trades_df, equity_curve, util_curve, all_dates, spy_df):
    xs = np.arange(len(all_dates))

    # ── Figure 1: equity + drawdown + utilisation + monthly returns ──────────
    fig1 = plt.figure(figsize=(22, 16))
    gs   = GridSpec(4, 1, height_ratios=[3, 1, 0.8, 1.5], hspace=0.1, figure=fig1)
    ax1, ax2, ax3, ax4 = (fig1.add_subplot(gs[i]) for i in range(4))

    ax1.plot(xs, equity_curve, color='#003399', lw=1.8, label='Strategy', zorder=3)

    # SPY benchmark
    if spy_df is not None:
        d_to_i = {d: i for i, d in enumerate(all_dates)}
        spy_eq  = np.full(len(all_dates), np.nan)
        base    = spy_df['close'].iloc[0]
        for d, v in spy_df['close'].items():
            if d in d_to_i: spy_eq[d_to_i[d]] = v / base * INITIAL_CAPITAL
        for i in range(1, len(spy_eq)):
            if np.isnan(spy_eq[i]): spy_eq[i] = spy_eq[i-1]
        ax1.plot(xs, spy_eq, color='#888888', lw=1.2, ls='--',
                 label='SPY Buy & Hold', zorder=2)

    ax1.fill_between(xs, equity_curve, INITIAL_CAPITAL,
                     where=equity_curve >= INITIAL_CAPITAL, alpha=0.10, color='green')
    ax1.fill_between(xs, equity_curve, INITIAL_CAPITAL,
                     where=equity_curve < INITIAL_CAPITAL,  alpha=0.10, color='red')
    ax1.axhline(INITIAL_CAPITAL, color='grey', lw=0.8, ls=':')
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:,.0f}'))
    ax1.set_ylabel('Portfolio Equity ($)', fontsize=11)
    direction = "Long Only" if LONG_ONLY else "Long + Short"
    ax1.set_title(
        f'NYSE Universe Swing Strategy  |  N={N}  |  Max {MAX_POSITIONS} positions  |  '
        f'Kelly-weighted  |  {direction}  |  {START_DATE} → {END_DATE}',
        fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10); ax1.grid(True, alpha=0.25)

    # Drawdown
    peak = np.maximum.accumulate(equity_curve)
    dd   = (equity_curve - peak) / peak * 100
    ax2.fill_between(xs, dd, 0, alpha=0.5, color='crimson')
    ax2.plot(xs, dd, color='darkred', lw=0.7)
    ax2.set_ylabel('Drawdown %', fontsize=10)
    ax2.grid(True, alpha=0.2); ax2.tick_params(labelbottom=False)

    # Capital utilisation
    ax3.fill_between(xs, util_curve * 100, 0, alpha=0.4, color='steelblue')
    ax3.plot(xs, util_curve * 100, color='navy', lw=0.8)
    ax3.set_ylim(0, 105)
    ax3.set_ylabel('Deployed %', fontsize=10)
    ax3.axhline(util_curve.mean()*100, color='orange', lw=1.0, ls='--',
                label=f"Mean {util_curve.mean()*100:.0f}%")
    ax3.legend(fontsize=8, loc='upper right')
    ax3.grid(True, alpha=0.2); ax3.tick_params(labelbottom=False)

    # Monthly returns
    eq_s    = pd.Series(equity_curve, index=all_dates)
    monthly = eq_s.resample('ME').last().pct_change().dropna() * 100
    colors  = ['#009944' if v >= 0 else '#cc2222' for v in monthly.values]
    ax4.bar(range(len(monthly)), monthly.values, color=colors, alpha=0.75, width=0.8)
    ax4.axhline(0, color='black', lw=0.6)
    ax4.set_ylabel('Monthly Ret %', fontsize=10)
    step4 = max(1, len(monthly)//14)
    ax4.set_xticks(range(0, len(monthly), step4))
    ax4.set_xticklabels([d.strftime('%b %y') for d in list(monthly.index)[::step4]],
                        rotation=40, ha='right', fontsize=8)
    ax4.grid(True, alpha=0.2, axis='y')

    step  = max(1, len(all_dates)//14)
    ticks = list(range(0, len(all_dates), step))
    for ax in (ax1, ax2, ax3):
        ax.set_xticks(ticks)
        ax.set_xticklabels([all_dates[t].strftime('%b %Y') for t in ticks],
                           rotation=40, ha='right', fontsize=8)
    ax1.tick_params(labelbottom=False); ax2.tick_params(labelbottom=False)
    for ax in (ax1, ax2, ax3): ax.set_xlim(0, len(all_dates)-1)

    fig1.savefig('swing_nyse_equity.png', dpi=150, bbox_inches='tight')
    print("  Saved → swing_nyse_equity.png")
    plt.close(fig1)

    if trades_df.empty: return

    # ── Figure 2: trade analytics ─────────────────────────────────────────────
    fig2, axes = plt.subplots(2, 3, figsize=(20, 10))
    fig2.suptitle('NYSE Universe Swing Strategy — Trade Analytics', fontsize=14, fontweight='bold')

    # Top 15 tickers by trade count
    tc = trades_df['ticker'].value_counts().head(15)
    axes[0,0].barh(tc.index[::-1], tc.values[::-1], color='steelblue', alpha=0.8)
    axes[0,0].set_title('Top 15 Most Traded Tickers'); axes[0,0].set_xlabel('# Trades')
    axes[0,0].grid(True, alpha=0.2, axis='x')

    # P&L distribution
    axes[0,1].hist(trades_df['pnl'], bins=50, color='steelblue', edgecolor='white', alpha=0.8)
    axes[0,1].axvline(0, color='red', lw=1.2, ls='--')
    axes[0,1].axvline(trades_df['pnl'].mean(), color='lime', lw=1.5, ls='--',
                      label=f"Mean ${trades_df['pnl'].mean():.0f}")
    axes[0,1].set_title('P&L Distribution'); axes[0,1].set_xlabel('P&L ($)')
    axes[0,1].legend(fontsize=8); axes[0,1].grid(True, alpha=0.2)

    # Kelly weight vs actual p_win scatter (signal quality)
    if 'p_win' in trades_df.columns and 'kelly_w' in trades_df.columns:
        won = trades_df['pnl'] > 0
        axes[0,2].scatter(trades_df.loc[~won, 'p_win'], trades_df.loc[~won, 'kelly_w']*100,
                          alpha=0.3, s=15, color='red',   label='Loss')
        axes[0,2].scatter(trades_df.loc[won,  'p_win'], trades_df.loc[won,  'kelly_w']*100,
                          alpha=0.3, s=15, color='green', label='Win')
        axes[0,2].set_xlabel('Estimated p_win'); axes[0,2].set_ylabel('Kelly Alloc %')
        axes[0,2].set_title('Kelly Sizing vs Estimated Win Prob')
        axes[0,2].legend(fontsize=8); axes[0,2].grid(True, alpha=0.2)

    # Win rate by direction
    for i, (lbl, sub) in enumerate([('Long',  trades_df[trades_df['type']=='long']),
                                     ('Short', trades_df[trades_df['type']=='short'])]):
        if len(sub) == 0: continue
        wr = (sub['pnl'] > 0).mean() * 100
        axes[1,0].bar([i*2, i*2+1], [wr, 100-wr], color=['#009944','#cc2222'],
                      alpha=0.8, width=0.8)
        axes[1,0].text(i*2,   wr+1,     f'{wr:.0f}%', ha='center', fontsize=9)
        axes[1,0].text(i*2+1, 100-wr+1, f'{100-wr:.0f}%', ha='center', fontsize=9)
    axes[1,0].set_xticks([0.5, 2.5]); axes[1,0].set_xticklabels(['Long','Short'])
    axes[1,0].set_title('Win/Loss Rate by Direction'); axes[1,0].set_ylabel('%')
    axes[1,0].legend(handles=[mpatches.Patch(color='#009944', label='Win'),
                               mpatches.Patch(color='#cc2222', label='Loss')], fontsize=8)
    axes[1,0].grid(True, alpha=0.2, axis='y')

    # Hold duration
    if 'entry_di' in trades_df.columns:
        hold = trades_df['exit_di'] - trades_df['entry_di']
        axes[1,1].hist(hold, bins=40, color='purple', edgecolor='white', alpha=0.8)
        axes[1,1].axvline(hold.mean(), color='gold', lw=1.5, ls='--',
                          label=f"Mean {hold.mean():.0f}d")
        axes[1,1].set_title('Trade Duration (days)'); axes[1,1].set_xlabel('Days Held')
        axes[1,1].legend(fontsize=8); axes[1,1].grid(True, alpha=0.2)

    # Top/bottom P&L by ticker
    by_tkr   = trades_df.groupby('ticker')['pnl'].sum().sort_values()
    combined = pd.concat([by_tkr.head(10), by_tkr.tail(10)]).sort_values()
    c_colors = ['#cc2222' if v < 0 else '#009944' for v in combined.values]
    axes[1,2].barh(combined.index, combined.values, color=c_colors, alpha=0.8)
    axes[1,2].axvline(0, color='black', lw=0.8)
    axes[1,2].set_title('Top/Bottom Cumulative P&L by Ticker')
    axes[1,2].set_xlabel('Total P&L ($)'); axes[1,2].grid(True, alpha=0.2, axis='x')

    fig2.tight_layout()
    fig2.savefig('swing_nyse_analysis.png', dpi=150, bbox_inches='tight')
    print("  Saved → swing_nyse_analysis.png")
    plt.close(fig2)

    # ── Figure 3: Kelly sizing analysis ──────────────────────────────────────
    if 'p_win' in trades_df.columns:
        fig3, axes3 = plt.subplots(1, 3, figsize=(18, 5))
        fig3.suptitle('Kelly Sizing Analysis', fontsize=13, fontweight='bold')

        # Kelly allocation distribution
        axes3[0].hist(trades_df['kelly_w']*100, bins=30, color='darkorange',
                      edgecolor='white', alpha=0.85)
        axes3[0].set_title('Kelly Allocation Distribution')
        axes3[0].set_xlabel('Allocation per Trade (% of equity)')
        axes3[0].axvline(trades_df['kelly_w'].mean()*100, color='navy', lw=1.5, ls='--',
                         label=f"Mean {trades_df['kelly_w'].mean()*100:.1f}%")
        axes3[0].legend(fontsize=9); axes3[0].grid(True, alpha=0.2)

        # Trend strength distribution
        if 'trend_str' in trades_df.columns:
            axes3[1].hist(trades_df['trend_str'], bins=20, color='teal',
                          edgecolor='white', alpha=0.85)
            axes3[1].set_title('Trend Strength at Entry')
            axes3[1].set_xlabel('Trend Strength Score (0–1)')
            axes3[1].grid(True, alpha=0.2)

        # p_win bucket performance
        if 'p_win' in trades_df.columns:
            trades_df['p_bucket'] = pd.cut(trades_df['p_win'],
                                           bins=[0.2,0.35,0.40,0.45,0.50,0.65],
                                           labels=['≤35%','35–40%','40–45%',
                                                   '45–50%','>50%'])
            bucket_wr = trades_df.groupby('p_bucket', observed=True)['pnl'].apply(
                lambda x: (x > 0).mean() * 100)
            bucket_n  = trades_df.groupby('p_bucket', observed=True).size()
            axes3[2].bar(bucket_wr.index, bucket_wr.values, color='steelblue', alpha=0.8)
            for i, (label, wr_val) in enumerate(bucket_wr.items()):
                n = bucket_n.get(label, 0)
                axes3[2].text(i, wr_val+1, f'n={n}', ha='center', fontsize=8)
            axes3[2].axhline(50, color='red', lw=1, ls='--', label='50% WR')
            axes3[2].set_title('Actual Win Rate by Estimated p_win Bucket')
            axes3[2].set_xlabel('Estimated p_win'); axes3[2].set_ylabel('Actual Win Rate %')
            axes3[2].legend(fontsize=8); axes3[2].grid(True, alpha=0.2, axis='y')

        fig3.tight_layout()
        fig3.savefig('swing_nyse_kelly.png', dpi=150, bbox_inches='tight')
        print("  Saved → swing_nyse_kelly.png")
        plt.close(fig3)


# ── Main ──────────────────────────────────────────────────────────────────────

def run():
    t0 = time.time()
    print_benchmark()
    print("=" * 68)
    print("  NYSE Universe  |  Swing Backtest  |  Kelly Position Sizing")
    print(f"  {START_DATE} → {END_DATE}")
    direction = "Long Only" if LONG_ONLY else "Long + Short"
    print(f"  N={N} | Cost={COST_BPS*100:.1f}% | MaxPos={MAX_POSITIONS} | "
          f"MinRR={MIN_RR} | MaxEntryRisk={MAX_ENTRY_RISK_PCT*100:.0f}% | {direction}")
    print(f"  Kelly: half={HALF_KELLY} | base_p={BASE_WIN_RATE} | "
          f"alloc=[{MIN_ALLOC_PCT*100:.0f}%,{MAX_ALLOC_PCT*100:.0f}%]")
    print("  NOTE: uses current NYSE listing — survivorship bias present")
    print("=" * 68)

    print("\n[1] NYSE tickers ...")
    tickers = get_nyse_tickers()

    print(f"\n[2] Downloading {len(tickers)} tickers ...")
    all_data = download_batch(tickers, START_DATE, END_DATE)
    spy_df   = all_data.get('SPY', None)

    print(f"\n[3] Processing swings & signals for {len(all_data)} tickers ...")
    all_signals = []; skipped = 0
    for tkr, df in all_data.items():
        try:
            shi, sli = detect_swings(df)
            if len(shi) < 3 or len(sli) < 3: skipped += 1; continue
            sh_df, sl_df = classify_swings(df, shi, sli)
            df           = assign_trend(df, sh_df, sl_df)
            df           = detect_breaks(df, sh_df, sl_df)
            all_data[tkr]= df
            sigs         = generate_signals(df, sh_df, sl_df)
            for s in sigs: s['ticker'] = tkr
            all_signals.extend(sigs)
        except Exception:
            skipped += 1

    l = sum(1 for s in all_signals if s['type'] == 'long')
    s = sum(1 for s in all_signals if s['type'] == 'short')
    print(f"  {len(all_data)-skipped} processed | {len(all_signals)} signals "
          f"({l} long, {s} short) | {skipped} skipped")
    if all_signals:
        avg_kw = np.mean([s['kelly_w'] for s in all_signals])
        avg_pw = np.mean([s['p_win']   for s in all_signals])
        print(f"  Avg signal kelly_w={avg_kw*100:.1f}%  avg p_win={avg_pw:.3f}")

    print(f"\n[4] Portfolio backtest ...")
    trades_df, equity_curve, util_curve, all_dates = \
        run_portfolio_backtest(all_signals, all_data)
    n_tkr = trades_df['ticker'].nunique() if not trades_df.empty else 0
    print(f"  Executed {len(trades_df)} trades across {n_tkr} unique tickers")

    stats = compute_stats(trades_df, equity_curve, util_curve)
    print(f"\n{'─'*55}")
    print("  PERFORMANCE")
    print(f"{'─'*55}")
    for k, v in stats.items():
        print(f"  {k:<32} {v}")

    print(f"\n[5] Charts ...")
    plot_results(trades_df, equity_curve, util_curve, all_dates, spy_df)

    if not trades_df.empty:
        cols = [c for c in ['ticker','type','entry_date','exit_date','entry',
                             'exit_price','stop','target','pnl','rr',
                             'p_win','kelly_w','alloc_pct','trend_str','exit_reason']
                if c in trades_df.columns]
        trades_df[cols].round(4).to_csv('swing_nyse_trades.csv', index=False)
        print("  Saved → swing_nyse_trades.csv")

    print(f"\n  Runtime: {time.time()-t0:.0f}s")
    return trades_df, equity_curve, stats


def sweep_base_win_rate():
    """Download once, sweep BASE_WIN_RATE values, report Sharpe/Return for each."""
    global BASE_WIN_RATE
    import sys
    t0 = time.time()

    print("\n" + "="*65)
    print("  BASE_WIN_RATE SWEEP  |  NYSE  |  N=3, EV ranking, trailing stop")
    print("="*65)

    print("\n[1] Building NYSE universe ...")
    tickers = get_nyse_tickers()

    print(f"\n[2] Downloading {len(tickers)} tickers ...")
    all_data_raw = download_batch(tickers, START_DATE, END_DATE)

    print("  Fetching SPY benchmark ...", end=' ')
    try:
        spy_raw = yf.download('SPY', start=START_DATE, end=END_DATE,
                              auto_adjust=True, progress=False)
        spy_raw.columns = [c.lower() if isinstance(c,str) else c[0].lower()
                           for c in spy_raw.columns]
        spy_df = spy_raw.dropna()
        print(f"OK ({len(spy_df)} bars)")
    except Exception as e:
        print(f"Failed: {e}"); spy_df = None

    # Process swings once (signals regenerated per sweep value)
    print(f"\n[3] Processing swing structure ...")
    swing_cache = {}; skipped = 0
    for tkr, df in all_data_raw.items():
        try:
            shi, sli = detect_swings(df)
            if len(shi) < 3 or len(sli) < 3: skipped += 1; continue
            sh_df, sl_df = classify_swings(df, shi, sli)
            df           = assign_trend(df, sh_df, sl_df)
            df           = detect_breaks(df, sh_df, sl_df)
            swing_cache[tkr] = (df, sh_df, sl_df)
        except Exception:
            skipped += 1
    print(f"  {len(swing_cache)} tickers cached | {skipped} skipped")

    values = [0.20, 0.25, 0.28, 0.30, 0.32, 0.35, 0.38, 0.40, 0.45]
    results = []

    print(f"\n[4] Sweeping BASE_WIN_RATE ...")
    print(f"  {'BWR':>5}  {'AvgPwin':>8}  {'Return%':>9}  {'Sharpe':>7}  {'MaxDD%':>8}  {'WR%':>6}  {'Trades':>7}")
    print(f"  {'─'*5}  {'─'*8}  {'─'*9}  {'─'*7}  {'─'*8}  {'─'*6}  {'─'*7}")

    for bwr in values:
        BASE_WIN_RATE = bwr
        all_signals = []
        all_data_proc = {}
        for tkr, (df, sh_df, sl_df) in swing_cache.items():
            sigs = generate_signals(df, sh_df, sl_df)
            for s in sigs: s['ticker'] = tkr
            all_signals.extend(sigs)
            all_data_proc[tkr] = df

        trades_df, eq_curve, util_curve, all_dates = \
            run_portfolio_backtest(all_signals, all_data_proc)
        stats = compute_stats(trades_df, eq_curve, util_curve)

        ret  = float(stats.get('Total Return %', 0))
        shr  = float(stats.get('Sharpe Ratio', 0))
        mdd  = float(stats.get('Max Drawdown %', 0))
        wr   = float(stats.get('Win Rate %', 0))
        ntrd = len(trades_df)
        apw  = np.mean([s['p_win'] for s in all_signals]) if all_signals else 0

        results.append({'bwr': bwr, 'ret': ret, 'sharpe': shr, 'mdd': mdd, 'wr': wr})
        marker = ' ◄' if shr == max(r['sharpe'] for r in results) else ''
        print(f"  {bwr:>5.2f}  {apw:>8.3f}  {ret:>+9.2f}  {shr:>7.3f}  "
              f"{mdd:>+8.2f}  {wr:>6.2f}  {ntrd:>7}{marker}")

    best = max(results, key=lambda r: r['sharpe'])
    print(f"\n  Best: BASE_WIN_RATE={best['bwr']:.2f}  "
          f"Return={best['ret']:+.2f}%  Sharpe={best['sharpe']:.3f}  MaxDD={best['mdd']:+.2f}%")
    print(f"  Sweep runtime: {time.time()-t0:.0f}s")
    return best['bwr']


if __name__ == '__main__':
    import sys
    if '--sweep' in sys.argv:
        best = sweep_base_win_rate()
        print(f"\n  → Set BASE_WIN_RATE = {best:.2f} in config for production run.")
    else:
        run()
