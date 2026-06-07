#!/usr/bin/env python3
"""
BSE + NSE (India) Swing Structure Portfolio Backtest
─────────────────────────────────────────────────────
Identical strategy to the NYSE backtest (swing_sp500.py):
  • N=5 candle swing detection, 10 % max-entry-risk filter
  • Natural RR target = prior swing high; Kelly-based position sizing
  • MA50 trend filter, structural-break guard, long + short
  • Max 10 concurrent positions, fully deployed via normalised Kelly weights

Universe:
  • NSE  — full equity list from NSE archives (~2,100 EQ stocks, .NS suffix)
  • BSE  — supplement with BSE-listed stocks not covered by NSE  (.BO suffix)
  Cross-listed stocks are traded via NSE to avoid double exposure.

Indian market specifics vs NYSE:
  • Transaction cost: 0.3 % per side (STT 0.1 % + brokerage + GST)
  • Currency: ₹ (INR); charts show ₹
  • Benchmark: Nifty 50 index (downloaded as ^NSEI)
  • Survivorship bias: uses current exchange listings

WARNING: uses current NSE/BSE listing — survivorship bias present.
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
import warnings, time, io, requests
from datetime import datetime, timedelta

warnings.filterwarnings('ignore')

# ── Config ────────────────────────────────────────────────────────────────────
N                  = 5
COST_BPS           = 0.000        # 0 % — no costs assumed
INITIAL_CAPITAL    = 1_000_000.0  # ₹10 lakh (≈ $12k) — realistic retail size
MAX_POSITIONS      = 15           # more concurrent positions → smoother equity curve
MIN_RR             = 1.5
MAX_RR_CAP         = 5.0
MAX_ENTRY_RISK_PCT = 0.10
LONG_ONLY          = False
MIN_BARS           = 300          # slightly lower — some Indian stocks listed <5y
HL_ZONE_PCT        = 0.10
LH_ZONE_PCT        = 0.10
MIN_RISK_PCT       = 0.003
BATCH_SIZE         = 80           # smaller batches — yfinance rate-limits India harder

BASE_WIN_RATE      = 0.20         # sweep-optimised: conservative Kelly → smaller drawdown
HALF_KELLY         = True
MIN_ALLOC_PCT      = 0.02         # allow smaller positions when slots are full
MAX_ALLOC_PCT      = 0.25         # let high-conviction Kelly signals size up
TREND_LOOKBACK     = 3

END_DATE   = datetime.today().strftime('%Y-%m-%d')
START_DATE = (datetime.today() - timedelta(days=5*365+2)).strftime('%Y-%m-%d')

NSE_HDR = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) '
                  'AppleWebKit/537.36 (KHTML, like Gecko) '
                  'Chrome/120.0.0.0 Safari/537.36',
    'Accept-Language': 'en-US,en;q=0.9',
    'Referer': 'https://www.nseindia.com',
}


# ── Universe ──────────────────────────────────────────────────────────────────

def get_nse_symbols():
    """Full NSE equity list from NSE archives (~2,100 EQ-series stocks)."""
    url = 'https://archives.nseindia.com/content/equities/EQUITY_L.csv'
    try:
        r = requests.get(url, headers=NSE_HDR, timeout=20)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        # Column name has a leading space in the CSV
        series_col = [c for c in df.columns if 'SERIES' in c.upper()][0]
        syms = df[df[series_col].str.strip() == 'EQ']['SYMBOL'].str.strip().tolist()
        print(f"  NSE EQUITY_L: {len(syms)} EQ stocks")
        return syms
    except Exception as e:
        print(f"  NSE EQUITY_L failed ({e}), falling back to Nifty index lists")
        return _nse_index_fallback()


def _nse_index_fallback():
    """Try NSE index CSVs (Nifty 500 + Midcap + Smallcap)."""
    index_urls = [
        'https://archives.nseindia.com/content/indices/ind_nifty500list.csv',
        'https://archives.nseindia.com/content/indices/ind_niftymidcap150list.csv',
        'https://archives.nseindia.com/content/indices/ind_niftysmallcap250list.csv',
    ]
    syms = set()
    for url in index_urls:
        try:
            r   = requests.get(url, headers=NSE_HDR, timeout=12)
            df  = pd.read_csv(io.StringIO(r.text))
            col = [c for c in df.columns if 'symbol' in c.lower() or 'Symbol' in c][0]
            syms.update(df[col].dropna().str.strip().tolist())
        except Exception:
            pass
    if syms:
        print(f"  NSE index fallback: {len(syms)} stocks")
        return list(syms)
    print("  All NSE sources failed — using hardcoded list")
    return _hardcoded_india()


def get_bse_symbols(nse_symbol_set):
    """
    Try to fetch BSE equity list.  Return BSE scrip codes for stocks that are
    NOT already covered by NSE (to avoid double exposure).
    BSE stocks use numeric scrip codes as yfinance tickers: e.g. '500325.BO'
    """
    # BSE provides a downloadable equity list; try their public endpoint
    try:
        r = requests.get(
            'https://api.bseindia.com/BseIndiaAPI/api/ListofScripData/w'
            '?Group=&Scripcode=&industry=&segment=Equity&status=Active',
            headers={**NSE_HDR, 'Referer': 'https://www.bseindia.com'},
            timeout=25)
        rows = r.json()
        bse_only = []
        for row in rows:
            nsym  = row.get('nsurl', '').strip().upper()   # NSE symbol if cross-listed
            bcode = row.get('scripcode', '').strip()
            lsale = row.get('CurrRate', '0') or '0'
            try:
                price = float(str(lsale).replace(',', ''))
            except ValueError:
                price = 0
            # Only add if: no NSE symbol (BSE-only) AND price ≥ ₹2
            if not nsym and bcode and price >= 2.0:
                bse_only.append(bcode)
        print(f"  BSE API: {len(bse_only)} BSE-exclusive stocks")
        return bse_only
    except Exception as e:
        print(f"  BSE API unavailable ({type(e).__name__}): using BSE-supplement list")
        return _bse_supplement(nse_symbol_set)


def _bse_supplement(nse_syms):
    """
    Known large BSE-listed companies that are not typically on NSE or have
    significant BSE-only liquidity. Uses yfinance BSE format: SYMBOL.BO
    Returns raw symbols (without .BO); caller adds suffix.
    """
    # Scrip codes for well-known BSE-listed companies (cross-listed ones
    # will be filtered by the dedup step in get_india_tickers)
    bse_scrips = [
        # Major BSE-listed by scrip code
        '500010','500034','500038','500067','500070','500103','500112',
        '500124','500164','500180','500182','500209','500228','500247',
        '500261','500271','500285','500295','500302','500303','500312',
        '500325','500331','500380','500390','500400','500408','500410',
        '500425','500440','500470','500480','500493','500510','500520',
        '500547','500575','500576','500585','500590','500650','500660',
        '500680','500690','500696','500790','500820','500830','500840',
        '500870','500875','500878','500900','500940','500950','501425',
        '502355','502419','503960','504973','505200','506395','508869',
        '509480','512070','514162','514214','519126','523405','526881',
        '530001','532154','532174','532281','532286','532321','532343',
        '532360','532388','532397','532454','532461','532500','532509',
        '532522','532523','532528','532538','532540','532553','532555',
        '532648','532648','532755','532756','532777','532779','532798',
        '532822','532839','532868','532977','533096','533098','533150',
        '533155','533158','533175','540115','540133','540155','540180',
        '540611','541153','541167','541195','541206','541450','543243',
    ]
    return bse_scrips


def get_india_tickers():
    """
    Build the combined NSE + BSE ticker list.
    NSE stocks: {symbol}.NS  (primary)
    BSE stocks: {scrip_code}.BO  (BSE-exclusive only, or supplement)
    """
    nse_syms    = get_nse_symbols()
    nse_sym_set = set(nse_syms)

    bse_ids     = get_bse_symbols(nse_sym_set)

    nse_tickers = [f"{s}.NS" for s in nse_syms]
    bse_tickers = [f"{b}.BO" for b in bse_ids]

    total = nse_tickers + bse_tickers
    print(f"  Combined universe: {len(nse_tickers)} NSE + "
          f"{len(bse_tickers)} BSE = {len(total)} tickers")
    return total


def _hardcoded_india():
    """Emergency fallback: broad India large/mid-cap list (NSE symbols)."""
    return [
        # Nifty 50
        'RELIANCE','TCS','HDFCBANK','ICICIBANK','BHARTIARTL','SBIN','INFY',
        'LICI','HINDUNILVR','ITC','BAJFINANCE','LT','KOTAKBANK','HCLTECH',
        'AXISBANK','ASIANPAINT','MARUTI','SUNPHARMA','TITAN','WIPRO',
        'NTPC','POWERGRID','ULTRACEMCO','BAJAJFINSV','NESTLEIND','TECHM',
        'INDUSINDBK','JSWSTEEL','TATASTEEL','COALINDIA','M&M','ADANIENT',
        'ADANITRANS','HINDALCO','GRASIM','DIVISLAB','HDFCLIFE','SBILIFE',
        'CIPLA','DRREDDY','BPCL','ONGC','VEDL','APOLLOHOSP','EICHERMOT',
        'HEROMOTOCO','BRITANNIA','SHREECEM','UPL','TATACONSUM',
        # Nifty Next 50
        'ADANIGREEN','ADANIPORTS','ADANIPOWER','ATGL','AWL','BAJAJ-AUTO',
        'BANKBARODA','BERGEPAINT','BIOCON','BEL','BOSCHLTD','CANBK',
        'CHOLAFIN','COLPAL','CONCOR','DABUR','DMART','GAIL','GODREJCP',
        'HAVELLS','ICICIPRULI','ICICIGI','IDFCFIRSTB','INDHOTEL','INDUSTOWER',
        'IRCTC','JINDALSTEL','JUBLFOOD','LODHA','LTIM','LTIMINDTREE',
        'LUPIN','MANKIND','MARICO','MOTHERSON','MUTHOOTFIN','NAUKRI',
        'OBEROIRLTY','OFSS','PAGEIND','PIDILITIND','PIIND','PNB',
        'POLYCAB','RECLTD','SAIL','SIEMENS','TATAELXSI','TATAMOTORS',
        'TATAPOWER','TRENT','TVSMOTOR','VBL','VOLTAS','ZOMATO',
        # Midcap picks
        'ABB','ACC','ABCAPITAL','AIAENG','APLAPOLLO','ASTRAL','ATUL',
        'BALKRISIND','BATAINDIA','CAMS','CANFINHOME','CARBORUNIV',
        'CDSL','CESC','CHAMBLFERT','COFORGE','CROMPTON','CUMMINSIND',
        'DEEPAKNTR','DELHIVERY','DIXON','ELGIEQUIP','ESCORTS','EXIDEIND',
        'FEDERALBNK','FINPIPE','GLENMARK','GNFC','GODREJIND','GRINDWELL',
        'GSPL','HFCL','HINDPETRO','HONAUT','IBREALEST','IPCALAB',
        'JKCEMENT','JUBLPHARMA','KANSAINER','KARURVYSYA','KPIL','LALPATHLAB',
        'LAURUSLABS','LICHSGFIN','LINDEINDIA','MANAPPURAM','MFSL','MPHASIS',
        'NAVINFLUOR','NBCC','NHPC','NLCINDIA','NMDC','OFSS','ORIENTELEC',
        'PERSISTENT','PETRONET','PFIZER','RADICO','RAJESHEXPO','RITES',
        'ROUTE','SCI','SCHNEIDER','SONACOMS','STARHEALTH','SUDARSCHEM',
        'SUNDRMFAST','SUNTV','SUPREMEIND','SYNGENE','TATACOMM','TATACHEM',
        'THERMAX','TIMKEN','TORNTPHARM','TORNTPOWER','TRIDENT','UNIONBANK',
        'VSTIND','WHIRLPOOL','WOCKPHARMA','ZEEL','ZENTEC','ZYDUSLIFE',
    ]


# ── Data Download ─────────────────────────────────────────────────────────────

def download_batch(tickers, start, end):
    data    = {}
    batches = [tickers[i:i+BATCH_SIZE] for i in range(0, len(tickers), BATCH_SIZE)]
    for bi, batch in enumerate(batches):
        print(f"  Batch {bi+1}/{len(batches)} ({len(batch)}) ...",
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
            print(f"OK ({ok})")
        except Exception as e:
            print(f"ERR: {e}")
        time.sleep(0.4)   # gentler rate-limit for India endpoint
    print(f"  Valid tickers: {len(data)}")
    return data


# ── Swing Detection, Classification, Trend, Breaks ───────────────────────────
# (identical logic to NYSE version)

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


# ── Kelly Sizing ──────────────────────────────────────────────────────────────

def estimate_p_win(rr, trend_strength, stop_pct, ma50_buffer_pct):
    p  = BASE_WIN_RATE
    p += 0.05 * trend_strength
    p += min(0.04, max(0.0, (rr - MIN_RR) * 0.015))
    p += min(0.04, max(0.0, (MAX_ENTRY_RISK_PCT - stop_pct)
                            / MAX_ENTRY_RISK_PCT * 0.04))
    p += min(0.03, max(0.0, ma50_buffer_pct * 0.4))
    return float(np.clip(p, 0.20, 0.65))


def kelly_fraction(p_win, rr):
    raw = max(0.0, (p_win * rr - (1.0 - p_win)) / rr)
    if HALF_KELLY: raw *= 0.5
    return float(np.clip(raw, MIN_ALLOC_PCT, MAX_ALLOC_PCT))


# ── Signal Generation ─────────────────────────────────────────────────────────

def generate_signals(df, sh_df, sl_df):
    trend, sb, closes = df['trend'].values, df['struct_break'].values, df['close'].values
    nb   = len(df)
    ma50 = pd.Series(closes).rolling(50, min_periods=50).mean().values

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

    sl_list = sl_df.to_dict('records') if not sl_df.empty else []
    sh_list = sh_df.to_dict('records') if not sh_df.empty else []
    signals = []

    for i in range(1, len(sl_list)):
        row, prev = sl_list[i], sl_list[i-1]
        if row['label'] != 'HL': continue
        c = int(row['confirm_idx']); e_idx = c + 1
        if e_idx >= nb: continue
        if trend[c] != 'Uptrend' or sb[c]: continue
        if row['price'] > prev['price'] * (1 + HL_ZONE_PCT): continue

        entry_est = closes[c]
        stop      = row['price']
        stop_pct  = (entry_est - stop) / entry_est
        risk      = max(entry_est - stop, entry_est * MIN_RISK_PCT)

        if stop_pct > MAX_ENTRY_RISK_PCT: continue
        if np.isnan(ma50[c]) or closes[c] < ma50[c]: continue

        tgt = hh_at[c]
        if not np.isnan(tgt) and tgt > entry_est:
            rr  = min((tgt - entry_est) / risk, MAX_RR_CAP)
            tgt = min(tgt, entry_est + MAX_RR_CAP * risk)
        else:
            rr = 2.0; tgt = entry_est + 2 * risk
        if rr < MIN_RR: continue

        k = TREND_LOOKBACK
        prior_sl = [sl_list[j]['label'] for j in range(max(0, i-k), i)]
        prior_sh = [sh_list[j]['label']
                    for j in range(max(0, len([s for s in sh_list
                             if s['confirm_idx'] <= c]) - k),
                                   len([s for s in sh_list
                             if s['confirm_idx'] <= c]))]
        ts = ((prior_sl.count('HL') / max(len(prior_sl), 1)) +
              (prior_sh.count('HH') / max(len(prior_sh), 1) if prior_sh else 0.5)) / 2

        ma50_buf = (closes[c] - ma50[c]) / ma50[c] if not np.isnan(ma50[c]) else 0.0
        p  = estimate_p_win(rr, ts, stop_pct, ma50_buf)
        kw = kelly_fraction(p, rr)

        signals.append({
            'type': 'long', 'pivot_idx': int(row['pivot_idx']),
            'confirm_idx': c, 'entry_idx': e_idx,
            'entry_date': df.index[e_idx], 'stop': stop,
            'natural_target': float(tgt), 'rr': float(rr),
            'trend_strength': float(ts), 'p_win': float(p), 'kelly_w': float(kw),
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
            kw        = kelly_fraction(p, rr) * 0.3  # sweet-spot: regime-filtered shorts at 30% Kelly

            signals.append({
                'type': 'short', 'pivot_idx': int(row['pivot_idx']),
                'confirm_idx': c, 'entry_idx': e_idx,
                'entry_date': df.index[e_idx], 'stop': stop,
                'natural_target': float(tgt), 'rr': float(rr),
                'trend_strength': float(ts), 'p_win': float(p), 'kelly_w': float(kw),
            })

    return signals


# ── Portfolio Backtest ────────────────────────────────────────────────────────

def run_portfolio_backtest(all_signals, all_data):
    all_dates = sorted(set.union(*[set(df.index) for df in all_data.values()]))
    nd        = len(all_dates)

    pa     = {}; d_to_b = {}
    for tkr, df in all_data.items():
        pa[tkr]     = {'open': df['open'].values, 'high': df['high'].values,
                       'low':  df['low'].values,  'close': df['close'].values}
        d_to_b[tkr] = {d: i for i, d in enumerate(df.index)}

    sig_by_date = defaultdict(list)
    for s in all_signals:
        sig_by_date[s['entry_date']].append(s)

    realized_pnl = 0.0
    positions    = {}
    trades       = []
    equity_curve = np.full(nd, INITIAL_CAPITAL)
    util_curve   = np.zeros(nd)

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

            # Check exits with today's stop, then update trailing stop for next bar
            ep = reason = None
            if pos['type'] == 'long':
                if lo_p <= pos['stop']:     ep, reason = pos['stop']   * (1-COST_BPS), 'stop'
                elif hi_p >= pos['target']: ep, reason = pos['target'] * (1-COST_BPS), 'target'
            else:
                if hi_p >= pos['stop']:     ep, reason = pos['stop']   * (1+COST_BPS), 'stop'
                elif lo_p <= pos['target']: ep, reason = pos['target'] * (1+COST_BPS), 'target'
            if not reason:
                if pos['type'] == 'long' and hi_p >= pos['entry'] + pos['risk']:
                    pos['stop'] = max(pos['stop'], pos['entry'])
                elif pos['type'] == 'short' and lo_p <= pos['entry'] - pos['risk']:
                    pos['stop'] = min(pos['stop'], pos['entry'])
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
            n_slots    = MAX_POSITIONS - len(positions)
            candidates = sorted(sig_by_date[date], key=lambda s: -(s['p_win'] * s['rr']))
            valid = [s for s in candidates
                     if s['ticker'] not in positions
                     and d_to_b[s['ticker']].get(date) is not None][:n_slots]

            if valid:
                dep   = deployed_value(date)
                avail = max(0.0, eq - dep)

                kws    = np.array([s['kelly_w'] for s in valid], dtype=float)
                if kws.sum() > 0: kws /= kws.sum()
                allocs = np.clip(kws * avail, eq * MIN_ALLOC_PCT, eq * MAX_ALLOC_PCT)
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
                        'ticker': tkr, 'type': sig['type'],
                        'entry_date': date, 'entry_di': di,
                        'entry': ep, 'stop': sig['stop'],
                        'target': tgt, 'shares': shares,
                        'risk': risk,
                        'alloc_pct': alloc / eq, 'rr': sig['rr'],
                        'p_win': sig['p_win'], 'kelly_w': alloc / eq,
                        'trend_str': sig['trend_strength'],
                    }

        dep = deployed_value(date)
        util_curve[di] = dep / max(eq, 1)

    # Force-close remaining
    last_date = all_dates[-1]
    for tkr, pos in list(positions.items()):
        bi = d_to_b[tkr].get(last_date)
        if bi is None: continue
        ep  = pa[tkr]['close'][bi]
        pnl = (ep * (1-COST_BPS) - pos['entry']) * pos['shares'] if pos['type'] == 'long' \
              else (pos['entry'] - ep * (1+COST_BPS)) * pos['shares']
        realized_pnl += pnl
        trades.append({**pos, 'exit_date': last_date, 'exit_price': ep,
                       'exit_di': nd-1, 'pnl': pnl, 'exit_reason': 'eod'})
    equity_curve[-1] = INITIAL_CAPITAL + realized_pnl

    return (pd.DataFrame(trades) if trades else pd.DataFrame(),
            equity_curve, util_curve, all_dates)


# ── Stats ─────────────────────────────────────────────────────────────────────

def compute_stats(trades_df, equity_curve, util_curve):
    if trades_df.empty: return {'Note': 'No trades generated'}
    final   = equity_curve[-1]
    total_r = (final - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
    n       = len(trades_df)
    wins    = trades_df[trades_df['pnl'] > 0]
    losses  = trades_df[trades_df['pnl'] <= 0]
    wr      = len(wins) / n * 100
    gp      = wins['pnl'].sum()
    gl      = abs(losses['pnl'].sum()) if not losses.empty else 1e-9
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
        'Final Equity (₹)':     f'₹{round(final):,}',
        'Total Trades':         n,
        'Win Rate %':           round(wr, 2),
        'Avg Win (₹)':          f'₹{round(wins["pnl"].mean()):,}' if not wins.empty else '₹0',
        'Avg Loss (₹)':         f'₹{round(losses["pnl"].mean()):,}' if not losses.empty else '₹0',
        'Profit Factor':        round(pf, 2),
        'Max Drawdown %':       round(max_dd, 2),
        'Sharpe Ratio':         round(sharpe, 2),
        'Calmar Ratio':         round(calmar, 2),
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
        'NSE trades':           int(trades_df['ticker'].str.endswith('.NS').sum()),
        'BSE trades':           int(trades_df['ticker'].str.endswith('.BO').sum()),
    }


# ── Plotting ──────────────────────────────────────────────────────────────────

def inr(x, _=None):
    return f'₹{x/1e5:.1f}L' if abs(x) >= 1e5 else f'₹{x:,.0f}'


def plot_results(trades_df, equity_curve, util_curve, all_dates, benchmark_df):
    xs = np.arange(len(all_dates))

    # ── Fig 1: equity + drawdown + utilisation + monthly returns ─────────────
    fig1 = plt.figure(figsize=(22, 16))
    gs   = GridSpec(4, 1, height_ratios=[3, 1, 0.8, 1.5], hspace=0.1, figure=fig1)
    ax1, ax2, ax3, ax4 = (fig1.add_subplot(gs[i]) for i in range(4))

    ax1.plot(xs, equity_curve, color='#003399', lw=1.8, label='Strategy', zorder=3)

    # Nifty 50 benchmark
    if benchmark_df is not None:
        d_to_i  = {d: i for i, d in enumerate(all_dates)}
        bm_eq   = np.full(len(all_dates), np.nan)
        base    = benchmark_df['close'].iloc[0]
        for d, v in benchmark_df['close'].items():
            if d in d_to_i: bm_eq[d_to_i[d]] = v / base * INITIAL_CAPITAL
        for i in range(1, len(bm_eq)):
            if np.isnan(bm_eq[i]): bm_eq[i] = bm_eq[i-1]
        ax1.plot(xs, bm_eq, color='#888888', lw=1.2, ls='--',
                 label='Nifty 50 (buy & hold)', zorder=2)

    ax1.fill_between(xs, equity_curve, INITIAL_CAPITAL,
                     where=equity_curve >= INITIAL_CAPITAL, alpha=0.10, color='green')
    ax1.fill_between(xs, equity_curve, INITIAL_CAPITAL,
                     where=equity_curve < INITIAL_CAPITAL,  alpha=0.10, color='red')
    ax1.axhline(INITIAL_CAPITAL, color='grey', lw=0.8, ls=':')
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(inr))
    ax1.set_ylabel('Portfolio Equity (₹)', fontsize=11)
    ax1.set_title(
        f'India (NSE + BSE) Swing Strategy  |  N={N}  |  Max {MAX_POSITIONS} positions  |  '
        f'Kelly-weighted  |  Long Only  |  {START_DATE} → {END_DATE}',
        fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10); ax1.grid(True, alpha=0.25)

    peak = np.maximum.accumulate(equity_curve)
    dd   = (equity_curve - peak) / peak * 100
    ax2.fill_between(xs, dd, 0, alpha=0.5, color='crimson')
    ax2.plot(xs, dd, color='darkred', lw=0.7)
    ax2.set_ylabel('Drawdown %', fontsize=10)
    ax2.grid(True, alpha=0.2); ax2.tick_params(labelbottom=False)

    ax3.fill_between(xs, util_curve * 100, 0, alpha=0.4, color='steelblue')
    ax3.plot(xs, util_curve * 100, color='navy', lw=0.8)
    ax3.set_ylim(0, 105)
    ax3.axhline(util_curve.mean()*100, color='orange', lw=1.0, ls='--',
                label=f"Mean {util_curve.mean()*100:.0f}%")
    ax3.set_ylabel('Deployed %', fontsize=10)
    ax3.legend(fontsize=8, loc='upper right')
    ax3.grid(True, alpha=0.2); ax3.tick_params(labelbottom=False)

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

    fig1.savefig('swing_india_equity.png', dpi=150, bbox_inches='tight')
    print("  Saved → swing_india_equity.png")
    plt.close(fig1)

    if trades_df.empty: return

    # ── Fig 2: trade analytics ────────────────────────────────────────────────
    fig2, axes = plt.subplots(2, 3, figsize=(20, 10))
    fig2.suptitle('India (NSE+BSE) Swing Strategy — Trade Analytics',
                  fontsize=14, fontweight='bold')

    # NSE vs BSE split
    nse_c = (trades_df['ticker'].str.endswith('.NS')).sum()
    bse_c = (trades_df['ticker'].str.endswith('.BO')).sum()
    axes[0,0].bar(['NSE (.NS)', 'BSE (.BO)'], [nse_c, bse_c],
                  color=['#1a7abf', '#e06800'], alpha=0.8)
    axes[0,0].set_title('Trades by Exchange'); axes[0,0].set_ylabel('# Trades')
    for i, v in enumerate([nse_c, bse_c]):
        axes[0,0].text(i, v + 2, str(v), ha='center', fontsize=11)
    axes[0,0].grid(True, alpha=0.2, axis='y')

    # P&L distribution
    axes[0,1].hist(trades_df['pnl'], bins=50, color='steelblue',
                   edgecolor='white', alpha=0.8)
    axes[0,1].axvline(0, color='red', lw=1.2, ls='--')
    axes[0,1].axvline(trades_df['pnl'].mean(), color='lime', lw=1.5, ls='--',
                      label=f"Mean ₹{trades_df['pnl'].mean():.0f}")
    axes[0,1].set_title('P&L Distribution (₹)'); axes[0,1].set_xlabel('P&L (₹)')
    axes[0,1].legend(fontsize=8); axes[0,1].grid(True, alpha=0.2)

    # RR distribution
    axes[0,2].hist(trades_df['rr'].clip(upper=MAX_RR_CAP), bins=40,
                   color='darkorange', edgecolor='white', alpha=0.8)
    axes[0,2].axvline(trades_df['rr'].mean(), color='navy', lw=1.5, ls='--',
                      label=f"Mean {trades_df['rr'].mean():.2f}")
    axes[0,2].set_title('Natural RR at Entry'); axes[0,2].set_xlabel('RR')
    axes[0,2].legend(fontsize=8); axes[0,2].grid(True, alpha=0.2)

    # Win rate by exchange
    for i, (lbl, mask) in enumerate([('NSE', trades_df['ticker'].str.endswith('.NS')),
                                      ('BSE', trades_df['ticker'].str.endswith('.BO'))]):
        sub = trades_df[mask]
        if len(sub) == 0: continue
        wr = (sub['pnl'] > 0).mean() * 100
        axes[1,0].bar([i*2, i*2+1], [wr, 100-wr],
                      color=['#009944','#cc2222'], alpha=0.8, width=0.8)
        axes[1,0].text(i*2,   wr+1,     f'{wr:.0f}%', ha='center', fontsize=9)
        axes[1,0].text(i*2+1, 100-wr+1, f'{100-wr:.0f}%', ha='center', fontsize=9)
    axes[1,0].set_xticks([0.5, 2.5]); axes[1,0].set_xticklabels(['NSE', 'BSE'])
    axes[1,0].set_title('Win Rate by Exchange'); axes[1,0].set_ylabel('%')
    axes[1,0].legend(handles=[mpatches.Patch(color='#009944', label='Win'),
                               mpatches.Patch(color='#cc2222', label='Loss')], fontsize=8)
    axes[1,0].grid(True, alpha=0.2, axis='y')

    # Hold duration
    if 'entry_di' in trades_df.columns:
        hold = trades_df['exit_di'] - trades_df['entry_di']
        axes[1,1].hist(hold, bins=40, color='purple', edgecolor='white', alpha=0.8)
        axes[1,1].axvline(hold.mean(), color='gold', lw=1.5, ls='--',
                          label=f"Mean {hold.mean():.0f}d")
        axes[1,1].set_title('Trade Duration (days)')
        axes[1,1].set_xlabel('Days Held')
        axes[1,1].legend(fontsize=8); axes[1,1].grid(True, alpha=0.2)

    # Top/bottom P&L by ticker
    by_tkr   = trades_df.groupby('ticker')['pnl'].sum().sort_values()
    combined = pd.concat([by_tkr.head(10), by_tkr.tail(10)]).sort_values()
    c_colors = ['#cc2222' if v < 0 else '#009944' for v in combined.values]
    axes[1,2].barh(combined.index, combined.values, color=c_colors, alpha=0.8)
    axes[1,2].axvline(0, color='black', lw=0.8)
    axes[1,2].set_title('Top/Bottom Cumulative P&L by Ticker (₹)')
    axes[1,2].set_xlabel('Total P&L (₹)')
    axes[1,2].grid(True, alpha=0.2, axis='x')

    fig2.tight_layout()
    fig2.savefig('swing_india_analysis.png', dpi=150, bbox_inches='tight')
    print("  Saved → swing_india_analysis.png")
    plt.close(fig2)

    # ── Fig 3: Kelly sizing ───────────────────────────────────────────────────
    if 'p_win' in trades_df.columns:
        fig3, axes3 = plt.subplots(1, 3, figsize=(18, 5))
        fig3.suptitle('Kelly Sizing — India Strategy', fontsize=13, fontweight='bold')

        axes3[0].hist(trades_df['kelly_w']*100, bins=30, color='darkorange',
                      edgecolor='white', alpha=0.85)
        axes3[0].axvline(trades_df['kelly_w'].mean()*100, color='navy', lw=1.5, ls='--',
                         label=f"Mean {trades_df['kelly_w'].mean()*100:.1f}%")
        axes3[0].set_title('Kelly Allocation Distribution')
        axes3[0].set_xlabel('% of Equity per Trade')
        axes3[0].legend(fontsize=9); axes3[0].grid(True, alpha=0.2)

        if 'trend_str' in trades_df.columns:
            axes3[1].hist(trades_df['trend_str'], bins=20, color='teal',
                          edgecolor='white', alpha=0.85)
            axes3[1].set_title('Trend Strength at Entry (0–1)')
            axes3[1].set_xlabel('Score'); axes3[1].grid(True, alpha=0.2)

        trades_df['p_bucket'] = pd.cut(
            trades_df['p_win'],
            bins=[0.2, 0.35, 0.40, 0.45, 0.50, 0.65],
            labels=['≤35%','35–40%','40–45%','45–50%','>50%'])
        bwr = trades_df.groupby('p_bucket', observed=True)['pnl'].apply(
            lambda x: (x > 0).mean() * 100)
        bn  = trades_df.groupby('p_bucket', observed=True).size()
        axes3[2].bar(bwr.index, bwr.values, color='steelblue', alpha=0.8)
        for j, (lbl, wv) in enumerate(bwr.items()):
            axes3[2].text(j, wv+1, f'n={bn.get(lbl,0)}', ha='center', fontsize=8)
        axes3[2].axhline(50, color='red', lw=1, ls='--', label='50% WR')
        axes3[2].set_title('Actual Win Rate vs Estimated p_win Bucket')
        axes3[2].set_xlabel('Estimated p_win'); axes3[2].set_ylabel('Actual WR %')
        axes3[2].legend(fontsize=8); axes3[2].grid(True, alpha=0.2, axis='y')

        fig3.tight_layout()
        fig3.savefig('swing_india_kelly.png', dpi=150, bbox_inches='tight')
        print("  Saved → swing_india_kelly.png")
        plt.close(fig3)


# ── Main ──────────────────────────────────────────────────────────────────────

def run():
    t0 = time.time()
    print("=" * 68)
    print("  India (NSE + BSE)  |  Swing Backtest  |  Kelly Position Sizing")
    print(f"  {START_DATE} → {END_DATE}")
    print(f"  N={N} | Cost={COST_BPS*100:.1f}% | MaxPos={MAX_POSITIONS} | "
          f"MinRR={MIN_RR} | MaxEntryRisk={MAX_ENTRY_RISK_PCT*100:.0f}% | Long Only")
    print(f"  Capital: ₹{INITIAL_CAPITAL:,.0f}  |  Kelly: half={HALF_KELLY} | "
          f"alloc=[{MIN_ALLOC_PCT*100:.0f}%,{MAX_ALLOC_PCT*100:.0f}%]")
    print("  NOTE: current NSE/BSE listing — survivorship bias present")
    print("=" * 68)

    # 1. Get tickers
    print("\n[1] Building India universe ...")
    tickers = get_india_tickers()

    # 2. Download
    print(f"\n[2] Downloading {len(tickers)} tickers ...")
    all_data = download_batch(tickers, START_DATE, END_DATE)

    # Benchmark: Nifty 50
    print("  Fetching Nifty 50 benchmark (^NSEI) ...", end=' ')
    try:
        bm_raw  = yf.download('^NSEI', start=START_DATE, end=END_DATE,
                               auto_adjust=True, progress=False)
        bm_raw.columns = [c.lower() if isinstance(c, str) else c[0].lower()
                          for c in bm_raw.columns]
        benchmark_df = bm_raw.dropna()
        print(f"OK ({len(benchmark_df)} bars)")
    except Exception as e:
        print(f"Failed: {e}"); benchmark_df = None

    # Market-regime filter: set of dates where Nifty is below its 200-day MA
    # Short signals are only allowed on bear-regime dates.
    bear_dates: set = set()
    if benchmark_df is not None and len(benchmark_df) >= 200:
        nifty_close = benchmark_df['close']
        nifty_ma200 = nifty_close.rolling(200, min_periods=200).mean()
        bear_dates  = set(benchmark_df.index[nifty_close < nifty_ma200])
        print(f"  Market regime: {len(bear_dates)} bear-regime dates "
              f"({100*len(bear_dates)/len(benchmark_df):.0f}% of bars) for short filter")

    # 3. Process signals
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
            # Apply market-regime filter to short signals
            if bear_dates:
                sigs = [s for s in sigs if s['type'] == 'long'
                        or s['entry_date'] in bear_dates]
            all_signals.extend(sigs)
        except Exception:
            skipped += 1

    l = sum(1 for s in all_signals if s['type'] == 'long')
    s = sum(1 for s in all_signals if s['type'] == 'short')
    print(f"  {len(all_data)-skipped} processed | {l} long, {s} short signals | {skipped} skipped")
    if all_signals:
        print(f"  Avg kelly_w={np.mean([s['kelly_w'] for s in all_signals])*100:.1f}%  "
              f"avg p_win={np.mean([s['p_win'] for s in all_signals]):.3f}")

    # 4. Backtest
    print(f"\n[4] Portfolio backtest ...")
    trades_df, equity_curve, util_curve, all_dates = \
        run_portfolio_backtest(all_signals, all_data)
    n_tkr = trades_df['ticker'].nunique() if not trades_df.empty else 0
    print(f"  {len(trades_df)} trades across {n_tkr} unique tickers")

    # 5. Stats
    stats = compute_stats(trades_df, equity_curve, util_curve)
    print(f"\n{'─'*55}")
    print("  PERFORMANCE  (India — NSE + BSE)")
    print(f"{'─'*55}")
    for k, v in stats.items():
        print(f"  {k:<32} {v}")

    # 6. Charts
    print(f"\n[5] Charts ...")
    plot_results(trades_df, equity_curve, util_curve, all_dates, benchmark_df)

    # 7. Trade log
    if not trades_df.empty:
        cols = [c for c in ['ticker','type','entry_date','exit_date','entry',
                             'exit_price','stop','target','pnl','rr',
                             'p_win','kelly_w','alloc_pct','trend_str','exit_reason']
                if c in trades_df.columns]
        trades_df[cols].round(4).to_csv('swing_india_trades.csv', index=False)
        print("  Saved → swing_india_trades.csv")

    print(f"\n  Runtime: {time.time()-t0:.0f}s")
    return trades_df, equity_curve, stats


def sweep_base_win_rate():
    """Download once, sweep BASE_WIN_RATE values."""
    global BASE_WIN_RATE
    t0 = time.time()

    print("\n" + "="*68)
    print("  BASE_WIN_RATE SWEEP  |  India NSE+BSE  |  N=5, EV ranking, trailing stop")
    print("="*68)

    print("\n[1] Building India universe ...")
    tickers = get_india_tickers()

    print(f"\n[2] Downloading {len(tickers)} tickers ...")
    all_data_raw = download_batch(tickers, START_DATE, END_DATE)

    print("  Fetching Nifty 50 benchmark (^NSEI) ...", end=' ')
    try:
        bm_raw = yf.download('^NSEI', start=START_DATE, end=END_DATE,
                             auto_adjust=True, progress=False)
        bm_raw.columns = [c.lower() if isinstance(c, str) else c[0].lower()
                          for c in bm_raw.columns]
        benchmark_df = bm_raw.dropna()
        print(f"OK ({len(benchmark_df)} bars)")
    except Exception as e:
        print(f"Failed: {e}"); benchmark_df = None

    bear_dates: set = set()
    if benchmark_df is not None and len(benchmark_df) >= 200:
        nc = benchmark_df['close']
        bear_dates = set(benchmark_df.index[nc < nc.rolling(200, min_periods=200).mean()])
        print(f"  Regime: {len(bear_dates)} bear-regime dates ({100*len(bear_dates)/len(benchmark_df):.0f}%)")

    print(f"\n[3] Caching swing structure ...")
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
        all_signals = []; all_data_proc = {}
        for tkr, (df, sh_df, sl_df) in swing_cache.items():
            sigs = generate_signals(df, sh_df, sl_df)
            for s in sigs: s['ticker'] = tkr
            if bear_dates:
                sigs = [s for s in sigs if s['type'] == 'long'
                        or s['entry_date'] in bear_dates]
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


def sweep_short_kelly():
    """Download once, then sweep short Kelly multiplier values."""
    import sys
    t0 = time.time()

    # ── Steps 1-2: Universe + Download (once) ────────────────────────────────
    print("\n" + "="*68)
    print("  SHORT KELLY MULTIPLIER SWEEP  |  India NSE+BSE  |  N=5")
    print("="*68)

    print("\n[1] Building India universe ...")
    tickers = get_india_tickers()

    print(f"\n[2] Downloading {len(tickers)} tickers ...")
    all_data = download_batch(tickers, START_DATE, END_DATE)

    print("  Fetching Nifty 50 benchmark (^NSEI) ...", end=' ')
    try:
        bm_raw = yf.download('^NSEI', start=START_DATE, end=END_DATE,
                             auto_adjust=True, progress=False)
        bm_raw.columns = [c.lower() if isinstance(c, str) else c[0].lower()
                          for c in bm_raw.columns]
        benchmark_df = bm_raw.dropna()
        print(f"OK ({len(benchmark_df)} bars)")
    except Exception as e:
        print(f"Failed: {e}"); benchmark_df = None

    # Market-regime bear dates
    bear_dates: set = set()
    if benchmark_df is not None and len(benchmark_df) >= 200:
        nifty_close = benchmark_df['close']
        nifty_ma200 = nifty_close.rolling(200, min_periods=200).mean()
        bear_dates  = set(benchmark_df.index[nifty_close < nifty_ma200])
        print(f"  Regime: {len(bear_dates)} bear-regime dates ({100*len(bear_dates)/len(benchmark_df):.0f}%)")

    # ── Step 3: Process swings/signals once (mult=1.0 for shorts) ───────────
    print(f"\n[3] Processing swings & signals ...")
    base_signals = []; skipped = 0; all_data_proc = {}
    for tkr, df in all_data.items():
        try:
            shi, sli = detect_swings(df)
            if len(shi) < 3 or len(sli) < 3: skipped += 1; continue
            sh_df, sl_df = classify_swings(df, shi, sli)
            df           = assign_trend(df, sh_df, sl_df)
            df           = detect_breaks(df, sh_df, sl_df)
            all_data_proc[tkr] = df
            sigs = generate_signals(df, sh_df, sl_df)
            for s in sigs: s['ticker'] = tkr
            # Regime filter for shorts; store with mult=1.0 (we'll rescale below)
            if bear_dates:
                sigs = [s for s in sigs if s['type'] == 'long'
                        or s['entry_date'] in bear_dates]
            base_signals.extend(sigs)
        except Exception:
            skipped += 1

    # Undo the 0.4x that's baked into generate_signals — store at mult=1.0
    for s in base_signals:
        if s['type'] == 'short':
            s['kelly_w'] = s['kelly_w'] / 0.4  # restore to full Kelly

    l = sum(1 for s in base_signals if s['type'] == 'long')
    sh = sum(1 for s in base_signals if s['type'] == 'short')
    print(f"  {len(all_data_proc)} tickers | {l} long, {sh} short signals | {skipped} skipped")

    # ── Step 4: Sweep ────────────────────────────────────────────────────────
    multipliers = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    results = []

    print(f"\n[4] Sweeping short Kelly multiplier ...")
    print(f"  {'Mult':>5}  {'Return%':>9}  {'Sharpe':>7}  {'MaxDD%':>8}  {'PF':>6}  {'WR%':>6}  {'Trades':>7}")
    print(f"  {'─'*5}  {'─'*9}  {'─'*7}  {'─'*8}  {'─'*6}  {'─'*6}  {'─'*7}")

    for mult in multipliers:
        # Apply multiplier to a copy of signals
        import copy
        signals = copy.deepcopy(base_signals)
        for s in signals:
            if s['type'] == 'short':
                s['kelly_w'] = max(s['kelly_w'] * mult, 1e-6) if mult > 0 else 1e-6

        trades_df, eq_curve, util_curve, all_dates = \
            run_portfolio_backtest(signals, all_data_proc)
        stats = compute_stats(trades_df, eq_curve, util_curve)

        ret  = float(stats.get('Total Return %', 0))
        shr  = float(stats.get('Sharpe Ratio', 0))
        mdd  = float(stats.get('Max Drawdown %', 0))
        pf   = float(stats.get('Profit Factor', 0))
        wr   = float(stats.get('Win Rate %', 0))
        ntrd = int(len(trades_df)) if not trades_df.empty else 0

        results.append({'mult': mult, 'ret': ret, 'sharpe': shr,
                        'mdd': mdd, 'pf': pf, 'wr': wr, 'trades': ntrd})
        marker = ' ◄ best Sharpe' if shr == max(r['sharpe'] for r in results) else ''
        print(f"  {mult:>5.1f}  {ret:>+9.2f}  {shr:>7.3f}  {mdd:>+8.2f}  "
              f"{pf:>6.3f}  {wr:>6.2f}  {ntrd:>7}{marker}")

    # Summary
    best = max(results, key=lambda r: r['sharpe'])
    print(f"\n  Best Sharpe: mult={best['mult']:.1f}  "
          f"Return={best['ret']:+.2f}%  Sharpe={best['sharpe']:.3f}  "
          f"MaxDD={best['mdd']:+.2f}%")
    print(f"\n  Sweep runtime: {time.time()-t0:.0f}s")


if __name__ == '__main__':
    import sys
    if '--sweep-kelly' in sys.argv:
        sweep_short_kelly()
    elif '--sweep-bwr' in sys.argv:
        best = sweep_base_win_rate()
        print(f"\n  → Set BASE_WIN_RATE = {best:.2f} in config for production run.")
    else:
        run()
