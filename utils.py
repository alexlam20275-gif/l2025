import requests, math
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# ---------- Helpers ----------
def safe_parse_date(s, default_years=1, end=None):
    if s:
        try:
            return datetime.fromisoformat(s)
        except:
            pass
    if end is None:
        end = datetime.today()
    return end - timedelta(days=365*default_years)

# ---------- Data fetch (VNDirect example) ----------
def fetch_ohlc_vndirect(symbol, start_date, end_date):
    """
    Fetch EOD OHLCV from VNDirect public endpoint.
    Note: API format can change; handle gracefully.
    """
    base = "https://finfoapi.vndirect.com.vn/v4/stock_prices"
    q = f"code:{symbol}~date:gte:{start_date}~date:lte:{end_date}"
    url = f"{base}?q={q}&size=5000&sort=date"
    try:
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        data = r.json().get("data", [])
        if not data:
            return pd.DataFrame()
        df = pd.DataFrame(data)
        # map fields that commonly exist
        field_map = {
            "date":"Date",
            "openPrice":"Open","highPrice":"High","lowPrice":"Low","closePrice":"Close",
            "nmVolume":"Volume","close":"Close"
        }
        for src,dst in field_map.items():
            if src in df.columns:
                df = df.rename(columns={src:dst})
        # ensure columns exist
        if "Date" not in df.columns or "Close" not in df.columns:
            return pd.DataFrame()
        df["Date"] = pd.to_datetime(df["Date"])
        # numeric conversions (errors coerce)
        for c in ["Open","High","Low","Close","Volume"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df[["Date","Open","High","Low","Close","Volume"]].dropna(subset=["Date","Close"])
        df = df.sort_values("Date").reset_index(drop=True)
        return df
    except Exception as e:
        # return empty DF on errors, caller handles
        return pd.DataFrame()

# ---------- Indicators ----------
def sma(series, window):
    return series.rolling(window=window, min_periods=1).mean()

def ema(series, span):
    return series.ewm(span=span, adjust=False).mean()

def rsi(close, period=14):
    delta = close.diff()
    up = delta.clip(lower=0)
    down = -1*delta.clip(upper=0)
    ma_up = up.ewm(alpha=1/period, adjust=False).mean()
    ma_down = down.ewm(alpha=1/period, adjust=False).mean()
    rs = ma_up / ma_down
    return 100 - (100 / (1 + rs))

def macd(close, fast=12, slow=26, signal=9):
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def atr(df, period=14):
    high_low = df['High'] - df['Low']
    high_close = (df['High'] - df['Close'].shift(1)).abs()
    low_close = (df['Low'] - df['Close'].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(period).mean()

# ---------- Compute all indicators on dataframe ----------
def compute_indicators(df):
    df = df.copy()
    df['MA20'] = sma(df['Close'], 20)
    df['MA50'] = sma(df['Close'], 50)
    df['MA200'] = sma(df['Close'], 200)
    df['RSI14'] = rsi(df['Close'], 14)
    macd_line, signal_line, hist = macd(df['Close'])
    df['MACD'] = macd_line
    df['MACD_SIGNAL'] = signal_line
    df['MACD_HIST'] = hist
    df['ATR14'] = atr(df, 14)
    df['Return_1M'] = df['Close'].pct_change(21)
    df['Return_3M'] = df['Close'].pct_change(63)
    df['Return_6M'] = df['Close'].pct_change(126)
    df['Return_12M'] = df['Close'].pct_change(252)
    return df

# ---------- Recommendation logic (rule-based scoring) ----------
def score_technical(df):
    """Return a technical score 0-100 based on latest indicators"""
    latest = df.iloc[-1]
    score = 50.0
    # trend: MA20 vs MA50 vs MA200
    if latest['MA20'] > latest['MA50']:
        score += 10
    else:
        score -= 10
    if latest['MA50'] > latest['MA200']:
        score += 10
    else:
        score -= 10
    # momentum: recent returns
    r3 = latest.get('Return_3M', 0) or 0
    r6 = latest.get('Return_6M', 0) or 0
    if r3 > 0:
        score += min(10, r3*100)  # scale
    else:
        score += max(-10, r3*100)
    # volatility penalty (high ATR relative to price)
    atr = latest.get('ATR14', 0) or 0
    vol_ratio = atr / max(1e-6, latest['Close'])
    if vol_ratio > 0.05:
        score -= 5
    # RSI extremes
    rsi = latest.get('RSI14', 50) or 50
    if rsi > 75:
        score -= 8
    elif rsi < 30:
        score += 5
    return max(0, min(100, round(score,1)))

def score_fundamental(fund):
    """Simple normalized fundamental score from dict {'pe':..,'roe':..,'growth':..}"""
    if not fund:
        return None
    score = 50.0
    pe = fund.get('pe')
    roe = fund.get('roe')
    growth = fund.get('growth')  # revenue growth YoY
    if pe and pe>0:
        # lower PE generally better (simplistic)
        if pe < 8: score += 15
        elif pe < 15: score += 8
        elif pe < 25: score += 2
        else: score -= 8
    if roe:
        if roe > 20: score += 12
        elif roe > 10: score += 6
    if growth:
        if growth > 0.2: score += 10
        elif growth > 0.1: score += 5
    return max(0, min(100, round(score,1)))

def generate_recommendations(df, ticker):
    """
    Generate structured recommendation for three horizons:
    - short: 3-6 months (technical-heavy)
    - mid: 12 months (50/50)
    - long: >3 years (fundamental-heavy)
    """
    latest = df.iloc[-1]
    tech_score = score_technical(df)
    # attempt to fetch basic fundamentals from VNDirect - simple endpoint
    fund = fetch_basic_fundamentals(ticker)
    fund_score = score_fundamental(fund) if fund else None

    # combine
    def combined_score(horizon):
        if horizon == 'short':
            if fund_score is None:
                return tech_score
            return round(0.75*tech_score + 0.25*fund_score,1)
        if horizon == 'mid':
            if fund_score is None:
                return tech_score
            return round(0.5*tech_score + 0.5*fund_score,1)
        if horizon == 'long':
            return fund_score if fund_score is not None else tech_score

    s_short = combined_score('short')
    s_mid = combined_score('mid')
    s_long = combined_score('long')

    # map score to recommendation label
    def label(score):
        if score is None:
            return "No data"
        if score >= 70:
            return "Mua mạnh"
        if score >= 55:
            return "Mua"
        if score >= 45:
            return "Nắm giữ"
        return "Bán/Tránh"

    # reasons
    reasons = []
    reasons.append(f"MA20={round(latest['MA20'],2)} MA50={round(latest['MA50'],2)} MA200={round(latest['MA200'],2)}")
    reasons.append(f"RSI14={round(latest['RSI14'],1)} MACD_hist={round(latest['MACD_HIST'] if not pd.isna(latest['MACD_HIST']) else 0,3)}")
    if fund:
        reasons.append(f"PE={fund.get('pe')} ROE={fund.get('roe')} growth={fund.get('growth')}")

    result = {
        "ticker": ticker.upper(),
        "date": latest["Date"].strftime("%Y-%m-%d"),
        "price": float(latest["Close"]),
        "technical_score": tech_score,
        "fundamental": fund or {},
        "fundamental_score": fund_score,
        "recommendations": {
            "3-6_months": {"score": s_short, "recommendation": label(s_short), "reason": reasons},
            "12_months": {"score": s_mid, "recommendation": label(s_mid), "reason": reasons},
            "3_years_plus": {"score": s_long, "recommendation": label(s_long), "reason": reasons}
        }
    }
    return result

# ---------- Basic fundamentals fetch (optional, best-effort) ----------
def fetch_basic_fundamentals(symbol):
    """
    Try VNDirect fundamentals endpoint. Data availability may vary.
    This is a best-effort attempt; if it fails, return None.
    """
    try:
        base = "https://finfoapi.vndirect.com.vn/v4/financial_statements"
        q = f"code:{symbol}"
        url = f"{base}?q={q}&size=10&sort=reportPeriod"
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        data = r.json().get("data", [])
        if not data:
            return None
        # pick latest annual report (if available)
        item = data[0]
        # try to extract pe/roe/growth if present (fields vary)
        pe = None
        roe = None
        growth = None
        # many APIs don't provide PE directly; skip if not present
        if 'ratios' in item:
            ratios = item['ratios']
            pe = ratios.get('pe') or ratios.get('peRatio')
            roe = ratios.get('roe') or ratios.get('returnOnEquity')
        # revenue growth estimate from income statement
        if 'incomeStatements' in item and isinstance(item['incomeStatements'], list) and len(item['incomeStatements'])>0:
            # naive: use last two revenue values
            try:
                revs = [float(x.get('totalRevenue',0) or 0) for x in item['incomeStatements'][:3]]
                if len(revs)>=2 and revs[1]>0:
                    growth = round((revs[0]-revs[1])/abs(revs[1]),3)
            except:
                growth = None
        return {"pe": pe, "roe": roe, "growth": growth}
    except:
        return None
