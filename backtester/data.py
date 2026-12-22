"""Price data: saved prices, Yahoo Finance downloads, CSV files, or fake prices.

All loaders return a DataFrame indexed by date with columns:
Open, High, Low, Close, Volume, all split/dividend adjusted, plus (when known)
Traded: the rupees one share really cost at that day's close. Whole-share maths needs
it, because adjusted prices of the past are lower than what anyone actually paid.

Yahoo's data has faults that look like crashes to a strategy. `repair` fixes the known
ones and `_clean` drops the fake bars Yahoo adds on some holidays.

Where prices come from, in order:
1. prices/<TICKER>.csv, saved in the repo by a daily GitHub job (see backtester/update.py).
   The hosted app never has to reach Yahoo itself, and every page sees the same prices.
2. Yahoo Finance, for any ticker that isn't saved, cached in data/ for the day.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data"
PRICES_DIR = ROOT / "prices"
COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
OHLC = COLUMNS[:4]
MAX_GAP = 0.25     # no Nifty stock opens 25% away from the previous close without a corporate action

# Corporate actions Yahoo gets wrong. On these days the price drops because shareholders were
# given something (bonus shares, or shares of a new company), not because they lost money.
# Older prices are scaled so that the overnight change on the day is zero.
#   ticker: (day, open is usable?, what happened)
UNADJUSTED = {
    "TRENT": ("2026-01-01", True, "1:2 bonus, really ex on 2026-06-04; Yahoo adjusted prices only back to 1 January"),
    "TMPV": ("2025-10-14", True, "Tata Motors commercial vehicles demerged: closed 660.75, reopened at 400"),
    "VEDL": ("2026-04-30", True, "Vedanta demerger: closed 773.60, reopened at 289.50"),
    "ADANIENT": ("2015-06-03", False, "ports, power and transmission demerged during the day; Yahoo's open is unusable"),
    "NESTLEIND": ("2010-01-08", True, "Yahoo's prices before this day are on a different scale"),
}
# Yahoo divided these days by 10 twice (NIFTYBEES 1:10 split of 19 Dec 2019).
WRONG_SCALE = {"NIFTYBEES": (("2019-12-19", "2019-12-20"), 10.0)}


def nse_symbol(ticker: str) -> str:
    """'RELIANCE' -> 'RELIANCE.NS'. Index symbols like '^NSEI' are left alone."""
    t = ticker.strip().upper()
    if t.startswith("^") or t.endswith(".NS") or t.endswith(".BO"):
        return t
    return f"{t}.NS"


def is_index(ticker: str) -> bool:
    """An index (^NSEI) has no shares to buy, so whole-share rules don't apply to it."""
    return ticker.strip().startswith("^")


def stored_file(ticker: str) -> Path:
    """'RELIANCE' -> prices/RELIANCE.csv, '^NSEI' -> prices/IDX_NSEI.csv."""
    t = ticker.strip().upper().removesuffix(".NS")
    return PRICES_DIR / (t.replace("^", "IDX_").replace("&", "_AND_") + ".csv")


def load_stored(ticker: str) -> pd.DataFrame | None:
    f = stored_file(ticker)
    return repair(ticker, load_csv(f)) if f.exists() else None


def repair(ticker: str, df: pd.DataFrame) -> pd.DataFrame:
    """Fix Yahoo's known faults (UNADJUSTED, WRONG_SCALE). Safe to run twice, and does nothing
    once Yahoo corrects its own data: a fix is applied only while the fake jump is still there."""
    name = ticker.strip().upper().removesuffix(".NS")
    if name in WRONG_SCALE:
        (a, b), k = WRONG_SCALE[name]
        days = df.loc[a:b].index
        before = df["Close"].loc[:a].iloc[:-1]
        if len(days) and len(before) and df.at[days[0], "Close"] < 0.5 * before.iloc[-1]:
            df = df.copy()
            df.loc[days, OHLC] *= k
    if name in UNADJUSTED:
        day, open_ok, _ = UNADJUSTED[name]
        day = pd.Timestamp(day)
        if day in df.index and df.index[0] < day:
            i = df.index.get_loc(day)
            prev = df["Close"].iloc[i - 1]
            first = df["Open" if open_ok else "Close"].iloc[i]
            if abs(first / prev - 1) > MAX_GAP:
                df = df.copy()
                df.iloc[:i, [df.columns.get_loc(c) for c in OHLC]] *= first / prev
                if not open_ok:
                    df.iloc[i, df.columns.get_loc("Open")] = first
                    df.iloc[i, df.columns.get_loc("High")] = max(first, df["Low"].iloc[i])
    return df


def fake_jumps(df: pd.DataFrame, since: str = "2010") -> list[str]:
    """Overnight gaps too big to be real: an unadjusted split, bonus or demerger."""
    d = df.loc[since:]
    gap = d["Open"] / d["Close"].shift() - 1
    return [f"{k.date()} ({gap[k]:+.0%})" for k in d.index[gap.abs() > MAX_GAP]]


def from_yahoo(ticker: str, raw: pd.DataFrame) -> pd.DataFrame:
    """Yahoo's unadjusted download -> adjusted prices + `Traded`.

    Yahoo's plain "Close" is already divided by later splits. Multiplying those splits back
    gives the rupees really paid; "Adj Close" also takes out dividends."""
    later = raw["Stock Splits"].replace(0, 1).astype(float)[::-1].cumprod()[::-1] / raw["Stock Splits"].replace(0, 1)
    dividends = raw["Adj Close"] / raw["Close"]
    name = ticker.strip().upper().removesuffix(".NS")
    if name == "TRENT":                      # repair first: its old prices still miss the 1:2 bonus
        fixed = repair(name, raw[COLUMNS])
        traded = fixed["Close"] * later
    else:                                    # demergers: people really did pay the old, higher price
        fixed = repair(name, raw[COLUMNS]) if name in WRONG_SCALE else raw[COLUMNS]
        traded = fixed["Close"] * later
    out = fixed[OHLC].mul(dividends, axis=0).assign(Volume=raw["Volume"], Traded=traded)
    return repair(name, _clean(out))


def stored_status() -> dict:
    """What the last daily update wrote: last trading day, when, and which tickers failed."""
    f = PRICES_DIR / "_status.json"
    try:
        return json.loads(f.read_text())
    except (OSError, ValueError):
        return {}


def download(ticker: str, start: str, end: str | None = None, use_cache: bool = True,
             use_store: bool = True) -> pd.DataFrame:
    """Daily OHLCV for an NSE ticker from `start` up to (not including) `end`.

    Uses the saved copy in prices/ when there is one, otherwise Yahoo (cached in data/)."""
    if use_store:
        saved = load_stored(ticker)
        if saved is not None:
            last = pd.Timestamp(end) - pd.Timedelta(days=1) if end else None
            return saved.loc[start:last]
    symbol = nse_symbol(ticker)
    CACHE_DIR.mkdir(exist_ok=True)
    # Open-ended requests are cached per calendar day, so rerunning a 50-stock scan is instant.
    tag = end or f"to{pd.Timestamp.today().date()}"
    safe = symbol.replace("^", "IDX_").replace("&", "and")
    cache = CACHE_DIR / f"{safe}_{start}_{tag}.csv"

    if use_cache and cache.exists():
        return load_csv(cache)

    import yfinance as yf  # imported lazily so tests/demo work offline

    raw = yf.download(symbol, start=start, end=end, auto_adjust=False, actions=True, progress=False)
    if raw is None or raw.empty:
        raise ValueError(
            f"No data for {symbol}. Check the ticker (NSE symbol, e.g. RELIANCE, TCS, ^NSEI) "
            "and your internet connection."
        )
    if isinstance(raw.columns, pd.MultiIndex):  # yfinance returns (field, ticker) columns
        raw.columns = raw.columns.get_level_values(0)
    df = from_yahoo(ticker, raw.dropna(subset=["Close"]))
    df.to_csv(cache)
    return df


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a CSV with a Date column plus Open/High/Low/Close/Volume (case-insensitive)."""
    df = pd.read_csv(path)
    df.columns = [c.strip().title() for c in df.columns]
    date_col = "Date" if "Date" in df.columns else df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col)
    df.index.name = "Date"
    return _clean(df)


def synthetic(days: int = 1500, seed: int = 7, start_price: float = 1000.0) -> pd.DataFrame:
    """Fake but realistic-looking prices (trending regimes + noise). For demos and tests."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2019-01-01", periods=days, name="Date")
    regime = np.repeat(rng.normal(0.0004, 0.0012, days // 120 + 1), 120)[:days]
    rets = regime + rng.normal(0, 0.015, days)
    close = start_price * np.exp(np.cumsum(rets))
    open_ = close * np.exp(rng.normal(0, 0.004, days))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, days)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, days)))
    vol = rng.integers(1e5, 5e6, days)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=idx)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Price data is missing columns: {missing}")
    df = df[COLUMNS + [c for c in ("Traded",) if c in df.columns]].apply(pd.to_numeric, errors="coerce")
    df = df[~df.index.duplicated()].sort_index()
    df = df.dropna(subset=["Close"])
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "Date"
    # On some holidays Yahoo repeats the last close with zero volume. Nobody could trade there.
    # (An index has no volume of its own, so mostly-zero volume means "no volume data".)
    dead = (df["Volume"].fillna(0) == 0) & (df["High"] == df["Low"])
    if 0 < dead.mean() < 0.5:
        df = df[~dead]
    return df
