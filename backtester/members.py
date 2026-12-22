"""Who was in the Nifty 50, and when.

nifty50.txt is TODAY's index: 50 companies we already know did well. Testing on it is
survivorship bias, because the companies that shrank and were dropped are missing.
index_changes.csv lists every replacement since 2012, so the index of any past day can
be rebuilt by walking back from today's list.

Symbols are the ones Yahoo uses now: INDUSTOWER was Bharti Infratel, SAMMAANCAP was
Indiabulls Housing, LTM was LTIMindtree, VEDL was Sesa Goa, UNITDSPR was United Spirits.
Source: the replacements table on en.wikipedia.org/wiki/NIFTY_50 (which cites NSE press
releases), plus BSE for Wipro on 30 Sep 2026.

No prices exist on Yahoo for these former members, so they can never be picked:
HDFC (merged 2023), CAIRN, IDFC, JPASSOCIAT, RANBAXY, STER. Only HDFC matters for test
years from 2017. The short-lived second line of Tata Motors shares (DVR) is left out.
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from .data import ROOT

NO_PRICES = {"HDFC", "CAIRN", "IDFC", "JPASSOCIAT", "RANBAXY", "STER"}
FIRST_DAY = pd.Timestamp("2012-01-01")


@lru_cache(maxsize=1)
def _history() -> tuple[frozenset, list]:
    today = frozenset(ln.strip().upper() for ln in (ROOT / "nifty50.txt").read_text().splitlines()
                      if ln.strip() and not ln.startswith("#"))
    ch = pd.read_csv(ROOT / "index_changes.csv", parse_dates=["date"]).sort_values("date", kind="stable")
    return today, list(ch.itertuples(index=False, name=None))


def members_on(day) -> set[str]:
    """The 50 members at the close of `day`."""
    day = pd.Timestamp(day)
    if day < FIRST_DAY:
        raise ValueError("index history starts in 2012")
    today, changes = _history()
    now = set(today)
    for date, added, removed in reversed(changes):
        if date <= day:
            break
        if added not in now or removed in now:
            raise ValueError(f"index_changes.csv doesn't add up at {date.date()}: +{added} -{removed}")
        now.remove(added)
        now.add(removed)
    return now


def ever_members() -> list[str]:
    """Everyone who was a member at any time since 2012, except those without prices."""
    today, changes = _history()
    return sorted((set(today) | {c for _, a, r in changes for c in (a, r)}) - NO_PRICES)


def membership(calendar: pd.DatetimeIndex, tickers) -> pd.DataFrame:
    """days x tickers, True where the stock was in the index at that day's close. False before 2012."""
    tickers = list(tickers)
    out = pd.DataFrame(False, index=calendar, columns=tickers)
    _, changes = _history()
    edges = sorted({FIRST_DAY, *(d for d, _, _ in changes)})
    for a, b in zip(edges, edges[1:] + [pd.Timestamp.max]):
        rows = (calendar >= a) & (calendar < b)
        if rows.any():
            now = members_on(a)
            out.loc[rows] = [t in now for t in tickers]
    return out
