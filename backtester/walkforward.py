"""Walk-forward tests against buying and holding the Nifty 50, on data the choice never saw.

MOMENTUM (`walk_forward`). For each test year:
  1. TRAIN on the 5 years before it: run every setting in GRID, keep the one with
     the best CAGR after costs.
  2. TEST that one setting on the year itself.
Only the test years count. They run as ONE account from the first test year to today:
positions carry over New Year, and every rupee of charges is paid.

SINGLE-STOCK STRATEGIES (`single_stock_test`). Each stock gets its own account with the
stated capital for as long as it was in the index, and the same money goes into the
benchmark over the same dates. Settings are either fixed (analysis.PRESETS, never fitted) or
picked each year on the previous 5 years from run.py's GRIDS.

Universe: the Nifty 50 as it was on each day (members.py), including the companies
that were later dropped. Using today's list instead is survivorship bias.

Benchmark: NIFTYBEES, an index ETF. It includes the index's dividends, and you can buy
whole units of it with a small account. ^NSEI has no dividends and can't be bought; it
is used only for the 200-day market filter and as the trading calendar.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .costs import DELIVERY, ETF, CostModel
from .engine import run
from .members import members_on, membership
from .metrics import RISK_FREE, TRADING_DAYS, max_drawdown, years_between
from .momentum import LOOKBACKS, momentum_scores, momentum_targets
from .portfolio import panel, run_portfolio
from .strategies import STRATEGIES, buy_and_hold

GRID = [(lb, n) for lb in LOOKBACKS for n in (3, 5, 10)]

BENCHMARK = "NIFTYBEES"


@dataclass
class WalkForward:
    capital: float
    windows: pd.DataFrame      # one row per test year
    combined: dict             # out-of-sample totals: strategy, index, same list held
    equity: pd.DataFrame       # chained out-of-sample growth of Rs 1: strategy, index, list


def _growth_stats(returns: pd.Series) -> dict:
    growth = (1 + returns).cumprod()
    years = years_between(returns.index)
    sd = returns.std()
    return {
        "CAGR %": 100 * (growth.iloc[-1] ** (1 / years) - 1),
        "Total return %": 100 * (growth.iloc[-1] - 1),
        "Max drawdown %": 100 * max_drawdown(pd.concat([pd.Series([1.0]), growth], ignore_index=True)),
        "Sharpe": float((returns - RISK_FREE / TRADING_DAYS).mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else 0.0,
    }


def hold_the_list(closes: pd.DataFrame, start, end, allowed: pd.DataFrame | None = None) -> pd.Series:
    """Daily returns of holding every stock (every index member, if `allowed` is given) that has a
    price at `start`, equal rupees, untouched till `end`. No costs, fractions allowed."""
    c = closes.ffill().loc[start:end]
    ok = c.iloc[0].notna()
    if allowed is not None:
        ok &= allowed.loc[c.index[0]].reindex(c.columns, fill_value=False)
    c = c.loc[:, ok]
    value = (c / c.iloc[0]).mean(axis=1)
    rets = value.pct_change()
    rets.iloc[0] = 0.0
    return rets


def walk_forward(data: dict[str, pd.DataFrame], index_df: pd.DataFrame, capital: float,
                 first_year: int = 2012, train_years: int = 5, costs: CostModel = DELIVERY,
                 max_weight: float = 0.40, max_exposure: float = 1.0, band: float = 0.20,
                 sma_days: int = 200, grid=None, benchmark_df: pd.DataFrame | None = None,
                 allowed: pd.DataFrame | None = None) -> WalkForward:
    """`benchmark_df`: prices of an index ETF, bought in whole units (default: the index itself, in
    fractions). `allowed`: days x tickers, True where a stock was in the index."""
    grid = grid or GRID
    cal = index_df.index
    closes = panel(data, "Close", cal)
    idx_close = index_df["Close"]
    plans = {}
    for lb, n in grid:
        plans[(lb, n)] = (momentum_targets(closes, idx_close, lb, n, sma_days=sma_days, allowed=allowed),
                          momentum_scores(closes, lb, allowed=allowed))

    def sim(targets, scores, start, end):
        return run_portfolio(data, targets, capital, costs, max_weight, max_exposure, band,
                             start, end, priority=scores, calendar=cal)

    test_years = range(first_year + train_years, cal[-1].year + 1)
    if not len(test_years):
        raise ValueError("not enough data for one train + test window")

    # 1. choose a setting for each test year, from the years before it only
    chosen, parts_t, parts_s = [], [], []
    for year in test_years:
        trained = {cfg: sim(*plans[cfg], f"{year - train_years}-01-01", f"{year - 1}-12-31").stats["CAGR %"]
                   for cfg in grid}
        best = max(grid, key=lambda cfg: trained[cfg])            # ties: first in GRID
        chosen.append((year, best, trained[best]))
        targets, scores = plans[best]
        # decisions that get filled during this year: from the last close of the year before
        fill = cal.searchsorted(targets.index, side="right")
        mine = np.array([k < len(cal) and cal[k].year == year for k in fill])
        parts_t.append(targets[mine])
        parts_s.append(scores[mine])

    # 2. one account through all the test years
    start = f"{test_years[0]}-01-01"
    test = sim(pd.concat(parts_t), pd.concat(parts_s), start, None)
    days = test.equity.index
    if benchmark_df is None:
        b = index_df.loc[days[0]:]
        bench = run(b, buy_and_hold(b), capital, costs, "index", whole_shares=False)
    else:
        b = benchmark_df.loc[days[0]:days[-1]]
        bench = run(b, buy_and_hold(b), capital, ETF if costs is not None and costs.stt > 0 else costs, BENCHMARK)
    bench_growth = (1 + bench.returns).cumprod().reindex(days).ffill()
    b_rets = bench_growth.pct_change()
    b_rets.iloc[0] = bench_growth.iloc[0] - 1

    rows, list_rets = [], []
    for year, best, train_cagr in chosen:
        yr = days.year == year
        s_y, b_y = test.returns[yr], b_rets[yr]
        held = hold_the_list(closes, days[yr][0], days[yr][-1], allowed)
        list_rets.append(held)
        t = test.trades[pd.DatetimeIndex(test.trades["date"]).year == year]
        s_ret, b_ret = (100 * ((1 + r).prod() - 1) for r in (s_y, b_y))
        rows.append({
            "Test": f"{year}" + ("" if days[yr][-1].month == 12 and days[yr][-1].day > 25 else f" (to {days[yr][-1]:%b %d})"),
            "Train": f"{year - train_years}-{year - 1}",
            "Chosen": f"{best[0]} top {best[1]}",
            "Train CAGR %": train_cagr,
            "Strategy %": s_ret,
            "Index %": b_ret,
            "Edge %": s_ret - b_ret,
            "List held %": 100 * ((1 + held).prod() - 1),
            "Exposure %": 100 * test.exposure[yr].mean(),
            "Sells": int((t["side"] == "sell").sum()),
            "Charges Rs": float(t["charges"].sum()),
        })

    windows = pd.DataFrame(rows)
    lst = pd.concat(list_rets)
    combined = {
        "strategy": _growth_stats(test.returns),
        "index": _growth_stats(b_rets),
        "list": _growth_stats(lst),
        "years": years_between(days),
        "windows_won": int((windows["Edge %"] > 0).sum()),
        "windows": len(windows),
        "charges": test.stats["Charges"],
        "final": test.stats["Final value"],
        "index_final": float(capital * bench_growth.iloc[-1]),
    }
    combined["edge"] = combined["strategy"]["CAGR %"] - combined["index"]["CAGR %"]
    combined["edge_over_list"] = combined["strategy"]["CAGR %"] - combined["list"]["CAGR %"]
    equity = pd.DataFrame({"strategy": (1 + test.returns).cumprod(), "index": bench_growth,
                           "list": (1 + lst).cumprod()})
    return WalkForward(float(capital), windows, combined, equity)


def verdict(wf: WalkForward) -> str:
    c = wf.combined
    if c["edge"] <= 0:
        return "DOES NOT BEAT the index out-of-sample"
    if c["edge_over_list"] <= 0:
        return "NOT PROVEN: ahead of the index, but behind simply holding the same stocks"
    return "BEATS the index out-of-sample, and beats simply holding the same stocks"


def report(wf: WalkForward) -> str:
    c, w = wf.combined, wf.windows
    lines = [f"Capital Rs {wf.capital:,.0f}", ""]
    lines.append(w.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    lines.append("")
    summary = pd.DataFrame({"Momentum (walk-forward)": c["strategy"], "Buy & hold the index": c["index"],
                            "Index members, just held (no costs)": c["list"]}).T
    lines.append(f"Combined out-of-sample, {wf.equity.index[0].date()} -> {wf.equity.index[-1].date()} "
                 f"({c['years']:.1f} years):")
    lines.append(summary.to_string(float_format=lambda v: f"{v:.2f}"))
    lines.append("")
    lines.append(f"Rs {wf.capital:,.0f} became Rs {c['final']:,.0f} (index: Rs {c['index_final']:,.0f}), "
                 f"after Rs {c['charges']:,.0f} of charges and slippage")
    lines.append(f"Test years won: {c['windows_won']} of {c['windows']}   |   Edge over the index: {c['edge']:+.1f} CAGR "
                 f"points   |   over the same stocks just held: {c['edge_over_list']:+.1f}")
    lines.append(f"VERDICT at Rs {wf.capital:,.0f}: {verdict(wf)}")
    return "\n".join(lines)


# ---------------------------------------------------------------- single-stock strategies

def fitted_signal(df: pd.DataFrame, strategy: str, grid: dict, years, train_years: int, capital: float,
                  costs: CostModel, fallback: dict) -> pd.Series:
    """Signal whose settings are re-picked every January by Sharpe on the previous `train_years`,
    exactly like `run.py optimize`, then used on the year that follows. `fallback` = the default
    settings, used when the stock has less than a year of history to train on."""
    keys, signals = list(grid), {}
    for combo in itertools.product(*grid.values()):
        try:
            signals[combo] = STRATEGIES[strategy](df, **dict(zip(keys, combo)))
        except ValueError:
            continue                                                # e.g. fast >= slow
    base = STRATEGIES[strategy](df, **fallback)
    out = pd.Series(0.0, index=df.index)
    for y in years:
        train = df.loc[f"{y - train_years}-01-01":f"{y - 1}-12-31"]
        sig = base
        if len(train) >= 250:
            score = {c: run(train, s.loc[train.index], capital, costs).stats["Sharpe"] for c, s in signals.items()}
            sig = signals[max(score, key=score.get)]
        # from the last close before the year (filled on its first day) onwards
        k = max(df.index.searchsorted(pd.Timestamp(f"{y}-01-01")) - 1, 0)
        out.iloc[k:] = sig.iloc[k:]
    return out


def member_spells(start, end) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    """(ticker, from, to) for every stretch of index membership between start and end."""
    days = pd.date_range(start, end)
    names = sorted(set().union(*(members_on(d) for d in days[days.is_month_end | (days == days[0]) | (days == days[-1])])))
    m = membership(days, names)
    out = []
    for t in names:
        on = m[t].to_numpy()
        edge = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
        out += [(t, days[a], days[b - 1]) for a, b in zip(edge[::2], edge[1::2])]
    return out


def single_stock_test(data: dict[str, pd.DataFrame], etf: pd.DataFrame, signal, spells, capital: float = 4_000,
                      costs: CostModel = DELIVERY, etf_costs: CostModel = ETF) -> tuple[pd.DataFrame, pd.Series]:
    """One account per membership spell. `signal(ticker, df)` returns the 0/1 signal on the full history.

    Returns one row per account, and the daily returns of the average account."""
    rows, rets = [], {}
    for n, (t, a, b) in enumerate(spells):
        if t not in data:
            continue
        df = data[t]
        k = max(df.index.searchsorted(a) - 1, 0)                    # decide on the last close before
        d = df.iloc[k:].loc[:b]
        if len(d) < 20:
            continue
        res = run(d, signal(t, df).loc[d.index], capital, costs, t)
        e = etf.loc[d.index[0]:d.index[-1]]
        ref = run(e, buy_and_hold(e), capital, etf_costs, BENCHMARK)
        rows.append({"Stock": t, "From": d.index[0].date(), "To": d.index[-1].date(),
                     "Final Rs": res.stats["Final value"], "Index Rs": ref.stats["Final value"],
                     "Trades": res.stats["Trades"], "Never bought": res.stats["Trades"] == 0})
        rets[n] = res.returns
    return pd.DataFrame(rows), pd.DataFrame(rets).mean(axis=1)


NOTES = """Read before believing any of this:
- Index members are those of each day, including companies later dropped. HDFC Ltd (merged
  2023) is missing because Yahoo has no prices for it.
- Whole shares are bought at the price really paid that day. For companies that later
  spun off a business (Reliance 2023, ITC 2025, ...) that price is up to ~10% too low.
- Dividends count as reinvested in the same stock at no cost, for stocks and ETF alike.
- Today's charges are applied to all years. STT has been 0.1% throughout; others were similar.
- Capital-gains tax is not counted. Below the basic exemption limit it is zero; above it,
  frequent selling is taxed at 20% and holding is not.
- Cash earns 0%."""
