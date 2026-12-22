"""December 2026 audit: one failing test per bug found, plus the look-ahead checks that passed.

Every test in the BUGS section failed on commit afeeae4 (the code before the audit).
"""
import numpy as np
import pandas as pd
import pytest

from backtester import DELIVERY, ZERO, STRATEGIES, CostModel, run, synthetic
from backtester.data import load_csv, load_stored
from backtester.portfolio import run_portfolio


def bars(prices, start="2024-01-01", volume=1000, **extra):
    idx = pd.bdate_range(start, periods=len(prices), name="Date")
    p = np.array(prices, dtype=float)
    df = pd.DataFrame({"Open": p, "High": p, "Low": p, "Close": p, "Volume": volume}, index=idx)
    return df.assign(**extra)


def always_in(df):
    return pd.Series(1.0, index=df.index)


def one_target(df, ticker="A", weight=1.0, day=0):
    return pd.DataFrame({ticker: [weight]}, index=[df.index[day]])


# ================================================================ BUGS: unrealistic fills

def test_single_stock_engine_buys_whole_shares_only():
    df = bars([3000, 3000, 3300])                          # Rs 4,000 buys ONE Rs 3,000 share, not 1.33
    res = run(df, always_in(df), capital=4000, costs=ZERO)
    assert res.equity.iloc[-1] == pytest.approx(4300)


def test_a_share_you_cannot_afford_is_not_bought():
    df = bars([5000, 5000, 9000])
    res = run(df, always_in(df), capital=4000, costs=ZERO)
    assert len(res.trades) == 0 and res.equity.iloc[-1] == 4000


def test_whole_shares_use_the_price_really_paid_not_the_adjusted_price():
    # The chart says Rs 100 because of later splits; on the day a share really cost Rs 2,500.
    df = bars([100, 100, 110], Traded=[2500.0, 2500.0, 2750.0])
    res = run(df, always_in(df), capital=4000, costs=ZERO)
    assert res.equity.iloc[-1] == pytest.approx(4250)      # 1 share, +Rs 250
    pf = run_portfolio({"A": df}, one_target(df), capital=4000, costs=ZERO, max_weight=1.0)
    assert pf.equity.iloc[-1] == pytest.approx(4250)


def test_a_later_split_does_not_change_what_you_could_buy_in_the_past():
    """Look-ahead through adjusted prices: a future 1:10 split must not make past shares cheaper."""
    before = bars([3000, 3000, 3000], Traded=3000.0)
    after = before.copy()
    after[["Open", "High", "Low", "Close"]] /= 10          # same history, re-downloaded after the split
    a, b = (run(d, always_in(d), capital=4000, costs=ZERO).position.iloc[-1] for d in (before, after))
    assert a == pytest.approx(0.75) and b == pytest.approx(a)


def test_no_fills_on_holidays_or_days_without_trades(tmp_path):
    df = bars([100, 100, 100, 120, 120])
    df.iloc[2, df.columns.get_loc("Volume")] = 0           # Yahoo's stale copy of the previous close
    f = tmp_path / "x.csv"
    df.to_csv(f)
    assert df.index[2] not in load_csv(f).index


# ================================================================ BUGS: missing costs

def test_stt_is_rounded_to_whole_rupees():
    c = CostModel(exchange=0, sebi=0, stamp_buy=0, gst=0, slippage=0, dp_charge=0)
    assert c.sell_proceeds(1600) == pytest.approx(1600 - 2)     # 1.60 -> Rs 2
    assert c.sell_proceeds(1300) == pytest.approx(1300 - 1)     # 1.30 -> Rs 1


@pytest.mark.parametrize("engine", ["single", "portfolio"])
def test_final_value_includes_the_cost_of_selling(engine):
    df = bars([1000] * 5)
    dp = CostModel(0, 0, 0, 0, 0, 0, dp_charge=15.34)
    if engine == "single":
        res = run(df, always_in(df), capital=4000, costs=dp)
    else:
        res = run_portfolio({"A": df}, one_target(df), capital=4000, costs=dp, max_weight=1.0)
    assert res.equity.iloc[-1] == pytest.approx(4000 - 15.34)


def flat_world(months=62):
    """One stock always ranked first, prices flat enough that only costs move the account."""
    idx = pd.bdate_range("2019-01-01", periods=21 * months, name="Date")
    t = np.arange(len(idx)) / len(idx)
    mk = lambda g: pd.DataFrame({k: 100 * (1 + g * t) for k in ("Open", "High", "Low", "Close")}, index=idx).assign(Volume=1000)  # noqa: E731
    return {"A": mk(0.02), "B": mk(0.01)}, mk(0.01)


def test_walk_forward_does_not_get_free_exits_every_new_year():
    from backtester.walkforward import walk_forward
    data, index = flat_world()
    kw = dict(capital=4000, first_year=2019, train_years=2, max_weight=1.0, grid=[("6m", 1)], sma_days=0)
    free = walk_forward(data, index, costs=ZERO, **kw)
    paid = walk_forward(data, index, costs=CostModel(0, 0, 0, 0, 0, 0, dp_charge=100), **kw)
    lost = 4000 * (free.equity["strategy"].iloc[-1] - paid.equity["strategy"].iloc[-1])
    sells = max(1, int(paid.windows["Sells"].sum()))
    assert lost == pytest.approx(100 * sells, rel=0.1)          # every position opened is also paid for on exit


# ================================================================ BUGS: unadjusted prices

@pytest.mark.parametrize("ticker, day, what", [
    ("TRENT", "2026-01-01", "1:2 bonus (ex-date 4 Jun 2026) applied by Yahoo from 1 Jan"),
    ("TMPV", "2025-10-14", "Tata Motors commercial-vehicle demerger"),
    ("ADANIENT", "2015-06-03", "Adani ports/power/transmission demerger"),
])
def test_saved_prices_have_no_fake_crash(ticker, day, what):
    df = load_stored(ticker)
    i = df.index.get_loc(pd.Timestamp(day))
    gap = df["Open"].iloc[i] / df["Close"].iloc[i - 1] - 1
    move = df["Close"].iloc[i] / df["Close"].iloc[i - 1] - 1
    assert abs(gap) < 0.15 and abs(move) < 0.15, what


def test_no_unexplained_overnight_jump_in_any_saved_file():
    from backtester.data import PRICES_DIR
    bad = []
    for f in sorted(PRICES_DIR.glob("*.csv")):
        name = f.stem.replace("IDX_", "^").replace("_AND_", "&")
        df = load_stored(name).loc["2010":]
        gap = (df["Open"] / df["Close"].shift() - 1).abs()
        bad += [f"{name} {d.date()} {gap[d]:.0%}" for d in gap.index[gap > 0.25]]
    assert not bad


def test_the_benchmark_includes_dividends_and_can_be_bought():
    """^NSEI is a price index: no dividends, and no one can buy it. Strategies got dividends, it didn't."""
    from backtester import walkforward as wf
    assert getattr(wf, "BENCHMARK", "^NSEI") != "^NSEI"
    etf, index = load_stored(wf.BENCHMARK)["Close"], load_stored("^NSEI")["Close"]
    yrs = 9.0
    g = [(s.loc["2025-12-31"] / s.loc["2016-12-30"]) ** (1 / yrs) - 1 for s in (etf, index)]
    assert 0.008 < g[0] - g[1] < 0.02                      # ahead by the Nifty's ~1.2%/yr dividends


# ================================================================ BUGS: survivorship bias

def test_membership_is_as_it_was_on_the_day():
    from backtester.members import members_on
    m = members_on("2017-01-02")
    assert {"BHEL", "IDEA", "YESBANK", "ZEEL", "LUPIN", "TATAPOWER"} <= m      # later dropped
    assert not {"BSE", "TRENT", "BEL", "ETERNAL", "BAJFINANCE"} & m            # joined later


@pytest.mark.parametrize("day", ["2012-01-02", "2015-01-01", "2017-01-02", "2020-01-01", "2023-01-02", "2026-12-18"])
def test_there_are_always_fifty_members(day):
    from backtester.members import members_on
    assert len(members_on(day)) == 50


def test_todays_members_match_nifty50_txt():
    from backtester.data import ROOT
    from backtester.members import members_on
    today = {ln.strip() for ln in (ROOT / "nifty50.txt").read_text().splitlines() if ln.strip() and not ln.startswith("#")}
    assert members_on("2026-12-18") == today


def test_momentum_never_picks_a_stock_before_it_joined_the_index():
    from backtester.momentum import momentum_targets
    data, index = flat_world()
    closes = pd.DataFrame({k: v["Close"] for k, v in data.items()})
    allowed = pd.DataFrame(True, index=closes.index, columns=closes.columns)
    allowed.loc[:"2021-06-30", "A"] = False                # A joins in July 2021
    w = momentum_targets(closes, index["Close"], "6m", top_n=1, sma_days=0, allowed=allowed)
    assert w.loc[:"2021-06-30", "A"].sum() == 0 and w.loc["2021-07-01":, "A"].min() == 1


# ================================================================ BUGS: statistics and testing method

def test_cagr_uses_calendar_years():
    """India has ~246 trading days a year, not 252, so counting days / 252 overstated every CAGR."""
    idx = pd.bdate_range("2014-01-01", "2024-01-01", name="Date")[::1]
    idx = idx[np.linspace(0, len(idx) - 1, 2460).astype(int)]          # 10 years, 246 days each
    p = np.linspace(100, 200, len(idx))
    df = pd.DataFrame({k: p for k in ("Open", "High", "Low", "Close")}, index=idx).assign(Volume=1)
    res = run(df, always_in(df), capital=1e9, costs=ZERO)
    assert res.stats["CAGR %"] == pytest.approx(100 * (2 ** 0.1 - 1), abs=0.03)


def test_sortino_measures_downside_from_target_not_scatter_of_losses():
    df = bars([100 * 0.99 ** i for i in range(300)])       # loses exactly 1% every day: huge downside risk
    res = run(df, always_in(df), capital=1e9, costs=ZERO)
    assert -20 < res.stats["Sortino"] < -10                # was meaningless: "no downside", so 0 or infinite


def test_optimize_gives_the_test_period_its_warm_up(monkeypatch, capsys, tmp_path):
    """SMA 200 needs 200 days. Starting cold on the test slice kept the strategy in cash for ~10 months."""
    import argparse
    import run as cli
    df = synthetic(1500)
    seen = {}
    real = cli.run

    def spy(d, sig, **kw):
        if kw["name"].startswith("sma"):
            seen["sig"] = sig.reindex(d.index)
        return real(d, sig, **kw)
    monkeypatch.setattr(cli, "load", lambda *a: df)
    monkeypatch.setattr(cli, "run", spy)
    monkeypatch.setattr(cli, "OUT", tmp_path)
    monkeypatch.setattr(cli, "GRIDS", {"sma": {"fast": [50], "slow": [200]}})
    cli.cmd_optimize(argparse.Namespace(source="X", start="2019-01-01", end=None, split="2022-01-01", strategy="sma",
                                        capital=1e6, no_costs=True, no_plot=True))
    want = STRATEGIES["sma"](df, fast=50, slow=200).loc["2022-01-01":]
    pd.testing.assert_series_equal(seen["sig"], want, check_names=False, check_freq=False)


# ================================================================ LOOK-AHEAD: tried to break it, could not

@pytest.mark.parametrize("name", ["sma", "rsi", "breakout"])
def test_signals_do_not_change_when_the_future_is_removed(name):
    df = synthetic(900, seed=3)
    full = STRATEGIES[name](df)
    for t in (250, 400, 777):
        pd.testing.assert_series_equal(STRATEGIES[name](df.iloc[:t]), full.iloc[:t], check_freq=False)


@pytest.mark.parametrize("kw", [{}, {"stop": 0.05}, {"stop": 0.05, "trailing": True}, {"vol_target": 0.15}])
def test_equity_up_to_today_does_not_depend_on_tomorrow(kw):
    df = synthetic(600, seed=5)
    sig = STRATEGIES["breakout"](df, lookback=20, exit_lookback=10)
    a = run(df, sig, capital=1e6, costs=DELIVERY, **kw).equity
    wild = df.copy()
    wild.iloc[401:, :4] *= 3                                # rewrite everything after day 400
    b = run(wild, sig, capital=1e6, costs=DELIVERY, **kw).equity
    np.testing.assert_allclose(a.iloc[:401], b.iloc[:401])


def test_momentum_ranking_does_not_see_the_future():
    from backtester.momentum import momentum_targets
    closes = pd.DataFrame({f"S{i}": synthetic(900, seed=i)["Close"] for i in range(8)})
    idx = synthetic(900, seed=99)["Close"]
    full = momentum_targets(closes, idx, "6m+12m", 3)
    cut = full.index[25]                                    # a month-end
    part = momentum_targets(closes.loc[:cut], idx.loc[:cut], "6m+12m", 3)
    pd.testing.assert_frame_equal(part, full.loc[:cut], check_freq=False)
