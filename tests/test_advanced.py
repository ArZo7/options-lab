import numpy as np
import pytest

from options_lab import chain as ch
from options_lab.cli import main
from options_lab.pricing import binomial_price, bs_price, expected_move, greeks, monte_carlo, prob_above, second_order
from options_lab.strategies import build

R = 0.04


def test_vectorised_binomial_matches_known_values():
    # American put benchmark (Hull): S=K=50, r=10%, vol=40%, T=5 months -> ~4.28
    assert binomial_price(50, 50, 5 / 12, 0.10, 0.40, "put", True, 2000) == pytest.approx(4.28, abs=0.01)
    eu = binomial_price(100, 100, 1, 0.05, 0.2, "call", False, 2000)
    assert eu == pytest.approx(bs_price(100, 100, 1, 0.05, 0.2, "call"), abs=0.01)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_second_order_greeks_match_finite_differences(kind):
    S, K, T, v = 100, 104, 0.4, 0.27
    so = second_order(S, K, T, R, v, kind)
    e = 1e-4
    vanna = (greeks(S, K, T, R, v + e, kind).delta - greeks(S, K, T, R, v - e, kind).delta) / (2 * e) / 100
    volga = (greeks(S, K, T, R, v + e, kind).vega - greeks(S, K, T, R, v - e, kind).vega) / (2 * e) / 100
    charm = greeks(S, K, T - 1 / 365, R, v, kind).delta - greeks(S, K, T, R, v, kind).delta
    assert so["vanna"] == pytest.approx(vanna, rel=1e-3)
    assert so["volga"] == pytest.approx(volga, rel=1e-3)
    assert so["charm"] == pytest.approx(charm, rel=2e-2)


def test_probabilities():
    assert prob_above(100, 100, 1, 0.2, mu=0.0) == pytest.approx(0.4602, abs=1e-3)  # N(-σ√T/2)
    assert prob_above(100, 50, 1, 0.2) > 0.99
    assert expected_move(100, 0.25, 0.2) == pytest.approx(10)


def test_monte_carlo_european_matches_black_scholes():
    mc = monte_carlo(100, 100, 1, 0.05, 0.2, "call", paths=60_000)
    lo, hi = mc.ci95
    assert lo - 0.02 < bs_price(100, 100, 1, 0.05, 0.2, "call") < hi + 0.02


def test_monte_carlo_exotics_ordering():
    vanilla = bs_price(100, 100, 1, 0.05, 0.2, "call")
    asian = monte_carlo(100, 100, 1, 0.05, 0.2, "call", "asian", paths=20_000, steps=100).price
    knock = monte_carlo(100, 100, 1, 0.05, 0.2, "call", "up_and_out", barrier=130, paths=20_000, steps=100).price
    look = monte_carlo(100, 100, 1, 0.05, 0.2, "call", "lookback", paths=20_000, steps=100).price
    assert asian < vanilla  # averaging lowers volatility
    assert knock < vanilla  # knock-out removes the best paths
    assert look > vanilla   # buying at the low beats a fixed strike
    with pytest.raises(ValueError):
        monte_carlo(100, 100, 1, 0.05, 0.2, "call", "up_and_out")


def test_strategy_probability_and_heatmap():
    strad = build("straddle", 100).price_legs(100, 30 / 365, R, 0.25)
    p = strad.probability(100, 30 / 365, 0.25, R)
    assert 0.2 < p["pop"] < 0.6
    assert abs(p["expected_pnl"]) < 0.1  # fair premiums -> ~zero risk-neutral expectation
    prices, days, grid = strad.heatmap(100, 30 / 365, R, 0.25, n_price=11, n_time=5)
    assert grid.shape == (5, 11)
    assert grid[-1, 5] < grid[-1, 0]  # at expiry, a straddle loses most at the strike


@pytest.fixture(scope="module")
def chain():
    return ch.demo_chain()


def test_demo_chain_recovers_its_own_smile(chain):
    q = chain.quotes.dropna(subset=["iv"])
    otm = q[q["otm"] & (q["mid"] > 0.5)]
    assert len(otm) > 300
    # solving the mid gives back the input vol (the analytics only use OTM quotes, where this holds)
    assert np.allclose(otm["iv"], otm["iv_yahoo"], atol=0.02)


def test_chain_analytics(chain):
    ts = ch.term_structure(chain)
    assert ts["atm_iv"].is_monotonic_increasing  # demo has upward-sloping term structure
    mv = ch.expected_moves(chain)
    assert (mv["move_pct"].diff().dropna() > 0).all()
    sk = ch.skew(chain)
    assert (sk["risk_reversal"] > 0).all()  # equity-style skew: puts richer than calls
    assert chain.spot * 0.8 < ch.max_pain(chain, chain.expiries[2]) < chain.spot * 1.2
    pos = ch.positioning(chain)
    assert pos["total_oi"] > 0


def test_implied_distribution_is_a_density_with_fat_left_tail(chain):
    e = chain.expiries[4]
    d = ch.implied_distribution(chain, e)
    area = float(np.sum(d["implied"]) * d["price"].diff().median())
    assert area == pytest.approx(1, abs=0.02)
    tails = ch.tail_probs(d, chain.spot).set_index("move")
    assert tails.at[-0.1, "implied"] > tails.at[-0.1, "lognormal"]
    assert tails.at[0.1, "implied"] < tails.at[0.1, "lognormal"]


def test_cli_new_commands(tmp_path, capsys):
    assert main(["chain", "DEMO", "--demo", "--out", str(tmp_path)]) == 0
    page = (tmp_path / "demo_vol_report.html").read_text()
    assert "What the market is pricing" in page and "data:image/png;base64," in page
    assert main(["strategy", "iron_condor", "--ticker", "DEMO", "--demo", "--days", "30", "--out", str(tmp_path)]) == 0
    assert main(["exotic", "asian", "--spot", "100", "--vol", "0.2", "--days", "365", "--paths", "4000"]) == 0
    out = capsys.readouterr().out
    assert "Probability of profit" in out and "Monte Carlo price" in out and "iv " in out


def test_cli_reports_bad_input(capsys):
    assert main(["iv", "--spot", "100", "--strike", "100", "--days", "30", "--price", "500"]) == 2
    assert "no-arbitrage" in capsys.readouterr().err


class _ClosedMarketTicker:
    """Stands in for yfinance.Ticker before the open: every bid and ask is zero, except one stale quote
    on a deep in-the-money call, as Yahoo shows overnight."""

    options = ("2027-01-15", "2027-02-19")
    fast_info = {"lastPrice": 500.0}

    def __init__(self, ticker):
        pass

    def option_chain(self, expiry):
        import types

        import pandas as pd
        df = pd.DataFrame({"strike": [300.0, 480.0, 500.0, 520.0], "bid": 0.0, "ask": 0.0,
                           "lastPrice": [200.0, 25.0, 12.0, 4.0], "volume": 0, "openInterest": 100,
                           "impliedVolatility": 0.2})
        calls = df.copy()
        calls.loc[0, ["bid", "ask"]] = [205.0, 209.0]
        return types.SimpleNamespace(calls=calls, puts=df)


def test_chain_without_live_quotes_explains_instead_of_crashing(monkeypatch, tmp_path, capsys):
    import yfinance

    monkeypatch.setattr(yfinance, "Ticker", _ClosedMarketTicker)
    monkeypatch.setattr(ch, "_risk_free", lambda: 0.04)
    monkeypatch.setattr(ch, "CACHE_DIR", tmp_path / "cache")
    assert main(["chain", "SPY", "--out", str(tmp_path / "out")]) == 2
    err = capsys.readouterr().err
    assert "No live quotes for SPY" in err and "too few near the current price" in err and "--demo" in err
    assert "Traceback" not in err
    assert not (tmp_path / "cache").exists()  # the empty chain must not be cached for after the open


def test_no_quotes_message_says_whether_the_market_is_closed():
    import pandas as pd

    q = pd.DataFrame({"bid": [0.0, 0.0], "ask": [0.0, 0.0]})
    closed = ch._no_quotes_message("SPY", q, pd.Timestamp("2026-12-15 05:16", tz="America/New_York"))
    assert "market is closed" in closed and "Tue 05:16" in closed
    weekend = ch._no_quotes_message("SPY", q, pd.Timestamp("2026-12-19 11:00", tz="America/New_York"))
    assert "market is closed" in weekend
    open_hours = ch._no_quotes_message("SPY", q, pd.Timestamp("2026-12-15 11:00", tz="America/New_York"))
    assert "holiday" in open_hours
    wide = ch._no_quotes_message("SPY", pd.DataFrame({"bid": [1.0, 0.0], "ask": [3.0, 0.0]}))
    assert "only 1 of 2" in wide and "too few near the current price" in wide
