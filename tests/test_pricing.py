import math

import pytest

from options_lab.cli import main
from options_lab.pricing import binomial_price, bs_price, greeks, implied_vol
from options_lab.strategies import NAMES, build

S, K, T, R, V = 100.0, 100.0, 1.0, 0.05, 0.2


def test_textbook_values():
    # Hull, Options Futures & Other Derivatives: 10.4506 / 5.5735
    assert bs_price(S, K, T, R, V, "call") == pytest.approx(10.4506, abs=1e-4)
    assert bs_price(S, K, T, R, V, "put") == pytest.approx(5.5735, abs=1e-4)


@pytest.mark.parametrize("k,q", [(80, 0), (100, 0.02), (130, 0.01)])
def test_put_call_parity(k, q):
    c, p = bs_price(S, k, T, R, V, "call", q), bs_price(S, k, T, R, V, "put", q)
    assert c - p == pytest.approx(S * math.exp(-q * T) - k * math.exp(-R * T), abs=1e-10)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_finite_differences(kind):
    g = greeks(S, 105, 0.5, R, V, kind, 0.01)
    h = 1e-4
    f = lambda **kw: bs_price(kw.get("S", S), 105, kw.get("T", 0.5), kw.get("r", R), kw.get("v", V), kind, 0.01)  # noqa: E731
    assert g.delta == pytest.approx((f(S=S + h) - f(S=S - h)) / (2 * h), abs=1e-6)
    assert g.gamma == pytest.approx((f(S=S + h) - 2 * f() + f(S=S - h)) / h**2, rel=1e-3)
    assert g.vega == pytest.approx((f(v=V + h) - f(v=V - h)) / (2 * h) / 100, abs=1e-6)
    assert g.rho == pytest.approx((f(r=R + h) - f(r=R - h)) / (2 * h) / 100, abs=1e-6)
    assert g.theta == pytest.approx(-(f(T=0.5 + h) - f(T=0.5 - h)) / (2 * h) / 365, abs=1e-6)


@pytest.mark.parametrize("vol", [0.05, 0.3, 1.2])
@pytest.mark.parametrize("kind,k", [("call", 90), ("put", 115)])
def test_implied_vol_round_trip(vol, kind, k):
    price = bs_price(S, k, 0.25, R, vol, kind)
    assert implied_vol(price, S, k, 0.25, R, kind) == pytest.approx(vol, abs=1e-6)


def test_implied_vol_rejects_impossible_price():
    with pytest.raises(ValueError):
        implied_vol(150, S, K, T, R, "call")


def test_binomial_converges_to_black_scholes():
    euro = binomial_price(S, K, T, R, V, "call", american=False, steps=800)
    assert euro == pytest.approx(bs_price(S, K, T, R, V, "call"), abs=0.01)


def test_american_put_has_early_exercise_value():
    amer = binomial_price(S, K, T, R, V, "put", american=True)
    assert amer > bs_price(S, K, T, R, V, "put") + 0.1
    # American call on non-dividend stock is never exercised early
    assert binomial_price(S, K, T, R, V, "call", True) == pytest.approx(
        binomial_price(S, K, T, R, V, "call", False), abs=1e-9)


def test_expiry_and_zero_vol_edge_cases():
    assert bs_price(110, 100, 0, R, V, "call") == pytest.approx(10)
    assert bs_price(90, 100, 0, R, V, "put") == pytest.approx(10)


def test_strategy_shapes():
    ic = build("iron_condor", 100).price_legs(100, 45 / 365, R, 0.25)
    a = ic.analyse(100)
    assert ic.net_debit < 0  # credit strategy
    assert len(a["breakevens"]) == 2
    assert a["max_profit"] == pytest.approx(-ic.net_debit, abs=1e-6)
    assert a["max_loss"] == pytest.approx(-(5 + ic.net_debit), abs=1e-6)

    straddle = build("straddle", 100).price_legs(100, 30 / 365, R, 0.25)
    assert math.isinf(straddle.analyse(100)["max_profit"])
    assert abs(straddle.greeks(100, 30 / 365, R, 0.25)["delta"]) < 0.15

    cc = build("covered_call", 100).price_legs(100, 30 / 365, R, 0.25)
    assert not math.isinf(cc.analyse(100)["max_profit"])


def test_every_strategy_and_cli(tmp_path, capsys):
    for name in NAMES:
        assert main(["strategy", name, "--spot", "250", "--days", "40", "--out", str(tmp_path)]) == 0
        assert (tmp_path / f"{name}.png").exists()
    assert main(["price", "--spot", "100", "--strike", "100", "--vol", "0.2", "--days", "365", "--rate", "0.05"]) == 0
    assert "10.4506" in capsys.readouterr().out


def test_option_kind_is_case_insensitive_and_validated():
    from options_lab.pricing import binomial_price, bs_price, greeks, monte_carlo, second_order
    from options_lab.strategies import Leg

    args = (100, 100, 1, 0.05, 0.2)
    assert greeks(*args, "Call").delta == pytest.approx(greeks(*args, "call").delta)
    assert binomial_price(*args, "CALL", american=False) == pytest.approx(bs_price(*args, "call"), abs=0.02)
    assert second_order(*args, "Put") == second_order(*args, "put")
    assert monte_carlo(*args, "Call", paths=2000).price > 8  # a put would be ~5.6, a call ~10.5
    assert Leg("Put", 1, 100).kind == "put"
    for bad in (lambda: bs_price(100, 100, 0, 0.05, 0.2, "banana"), lambda: greeks(*args, "c"),
                lambda: Leg("future", 1)):
        with pytest.raises(ValueError, match="kind must be"):
            bad()


@pytest.mark.parametrize("args", [
    (10, 100, 90, 0, 0.05),     # at expiry the price is intrinsic whatever the volatility
    (0.0, 100, 150, 0.1, 0.0),  # worthless far out of the money: any low volatility fits
])
def test_implied_vol_refuses_when_volatility_does_not_matter(args):
    with pytest.raises(ValueError, match="undefined"):
        implied_vol(*args)
