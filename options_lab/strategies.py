"""Multi-leg option strategies: payoff, value before expiry, Greeks, breakevens."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .pricing import bs_price, greeks


@dataclass
class Leg:
    kind: str        # "call", "put" or "stock"
    qty: int         # +1 long, -1 short (contracts are per 1 share here)
    strike: float = 0.0
    premium: float | None = None  # filled in from Black-Scholes if None
    vol: float | None = None      # per-leg implied vol (e.g. from a live smile); None = strategy vol

    def __post_init__(self):
        self.kind = str(self.kind).strip().lower()
        if self.kind not in ("call", "put", "stock"):
            raise ValueError(f"leg kind must be 'call', 'put' or 'stock', not {self.kind!r}")

    def payoff(self, S):
        S = np.asarray(S, dtype=float)
        if self.kind == "stock":
            return self.qty * (S - self.strike)  # strike = entry price
        intrinsic = np.maximum(S - self.strike, 0) if self.kind == "call" else np.maximum(self.strike - S, 0)
        return self.qty * (intrinsic - self.premium)


@dataclass
class Strategy:
    name: str
    legs: list[Leg]

    def price_legs(self, S, T, r, vol, q=0.0):
        for leg in self.legs:
            if leg.kind == "stock":
                leg.strike = leg.strike or S
            elif leg.premium is None:
                leg.premium = bs_price(S, leg.strike, T, r, leg.vol or vol, leg.kind, q)
        return self

    @property
    def net_debit(self) -> float:
        """Cash paid to open (negative = credit received)."""
        return sum(leg.qty * (leg.premium if leg.kind != "stock" else leg.strike) for leg in self.legs)

    def payoff(self, S):
        return sum(leg.payoff(S) for leg in self.legs)

    def value(self, S_grid, T, r, vol, q=0.0):
        """Profit/loss today if the underlying jumped to each price in S_grid."""
        out = np.zeros(len(S_grid))
        for leg in self.legs:
            if leg.kind == "stock":
                out += leg.qty * (np.asarray(S_grid) - leg.strike)
            else:
                now = np.array([bs_price(s, leg.strike, T, r, leg.vol or vol, leg.kind, q) for s in S_grid])
                out += leg.qty * (now - leg.premium)
        return out

    def greeks(self, S, T, r, vol, q=0.0) -> dict:
        tot = dict(delta=0.0, gamma=0.0, vega=0.0, theta=0.0, rho=0.0)
        for leg in self.legs:
            if leg.kind == "stock":
                tot["delta"] += leg.qty
                continue
            g = greeks(S, leg.strike, T, r, leg.vol or vol, leg.kind, q).as_dict()
            for k in tot:
                tot[k] += leg.qty * g[k]
        return tot

    def analyse(self, S, width: float = 0.6, n: int = 2001) -> dict:
        grid = np.linspace(S * (1 - width), S * (1 + width), n)
        pnl = self.payoff(grid)
        sign = np.sign(pnl)
        cross = np.where(np.diff(sign) != 0)[0]
        breakevens = [float(grid[i] - pnl[i] * (grid[i + 1] - grid[i]) / (pnl[i + 1] - pnl[i])) for i in cross]
        # slopes at the edges tell us if profit/loss is unbounded
        unlimited_up = pnl[-1] - pnl[-2] > 1e-9
        unlimited_down_loss = pnl[-1] - pnl[-2] < -1e-9
        return {
            "max_profit": float("inf") if unlimited_up else float(pnl.max()),
            "max_loss": float("-inf") if unlimited_down_loss else float(pnl.min()),
            "breakevens": breakevens,
            "grid": grid,
            "pnl": pnl,
        }


    def probability(self, S, T, vol, mu=0.0, q=0.0, n=4001) -> dict:
        """Probability of profit and expected P&L at expiry if the price is lognormal.

        ``mu`` is the assumed annual drift: the risk-free rate gives the market's (risk-neutral)
        view, 0 is a common conservative choice.
        """
        sd = vol * np.sqrt(T)
        z = np.linspace(-6, 6, n)
        prices = S * np.exp((mu - q - 0.5 * vol**2) * T + sd * z)
        dens = np.exp(-0.5 * z**2)
        dens /= dens.sum()
        pnl = self.payoff(prices)
        return {"pop": float(dens[pnl > 0].sum()), "expected_pnl": float(dens @ pnl),
                "p_max_loss": float(dens[pnl <= pnl.min() + 1e-6].sum())}

    def heatmap(self, S, T, r, vol, q=0.0, width=0.2, n_price=41, n_time=12):
        """P&L grid over price (columns) and days remaining (rows), for a chart."""
        prices = np.linspace(S * (1 - width), S * (1 + width), n_price)
        days_left = np.linspace(T * 365, 0, n_time)
        grid = np.array([self.value(prices, max(d / 365, 1e-6), r, vol, q) for d in days_left])
        return prices, days_left, grid


def _r(x, step=1.0):
    return round(x / step) * step


def build(name: str, S: float, width: float = 0.05) -> Strategy:
    """Common strategies with strikes placed around spot. width = strike spacing as % of spot."""
    step = 1.0 if S < 200 else 5.0
    k = lambda m: _r(S * (1 + m * width), step)  # noqa: E731
    atm = _r(S, step)
    table = {
        "long_call": [Leg("call", 1, atm)],
        "long_put": [Leg("put", 1, atm)],
        "covered_call": [Leg("stock", 1), Leg("call", -1, k(1))],
        "protective_put": [Leg("stock", 1), Leg("put", 1, k(-1))],
        "collar": [Leg("stock", 1), Leg("put", 1, k(-1)), Leg("call", -1, k(1))],
        "bull_call_spread": [Leg("call", 1, atm), Leg("call", -1, k(1))],
        "bear_put_spread": [Leg("put", 1, atm), Leg("put", -1, k(-1))],
        "straddle": [Leg("call", 1, atm), Leg("put", 1, atm)],
        "strangle": [Leg("call", 1, k(1)), Leg("put", 1, k(-1))],
        "iron_condor": [Leg("put", 1, k(-2)), Leg("put", -1, k(-1)), Leg("call", -1, k(1)), Leg("call", 1, k(2))],
        "butterfly": [Leg("call", 1, k(-1)), Leg("call", -2, atm), Leg("call", 1, k(1))],
    }
    if name not in table:
        raise KeyError(f"unknown strategy {name!r}; choose from {sorted(table)}")
    return Strategy(name, table[name])


NAMES = ["long_call", "long_put", "covered_call", "protective_put", "collar", "bull_call_spread",
         "bear_put_spread", "straddle", "strangle", "iron_condor", "butterfly"]
