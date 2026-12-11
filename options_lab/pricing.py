"""Option pricing: Black-Scholes-Merton, Greeks, implied volatility, binomial trees."""
from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.optimize import brentq
from scipy.stats import norm


def _check(S, K, T, vol):
    if S <= 0 or K <= 0:
        raise ValueError("spot and strike must be positive")
    if T < 0 or vol < 0:
        raise ValueError("time and volatility cannot be negative")


def _d1d2(S, K, T, r, vol, q):
    d1 = (math.log(S / K) + (r - q + 0.5 * vol * vol) * T) / (vol * math.sqrt(T))
    return d1, d1 - vol * math.sqrt(T)


def bs_price(S: float, K: float, T: float, r: float, vol: float, kind: str = "call", q: float = 0.0) -> float:
    """European option price. T in years; r, vol, q as decimals (continuous)."""
    _check(S, K, T, vol)
    kind = kind.lower()
    if T == 0 or vol == 0:
        fwd = S * math.exp((r - q) * T)
        intrinsic = max(fwd - K, 0) if kind == "call" else max(K - fwd, 0)
        return intrinsic * math.exp(-r * T)
    d1, d2 = _d1d2(S, K, T, r, vol, q)
    if kind == "call":
        return S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    if kind == "put":
        return K * math.exp(-r * T) * norm.cdf(-d2) - S * math.exp(-q * T) * norm.cdf(-d1)
    raise ValueError("kind must be 'call' or 'put'")


@dataclass
class Greeks:
    price: float
    delta: float
    gamma: float
    vega: float    # per 1 vol point (0.01)
    theta: float   # per calendar day
    rho: float     # per 1% rate move

    def as_dict(self):
        return self.__dict__.copy()


def greeks(S, K, T, r, vol, kind="call", q=0.0) -> Greeks:
    _check(S, K, T, vol)
    if T <= 0 or vol <= 0:
        raise ValueError("Greeks need T > 0 and vol > 0")
    d1, d2 = _d1d2(S, K, T, r, vol, q)
    sqT = math.sqrt(T)
    dq, dr = math.exp(-q * T), math.exp(-r * T)
    pdf = norm.pdf(d1)
    gamma = dq * pdf / (S * vol * sqT)
    vega = S * dq * pdf * sqT / 100
    if kind == "call":
        delta = dq * norm.cdf(d1)
        theta = (-S * dq * pdf * vol / (2 * sqT) - r * K * dr * norm.cdf(d2) + q * S * dq * norm.cdf(d1)) / 365
        rho = K * T * dr * norm.cdf(d2) / 100
    else:
        delta = -dq * norm.cdf(-d1)
        theta = (-S * dq * pdf * vol / (2 * sqT) + r * K * dr * norm.cdf(-d2) - q * S * dq * norm.cdf(-d1)) / 365
        rho = -K * T * dr * norm.cdf(-d2) / 100
    return Greeks(bs_price(S, K, T, r, vol, kind, q), delta, gamma, vega, theta, rho)


def implied_vol(price: float, S, K, T, r, kind="call", q=0.0, lo=1e-4, hi=5.0) -> float:
    """Volatility that makes the Black-Scholes price equal the market price."""
    low_p, high_p = bs_price(S, K, T, r, lo, kind, q), bs_price(S, K, T, r, hi, kind, q)
    if not low_p - 1e-10 <= price <= high_p + 1e-10:
        raise ValueError(f"price {price:.4f} is outside the no-arbitrage range [{low_p:.4f}, {high_p:.4f}]")
    # Newton first (fast), Brent as a safe fallback
    vol = 0.3
    for _ in range(50):
        diff = bs_price(S, K, T, r, vol, kind, q) - price
        if abs(diff) < 1e-10:
            return vol
        v = greeks(S, K, T, r, vol, kind, q).vega * 100
        if v < 1e-8:
            break
        vol -= diff / v
        if not lo < vol < hi:
            break
    return brentq(lambda s: bs_price(S, K, T, r, s, kind, q) - price, lo, hi, xtol=1e-12)


def binomial_price(S, K, T, r, vol, kind="put", american=True, steps=500, q=0.0) -> float:
    """Cox-Ross-Rubinstein tree. Handles early exercise for American options."""
    _check(S, K, T, vol)
    dt = T / steps
    u = math.exp(vol * math.sqrt(dt))
    d = 1 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    if not 0 < p < 1:
        raise ValueError("unstable tree: increase steps")
    disc = math.exp(-r * dt)
    sign = 1 if kind == "call" else -1
    values = [max(sign * (S * u ** j * d ** (steps - j) - K), 0.0) for j in range(steps + 1)]
    for i in range(steps - 1, -1, -1):
        for j in range(i + 1):
            cont = disc * (p * values[j + 1] + (1 - p) * values[j])
            if american:
                cont = max(cont, sign * (S * u ** j * d ** (i - j) - K))
            values[j] = cont
    return values[0]
