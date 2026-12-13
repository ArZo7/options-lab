"""Option pricing: Black-Scholes-Merton, Greeks, implied volatility, binomial trees."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def _check(S, K, T, vol):
    if S <= 0 or K <= 0:
        raise ValueError("spot and strike must be positive")
    if T < 0 or vol < 0:
        raise ValueError("time and volatility cannot be negative")


def _kind(kind: str) -> str:
    """'call' or 'put', whatever the capitalisation; anything else is an error, not a silent put."""
    k = str(kind).strip().lower()
    if k not in ("call", "put"):
        raise ValueError(f"kind must be 'call' or 'put', not {kind!r}")
    return k


def _d1d2(S, K, T, r, vol, q):
    d1 = (math.log(S / K) + (r - q + 0.5 * vol * vol) * T) / (vol * math.sqrt(T))
    return d1, d1 - vol * math.sqrt(T)


def bs_price(S: float, K: float, T: float, r: float, vol: float, kind: str = "call", q: float = 0.0) -> float:
    """European option price. T in years; r, vol, q as decimals (continuous)."""
    _check(S, K, T, vol)
    kind = _kind(kind)
    if T == 0 or vol == 0:
        fwd = S * math.exp((r - q) * T)
        intrinsic = max(fwd - K, 0) if kind == "call" else max(K - fwd, 0)
        return intrinsic * math.exp(-r * T)
    d1, d2 = _d1d2(S, K, T, r, vol, q)
    if kind == "call":
        return S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * math.exp(-q * T) * norm.cdf(-d1)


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
    kind = _kind(kind)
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
    kind = _kind(kind)
    low_p, high_p = bs_price(S, K, T, r, lo, kind, q), bs_price(S, K, T, r, hi, kind, q)
    if not low_p - 1e-10 <= price <= high_p + 1e-10:
        raise ValueError(f"price {price:.4f} is outside the no-arbitrage range [{low_p:.4f}, {high_p:.4f}]")
    if high_p - low_p < 1e-12 or price <= low_p + 1e-10:
        # at expiry, or priced at its zero-volatility value: every volatility fits, so there is no answer
        raise ValueError(f"price {price:.4f} does not depend on volatility here; implied volatility is undefined")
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
    """Cox-Ross-Rubinstein tree, vectorised with NumPy. Handles early exercise for American options."""
    _check(S, K, T, vol)
    kind = _kind(kind)
    if T == 0 or vol == 0:
        return bs_price(S, K, T, r, vol, kind, q)
    dt = T / steps
    u = math.exp(vol * math.sqrt(dt))
    d = 1 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    if not 0 < p < 1:
        raise ValueError("unstable tree: increase steps")
    disc = math.exp(-r * dt)
    sign = 1 if kind == "call" else -1
    j = np.arange(steps + 1)
    values = np.maximum(sign * (S * u**j * d ** (steps - j) - K), 0.0)
    for i in range(steps - 1, -1, -1):
        values = disc * (p * values[1:i + 2] + (1 - p) * values[: i + 1])
        if american:
            jj = j[: i + 1]
            values = np.maximum(values, sign * (S * u**jj * d ** (i - jj) - K))
    return float(values[0])


def second_order(S, K, T, r, vol, kind="call", q=0.0) -> dict:
    """Vanna (dDelta/dVol per vol point), volga (dVega/dVol per vol point²) and charm (dDelta per day)."""
    _check(S, K, T, vol)
    kind = _kind(kind)
    if T <= 0 or vol <= 0:
        raise ValueError("needs T > 0 and vol > 0")
    d1, d2 = _d1d2(S, K, T, r, vol, q)
    sqT = math.sqrt(T)
    dq = math.exp(-q * T)
    pdf = norm.pdf(d1)
    vanna = -dq * pdf * d2 / vol / 100
    volga = S * dq * pdf * sqT * d1 * d2 / vol / 10_000
    charm_common = dq * pdf * (2 * (r - q) * T - d2 * vol * sqT) / (2 * T * vol * sqT)
    if kind == "call":
        charm = q * dq * norm.cdf(d1) - charm_common
    else:
        charm = -q * dq * norm.cdf(-d1) - charm_common
    return {"vanna": float(vanna), "volga": float(volga), "charm": float(charm / 365)}


def prob_above(S, K, T, vol, mu=0.0, q=0.0) -> float:
    """Probability that a lognormal price ends above K. ``mu`` = drift (use r for risk-neutral)."""
    if T <= 0 or vol <= 0:
        return float(S > K)
    d2 = (math.log(S / K) + (mu - q - 0.5 * vol * vol) * T) / (vol * math.sqrt(T))
    return float(norm.cdf(d2))


def expected_move(S, T, vol) -> float:
    """One standard deviation price move over T years: S · σ · √T."""
    return S * vol * math.sqrt(T)


@dataclass
class MCResult:
    price: float
    std_error: float
    paths: int

    @property
    def ci95(self) -> tuple[float, float]:
        return self.price - 1.96 * self.std_error, self.price + 1.96 * self.std_error


def monte_carlo(S, K, T, r, vol, kind="call", style="european", barrier: float | None = None,
                q=0.0, paths=100_000, steps=252, seed=0) -> MCResult:
    """Monte Carlo pricer under geometric Brownian motion with antithetic variates.

    style:
      ``european``  payoff on the final price
      ``asian``     payoff on the arithmetic average price (average-price option)
      ``up_and_out`` / ``down_and_out``  knocked out if the path touches ``barrier``
      ``lookback``  floating strike: call pays S_T − min(S), put pays max(S) − S_T (K ignored)
    """
    _check(S, K, T, vol)
    kind = _kind(kind)
    if style in ("up_and_out", "down_and_out") and barrier is None:
        raise ValueError("barrier options need a barrier level")
    rng = np.random.default_rng(seed)
    half = max(paths // 2, 1)
    steps = 1 if style == "european" else steps
    dt = T / steps
    sign = 1 if kind == "call" else -1
    drift, diff = (r - q - 0.5 * vol**2) * dt, vol * math.sqrt(dt)

    def payoff_of(path):
        final = path[:, -1]
        if style == "european":
            return np.maximum(sign * (final - K), 0)
        if style == "asian":
            return np.maximum(sign * (path.mean(axis=1) - K), 0)
        if style == "up_and_out":
            return np.where(path.max(axis=1) < barrier, np.maximum(sign * (final - K), 0), 0.0)
        if style == "down_and_out":
            return np.where(path.min(axis=1) > barrier, np.maximum(sign * (final - K), 0), 0.0)
        if style == "lookback":
            lo, hi = np.minimum(path.min(axis=1), S), np.maximum(path.max(axis=1), S)
            return final - lo if kind == "call" else hi - final
        raise ValueError(f"unknown style {style!r}")

    # simulate in chunks of ~1M numbers so memory stays small whatever `paths` is
    chunk = max(1, 1_000_000 // steps)
    pair_means = []
    for start in range(0, half, chunk):
        m = min(chunk, half - start)
        z = rng.standard_normal((m, steps))
        up = S * np.exp(np.cumsum(drift + diff * z, axis=1))
        down = S * np.exp(np.cumsum(drift - diff * z, axis=1))  # antithetic twin
        pair_means.append((payoff_of(up) + payoff_of(down)) / 2)
    pair = math.exp(-r * T) * np.concatenate(pair_means)
    return MCResult(float(pair.mean()), float(pair.std(ddof=1) / math.sqrt(half)), 2 * half)
