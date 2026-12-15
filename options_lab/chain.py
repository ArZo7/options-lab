"""Live option-chain analytics: implied volatility smile, term structure, expected moves,
skew, max pain and the market's implied probability distribution."""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .pricing import bs_price, greeks, implied_vol

CACHE_DIR = Path.home() / ".cache" / "options-lab"


@dataclass
class Chain:
    ticker: str
    spot: float
    rate: float
    asof: pd.Timestamp
    quotes: pd.DataFrame  # expiry, T, kind, strike, bid, ask, mid, volume, oi, iv

    @property
    def expiries(self) -> list[pd.Timestamp]:
        return sorted(self.quotes["expiry"].unique())


# ---------------------------------------------------------------- loading

def _risk_free() -> float:
    """13-week T-bill yield from Yahoo (^IRX), falling back to 4%."""
    try:
        import yfinance as yf

        hist = yf.Ticker("^IRX").history(period="5d")
        if len(hist):
            return float(hist["Close"].iloc[-1]) / 100
    except Exception:  # noqa: BLE001 - network problems should not stop the report
        pass
    return 0.04


def fetch_chain(ticker: str, max_expiries: int = 8, min_days: int = 2, use_cache: bool = True) -> Chain:
    """Download calls and puts for the nearest ``max_expiries`` expiries (cached 15 minutes)."""
    ticker = ticker.upper()
    path = CACHE_DIR / f"chain_{hashlib.sha1(f'v2{ticker}{max_expiries}{min_days}'.encode()).hexdigest()[:12]}.pkl"
    if use_cache and path.exists() and time.time() - path.stat().st_mtime < 900:
        return pd.read_pickle(path)
    import yfinance as yf

    tk = yf.Ticker(ticker)
    expiries = list(tk.options)
    if not expiries:
        raise SystemExit(f"No listed options for {ticker}.")
    spot = float(tk.fast_info["lastPrice"])
    today = pd.Timestamp.today().normalize()
    rows = []
    picked = [e for e in expiries if (pd.Timestamp(e) - today).days >= min_days]
    # spread the picks: weeklies first, then monthlies further out
    if len(picked) > max_expiries:
        near = picked[: max_expiries // 2]
        far = picked[max_expiries // 2:]
        step = max(1, len(far) // (max_expiries - len(near)))
        picked = near + far[::step][: max_expiries - len(near)]
    for e in picked:
        oc = tk.option_chain(e)
        for kind, df in (("call", oc.calls), ("put", oc.puts)):
            d = df[["strike", "bid", "ask", "lastPrice", "volume", "openInterest", "impliedVolatility"]].copy()
            d.columns = ["strike", "bid", "ask", "last", "volume", "oi", "iv_yahoo"]
            d["kind"], d["expiry"] = kind, pd.Timestamp(e)
            rows.append(d)
    quotes = pd.concat(rows, ignore_index=True)
    chain = _finish(ticker, spot, _risk_free(), today, quotes)
    # Outside market hours Yahoo shows zero bids and asks, apart from a few stale quotes far from the money,
    # so nothing near the spot is left to measure volatility. Check before caching, so such a chain
    # isn't reused for 15 minutes after the open.
    if term_structure(chain).empty or expected_moves(chain).empty:
        raise ValueError(_no_quotes_message(ticker, quotes))
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        pd.to_pickle(chain, path)
    return chain


def _no_quotes_message(ticker: str, quotes: pd.DataFrame, now: pd.Timestamp | None = None) -> str:
    """Explain why no contract has a usable bid/ask, instead of failing later on an empty table."""
    n = len(quotes)
    quoted = int(((quotes["bid"] > 0) & (quotes["ask"] > quotes["bid"])).sum())
    detail = (f"all {n:,} option contracts show a zero bid and ask" if not quoted else
              f"only {quoted:,} of {n:,} option contracts have a bid and ask, "
              "too few near the current price to measure implied volatility")
    now = now if now is not None else pd.Timestamp.now(tz="America/New_York")
    open_now = now.weekday() < 5 and (9, 30) <= (now.hour, now.minute) < (16, 0)
    why = ("The market should be open, so it may be a holiday or Yahoo Finance's feed may be delayed."
           if open_now else
           f"The US options market is closed (it is {now:%a %H:%M} in New York; "
           "regular hours are Mon-Fri 9:30-16:00).")
    return (f"No live quotes for {ticker}: {detail}. {why} "
            "Try again when it opens, or run with --demo for a sample report.")


def demo_chain(ticker: str = "DEMO", spot: float = 500.0, rate: float = 0.04, seed: int = 0) -> Chain:
    """Synthetic chain with a realistic equity skew and upward-sloping term structure."""
    rng = np.random.default_rng(seed)
    today = pd.Timestamp("2026-12-11")
    rows = []
    for days in (7, 14, 30, 45, 63, 91, 182, 365):
        T = (days + 0.5) / 365  # same convention as _finish
        atm = 0.16 + 0.03 * math.sqrt(T)
        for K in np.arange(round(spot * 0.6 / 5) * 5, spot * 1.4, 5.0):
            k = math.log(K / spot) / math.sqrt(T)
            iv = max(atm * (1 - 0.55 * k + 0.9 * k * k), 0.05)
            for kind in ("call", "put"):
                fair = bs_price(spot, K, T, rate, iv, kind)
                spread = max(0.02, fair * 0.03)
                oi = int(rng.gamma(2, 400) * math.exp(-8 * (K / spot - (0.95 if kind == "put" else 1.03)) ** 2))
                rows.append({"strike": K, "bid": max(fair - spread / 2, 0.0), "ask": fair + spread / 2, "last": fair,
                             "volume": int(oi * rng.uniform(0.05, 0.4)), "oi": oi, "iv_yahoo": iv,
                             "kind": kind, "expiry": today + pd.Timedelta(days=days)})
    return _finish(ticker, spot, rate, today, pd.DataFrame(rows))


def _finish(ticker, spot, rate, today, q: pd.DataFrame) -> Chain:
    q = q.copy()
    q[["volume", "oi"]] = q[["volume", "oi"]].fillna(0)
    q["days"] = (q["expiry"] - today).dt.days.clip(lower=1)
    q["T"] = (q["days"] + 0.5) / 365  # expiry is at the close, so add half a day
    has_quote = (q["bid"] > 0) & (q["ask"] > q["bid"])
    q["mid"] = np.where(has_quote, (q["bid"] + q["ask"]) / 2, np.nan)
    q["spread_pct"] = np.where(has_quote, (q["ask"] - q["bid"]) / q["mid"], np.nan)
    q["iv"] = [_safe_iv(r.mid, spot, r.strike, r.T, rate, r.kind) if r.spread_pct < 0.5 else np.nan
               for r in q.itertuples()]
    q["otm"] = np.where(q["kind"] == "call", q["strike"] >= spot, q["strike"] <= spot)
    return Chain(ticker, float(spot), float(rate), today, q.sort_values(["expiry", "kind", "strike"]).reset_index(drop=True))


def _safe_iv(price, S, K, T, r, kind):
    if not np.isfinite(price) or price <= 0:
        return np.nan
    try:
        v = implied_vol(price, S, K, T, r, kind)
    except (ValueError, RuntimeError):
        return np.nan
    return v if 0.01 < v < 3 else np.nan


# ---------------------------------------------------------------- analytics

def smile(chain: Chain, expiry) -> pd.DataFrame:
    """Out-of-the-money IVs (puts below spot, calls above) for one expiry."""
    q = chain.quotes
    s = q[(q["expiry"] == expiry) & q["otm"] & q["iv"].notna()][["strike", "kind", "iv", "mid", "oi"]]
    s = s.assign(moneyness=s["strike"] / chain.spot)
    return s[(s["moneyness"] > 0.6) & (s["moneyness"] < 1.5)].sort_values("strike")


def _fit_smile(chain: Chain, expiry):
    """Quadratic fit of IV in log-moneyness; returns (fn(K) -> iv, T)."""
    s = smile(chain, expiry)
    if len(s) < 5:
        return None, None
    T = float(chain.quotes.loc[chain.quotes["expiry"] == expiry, "T"].iloc[0])
    x = np.log(s["strike"] / chain.spot)
    w = 1 / (0.05 + np.abs(x))  # trust near-the-money quotes more
    coef = np.polyfit(x, s["iv"], 2, w=w)
    lo, hi = s["iv"].min() * 0.7, s["iv"].max() * 1.3
    return (lambda K: np.clip(np.polyval(coef, np.log(np.asarray(K) / chain.spot)), lo, hi)), T


def atm_iv(chain: Chain, expiry) -> float:
    fn, _ = _fit_smile(chain, expiry)
    return float(fn(chain.spot)) if fn else np.nan


def term_structure(chain: Chain) -> pd.DataFrame:
    rows = []
    for e in chain.expiries:
        days = int(chain.quotes.loc[chain.quotes["expiry"] == e, "days"].iloc[0])
        rows.append({"expiry": e, "days": days, "atm_iv": atm_iv(chain, e)})
    return pd.DataFrame(rows).dropna()


def expected_moves(chain: Chain) -> pd.DataFrame:
    """Market-implied move from the at-the-money straddle (≈0.8 × straddle ≈ 1σ)."""
    q, rows = chain.quotes, []
    for e in chain.expiries:
        d = q[(q["expiry"] == e) & q["mid"].notna()]
        strikes = sorted(set(d.loc[d["kind"] == "call", "strike"]) & set(d.loc[d["kind"] == "put", "strike"]))
        if not strikes:
            continue
        k = min(strikes, key=lambda x: abs(x - chain.spot))
        straddle = float(d[(d["strike"] == k)]["mid"].sum())
        rows.append({"expiry": e, "days": int(d["days"].iloc[0]), "atm_strike": k, "straddle": straddle,
                     "move": straddle * 0.8, "move_pct": straddle * 0.8 / chain.spot,
                     "low": chain.spot - straddle * 0.8, "high": chain.spot + straddle * 0.8})
    return pd.DataFrame(rows)


def skew(chain: Chain) -> pd.DataFrame:
    """25-delta risk reversal (put IV − call IV) and butterfly per expiry from the fitted smile."""
    rows = []
    for e in chain.expiries:
        fn, T = _fit_smile(chain, e)
        if fn is None:
            continue
        grid = np.linspace(chain.spot * 0.6, chain.spot * 1.4, 400)
        ivs = fn(grid)
        cd = np.array([greeks(chain.spot, k, T, chain.rate, v, "call").delta for k, v in zip(grid, ivs, strict=True)])
        pd_ = cd - 1  # put delta (no dividends)
        call25 = float(ivs[np.argmin(np.abs(cd - 0.25))])
        put25 = float(ivs[np.argmin(np.abs(pd_ + 0.25))])
        atm = float(fn(chain.spot))
        rows.append({"expiry": e, "days": int(round(T * 365 - 0.5)), "atm_iv": atm, "put25_iv": put25, "call25_iv": call25,
                     "risk_reversal": put25 - call25, "butterfly": (put25 + call25) / 2 - atm})
    return pd.DataFrame(rows)


def max_pain(chain: Chain, expiry) -> float:
    """Strike at which option holders' total payout at expiry would be smallest."""
    d = chain.quotes[chain.quotes["expiry"] == expiry]
    strikes = np.sort(d["strike"].unique())
    calls = d[d["kind"] == "call"][["strike", "oi"]].to_numpy()
    puts = d[d["kind"] == "put"][["strike", "oi"]].to_numpy()
    pain = [(np.maximum(s - calls[:, 0], 0) * calls[:, 1]).sum() + (np.maximum(puts[:, 0] - s, 0) * puts[:, 1]).sum()
            for s in strikes]
    return float(strikes[int(np.argmin(pain))])


def positioning(chain: Chain) -> dict:
    q = chain.quotes
    c, p = q[q["kind"] == "call"], q[q["kind"] == "put"]
    return {"put_call_volume": float(p["volume"].sum() / max(c["volume"].sum(), 1)),
            "put_call_oi": float(p["oi"].sum() / max(c["oi"].sum(), 1)),
            "total_oi": int(q["oi"].sum())}


def implied_distribution(chain: Chain, expiry, points: int = 400) -> pd.DataFrame | None:
    """Risk-neutral density of the price at expiry (Breeden-Litzenberger: f(K) = e^{rT} ∂²C/∂K²).

    Call prices come from the smoothed smile so the second derivative is stable. Compared with
    a lognormal at the ATM IV, equity densities usually show a fatter left tail: the crash risk
    the market is paying for.
    """
    fn, T = _fit_smile(chain, expiry)
    if fn is None:
        return None
    K = np.linspace(chain.spot * 0.55, chain.spot * 1.45, points)
    C = np.array([bs_price(chain.spot, k, T, chain.rate, float(v), "call") for k, v in zip(K, fn(K), strict=True)])
    dk = K[1] - K[0]
    dens = np.exp(chain.rate * T) * np.gradient(np.gradient(C, dk), dk)
    dens[:3] = dens[-3:] = 0.0  # finite-difference edge artefacts
    dens = np.clip(dens, 0, None)
    dens /= np.trapezoid(dens, K) if hasattr(np, "trapezoid") else np.trapz(dens, K)
    atm = float(fn(chain.spot))
    sd = atm * math.sqrt(T)
    mu = math.log(chain.spot) + (chain.rate - 0.5 * atm**2) * T
    logn = np.exp(-((np.log(K) - mu) ** 2) / (2 * sd**2)) / (K * sd * math.sqrt(2 * math.pi))
    return pd.DataFrame({"price": K, "implied": dens, "lognormal": logn})


def tail_probs(dist: pd.DataFrame, spot: float, moves=(-0.2, -0.1, -0.05, 0.05, 0.1, 0.2)) -> pd.DataFrame:
    """Probability of finishing below (for drops) or above (for rises) spot × (1 + move)."""
    K, dk = dist["price"].to_numpy(), dist["price"].diff().median()
    rows = []
    for m in moves:
        level = spot * (1 + m)
        mask = K <= level if m < 0 else K >= level
        rows.append({"move": m, "level": level,
                     "implied": float(dist["implied"][mask].sum() * dk),
                     "lognormal": float(dist["lognormal"][mask].sum() * dk)})
    return pd.DataFrame(rows)
