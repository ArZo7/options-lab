"""Command line.

  options-lab price    --spot 100 --strike 105 --days 30 --vol 0.25
  options-lab iv       --spot 100 --strike 105 --days 30 --price 1.20
  options-lab strategy iron_condor --spot 100 --days 45 --vol 0.22
  options-lab strategy iron_condor --ticker SPY --days 30      # live spot + smile IV per leg
  options-lab chain    SPY --open                              # volatility report from the live chain
  options-lab exotic   asian --spot 100 --strike 100 --days 365 --vol 0.2
  options-lab list
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import webbrowser
from pathlib import Path

import numpy as np

from . import __version__
from .pricing import binomial_price, greeks, implied_vol, monte_carlo, prob_above, second_order
from .strategies import NAMES, build

BG, FG, MUTED, GRID = "#0f1420", "#e6ebf5", "#8a94ab", "#232c40"


def _common(p, spot_required=True):
    p.add_argument("--spot", type=float, required=spot_required)
    p.add_argument("--days", type=float, default=30, help="calendar days to expiry")
    p.add_argument("--rate", type=float, default=0.04, help="risk-free rate, e.g. 0.04")
    p.add_argument("--div", type=float, default=0.0, help="dividend yield, e.g. 0.01")


def _money(x):
    return "unlimited" if math.isinf(x) else f"{x:+.2f}"


def _style(ax, title):
    ax.set_facecolor(BG)
    ax.set_title(title, color=FG, loc="left", fontsize=11)
    ax.tick_params(colors=MUTED)
    ax.grid(color=GRID, lw=0.6)
    for s in ax.spines.values():
        s.set_visible(False)


def plot_strategy(strat, S, T, r, vol, q, path, prob: dict | None = None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    strikes = [leg.strike for leg in strat.legs if leg.kind != "stock"] + [S]
    span = max(max(strikes) - S, S - min(strikes)) / S + 0.12
    a = strat.analyse(S, width=min(span, 0.6))
    grid, pnl = a["grid"], a["pnl"]
    fig, (ax, hx) = plt.subplots(1, 2, figsize=(15, 5.2), facecolor=BG, gridspec_kw={"width_ratios": [1.15, 1]})
    ax.fill_between(grid, pnl, 0, where=pnl >= 0, color="#34d399", alpha=0.18, interpolate=True)
    ax.fill_between(grid, pnl, 0, where=pnl < 0, color="#f87171", alpha=0.18, interpolate=True)
    ax.plot(grid, pnl, color=FG, lw=1.8, label="At expiry")
    for frac, c in [(1.0, "#60a5fa"), (0.5, "#a78bfa")]:
        t = T * frac
        label = f"Today ({t * 365:.0f} days left)" if frac == 1.0 else f"Halfway ({t * 365:.0f} days left)"
        ax.plot(grid[::20], strat.value(grid[::20], t, r, vol, q), color=c, lw=1.2, ls="--", label=label)
    move = S * vol * math.sqrt(T)
    ax.axvspan(S - move, S + move, color="#60a5fa", alpha=0.06, label="±1σ expected move")
    ax.axhline(0, color="#56607a", lw=0.8)
    ax.axvline(S, color="#fbbf24", lw=0.9, ls=":", label=f"Spot {S:g}")
    for be in a["breakevens"]:
        ax.annotate(f"{be:.2f}", (be, 0), xytext=(0, -14), textcoords="offset points", color="#c9d1e0",
                    ha="center", fontsize=8)
    title = f"{strat.name.replace('_', ' ').title()} · profit/loss per share"
    if prob:
        title += f" · P(profit) {prob['pop']:.0%}"
    _style(ax, title)
    ax.legend(frameon=False, labelcolor=FG, fontsize=8)

    prices, days_left, z = strat.heatmap(S, T, r, vol, q, width=min(span, 0.4))
    lim = np.abs(z).max() or 1
    im = hx.imshow(z, aspect="auto", cmap="RdYlGn", norm=TwoSlopeNorm(0, -lim, lim),
                   extent=[prices[0], prices[-1], days_left[-1], days_left[0]])
    hx.axvline(S, color="#111", lw=0.8, ls=":")
    hx.set_xlabel("Underlying price", color=MUTED)
    hx.set_ylabel("Days to expiry", color=MUTED)
    _style(hx, "P&L heatmap: price × time")
    hx.grid(False)
    cb = fig.colorbar(im, ax=hx, pad=0.02)
    cb.ax.tick_params(colors=MUTED, labelsize=8)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def build_parser():
    ap = argparse.ArgumentParser(prog="options-lab", description="Options pricing and volatility toolkit")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("price", help="price an option and show Greeks")
    _common(p)
    p.add_argument("--strike", type=float, required=True)
    p.add_argument("--vol", type=float, required=True, help="volatility, e.g. 0.25")
    p.add_argument("--type", choices=["call", "put"], default="call")

    p = sub.add_parser("iv", help="implied volatility from a market price")
    _common(p)
    p.add_argument("--strike", type=float, required=True)
    p.add_argument("--price", type=float, required=True)
    p.add_argument("--type", choices=["call", "put"], default="call")

    p = sub.add_parser("strategy", help="analyse a multi-leg strategy and save a payoff chart")
    p.add_argument("name", choices=NAMES)
    _common(p, spot_required=False)
    p.add_argument("--vol", type=float, default=0.25)
    p.add_argument("--width", type=float, default=0.05, help="strike spacing as fraction of spot")
    p.add_argument("--drift", type=float, help="annual drift for probability of profit (default: --rate)")
    p.add_argument("--ticker", help="use the live spot and each strike's implied vol from this ticker's chain")
    p.add_argument("--demo", action="store_true", help="with --ticker: use a synthetic chain")
    p.add_argument("--out", default="reports")

    p = sub.add_parser("chain", help="volatility report from a live option chain")
    p.add_argument("ticker")
    p.add_argument("--expiries", type=int, default=8, help="how many expiries to load (default 8)")
    p.add_argument("--demo", action="store_true", help="synthetic chain (offline)")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--out", default="reports")
    p.add_argument("--open", action="store_true")

    p = sub.add_parser("exotic", help="Monte Carlo price of a path-dependent option")
    p.add_argument("style", choices=["european", "asian", "up_and_out", "down_and_out", "lookback"])
    _common(p)
    p.add_argument("--strike", type=float, help="strike (default: spot)")
    p.add_argument("--vol", type=float, required=True)
    p.add_argument("--type", choices=["call", "put"], default="call")
    p.add_argument("--barrier", type=float)
    p.add_argument("--paths", type=int, default=100_000)
    p.add_argument("--steps", type=int, default=252)
    p.add_argument("--seed", type=int, default=0)

    sub.add_parser("list", help="list strategies")
    return ap


def cmd_price(a):
    T = a.days / 365
    g = greeks(a.spot, a.strike, T, a.rate, a.vol, a.type, a.div)
    am = binomial_price(a.spot, a.strike, T, a.rate, a.vol, a.type, True, 1000, a.div)
    eu_tree = binomial_price(a.spot, a.strike, T, a.rate, a.vol, a.type, False, 1000, a.div)
    so = second_order(a.spot, a.strike, T, a.rate, a.vol, a.type, a.div)
    p_itm = prob_above(a.spot, a.strike, T, a.vol, a.rate, a.div)
    p_itm = p_itm if a.type == "call" else 1 - p_itm
    print(f"{a.type.upper()}  S={a.spot:g} K={a.strike:g} {a.days:g}d vol={a.vol:.0%} r={a.rate:.2%}")
    print(f"  European (Black-Scholes) {g.price:10.4f}")
    print(f"  American (binomial)      {am:10.4f}   early-exercise premium {max(am - eu_tree, 0):.4f}")
    print(f"  delta {g.delta:+.4f}  gamma {g.gamma:.4f}  vega {g.vega:.4f}/vol-pt  "
          f"theta {g.theta:+.4f}/day  rho {g.rho:+.4f}/1%")
    print(f"  vanna {so['vanna']:+.5f}  volga {so['volga']:+.5f}  charm {so['charm']:+.5f}/day")
    print(f"  chance of expiring in the money (risk-neutral): {p_itm:.1%}   "
          f"1σ expected move ±{a.spot * a.vol * math.sqrt(T):.2f}")


def cmd_strategy(a):
    T = a.days / 365
    spot, vol, source = a.spot, a.vol, "inputs"
    strat_vol_fn = None
    if a.ticker:
        from . import chain as ch

        c = ch.demo_chain(a.ticker) if a.demo else ch.fetch_chain(a.ticker)
        expiry = min(c.expiries, key=lambda e: abs((e - c.asof).days - a.days))
        fn, T = ch._fit_smile(c, expiry)
        if fn is None:
            raise SystemExit(f"not enough quotes for {a.ticker} around {a.days:g} days")
        spot, vol, strat_vol_fn = c.spot, float(fn(c.spot)), fn
        source = f"{a.ticker.upper()} chain, expiry {expiry:%Y-%m-%d}, ATM IV {vol:.1%}"
    if spot is None:
        raise SystemExit("--spot is required unless you pass --ticker")
    strat = build(a.name, spot, a.width)
    if strat_vol_fn is not None:
        for leg in strat.legs:
            if leg.kind != "stock":
                leg.vol = float(strat_vol_fn(leg.strike))
    strat.price_legs(spot, T, a.rate, vol, a.div)
    res = strat.analyse(spot)
    prob = strat.probability(spot, T, vol, a.rate if a.drift is None else a.drift, a.div)
    print(f"{a.name}  spot {spot:g}  {T * 365:.0f} days  vol {vol:.0%}  ({source})")
    for leg in strat.legs:
        if leg.kind == "stock":
            print(f"  {'long' if leg.qty > 0 else 'short'} {abs(leg.qty)} stock @ {leg.strike:.2f}")
        else:
            iv = f"  iv {leg.vol:.1%}" if leg.vol else ""
            print(f"  {'buy ' if leg.qty > 0 else 'sell'} {abs(leg.qty)} {leg.strike:g} {leg.kind} @ {leg.premium:.2f}{iv}")
    nd = strat.net_debit
    print(f"Net {'debit' if nd > 0 else 'credit'}: {abs(nd):.2f}")
    print(f"Max profit {_money(res['max_profit'])}  Max loss {_money(res['max_loss'])}  "
          f"Breakevens {', '.join(f'{b:.2f}' for b in res['breakevens']) or 'none'}")
    print(f"Probability of profit {prob['pop']:.1%}  Expected P&L {prob['expected_pnl']:+.2f}  "
          f"Chance of max loss {prob['p_max_loss']:.1%}")
    g = strat.greeks(spot, T, a.rate, vol, a.div)
    print("Greeks  " + "  ".join(f"{k} {v:+.4f}" for k, v in g.items()))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.name}.png"
    plot_strategy(strat, spot, T, a.rate, vol, a.div, path, prob)
    print(f"Chart: {path.resolve()}")


def cmd_chain(a):
    from . import chain as ch
    from .volreport import build as build_report

    c = ch.demo_chain(a.ticker) if a.demo else ch.fetch_chain(a.ticker, a.expiries, use_cache=not a.no_cache)
    page, summary = build_report(c, "synthetic demo chain" if a.demo else "Yahoo Finance")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{c.ticker.lower()}_vol_report.html"
    path.write_text(page)
    c.quotes.to_csv(out / f"{c.ticker.lower()}_chain.csv", index=False, float_format="%.5f")
    (out / f"{c.ticker.lower()}_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"{c.ticker}  spot {c.spot:,.2f}  ATM IV {summary['atm_iv']:.1%}  expected move ±{summary['expected_move_pct']:.1%}  "
          f"put/call OI {summary['put_call_oi']:.2f}  max pain {summary['max_pain']:,.0f}")
    print(ch.term_structure(c).assign(atm_iv=lambda d: d.atm_iv.map("{:.1%}".format)).to_string(index=False))
    print(f"Report: {path.resolve()}")
    if a.open:
        webbrowser.open(path.resolve().as_uri())


def cmd_exotic(a):
    K = a.strike or a.spot
    T = a.days / 365
    res = monte_carlo(a.spot, K, T, a.rate, a.vol, a.type, a.style, a.barrier, a.div, a.paths, a.steps, a.seed)
    vanilla = greeks(a.spot, K, T, a.rate, a.vol, a.type, a.div).price
    lo, hi = res.ci95
    print(f"{a.style} {a.type}  S={a.spot:g} K={K:g} {a.days:g}d vol={a.vol:.0%}"
          + (f" barrier={a.barrier:g}" if a.barrier else ""))
    print(f"  Monte Carlo price {res.price:.4f} ± {res.std_error:.4f}  (95% CI {lo:.4f} – {hi:.4f}, {res.paths:,} paths)")
    print(f"  Vanilla Black-Scholes {vanilla:.4f}   ratio {res.price / vanilla if vanilla else float('nan'):.2f}×")


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        if a.cmd == "list":
            print("\n".join(NAMES))
        elif a.cmd == "price":
            cmd_price(a)
        elif a.cmd == "iv":
            iv = implied_vol(a.price, a.spot, a.strike, a.days / 365, a.rate, a.type, a.div)
            print(f"Implied volatility: {iv:.2%}")
        elif a.cmd == "strategy":
            cmd_strategy(a)
        elif a.cmd == "chain":
            cmd_chain(a)
        elif a.cmd == "exotic":
            cmd_exotic(a)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
