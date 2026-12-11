"""Command line.

  python -m options_lab price  --spot 100 --strike 105 --days 30 --vol 0.25
  python -m options_lab iv     --spot 100 --strike 105 --days 30 --price 1.20
  python -m options_lab strategy iron_condor --spot 100 --days 45 --vol 0.22
  python -m options_lab list
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from .pricing import binomial_price, greeks, implied_vol
from .strategies import NAMES, build


def _common(p):
    p.add_argument("--spot", type=float, required=True)
    p.add_argument("--days", type=float, default=30, help="calendar days to expiry")
    p.add_argument("--rate", type=float, default=0.04, help="risk-free rate, e.g. 0.04")
    p.add_argument("--div", type=float, default=0.0, help="dividend yield, e.g. 0.01")


def _money(x):
    return "unlimited" if math.isinf(x) else f"{x:+.2f}"


def plot_strategy(strat, S, T, r, vol, q, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    strikes = [leg.strike for leg in strat.legs if leg.kind != "stock"] + [S]
    span = max(max(strikes) - S, S - min(strikes)) / S + 0.12
    a = strat.analyse(S, width=min(span, 0.6))
    grid, pnl = a["grid"], a["pnl"]
    fig, ax = plt.subplots(figsize=(9, 5.2), facecolor="#0f1420")
    ax.set_facecolor("#0f1420")
    ax.fill_between(grid, pnl, 0, where=pnl >= 0, color="#34d399", alpha=0.18, interpolate=True)
    ax.fill_between(grid, pnl, 0, where=pnl < 0, color="#f87171", alpha=0.18, interpolate=True)
    ax.plot(grid, pnl, color="#e6ebf5", lw=1.8, label="At expiry")
    for frac, c in [(1.0, "#60a5fa"), (0.5, "#a78bfa")]:
        t = T * frac
        label = f"Today ({t * 365:.0f} days left)" if frac == 1.0 else f"Halfway ({t * 365:.0f} days left)"
        ax.plot(grid[::20], strat.value(grid[::20], t, r, vol, q), color=c, lw=1.2, ls="--", label=label)
    ax.axhline(0, color="#56607a", lw=0.8)
    ax.axvline(S, color="#fbbf24", lw=0.9, ls=":", label=f"Spot {S:g}")
    for be in a["breakevens"]:
        ax.annotate(f"{be:.2f}", (be, 0), xytext=(0, -14), textcoords="offset points", color="#c9d1e0",
                    ha="center", fontsize=8)
    ax.set_title(f"{strat.name.replace('_', ' ').title()} · profit/loss per share", color="#e6ebf5", loc="left")
    ax.tick_params(colors="#8a94ab")
    ax.grid(color="#232c40", lw=0.6)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.legend(frameon=False, labelcolor="#e6ebf5", fontsize=8)
    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor="#0f1420")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Options pricing toolkit")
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
    _common(p)
    p.add_argument("--vol", type=float, default=0.25)
    p.add_argument("--width", type=float, default=0.05, help="strike spacing as fraction of spot")
    p.add_argument("--out", default="reports")

    sub.add_parser("list", help="list strategies")
    a = ap.parse_args(argv)

    if a.cmd == "list":
        print("\n".join(NAMES))
        return 0

    T = a.days / 365
    if a.cmd == "price":
        g = greeks(a.spot, a.strike, T, a.rate, a.vol, a.type, a.div)
        am = binomial_price(a.spot, a.strike, T, a.rate, a.vol, a.type, True, 400, a.div)
        print(f"{a.type.upper()}  S={a.spot:g} K={a.strike:g} {a.days:g}d vol={a.vol:.0%} r={a.rate:.2%}")
        print(f"  European (Black-Scholes) {g.price:10.4f}")
        print(f"  American (binomial)      {am:10.4f}   early-exercise premium {am - g.price:.4f}")
        print(f"  delta {g.delta:+.4f}  gamma {g.gamma:.4f}  vega {g.vega:.4f}/vol-pt  "
              f"theta {g.theta:+.4f}/day  rho {g.rho:+.4f}/1%")
    elif a.cmd == "iv":
        iv = implied_vol(a.price, a.spot, a.strike, T, a.rate, a.type, a.div)
        print(f"Implied volatility: {iv:.2%}")
    else:
        strat = build(a.name, a.spot, a.width).price_legs(a.spot, T, a.rate, a.vol, a.div)
        res = strat.analyse(a.spot)
        print(f"{a.name}  spot {a.spot:g}  {a.days:g} days  vol {a.vol:.0%}")
        for leg in strat.legs:
            if leg.kind == "stock":
                print(f"  {'long' if leg.qty > 0 else 'short'} {abs(leg.qty)} stock @ {leg.strike:.2f}")
            else:
                print(f"  {'buy ' if leg.qty > 0 else 'sell'} {abs(leg.qty)} {leg.strike:g} {leg.kind} @ {leg.premium:.2f}")
        nd = strat.net_debit
        print(f"Net {'debit' if nd > 0 else 'credit'}: {abs(nd):.2f}")
        print(f"Max profit {_money(res['max_profit'])}  Max loss {_money(res['max_loss'])}  "
              f"Breakevens {', '.join(f'{b:.2f}' for b in res['breakevens']) or 'none'}")
        g = strat.greeks(a.spot, T, a.rate, a.vol, a.div)
        print("Greeks  " + "  ".join(f"{k} {v:+.4f}" for k, v in g.items()))
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{a.name}.png"
        plot_strategy(strat, a.spot, T, a.rate, a.vol, a.div, path)
        print(f"Chart: {path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
