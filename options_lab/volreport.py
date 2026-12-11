"""HTML volatility report for a ticker's option chain."""
from __future__ import annotations

import base64
import html
import io
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import chain as ch  # noqa: E402

BG, CARD, FG, MUTED, GRID = "#0b0f19", "#0f1420", "#e6ebf5", "#8a94ab", "#232c40"
GREEN, RED, BLUE, AMBER, VIOLET = "#34d399", "#f87171", "#60a5fa", "#fbbf24", "#a78bfa"


def _b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=115, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _ax(ax, title):
    ax.set_facecolor(CARD)
    ax.set_title(title, color=FG, loc="left", fontsize=10)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)


def smile_chart(c: ch.Chain, expiries) -> str:
    fig, ax = plt.subplots(figsize=(6.4, 4), facecolor=CARD)
    _ax(ax, "Volatility smile (out-of-the-money quotes)")
    cmap = matplotlib.colormaps["cool"]
    for i, e in enumerate(expiries):
        s = ch.smile(c, e)
        if s.empty:
            continue
        days = int(c.quotes.loc[c.quotes["expiry"] == e, "days"].iloc[0])
        ax.plot(s["moneyness"] * 100, s["iv"] * 100, "o-", ms=2.5, lw=1.2,
                color=cmap(i / max(len(expiries) - 1, 1)), label=f"{days}d")
    ax.axvline(100, color=AMBER, lw=0.8, ls=":")
    ax.set_xlabel("Strike as % of spot", color=MUTED, fontsize=8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.legend(frameon=False, labelcolor=FG, fontsize=7, ncol=2)
    return _b64(fig)


def term_chart(ts: pd.DataFrame, sk: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(6.4, 4), facecolor=CARD)
    _ax(ax, "Term structure: ATM and 25-delta IV")
    ax.plot(ts["days"], ts["atm_iv"] * 100, "o-", color=BLUE, lw=1.6, label="ATM")
    if not sk.empty:
        ax.plot(sk["days"], sk["put25_iv"] * 100, "o--", color=RED, lw=1.0, ms=3, label="25Δ put")
        ax.plot(sk["days"], sk["call25_iv"] * 100, "o--", color=GREEN, lw=1.0, ms=3, label="25Δ call")
    ax.set_xlabel("Days to expiry", color=MUTED, fontsize=8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.legend(frameon=False, labelcolor=FG, fontsize=8)
    return _b64(fig)


def distribution_chart(c: ch.Chain, dist: pd.DataFrame, days: int, moves: pd.Series | None) -> str:
    fig, ax = plt.subplots(figsize=(6.4, 4), facecolor=CARD)
    _ax(ax, f"Market-implied price distribution in {days} days")
    ax.fill_between(dist["price"], dist["implied"], color=VIOLET, alpha=0.35, label="Implied by option prices")
    ax.plot(dist["price"], dist["implied"], color=VIOLET, lw=1.4)
    ax.plot(dist["price"], dist["lognormal"], color=MUTED, lw=1.1, ls="--", label="Lognormal at ATM IV")
    ax.axvline(c.spot, color=AMBER, lw=0.9, ls=":", label=f"Spot {c.spot:,.2f}")
    if moves is not None:
        ax.axvspan(moves["low"], moves["high"], color=BLUE, alpha=0.08, label="Expected move (straddle)")
    ax.set_yticks([])
    ax.set_xlim(c.spot * 0.72, c.spot * 1.25)
    ax.legend(frameon=False, labelcolor=FG, fontsize=7.5)
    return _b64(fig)


def oi_chart(c: ch.Chain, expiry, pain: float) -> str:
    d = c.quotes[(c.quotes["expiry"] == expiry) & (c.quotes["strike"].between(c.spot * 0.85, c.spot * 1.15))]
    calls = d[d["kind"] == "call"].groupby("strike")["oi"].sum()
    puts = d[d["kind"] == "put"].groupby("strike")["oi"].sum()
    fig, ax = plt.subplots(figsize=(6.4, 4), facecolor=CARD)
    days = int(d["days"].iloc[0]) if len(d) else 0
    _ax(ax, f"Open interest by strike ({days}d expiry)")
    width = (d["strike"].diff().replace(0, np.nan).median() or 1) * 0.42
    ax.bar(calls.index + width / 2, calls.values, width=width, color=GREEN, alpha=0.8, label="Calls")
    ax.bar(puts.index - width / 2, puts.values, width=width, color=RED, alpha=0.8, label="Puts")
    ax.axvline(c.spot, color=AMBER, lw=0.9, ls=":", label="Spot")
    ax.axvline(pain, color=FG, lw=0.9, ls="--", label=f"Max pain {pain:g}")
    ax.legend(frameon=False, labelcolor=FG, fontsize=7.5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    return _b64(fig)


def _p(x, signed=False):
    return "–" if pd.isna(x) else (f"{x:+.1%}" if signed else f"{x:.1%}")


def _ratio(a, b) -> str:
    if b > 1e-4:
        return f"{a / b:.1f}×"
    return "∞" if a > 1e-4 else "–"


def _kpi(label, value, sub=""):
    return f"<div class='kpi'><span>{label}</span><b>{value}</b><small>{sub}</small></div>"


def build(c: ch.Chain, source: str) -> tuple[str, dict]:
    ts, mv, sk = ch.term_structure(c), ch.expected_moves(c), ch.skew(c)
    pos = ch.positioning(c)
    # the "focus" expiry: first one at least ~3 weeks out, for distribution and OI
    focus = next((e for e in c.expiries if (e - c.asof).days >= 20), c.expiries[-1])
    near = next((e for e in c.expiries if (e - c.asof).days >= 5), c.expiries[0])
    focus_days = int(c.quotes.loc[c.quotes["expiry"] == focus, "days"].iloc[0])
    dist = ch.implied_distribution(c, focus)
    tails = ch.tail_probs(dist, c.spot) if dist is not None else pd.DataFrame()
    pain = ch.max_pain(c, near)
    mv_focus = mv[mv["expiry"] == focus].iloc[0] if (mv["expiry"] == focus).any() else None
    slope = ts["atm_iv"].iloc[-1] - ts["atm_iv"].iloc[0] if len(ts) > 1 else np.nan
    shape = "contango (calm)" if slope > 0.005 else ("backwardation (stress)" if slope < -0.005 else "flat")

    summary = {"spot": c.spot, "atm_iv": float(ts["atm_iv"].iloc[0]) if len(ts) else np.nan,
               "term_slope": float(slope), "max_pain": pain, **pos,
               "expected_move_pct": float(mv_focus["move_pct"]) if mv_focus is not None else np.nan}

    kpis = "".join([
        _kpi("Spot", f"{c.spot:,.2f}", f"risk-free {c.rate:.2%}"),
        _kpi(f"ATM IV · {int(ts['days'].iloc[0])}d" if len(ts) else "ATM IV", _p(summary["atm_iv"]), f"term structure: {shape}"),
        _kpi(f"Expected move · {focus_days}d", f"±{_p(summary['expected_move_pct'])}",
             f"{mv_focus['low']:,.0f} – {mv_focus['high']:,.0f}" if mv_focus is not None else ""),
        _kpi("25Δ risk reversal", f"{sk['risk_reversal'].iloc[0] * 100:+.1f} vol" if len(sk) else "–", "puts over calls = crash hedging"),
        _kpi("Put/call OI", f"{pos['put_call_oi']:.2f}", f"volume {pos['put_call_volume']:.2f} · OI {pos['total_oi']:,}"),
        _kpi("Max pain", f"{pain:,.0f}", f"nearest weekly-plus expiry · {(pain / c.spot - 1):+.1%} from spot"),
    ])
    mv_rows = "".join(
        f"<tr><td>{r.expiry:%a %d %b %Y}</td><td class='num'>{r.days}</td><td class='num'>{r.atm_strike:g}</td>"
        f"<td class='num'>{r.straddle:,.2f}</td><td class='num'>±{r.move:,.2f}</td><td class='num'>±{r.move_pct:.1%}</td>"
        f"<td class='num'>{r.low:,.2f} – {r.high:,.2f}</td></tr>" for r in mv.itertuples())
    sk_rows = "".join(
        f"<tr><td>{r.expiry:%d %b %Y}</td><td class='num'>{r.days}</td><td class='num'>{r.atm_iv:.1%}</td>"
        f"<td class='num'>{r.put25_iv:.1%}</td><td class='num'>{r.call25_iv:.1%}</td>"
        f"<td class='num'>{r.risk_reversal * 100:+.1f}</td><td class='num'>{r.butterfly * 100:+.1f}</td></tr>" for r in sk.itertuples())
    tail_rows = "".join(
        f"<tr><td>{'Below' if r.move < 0 else 'Above'} {r.level:,.2f} ({r.move:+.0%})</td><td class='num'>{r.implied:.1%}</td>"
        f"<td class='num'>{r.lognormal:.1%}</td><td class='num {'warn' if r.implied > 1.5 * r.lognormal + 0.005 else ''}'>"
        f"{_ratio(r.implied, r.lognormal)}</td></tr>" for r in tails.itertuples())
    shown = c.expiries[:: max(1, len(c.expiries) // 6)][:6]
    dist_img = distribution_chart(c, dist, focus_days, mv_focus) if dist is not None else ""

    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(c.ticker)} volatility report</title><style>
:root{{color-scheme:dark}} *{{box-sizing:border-box}}
body{{margin:0;background:{BG};color:{FG};font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif}}
main{{max-width:1180px;margin:0 auto;padding:36px 22px 60px}} h1{{font-size:32px;margin:0}} h2{{font-size:20px;margin:36px 0 4px}}
.sub{{color:{MUTED};margin:4px 0 14px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:18px 0}}
.kpi{{background:{CARD};border:1px solid #1d2638;border-radius:12px;padding:12px 14px}}
.kpi span{{display:block;color:{MUTED};font-size:12px}} .kpi b{{display:block;font-size:20px;margin:2px 0}} .kpi small{{color:#69738a;font-size:11.5px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:14px}} @media(max-width:900px){{.grid{{grid-template-columns:1fr}}}}
.card{{background:{CARD};border:1px solid #1d2638;border-radius:12px;padding:12px 14px;overflow-x:auto}} img{{width:100%;display:block}}
table{{width:100%;border-collapse:collapse;font-size:13px}} th{{color:{MUTED};font-weight:500;text-align:left;padding:5px 7px}}
td{{padding:5px 7px;border-top:1px solid #1a2233;white-space:nowrap}} .num{{text-align:right;font-variant-numeric:tabular-nums}}
.warn{{color:{AMBER};font-weight:600}} footer{{color:#69738a;margin-top:40px;font-size:12px;border-top:1px solid #1a2233;padding-top:14px}}
</style></head><body><main>
<h1>{html.escape(c.ticker)} options · volatility report</h1>
<p class="sub">Generated {datetime.now():%Y-%m-%d %H:%M} · data: {html.escape(source)} · {len(c.expiries)} expiries ·
{int(c.quotes['iv'].notna().sum()):,} quotes with a solvable implied volatility (from bid/ask mid)</p>
<div class="kpis">{kpis}</div>
<div class="grid">
<div class="card"><img alt="smile" src="data:image/png;base64,{smile_chart(c, shown)}"></div>
<div class="card"><img alt="term structure" src="data:image/png;base64,{term_chart(ts, sk)}"></div>
<div class="card">{f'<img alt="distribution" src="data:image/png;base64,{dist_img}">' if dist_img else 'Not enough quotes.'}</div>
<div class="card"><img alt="open interest" src="data:image/png;base64,{oi_chart(c, near, pain)}"></div>
</div>
<h2>What the market is pricing</h2>
<p class="sub">Probabilities from the implied distribution ({focus_days} days) vs a plain lognormal with the same ATM volatility.
Ratios well above 1× mean the market charges extra for that tail.</p>
<div class="card"><table><thead><tr><th>Outcome at expiry</th><th class="num">Market-implied</th><th class="num">Lognormal</th>
<th class="num">Ratio</th></tr></thead><tbody>{tail_rows}</tbody></table></div>
<h2>Expected move by expiry</h2><p class="sub">≈ 0.8 × the at-the-money straddle, the market's one-standard-deviation range.</p>
<div class="card"><table><thead><tr><th>Expiry</th><th class="num">Days</th><th class="num">ATM strike</th><th class="num">Straddle</th>
<th class="num">Move</th><th class="num">%</th><th class="num">Range</th></tr></thead><tbody>{mv_rows}</tbody></table></div>
<h2>Skew</h2><p class="sub">Risk reversal = 25-delta put IV − 25-delta call IV (vol points); butterfly = wings over ATM.</p>
<div class="card"><table><thead><tr><th>Expiry</th><th class="num">Days</th><th class="num">ATM IV</th><th class="num">25Δ put</th>
<th class="num">25Δ call</th><th class="num">Risk reversal</th><th class="num">Butterfly</th></tr></thead><tbody>{sk_rows}</tbody></table></div>
<footer>Implied volatilities are solved from bid/ask mids with Black-Scholes (no dividends). The implied distribution uses
Breeden-Litzenberger on a smoothed smile and is risk-neutral, not a forecast. Not investment advice.</footer>
</main></body></html>"""
    return page, summary
