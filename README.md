# Options Lab

[![CI](https://github.com/ArZo7/options-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/ArZo7/options-lab/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

An options toolkit that reads what the market is pricing. Point it at a ticker and it pulls the live option
chain, solves its own implied volatilities, and shows you the smile, the term structure, the expected move,
the skew, where open interest sits, and the **probability distribution the market is implying** for the
stock at expiry. On top of that: pricing with first and second-order Greeks, Monte Carlo for exotics,
strategy odds, and a zero-install browser playground.

![SPY volatility report](docs/vol_report.png)

*Live SPY report from 12 Dec 2026: 1,671 quotes solved for IV across 8 expiries. Note the purple curve
(market-implied) leaning left of the dashed lognormal: the market prices a ~2× bigger chance of a 10% drop
than a normal model does, and a much smaller chance of a 10% rally. That is crash insurance, visible in
the numbers.*

## Quick start

```bash
pip install -e .            # or: pip install -r requirements.txt

options-lab chain SPY --open                                   # live volatility report
options-lab strategy iron_condor --ticker SPY --days 30        # priced off the live smile
options-lab price --spot 100 --strike 105 --days 30 --vol 0.25 --type put
options-lab exotic up_and_out --spot 100 --vol 0.2 --days 365 --barrier 130
```

Everything works offline too: add `--demo` to `chain`, or to `strategy --ticker`, for a synthetic skewed chain.
`python -m options_lab ...` works without installing.

## What's inside

### 1. Volatility report — `chain TICKER`

| Section | What it tells you |
|---|---|
| **Smile** per expiry | How much more the market pays for downside strikes (out-of-the-money quotes only) |
| **Term structure** (ATM, 25Δ put, 25Δ call) | Contango = calm; backwardation = stress priced into the near term |
| **Expected move** | ≈ 0.8 × ATM straddle: the market's ±1σ range per expiry |
| **Skew table** | 25-delta risk reversal and butterfly in vol points |
| **Open interest** by strike | Where positions are concentrated, plus max pain and put/call ratios |
| **Implied distribution** | Breeden-Litzenberger on a smoothed smile vs a lognormal at the same ATM IV |
| **Tail table** | Market-implied vs lognormal odds of ±5/10/20% moves, with the ratio |

It also writes `<ticker>_chain.csv` (every quote with mid, spread, solved IV, moneyness) and a JSON summary.

Implied vols come from the **bid/ask mid**, solved with Black-Scholes. Quotes with spreads over 50% are
dropped. The vendor's IV column is kept for comparison, not trusted.

### 2. Strategies with odds — `strategy NAME`

```
$ options-lab strategy iron_condor --ticker SPY --days 30
iron_condor  spot 705.29  28 days  vol 20%  (SPY chain, expiry 2027-01-08, ATM IV 20.0%)
  buy  1 635 put @ 2.07  iv 28.7%
  sell 1 670 put @ 5.23  iv 24.1%
  sell 1 740 call @ 2.75  iv 16.5%
  buy  1 775 call @ 0.06  iv 13.5%
Net credit: 5.86
Max profit +5.86  Max loss -29.14  Breakevens 664.14, 745.86
Probability of profit 70.9%  Expected P&L -0.79  Chance of max loss 7.2%
```

With `--ticker`, each leg is priced at **its own strike's implied vol**, so the skew is in the premiums.
That is why the 635 put costs 28.7% vol and the 775 call only 13.5%. The 71% chance of profit
comes with a negative expected P&L: the classic short-premium trade-off, shown honestly.

![Iron condor](docs/iron_condor.png)

Strategies: long call/put, covered call, protective put, collar, bull call spread, bear put spread, straddle,
strangle, iron condor, butterfly. `--drift` sets the drift for the probability (default: the risk-free rate).

### 3. Pricing — `price`, `iv`, `exotic`

```
$ options-lab price --spot 100 --strike 100 --vol 0.2 --days 365 --rate 0.05
  European (Black-Scholes)    10.4506
  American (binomial)         10.4486   early-exercise premium 0.0000
  delta +0.6368  gamma 0.0188  vega 0.3752/vol-pt  theta -0.0176/day  rho +0.5323/1%
  vanna -0.00281  volga +0.00099  charm -0.00018/day
  chance of expiring in the money (risk-neutral): 56.0%   1σ expected move ±20.00

$ options-lab exotic up_and_out --spot 100 --vol 0.2 --days 365 --barrier 130
  Monte Carlo price 3.4833 ± 0.0167  (95% CI 3.4506 – 3.5161, 100,000 paths)
  Vanilla Black-Scholes 9.9251   ratio 0.35×
```

Exotic styles: `european`, `asian` (arithmetic average), `up_and_out`, `down_and_out`, `lookback`
(floating strike). Antithetic variates, simulated in chunks so 100k × 252 paths stay under ~170 MB of RAM.

### 4. Browser playground — `web/index.html`

![Playground](docs/playground.png)

Open the file in any browser, with no server or internet needed. Pick from 15 presets or build your own legs,
then drag spot, vol, time and rates. You get the payoff at expiry and at any what-if date, a ±1σ band,
the chance of profit, position Greeks and a live P&L heatmap. **Copy share link** encodes the whole position
in the URL.

## Library

```python
from options_lab.pricing import bs_price, greeks, second_order, implied_vol, binomial_price, monte_carlo
from options_lab import chain as ch

bs_price(100, 100, 1, 0.05, 0.2, "call")                       # 10.4506
second_order(100, 105, 0.5, 0.04, 0.25, "put")                 # {'vanna': ..., 'volga': ..., 'charm': ...}
monte_carlo(100, 100, 1, 0.05, 0.2, "call", "asian").ci95

c = ch.fetch_chain("QQQ")                                      # or ch.demo_chain()
ch.term_structure(c); ch.skew(c); ch.expected_moves(c); ch.max_pain(c, c.expiries[1])
ch.tail_probs(ch.implied_distribution(c, c.expiries[4]), c.spot)
```

## Methods

- Black-Scholes-Merton with continuous dividend yield; Greeks in trader units (vega per vol point, theta per day, rho per 1%)
- Implied vol: Newton-Raphson with a Brent fallback and a no-arbitrage bounds check
- Cox-Ross-Rubinstein binomial tree, vectorised, for American exercise
- Smile fit: weighted quadratic in log-moneyness per expiry (weights favour tight spreads)
- Implied density: second derivative of call prices from the fitted smile (Breeden-Litzenberger), renormalised
- Expiry counted to the close (`days + 0.5`), risk-free rate from the 13-week T-bill (^IRX)

## Tests

```bash
pip install -e ".[dev]"
pytest          # 30 tests
ruff check .
```

The tests cover textbook prices (Hull), put-call parity, all Greeks against finite differences (including
vanna, volga and charm), IV round-trips, binomial convergence, and Monte Carlo against Black-Scholes. They
check the exotic price ordering (Asian < vanilla < lookback), that the demo chain recovers its own smile,
that the implied density integrates to 1 with a fat left tail, and every CLI command end to end.

## Limitations

- Yahoo quotes can be delayed or stale outside market hours; wide-spread quotes are filtered but not perfectly.
- No dividends in the chain IV solve (fine for indices and short expiries, a small bias for high-yield stocks).
- The implied distribution is **risk-neutral**: it includes risk premia and is not a forecast.

> Educational tool, not investment advice.

MIT © 2026 Arya
