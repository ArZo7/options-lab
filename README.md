# Options Lab

Option pricing toolkit in Python plus a zero-install browser playground.

![Playground](docs/playground.png)

## Browser playground

Open `web/index.html` in any browser (no server, no internet needed). Pick a preset or build your own legs, then drag the sliders for spot, volatility, time and rates. The chart shows profit/loss at expiry and at any "days elapsed" point, with breakevens, max profit/loss and position Greeks.

## Python CLI

```bash
pip install -r requirements.txt

# price + Greeks, European and American
python -m options_lab price --spot 100 --strike 105 --days 30 --vol 0.25 --type put

# implied volatility from a market price
python -m options_lab iv --spot 100 --strike 105 --days 30 --price 1.20

# analyse a strategy and save a payoff chart to reports/
python -m options_lab strategy iron_condor --spot 100 --days 45 --vol 0.22
python -m options_lab list
```

![Iron condor](docs/iron_condor.png)

Strategies: long call/put, covered call, protective put, collar, bull call spread, bear put spread, straddle, strangle, iron condor, butterfly.

## Library

```python
from options_lab.pricing import bs_price, greeks, implied_vol, binomial_price
bs_price(100, 100, 1, 0.05, 0.2, "call")          # 10.4506
greeks(100, 105, 0.5, 0.04, 0.25, "put").delta
implied_vol(3.10, 100, 105, 0.25, 0.04, "call")
binomial_price(100, 100, 1, 0.05, 0.2, "put", american=True)
```

- Black-Scholes-Merton with continuous dividend yield
- Greeks: delta, gamma, vega (per vol point), theta (per day), rho (per 1%)
- Implied vol: Newton-Raphson with a Brent fallback and no-arbitrage bounds check
- Cox-Ross-Rubinstein binomial tree for American exercise

Tests check textbook values, put-call parity, Greeks against finite differences, IV round-trips and binomial convergence: `pip install pytest && pytest`

> Educational tool, not investment advice.
