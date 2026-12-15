# Changelog

## Unreleased

### Fixed
- `chain` no longer crashes with `KeyError: 'expiry'` when there are no usable live quotes, as before the US
  open, when Yahoo shows zero bids and asks apart from a few stale quotes far from the money. It now exits
  with a message saying why (market closed, with the New York time, or a holiday or delayed feed) and
  suggests `--demo`. Such a chain is no longer cached, so it isn't reused for 15 minutes after the open.

## 1.0.0 — 2026-12-12

### Added
- `chain` command: loads a live option chain (Yahoo Finance, 15-minute cache) and writes an HTML volatility
  report: smile per expiry, ATM and 25-delta term structure, expected move per expiry from the straddle,
  risk reversal and butterfly, open interest by strike with max pain, put/call ratios, and the
  market-implied price distribution (Breeden-Litzenberger) against a lognormal, with tail probabilities.
  Also saves the cleaned chain as CSV and a JSON summary. `--demo` uses a synthetic skewed chain offline.
- Own implied volatilities solved from bid/ask mids instead of trusting the vendor's IV column.
- `strategy --ticker SPY`: live spot, nearest expiry, and each leg priced at its own strike's implied vol from the smile.
- Probability of profit, expected P&L and chance of max loss for every strategy.
- P&L heatmap (price × days left) next to the payoff chart.
- `exotic` command: chunked, antithetic Monte Carlo for Asian, up-and-out, down-and-out and lookback options,
  with a 95% confidence interval and comparison to the vanilla price.
- Second-order Greeks (vanna, volga, charm), risk-neutral chance of finishing in the money, 1σ expected move.
- Playground: chance of profit, ±1σ band, live P&L heatmap, five more presets (short strangle, jade lizard,
  call ratio spread, risk reversal, collar) and shareable links that restore the exact position.
- 12 new tests (30 total), ruff, GitHub Actions on Python 3.10–3.12, MIT licence.

### Changed
- Binomial tree is vectorised with NumPy (2,000 steps in ~35 ms instead of seconds).
- The early-exercise premium is now measured against a European tree of the same size, so it is never negative.

## 0.1.0

- Black-Scholes, Greeks, implied volatility, binomial trees, ten strategies and a browser playground.
