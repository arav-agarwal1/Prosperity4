# IMC Prosperity 4 — Market-Making Trader

My algorithm and tooling for the tutorial round of [IMC Prosperity 4](https://prosperity.imc.com/), a trading competition where each team uploads a Python `Trader` that quotes against an exchange simulation.

The tutorial round has two products:

| Product | Behaviour | Strategy |
|---|---|---|
| **EMERALDS** | Pinned around a fixed fair value of 10,000 | Take any mispriced orders, then rest one passive quote on each side of fair |
| **TOMATOES** | Drifts and mean-reverts | Fair value from an EMA of the "wall mid" (midpoint of the deepest bid and ask levels), an edge gate before taking, a per-tick size cap, and inventory skew applied to the passive spread |

The header of `trader.py` explains how the final version combines the pricing engine of one earlier submission with the simpler execution of another.

## What's in here

| File | Purpose |
|---|---|
| `trader.py` | The submission: the `Trader.run()` entry point the exchange calls every tick |
| `trader_hybrid.py` | Named snapshot of the same hybrid design |
| `datamodel.py` | Local copy of the competition's data classes (`OrderDepth`, `TradingState`, `Order`) |
| `backtester.py` | Local backtester that reproduces the exchange's matching rules (see below) |
| `tune.py`, `sweep.py` | Parameter sweeps written for earlier versions of the trader (they target older parameter names, so their auto-patch step does not apply to the current `trader.py`) |
| `analysis.py` | Exploratory analysis of the round's data; writes the `plot_*.png` charts |
| `tuning_results.md` | Sweep notes from an early version; the final parameters are in `trader.py` |
| `data/` | Tutorial-round price and trade history (days -2 and -1) |

## Backtester

The exchange has a few rules that naive backtesters get wrong, and `backtester.py` implements them:

1. **All-or-nothing position limits.** If every buy (or sell) order for a product would breach the position limit if all filled, the whole side is rejected, not clamped.
2. **Fills at the book price**, not the order's limit price.
3. **Shared liquidity.** Book depth is consumed tick by tick, so two orders can't both fill against the same level.
4. **Exchange sign convention.** Sell-side quantities in `OrderDepth` are negative.

It cannot simulate other participants crossing your resting quotes, so passive market-making PnL shows up as zero locally (see `tuning_results.md`).

## Running it

```bash
pip install numpy pandas matplotlib
python backtester.py                 # backtest trader.py on round 0, days -2 and -1
python backtester.py --no-plot --quiet
python analysis.py                   # regenerate the analysis plots
```

![Backtest results](backtest_results.png)

## License

[MIT](LICENSE)
