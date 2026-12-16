> Historical notes from an early version of the trader. The final submitted parameters are the `EM_*` / `TM_*` constants in `trader.py`.

# Parameter Tuning Results — Tutorial Round (days -2, -1)

## EMERALDS

All combinations produce **+0 PnL** in the backtester.
This is expected: the strategy posts resting passive orders (fair ± spread) that
only fill when live exchange bots cross them.  The backtester cannot simulate that.
No parameter change affects backtest PnL here; keep fixed fair value = 10000, spread = ±2.

## TOMATOES

| EMA period | Aggressiveness threshold | PnL (seashells) |
|-----------|--------------------------|-----------------|
| 10        | ask < EMA (everything)   | +173            |
| 10        | ask < EMA−1              | −967            |
| 10        | ask < EMA−2              | −967            |
| 10        | ask < EMA−3              | −967            |
| 20        | ask < EMA (everything)   | +1,044          |
| 20        | ask < EMA−1              | +6              |
| 20        | ask < EMA−2              | +6              |
| 20        | ask < EMA−3              | +6              |
| 50        | ask < EMA (everything)   | +2,029          |
| 50        | ask < EMA−1              | +1,509          |
| 50        | ask < EMA−2              | +1,509          |
| 50        | ask < EMA−3              | +1,509          |
| **100**   | ask < EMA (everything)   | **+2,854**      |
| **100**   | **ask < EMA−1**          | **+3,432** ✓    |
| **100**   | ask < EMA−2              | +3,432          |
| **100**   | ask < EMA−3              | +3,432          |

**Winner: period=100, threshold=EMA−1 → +3,432**

### Why does a slower EMA win?
- Period 10 reacts fast and chases intraday noise → frequent wrong-way fills
- Period 100 acts more like a long-run fair value; the price oscillates *around*
  it rather than tracking it, giving clean mean-reversion signals
- The EMA−1 threshold on aggression filters out fills right at fair value
  (spread is ~13, so EMA−1 still captures most of the edge while avoiding
  trades at the exact midpoint where edge is smallest)

### Caveats
- TOMATOES trends across days (day-2 mean ~5008, day-1 mean ~4978).
  A very slow EMA may lag multi-day trends — monitor on Round 1 live data.
- The open position at end of backtest is still unrealised; real PnL depends
  on whether the position closes profitably on the exchange.
