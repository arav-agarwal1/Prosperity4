"""
Local backtester for IMC Prosperity 4.

Exchange rules faithfully implemented:
  1. Position-limit pre-check: if the sum of ALL buy (or sell) orders for a
     product would push the position past the limit if ALL filled, the ENTIRE
     side is rejected — no clamping, no partial acceptance.
     Buy and sell sides are checked independently.
  2. Fills execute at the BOOK price (best ask for buys, best bid for sells),
     NOT at the order's stated price.
  3. Book liquidity is consumed tick-by-tick so two orders share the same book.
  4. sell_orders in OrderDepth use negative quantities (exchange convention).
  5. Resting orders (price doesn't cross the spread) do not fill.
  6. PnL = cumulative realised cash from fills
           + mark-to-market value of open positions at current mid_price.

Usage:
  python backtester.py                          # all tutorial days, verbose
  python backtester.py --days -1                # single day
  python backtester.py --quiet                  # suppress per-fill output
  python backtester.py --no-plot                # skip PnL chart
  python backtester.py --limits EMERALDS=20 TOMATOES=30
"""

import argparse
import csv
import importlib
import os
import sys
from collections import defaultdict
from copy import deepcopy
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from datamodel import (
    Listing, Observation, Order, OrderDepth,
    Product, Symbol, Trade, TradingState,
)

# ── defaults ──────────────────────────────────────────────────────────────────

DEFAULT_LIMITS: Dict[str, int] = {
    "EMERALDS": 50,
    "TOMATOES": 50,
}
PRICE_LEVELS = 3
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


# ── data loading ──────────────────────────────────────────────────────────────

def _load_prices(path: str) -> Tuple[
    Dict[int, Dict[Symbol, OrderDepth]],
    Dict[int, Dict[Symbol, float]],
]:
    """Return (depths_by_ts, mids_by_ts) from a prices CSV."""
    depths: Dict[int, Dict[Symbol, OrderDepth]] = defaultdict(dict)
    mids:   Dict[int, Dict[Symbol, float]]       = defaultdict(dict)

    with open(path, newline="") as f:
        for row in csv.DictReader(f, delimiter=";"):
            ts  = int(row["timestamp"])
            sym = row["product"]
            od  = OrderDepth()
            for i in range(1, PRICE_LEVELS + 1):
                bp = row.get(f"bid_price_{i}", "").strip()
                bv = row.get(f"bid_volume_{i}", "").strip()
                ap = row.get(f"ask_price_{i}", "").strip()
                av = row.get(f"ask_volume_{i}", "").strip()
                if bp:
                    od.buy_orders[int(float(bp))] = int(float(bv))
                if ap:
                    od.sell_orders[int(float(ap))] = -int(float(av))
            depths[ts][sym] = od
            mp = row.get("mid_price", "").strip()
            if mp:
                mids[ts][sym] = float(mp)

    return depths, mids


def _load_market_trades(path: str) -> Dict[int, Dict[Symbol, List[Trade]]]:
    result: Dict[int, Dict[Symbol, List[Trade]]] = defaultdict(lambda: defaultdict(list))
    if not os.path.exists(path):
        return result
    with open(path, newline="") as f:
        for row in csv.DictReader(f, delimiter=";"):
            ts  = int(row["timestamp"])
            sym = row["symbol"]
            result[ts][sym].append(Trade(
                symbol=sym,
                price=int(float(row["price"])),
                quantity=int(float(row["quantity"])),
                buyer=row.get("buyer") or "",
                seller=row.get("seller") or "",
                timestamp=ts,
            ))
    return result


# ── position-limit pre-check ─────────────────────────────────────────────────

def _check_limits(
    orders_by_sym: Dict[Symbol, List[Order]],
    positions: Dict[Product, int],
    limits: Dict[str, int],
    verbose: bool,
) -> Dict[Symbol, List[Order]]:
    """
    Exchange rule: if the TOTAL volume on a side (buy or sell) would push the
    position past the limit if ALL orders filled → reject the ENTIRE side.
    Sides are checked independently.
    """
    accepted: Dict[Symbol, List[Order]] = {}
    for sym, orders in orders_by_sym.items():
        limit = limits.get(sym, 20)
        pos   = positions.get(sym, 0)

        buys  = [o for o in orders if o.quantity > 0]
        sells = [o for o in orders if o.quantity < 0]

        total_buy  = sum(o.quantity       for o in buys)
        total_sell = sum(abs(o.quantity)  for o in sells)

        keep_buys  = (pos + total_buy)  <= limit
        keep_sells = (pos - total_sell) >= -limit

        if not keep_buys and verbose:
            print(f"    [LIMIT REJECT] {sym} BUY side "
                  f"(pos={pos} + qty={total_buy} = {pos+total_buy} > {limit})")
        if not keep_sells and verbose:
            print(f"    [LIMIT REJECT] {sym} SELL side "
                  f"(pos={pos} - qty={total_sell} = {pos-total_sell} < -{limit})")

        accepted[sym] = (buys if keep_buys else []) + (sells if keep_sells else [])
    return accepted


# ── order matching ────────────────────────────────────────────────────────────

def _match(
    accepted: Dict[Symbol, List[Order]],
    order_depths: Dict[Symbol, OrderDepth],
    positions: Dict[Product, int],
) -> Tuple[Dict[Product, int], float, Dict[Symbol, List[Trade]]]:
    """
    Match accepted orders against book copies (liquidity is consumed).

    Returns:
      new_positions  — updated positions dict
      cash_delta     — net cash change this tick (negative for buys)
      own_trades     — fills keyed by symbol (Trade objects at fill price)
    """
    books = {sym: deepcopy(od) for sym, od in order_depths.items()}
    cash_delta = 0.0
    own_trades: Dict[Symbol, List[Trade]] = defaultdict(list)
    pos = dict(positions)

    for sym, orders in accepted.items():
        book = books.get(sym)
        if book is None:
            continue

        for order in orders:
            qty = order.quantity   # positive = buy, negative = sell

            if qty > 0:  # ── BUY: sweep asks from cheapest up ──────────────
                remaining = qty
                for ask_px in sorted(book.sell_orders):
                    if ask_px > order.price or remaining <= 0:
                        break
                    available = abs(book.sell_orders[ask_px])
                    filled    = min(remaining, available)
                    if filled == 0:
                        continue
                    cash_delta           -= filled * ask_px
                    pos[sym]              = pos.get(sym, 0) + filled
                    remaining            -= filled
                    book.sell_orders[ask_px] += filled   # sell_orders are negative
                    if book.sell_orders[ask_px] == 0:
                        del book.sell_orders[ask_px]
                    own_trades[sym].append(
                        Trade(sym, ask_px, filled, buyer="SUBMISSION", seller="")
                    )

            else:  # ── SELL: sweep bids from highest down ──────────────────
                remaining = abs(qty)
                for bid_px in sorted(book.buy_orders, reverse=True):
                    if bid_px < order.price or remaining <= 0:
                        break
                    available = book.buy_orders[bid_px]
                    filled    = min(remaining, available)
                    if filled == 0:
                        continue
                    cash_delta          += filled * bid_px
                    pos[sym]             = pos.get(sym, 0) - filled
                    remaining           -= filled
                    book.buy_orders[bid_px] -= filled
                    if book.buy_orders[bid_px] == 0:
                        del book.buy_orders[bid_px]
                    own_trades[sym].append(
                        Trade(sym, bid_px, filled, buyer="", seller="SUBMISSION")
                    )

    return pos, cash_delta, dict(own_trades)


# ── backtest loop ─────────────────────────────────────────────────────────────

def run_backtest(
    round_num: int = 0,
    days: Optional[List[int]] = None,
    data_dir: Optional[str] = None,
    limits: Optional[Dict[str, int]] = None,
    verbose: bool = True,
    plot: bool = True,
) -> float:
    if days     is None: days     = [-2, -1]
    if data_dir is None: data_dir = DATA_DIR
    if limits   is None: limits   = dict(DEFAULT_LIMITS)

    # Reload trader module so edits to trader.py are picked up each run
    if "trader" in sys.modules:
        importlib.reload(sys.modules["trader"])
    from trader import Trader  # type: ignore

    trader      = Trader()
    trader_data = ""
    positions: Dict[Product, int] = {}
    cash        = 0.0

    # Logging for plots
    ts_log:  List[int]   = []
    pnl_log: List[float] = []
    pos_log: Dict[str, List[int]] = defaultdict(list)

    last_mids: Dict[Symbol, float] = {}
    day_offset = 0

    for day in days:
        prices_path = os.path.join(data_dir, f"prices_round_{round_num}_day_{day}.csv")
        trades_path = os.path.join(data_dir, f"trades_round_{round_num}_day_{day}.csv")

        if not os.path.exists(prices_path):
            print(f"[WARN] {prices_path} not found — skipping day {day}.")
            continue

        depths_by_ts, mids_by_ts = _load_prices(prices_path)
        mkt_trades_by_ts          = _load_market_trades(trades_path)
        timestamps                = sorted(depths_by_ts)
        own_trades_prev: Dict[Symbol, List[Trade]] = {}

        for ts in timestamps:
            od   = depths_by_ts[ts]
            mids = mids_by_ts.get(ts, {})
            last_mids.update(mids)

            state = TradingState(
                traderData   = trader_data,
                timestamp    = ts,
                listings     = {sym: Listing(sym, sym, "SEASHELLS") for sym in od},
                order_depths = deepcopy(od),   # trader gets an isolated copy
                own_trades   = own_trades_prev,
                market_trades= dict(mkt_trades_by_ts.get(ts, {})),
                position     = dict(positions),
                observations = Observation({}, {}),
            )

            result, _conversions, trader_data = trader.run(state)

            # Organise orders by symbol
            orders_by_sym: Dict[Symbol, List[Order]] = defaultdict(list)
            for sym, sym_orders in result.items():
                orders_by_sym[sym].extend(sym_orders)

            # 1. Position-limit pre-check
            accepted = _check_limits(dict(orders_by_sym), positions, limits, verbose)

            # 2. Match accepted orders against the book
            new_pos, cash_delta, own_trades_now = _match(accepted, od, positions)
            positions  = new_pos
            cash      += cash_delta

            # 3. PnL = cash + mark-to-market
            mtm       = sum(positions.get(s, 0) * mids.get(s, last_mids.get(s, 0.0))
                            for s in set(list(positions) + list(mids)))
            total_pnl = cash + mtm

            ts_log.append(day_offset + ts)
            pnl_log.append(total_pnl)
            for sym in od:
                pos_log[sym].append(positions.get(sym, 0))

            if verbose and cash_delta != 0.0:
                fills_str = "; ".join(
                    f"{sym}: " + ", ".join(str(t) for t in trades)
                    for sym, trades in own_trades_now.items()
                )
                print(f"  day={day} ts={ts:7d}  "
                      f"cash_Δ={cash_delta:+9.2f}  pnl={total_pnl:+10.2f}  "
                      f"pos={positions}  fills=[{fills_str}]")

            own_trades_prev = own_trades_now

        if timestamps:
            day_offset += max(timestamps) + 100
        print(f"Day {day}: cash={cash:+.2f}  positions={positions}")

    # Final PnL with last known mid prices
    final_mtm = sum(positions.get(s, 0) * last_mids.get(s, 0.0) for s in positions)
    final_pnl = cash + final_mtm

    print(f"\n{'='*52}")
    print(f"  Realised cash : {cash:>+14.2f}")
    print(f"  Mark-to-market: {final_mtm:>+14.2f}")
    print(f"  Final PnL     : {final_pnl:>+14.2f}")
    print(f"  Final positions: {positions}")
    print(f"{'='*52}")

    if plot and ts_log:
        _plot(ts_log, pnl_log, pos_log)

    return final_pnl


# ── plotting ──────────────────────────────────────────────────────────────────

def _plot(
    ts_log:  List[int],
    pnl_log: List[float],
    pos_log: Dict[str, List[int]],
) -> None:
    symbols = list(pos_log)
    n_rows  = 1 + len(symbols)
    fig, axes = plt.subplots(n_rows, 1, figsize=(16, 4 * n_rows), sharex=True)
    if n_rows == 1:
        axes = [axes]

    # PnL panel
    ax = axes[0]
    ax.plot(ts_log, pnl_log, lw=1.2, color="steelblue")
    ax.axhline(0, color="black", lw=0.6, ls="--")
    ax.fill_between(ts_log, pnl_log, 0,
                    where=[p >= 0 for p in pnl_log], alpha=0.15, color="green",
                    label="profit")
    ax.fill_between(ts_log, pnl_log, 0,
                    where=[p <  0 for p in pnl_log], alpha=0.15, color="red",
                    label="loss")
    ax.set_title("Portfolio PnL (realised cash + mark-to-market)", fontsize=12)
    ax.set_ylabel("PnL (seashells)")
    ax.legend(fontsize=8)

    # Position panels
    colors = ["darkorange", "mediumpurple", "tomato", "teal"]
    for i, sym in enumerate(symbols):
        ax = axes[1 + i]
        vals = pos_log[sym]
        ax.plot(ts_log[:len(vals)], vals, lw=1.0, color=colors[i % len(colors)])
        ax.axhline(0, color="black", lw=0.5, ls="--")
        ax.set_title(f"{sym} — position", fontsize=11)
        ax.set_ylabel("units")

    axes[-1].set_xlabel("continuous timestamp")
    plt.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "backtest_results.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"\nPlot saved → backtest_results.png")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="IMC Prosperity 4 — local backtester",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example: python backtester.py --days -1 --limits EMERALDS=20",
    )
    parser.add_argument("--round",    type=int, default=0)
    parser.add_argument("--days",     type=int, nargs="+", default=[-2, -1])
    parser.add_argument("--data-dir", default=None)
    parser.add_argument(
        "--limits", nargs="+", metavar="PRODUCT=N",
        help="Override position limits e.g. EMERALDS=20 TOMATOES=30",
    )
    parser.add_argument("--quiet",   action="store_true",
                        help="Suppress per-fill output")
    parser.add_argument("--no-plot", action="store_true",
                        help="Skip PnL chart")
    args = parser.parse_args()

    limits = dict(DEFAULT_LIMITS)
    if args.limits:
        for spec in args.limits:
            prod, n = spec.split("=", 1)
            limits[prod.strip()] = int(n)

    run_backtest(
        round_num=args.round,
        days=args.days,
        data_dir=args.data_dir,
        limits=limits,
        verbose=not args.quiet,
        plot=not args.no_plot,
    )


if __name__ == "__main__":
    main()
