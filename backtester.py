"""
Local backtester for IMC Prosperity 4.

Reads prices_round_X_day_Y.csv and trades_round_X_day_Y.csv from data/,
reconstructs TradingState at each timestamp, and runs trader.run().

CSV formats expected:
  prices: day;timestamp;product;bid_price_1;bid_volume_1;...;ask_price_1;ask_volume_1;...;mid_price;profit_and_loss
  trades: day;timestamp;symbol;price;quantity;buyer;seller

Usage:
  python backtester.py --round 0 --days -2 -1
"""

import argparse
import csv
import os
from collections import defaultdict
from typing import Dict, List, Tuple

from datamodel import (
    Listing, Observation, Order, OrderDepth, Position,
    Product, Symbol, Trade, TradingState,
)


PRICE_LEVELS = 3  # number of bid/ask levels in the CSV


def load_prices(path: str) -> Dict[int, Dict[Symbol, OrderDepth]]:
    """Return {timestamp: {symbol: OrderDepth}}."""
    depths: Dict[int, Dict[Symbol, OrderDepth]] = defaultdict(dict)
    with open(path, newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            ts = int(row["timestamp"])
            symbol = row["product"]
            od = OrderDepth()
            for i in range(1, PRICE_LEVELS + 1):
                bp_key = f"bid_price_{i}"
                bv_key = f"bid_volume_{i}"
                ap_key = f"ask_price_{i}"
                av_key = f"ask_volume_{i}"
                if row.get(bp_key) and row[bp_key] != "":
                    od.buy_orders[int(float(row[bp_key]))] = int(float(row[bv_key]))
                if row.get(ap_key) and row[ap_key] != "":
                    od.sell_orders[int(float(row[ap_key]))] = -int(float(row[av_key]))
            depths[ts][symbol] = od
    return depths


def load_trades(path: str) -> Dict[int, Dict[Symbol, List[Trade]]]:
    """Return {timestamp: {symbol: [Trade, ...]}}."""
    trades: Dict[int, Dict[Symbol, List[Trade]]] = defaultdict(lambda: defaultdict(list))
    with open(path, newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            ts = int(row["timestamp"])
            symbol = row["symbol"]
            t = Trade(
                symbol=symbol,
                price=int(float(row["price"])),
                quantity=int(float(row["quantity"])),
                buyer=row.get("buyer", ""),
                seller=row.get("seller", ""),
                timestamp=ts,
            )
            trades[ts][symbol].append(t)
    return trades


def match_orders(
    orders: List[Order],
    order_depths: Dict[Symbol, OrderDepth],
    positions: Dict[Product, int],
    position_limits: Dict[Product, int],
) -> Tuple[Dict[Product, int], float]:
    """
    Simple order matching against the order book.
    Returns (updated positions, pnl delta from fills this step).
    """
    pnl_delta = 0.0
    for order in orders:
        sym = order.symbol
        od = order_depths.get(sym)
        if od is None:
            continue
        limit = position_limits.get(sym, 20)
        pos = positions.get(sym, 0)
        qty = order.quantity  # positive = buy, negative = sell

        if qty > 0:  # buy order — match against asks
            remaining = min(qty, limit - pos)
            for ask_price in sorted(od.sell_orders.keys()):
                if ask_price > order.price or remaining <= 0:
                    break
                available = abs(od.sell_orders[ask_price])
                filled = min(remaining, available)
                pnl_delta -= filled * ask_price
                remaining -= filled
                pos += filled
        else:  # sell order — match against bids
            remaining = min(abs(qty), pos + limit)
            for bid_price in sorted(od.buy_orders.keys(), reverse=True):
                if bid_price < order.price or remaining <= 0:
                    break
                available = od.buy_orders[bid_price]
                filled = min(remaining, available)
                pnl_delta += filled * bid_price
                remaining -= filled
                pos -= filled

        positions[sym] = pos

    return positions, pnl_delta


def run_backtest(
    round_num: int,
    days: List[int],
    data_dir: str = "data",
    position_limits: Dict[str, int] = None,
    verbose: bool = True,
) -> float:
    if position_limits is None:
        position_limits = {}

    # Import trader here so edits to trader.py are picked up each run
    import importlib
    import sys
    if "trader" in sys.modules:
        importlib.reload(sys.modules["trader"])
    from trader import Trader

    trader = Trader()
    trader_data = ""
    positions: Dict[Product, int] = defaultdict(int)
    total_pnl = 0.0

    for day in days:
        prices_path = os.path.join(data_dir, f"prices_round_{round_num}_day_{day}.csv")
        trades_path = os.path.join(data_dir, f"trades_round_{round_num}_day_{day}.csv")

        if not os.path.exists(prices_path):
            print(f"[WARN] Missing {prices_path}, skipping.")
            continue

        depths_by_ts = load_prices(prices_path)
        market_trades_by_ts = load_trades(trades_path) if os.path.exists(trades_path) else {}

        timestamps = sorted(depths_by_ts.keys())
        prev_own_trades: Dict[Symbol, List[Trade]] = defaultdict(list)

        for ts in timestamps:
            od = depths_by_ts[ts]
            mt = dict(market_trades_by_ts.get(ts, {}))

            # Build listings from whatever symbols appear
            listings = {sym: Listing(sym, sym, "SEASHELLS") for sym in od}

            state = TradingState(
                traderData=trader_data,
                timestamp=ts,
                listings=listings,
                order_depths=od,
                own_trades=prev_own_trades,
                market_trades=mt,
                position=dict(positions),
                observations=Observation({}, {}),
            )

            result, conversions, trader_data = trader.run(state)

            # Flatten all orders
            all_orders: List[Order] = []
            for sym_orders in result.values():
                all_orders.extend(sym_orders)

            positions, pnl_delta = match_orders(
                all_orders, od, dict(positions), position_limits
            )
            positions = defaultdict(int, positions)
            total_pnl += pnl_delta

            if verbose:
                print(
                    f"  ts={ts:6d}  pnl_delta={pnl_delta:+10.2f}  "
                    f"total_pnl={total_pnl:+12.2f}  "
                    f"positions={dict(positions)}"
                )

            prev_own_trades = defaultdict(list)
            for order in all_orders:
                prev_own_trades[order.symbol].append(
                    Trade(order.symbol, order.price, order.quantity, timestamp=ts)
                )

        print(f"Day {day} done.")

    print(f"\nFinal PnL: {total_pnl:+.2f}")
    return total_pnl


def main():
    parser = argparse.ArgumentParser(description="Prosperity 4 local backtester")
    parser.add_argument("--round", type=int, default=0, help="Round number")
    parser.add_argument("--days", type=int, nargs="+", default=[-2, -1], help="Day(s) to backtest")
    parser.add_argument("--data-dir", default="data", help="Path to data directory")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-tick output")
    args = parser.parse_args()

    run_backtest(
        round_num=args.round,
        days=args.days,
        data_dir=args.data_dir,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
