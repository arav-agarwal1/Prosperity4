"""
Prosperity 4 — parameter sweep / tuner.

Tests EMERALDS (passive spread, dynamic fair value) and TOMATOES
(EMA period, inventory skew, passive spread) independently over both
data days.  Prints ranked comparison tables, picks the best combo for
each product, then patches trader.py in-place.

Usage:
    python tune.py
"""

import json
import os
import re
import sys
from collections import defaultdict
from copy import deepcopy

sys.path.insert(0, os.path.dirname(__file__))

from datamodel import Listing, Observation, Order, OrderDepth, Trade, TradingState
from backtester import (
    _load_prices, _load_market_trades,
    _check_limits, _match,
    DATA_DIR, DEFAULT_LIMITS,
)
from trader import clamp_orders

LIMIT = 50
ROUND = 0
DAYS  = [-2, -1]


# ── parameterised trader ───────────────────────────────────────────────────────

class TraderParam:
    """Fully parameterised trader used exclusively by the tuner."""

    def __init__(
        self,
        em_spread:  int   = 2,
        em_dynamic: bool  = False,
        tm_period:  int   = 10,
        tm_skew:    float = 0.2,
        tm_spread:  int   = 2,
    ):
        self.em_spread  = em_spread
        self.em_dynamic = em_dynamic
        self.tm_alpha   = 2 / (tm_period + 1)
        self.tm_skew    = tm_skew
        self.tm_spread  = tm_spread

    def run(self, state: TradingState):
        memory = json.loads(state.traderData) if state.traderData else {}
        result = {}

        if "EMERALDS" in state.order_depths:
            result["EMERALDS"] = self._trade_emeralds(
                state.order_depths["EMERALDS"],
                state.position.get("EMERALDS", 0),
            )

        if "TOMATOES" in state.order_depths:
            result["TOMATOES"], memory = self._trade_tomatoes(
                state.order_depths["TOMATOES"],
                state.position.get("TOMATOES", 0),
                memory,
            )

        return result, 0, json.dumps(memory)

    # ── EMERALDS ──────────────────────────────────────────────────────────────

    def _trade_emeralds(self, od: OrderDepth, position: int):
        if self.em_dynamic and od.buy_orders and od.sell_orders:
            fair = (max(od.buy_orders) + min(od.sell_orders)) / 2
        else:
            fair = 10_000.0

        buy_cap  = max(0, LIMIT - position)
        sell_cap = max(0, LIMIT + position)
        orders   = []

        for ask in sorted(od.sell_orders):
            if ask >= fair or buy_cap <= 0:
                break
            qty = min(abs(od.sell_orders[ask]), buy_cap)
            orders.append(Order("EMERALDS", ask, qty))
            buy_cap -= qty

        for bid in sorted(od.buy_orders, reverse=True):
            if bid <= fair or sell_cap <= 0:
                break
            qty = min(od.buy_orders[bid], sell_cap)
            orders.append(Order("EMERALDS", bid, -qty))
            sell_cap -= qty

        fi = round(fair)
        if buy_cap  > 0: orders.append(Order("EMERALDS", fi - self.em_spread,  buy_cap))
        if sell_cap > 0: orders.append(Order("EMERALDS", fi + self.em_spread, -sell_cap))

        return clamp_orders(orders, position, LIMIT)

    # ── TOMATOES ──────────────────────────────────────────────────────────────

    def _trade_tomatoes(self, od: OrderDepth, position: int, memory: dict):
        if not od.buy_orders or not od.sell_orders:
            return [], memory

        mid      = (max(od.buy_orders) + min(od.sell_orders)) / 2
        prev_ema = memory.get("ema_tomatoes", mid)
        ema      = self.tm_alpha * mid + (1 - self.tm_alpha) * prev_ema
        memory["ema_tomatoes"] = ema

        sf       = round(ema - position * self.tm_skew)
        buy_cap  = max(0, LIMIT - position)
        sell_cap = max(0, LIMIT + position)
        orders   = []

        for ask in sorted(od.sell_orders):
            if ask >= sf or buy_cap <= 0:
                break
            qty = min(abs(od.sell_orders[ask]), buy_cap)
            orders.append(Order("TOMATOES", ask, qty))
            buy_cap -= qty

        for bid in sorted(od.buy_orders, reverse=True):
            if bid <= sf or sell_cap <= 0:
                break
            qty = min(od.buy_orders[bid], sell_cap)
            orders.append(Order("TOMATOES", bid, -qty))
            sell_cap -= qty

        sp = self.tm_spread
        if buy_cap  > 0: orders.append(Order("TOMATOES", sf - sp,  buy_cap))
        if sell_cap > 0: orders.append(Order("TOMATOES", sf + sp, -sell_cap))

        return clamp_orders(orders, position, LIMIT), memory


# ── single-day backtest ────────────────────────────────────────────────────────

def run_one(trader: TraderParam, day: int) -> dict:
    """Run one day, return {symbol: pnl} dict."""
    prices_path = os.path.join(DATA_DIR, f"prices_round_{ROUND}_day_{day}.csv")
    trades_path = os.path.join(DATA_DIR, f"trades_round_{ROUND}_day_{day}.csv")

    depths_by_ts, mids_by_ts = _load_prices(prices_path)
    mkt_trades_by_ts         = _load_market_trades(trades_path)
    timestamps               = sorted(depths_by_ts)

    positions        = {}
    cash_by_sym      = defaultdict(float)
    trader_data      = ""
    rejection_counts = defaultdict(lambda: {"buy": 0, "sell": 0})
    last_mids        = {}
    own_trades_prev  = {}

    for ts in timestamps:
        od   = depths_by_ts[ts]
        mids = mids_by_ts.get(ts, {})
        last_mids.update(mids)

        state = TradingState(
            traderData    = trader_data,
            timestamp     = ts,
            listings      = {sym: Listing(sym, sym, "SEASHELLS") for sym in od},
            order_depths  = deepcopy(od),
            own_trades    = own_trades_prev,
            market_trades = dict(mkt_trades_by_ts.get(ts, {})),
            position      = dict(positions),
            observations  = Observation({}, {}),
        )

        result, _, trader_data = trader.run(state)

        orders_by_sym = defaultdict(list)
        for sym, sym_orders in result.items():
            orders_by_sym[sym].extend(sym_orders)

        accepted = _check_limits(
            dict(orders_by_sym), positions, DEFAULT_LIMITS, False, rejection_counts
        )
        new_pos, _, own_trades_now = _match(accepted, od, positions)
        positions = new_pos

        for sym, trades in own_trades_now.items():
            for t in trades:
                if t.buyer == "SUBMISSION":
                    cash_by_sym[sym] -= t.price * t.quantity
                else:
                    cash_by_sym[sym] += t.price * t.quantity

        own_trades_prev = own_trades_now

    pnl = {}
    for sym in set(list(cash_by_sym) + list(positions)):
        mtm = positions.get(sym, 0) * last_mids.get(sym, 0.0)
        pnl[sym] = cash_by_sym[sym] + mtm
    return pnl


def run_both_days(trader: TraderParam) -> tuple:
    """Returns (day_minus2_pnl, day_minus1_pnl) per product dicts."""
    return run_one(trader, -2), run_one(trader, -1)


# ── EMERALDS sweep ─────────────────────────────────────────────────────────────

def sweep_emeralds():
    spreads  = [1, 2, 3]
    dynamics = [False, True]

    print("\n" + "═" * 70)
    print("  EMERALDS PARAMETER SWEEP")
    print("  Note: passive fill PnL isn't simulated; differences reflect")
    print("  aggressive-take threshold changes (dynamic fair only).")
    print("═" * 70)
    hdr = f"  {'spread':>6}  {'fair':>9}  {'day-2':>8}  {'day-1':>8}  {'avg':>8}"
    print(hdr)
    print("  " + "─" * 46)

    results = []
    for sp in spreads:
        for dyn in dynamics:
            t      = TraderParam(em_spread=sp, em_dynamic=dyn)
            d2, d1 = run_both_days(t)
            p2     = d2.get("EMERALDS", 0.0)
            p1     = d1.get("EMERALDS", 0.0)
            avg    = (p2 + p1) / 2
            label  = "dynamic" if dyn else "fixed"
            results.append((avg, sp, dyn, p2, p1))
            print(f"  {sp:>6}  {label:>9}  {p2:>+8.0f}  {p1:>+8.0f}  {avg:>+8.0f}")

    results.sort(reverse=True)
    best_avg, best_sp, best_dyn, _, _ = results[0]
    print(f"\n  Best: spread=±{best_sp}, fair={'dynamic' if best_dyn else 'fixed'} "
          f"→ avg PnL {best_avg:+.0f}")
    return best_sp, best_dyn


# ── TOMATOES sweep ─────────────────────────────────────────────────────────────

def sweep_tomatoes():
    periods  = [5, 10, 15, 20, 30]
    skews    = [0.1, 0.2, 0.3, 0.5]
    spreads  = [1, 2, 3]

    print("\n" + "═" * 70)
    print("  TOMATOES PARAMETER SWEEP")
    print("═" * 70)
    hdr = f"  {'period':>7}  {'skew':>5}  {'spread':>6}  {'day-2':>8}  {'day-1':>8}  {'avg':>8}"
    print(hdr)
    print("  " + "─" * 54)

    results = []
    for p in periods:
        for sk in skews:
            for sp in spreads:
                t      = TraderParam(tm_period=p, tm_skew=sk, tm_spread=sp)
                d2, d1 = run_both_days(t)
                p2     = d2.get("TOMATOES", 0.0)
                p1     = d1.get("TOMATOES", 0.0)
                avg    = (p2 + p1) / 2
                results.append((avg, p, sk, sp, p2, p1))
                print(f"  {p:>7}  {sk:>5.1f}  {sp:>6}  {p2:>+8.0f}  {p1:>+8.0f}  {avg:>+8.0f}")

    results.sort(reverse=True)
    print("\n  Top 5 combos:")
    print(f"  {'period':>7}  {'skew':>5}  {'spread':>6}  {'day-2':>8}  {'day-1':>8}  {'avg':>8}")
    print("  " + "─" * 54)
    for avg, p, sk, sp, p2, p1 in results[:5]:
        print(f"  {p:>7}  {sk:>5.1f}  {sp:>6}  {p2:>+8.0f}  {p1:>+8.0f}  {avg:>+8.0f}")

    best_avg, best_p, best_sk, best_sp, _, _ = results[0]
    print(f"\n  Best: period={best_p}, skew={best_sk}, spread=±{best_sp} "
          f"→ avg PnL {best_avg:+.0f}")
    return best_p, best_sk, best_sp


# ── patch trader.py ────────────────────────────────────────────────────────────

TRADER_PATH = os.path.join(os.path.dirname(__file__), "trader.py")


def _replace(src: str, pattern: str, new_line: str) -> str:
    return re.sub(pattern, new_line, src, count=1, flags=re.MULTILINE)


def patch_trader(em_spread, em_dynamic, tm_period, tm_skew, tm_spread):
    with open(TRADER_PATH) as f:
        src = f.read()

    # ── EMERALDS_PASSIVE_SPREAD constant ──────────────────────────────────────
    # Insert after EMERALDS_LIMIT line if not already present
    if "EMERALDS_PASSIVE_SPREAD" not in src:
        src = src.replace(
            "EMERALDS_LIMIT = 50       # position limit",
            f"EMERALDS_LIMIT = 50       # position limit\n"
            f"EMERALDS_PASSIVE_SPREAD = {em_spread}    # passive quote distance from fair value",
        )
    else:
        src = _replace(
            src,
            r"EMERALDS_PASSIVE_SPREAD\s*=\s*\d+.*",
            f"EMERALDS_PASSIVE_SPREAD = {em_spread}    # passive quote distance from fair value",
        )

    # ── TOMATOES constants ────────────────────────────────────────────────────
    src = _replace(src,
        r"TOMATOES_PERIOD\s*=\s*\d+.*",
        f"TOMATOES_PERIOD        = {tm_period}"
        f"                          # fast EMA — reacts within ~{tm_period} iterations",
    )
    src = _replace(src,
        r"TOMATOES_ALPHA\s*=.*",
        "TOMATOES_ALPHA         = 2 / (TOMATOES_PERIOD + 1)  "
        f"# = {2/(tm_period+1):.4f}...",
    )
    src = _replace(src,
        r"TOMATOES_INV_SKEW\s*=.*",
        f"TOMATOES_INV_SKEW      = {tm_skew}   "
        "# skewed_fair = ema - position * skew",
    )
    src = _replace(src,
        r"TOMATOES_PASSIVE_SPREAD\s*=\s*\d+.*",
        f"TOMATOES_PASSIVE_SPREAD = {tm_spread}    # passive quotes sit this many ticks from skewed_fair",
    )

    # ── hardcoded 9998/10002 → EMERALDS_FAIR ± EMERALDS_PASSIVE_SPREAD ───────
    src = src.replace(
        "orders.append(Order(\"EMERALDS\", 9998,  buy_capacity))",
        "orders.append(Order(\"EMERALDS\", EMERALDS_FAIR - EMERALDS_PASSIVE_SPREAD,  buy_capacity))",
    )
    src = src.replace(
        "orders.append(Order(\"EMERALDS\", 10002, -sell_capacity))",
        "orders.append(Order(\"EMERALDS\", EMERALDS_FAIR + EMERALDS_PASSIVE_SPREAD, -sell_capacity))",
    )

    with open(TRADER_PATH, "w") as f:
        f.write(src)

    print(f"\n  trader.py patched:")
    print(f"    EMERALDS_PASSIVE_SPREAD = {em_spread}  (fair={'dynamic' if em_dynamic else 'fixed=10000'})")
    print(f"    TOMATOES_PERIOD         = {tm_period}")
    print(f"    TOMATOES_ALPHA          = {2/(tm_period+1):.4f}")
    print(f"    TOMATOES_INV_SKEW       = {tm_skew}")
    print(f"    TOMATOES_PASSIVE_SPREAD = {tm_spread}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    print("Running parameter sweep…  (2 days × 66 combos)")

    best_em_spread, best_em_dynamic = sweep_emeralds()
    best_tm_period, best_tm_skew, best_tm_spread = sweep_tomatoes()

    print("\n" + "═" * 70)
    print("  FINAL RESULTS — patching trader.py")
    print("═" * 70)
    patch_trader(
        em_spread  = best_em_spread,
        em_dynamic = best_em_dynamic,
        tm_period  = best_tm_period,
        tm_skew    = best_tm_skew,
        tm_spread  = best_tm_spread,
    )

    # Verify the final PnL with best params
    t      = TraderParam(
        em_spread  = best_em_spread,
        em_dynamic = best_em_dynamic,
        tm_period  = best_tm_period,
        tm_skew    = best_tm_skew,
        tm_spread  = best_tm_spread,
    )
    d2, d1 = run_both_days(t)
    em_avg = ((d2.get("EMERALDS", 0) + d1.get("EMERALDS", 0)) / 2)
    tm_avg = ((d2.get("TOMATOES", 0) + d1.get("TOMATOES", 0)) / 2)
    combined = sum(d2.values()) + sum(d1.values())
    print(f"\n  Verification with best params:")
    print(f"    EMERALDS avg PnL  : {em_avg:>+.0f}")
    print(f"    TOMATOES avg PnL  : {tm_avg:>+.0f}")
    print(f"    Combined (2 days) : {combined:>+.0f}")


if __name__ == "__main__":
    main()
