"""
Prosperity 4 — parameter sweep for the multi-level quoting strategy.

Tests EMERALDS (EM_SKEW, SOFT_LIMIT, wide spread) and TOMATOES
(TM_SKEW, SOFT_LIMIT, wide spread) independently over both data days.
Picks the best average-PnL combo for each product, then patches trader.py.

Usage:
    python sweep.py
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

LIMIT = 50
ROUND = 0
DAYS  = [-2, -1]


# ── parameterised trader ──────────────────────────────────────────────────────

class TraderParam:
    def __init__(
        self,
        em_skew:       float = 1.0,
        em_soft_limit: int   = 25,
        em_wide:       int   = 4,
        tm_skew:       float = 0.5,
        tm_soft_limit: int   = 25,
        tm_wide:       int   = 3,
    ):
        self.em_skew       = em_skew
        self.em_soft_limit = em_soft_limit
        self.em_wide       = em_wide
        self.tm_skew       = tm_skew
        self.tm_soft_limit = tm_soft_limit
        self.tm_wide       = tm_wide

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
        if not od.buy_orders or not od.sell_orders:
            return []

        from datamodel import Order as O
        orig_position = position
        fair    = 10_000.0
        fair_px = 10_000
        buy_cap  = max(0, LIMIT - position)
        sell_cap = max(0, LIMIT + position)
        orders   = []

        # Phase 1: TAKE
        for ask in sorted(od.sell_orders):
            if ask >= fair or buy_cap <= 0:
                break
            vol = min(abs(od.sell_orders[ask]), buy_cap)
            if vol > 0:
                orders.append(O("EMERALDS", ask, vol))
                buy_cap -= vol; position += vol

        for bid in sorted(od.buy_orders, reverse=True):
            if bid <= fair or sell_cap <= 0:
                break
            vol = min(od.buy_orders[bid], sell_cap)
            if vol > 0:
                orders.append(O("EMERALDS", bid, -vol))
                sell_cap -= vol; position -= vol

        # Phase 2: CLEAR at fair±1
        if position > self.em_soft_limit and sell_cap > 0:
            qty = min(position - self.em_soft_limit, sell_cap, 20)
            orders.append(O("EMERALDS", fair_px + 1, -qty))
            sell_cap -= qty; position -= qty
        elif position < -self.em_soft_limit and buy_cap > 0:
            qty = min(-position - self.em_soft_limit, buy_cap, 20)
            orders.append(O("EMERALDS", fair_px - 1, qty))
            buy_cap -= qty; position += qty

        # Phase 3: MAKE — two levels
        skew     = int(position * self.em_skew)
        best_bid = max(od.buy_orders)
        best_ask = min(od.sell_orders)

        penny_bid = min(best_bid + 1, fair_px - 1) - skew
        penny_ask = max(best_ask - 1, fair_px + 1) - skew
        wide_bid  = fair_px - self.em_wide - skew
        wide_ask  = fair_px + self.em_wide - skew

        if buy_cap > 0:
            pq = max(1, int(buy_cap * 0.6)); wq = buy_cap - pq
            if pq > 0 and penny_bid < fair_px:
                orders.append(O("EMERALDS", penny_bid, pq))
            if wq > 0 and wide_bid < fair_px:
                orders.append(O("EMERALDS", wide_bid, wq))

        if sell_cap > 0:
            pq = max(1, int(sell_cap * 0.6)); wq = sell_cap - pq
            if pq > 0 and penny_ask > fair_px:
                orders.append(O("EMERALDS", penny_ask, -pq))
            if wq > 0 and wide_ask > fair_px:
                orders.append(O("EMERALDS", wide_ask, -wq))

        return _clamp(orders, orig_position, LIMIT)

    # ── TOMATOES ──────────────────────────────────────────────────────────────

    def _trade_tomatoes(self, od: OrderDepth, position: int, memory: dict):
        if not od.buy_orders or not od.sell_orders:
            return [], memory

        from datamodel import Order as O
        orig_position = position

        wall_bid = max(od.buy_orders.items(),  key=lambda x: x[1])[0]
        wall_ask = min(od.sell_orders.items(), key=lambda x: x[1])[0]
        fair    = (wall_bid + wall_ask) / 2.0
        fair_px = int(round(fair))

        buy_cap  = max(0, LIMIT - position)
        sell_cap = max(0, LIMIT + position)
        orders   = []

        # Phase 1: TAKE
        for ask in sorted(od.sell_orders):
            if ask >= fair or buy_cap <= 0:
                break
            vol = min(abs(od.sell_orders[ask]), buy_cap)
            if vol > 0:
                orders.append(O("TOMATOES", ask, vol))
                buy_cap -= vol; position += vol

        for bid in sorted(od.buy_orders, reverse=True):
            if bid <= fair or sell_cap <= 0:
                break
            vol = min(od.buy_orders[bid], sell_cap)
            if vol > 0:
                orders.append(O("TOMATOES", bid, -vol))
                sell_cap -= vol; position -= vol

        # Phase 2: CLEAR at fair±1
        if position > self.tm_soft_limit and sell_cap > 0:
            qty = min(position - self.tm_soft_limit, sell_cap, 20)
            orders.append(O("TOMATOES", fair_px + 1, -qty))
            sell_cap -= qty; position -= qty
        elif position < -self.tm_soft_limit and buy_cap > 0:
            qty = min(-position - self.tm_soft_limit, buy_cap, 20)
            orders.append(O("TOMATOES", fair_px - 1, qty))
            buy_cap -= qty; position += qty

        # Phase 3: MAKE — two levels
        skew     = int(position * self.tm_skew)
        best_bid = max(od.buy_orders)
        best_ask = min(od.sell_orders)

        penny_bid = min(best_bid + 1, fair_px - 1) - skew
        penny_ask = max(best_ask - 1, fair_px + 1) - skew
        wide_bid  = fair_px - self.tm_wide - skew
        wide_ask  = fair_px + self.tm_wide - skew

        if buy_cap > 0:
            pq = max(1, int(buy_cap * 0.6)); wq = buy_cap - pq
            if pq > 0 and penny_bid < fair_px:
                orders.append(O("TOMATOES", penny_bid, pq))
            if wq > 0 and wide_bid < fair_px:
                orders.append(O("TOMATOES", wide_bid, wq))

        if sell_cap > 0:
            pq = max(1, int(sell_cap * 0.6)); wq = sell_cap - pq
            if pq > 0 and penny_ask > fair_px:
                orders.append(O("TOMATOES", penny_ask, -pq))
            if wq > 0 and wide_ask > fair_px:
                orders.append(O("TOMATOES", wide_ask, -wq))

        return _clamp(orders, orig_position, LIMIT), memory


# ── clamp (local copy to avoid import cycle) ─────────────────────────────────

def _clamp(orders, position: int, limit: int):
    buys  = [o for o in orders if o.quantity > 0]
    sells = [o for o in orders if o.quantity < 0]
    mb = max(0, limit - position)
    ms = max(0, limit + position)
    tb = sum(o.quantity  for o in buys)
    ts = sum(-o.quantity for o in sells)
    if tb > mb > 0:
        sc = mb / tb
        for o in buys:  o.quantity = max(1, int(o.quantity * sc))
    if ts > ms > 0:
        sc = ms / ts
        for o in sells: o.quantity = min(-1, int(o.quantity * sc))
    final = []; rb = rs = 0
    for o in orders:
        if o.quantity > 0 and rb + o.quantity <= mb:
            final.append(o); rb += o.quantity
        elif o.quantity < 0 and rs + (-o.quantity) <= ms:
            final.append(o); rs += (-o.quantity)
    return final


# ── single-day backtest ───────────────────────────────────────────────────────

def run_one(trader: TraderParam, day: int) -> dict:
    prices_path = os.path.join(DATA_DIR, f"prices_round_{ROUND}_day_{day}.csv")
    trades_path = os.path.join(DATA_DIR, f"trades_round_{ROUND}_day_{day}.csv")

    depths_by_ts, mids_by_ts = _load_prices(prices_path)
    mkt_trades_by_ts         = _load_market_trades(trades_path)
    timestamps               = sorted(depths_by_ts)

    positions       = {}
    cash_by_sym     = defaultdict(float)
    trader_data     = ""
    rejection_counts = defaultdict(lambda: {"buy": 0, "sell": 0})
    last_mids       = {}
    own_trades_prev = {}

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


def run_both(trader: TraderParam):
    return run_one(trader, -2), run_one(trader, -1)


# ── EMERALDS sweep ────────────────────────────────────────────────────────────

def sweep_emeralds():
    em_skews  = [0.5, 1.0, 1.5, 2.0]
    soft_lims = [20, 25, 30]
    wides     = [3, 4, 5]

    print("\n" + "═" * 78)
    print("  EMERALDS SWEEP  (EM_SKEW × SOFT_LIMIT × wide_spread)")
    print("═" * 78)
    print(f"  {'skew':>5}  {'soft':>5}  {'wide':>5}  {'day-2':>8}  {'day-1':>8}  {'avg':>8}")
    print("  " + "─" * 50)

    results = []
    for sk in em_skews:
        for sl in soft_lims:
            for wd in wides:
                t = TraderParam(em_skew=sk, em_soft_limit=sl, em_wide=wd)
                d2, d1 = run_both(t)
                p2 = d2.get("EMERALDS", 0.0)
                p1 = d1.get("EMERALDS", 0.0)
                avg = (p2 + p1) / 2
                results.append((avg, sk, sl, wd, p2, p1))
                print(f"  {sk:>5.1f}  {sl:>5}  {wd:>5}  {p2:>+8.0f}  {p1:>+8.0f}  {avg:>+8.0f}")

    results.sort(reverse=True)
    print(f"\n  Top 5:")
    print(f"  {'skew':>5}  {'soft':>5}  {'wide':>5}  {'day-2':>8}  {'day-1':>8}  {'avg':>8}")
    print("  " + "─" * 50)
    for avg, sk, sl, wd, p2, p1 in results[:5]:
        print(f"  {sk:>5.1f}  {sl:>5}  {wd:>5}  {p2:>+8.0f}  {p1:>+8.0f}  {avg:>+8.0f}")

    best = results[0]
    print(f"\n  Best: skew={best[1]}, soft_limit={best[2]}, wide={best[3]}  →  avg {best[0]:+.0f}")
    return best[1], best[2], best[3]


# ── TOMATOES sweep ────────────────────────────────────────────────────────────

def sweep_tomatoes():
    tm_skews  = [0.3, 0.5, 0.8, 1.0]
    soft_lims = [20, 25, 30]
    wides     = [2, 3, 4]

    print("\n" + "═" * 78)
    print("  TOMATOES SWEEP  (TM_SKEW × SOFT_LIMIT × wide_spread)")
    print("═" * 78)
    print(f"  {'skew':>5}  {'soft':>5}  {'wide':>5}  {'day-2':>8}  {'day-1':>8}  {'avg':>8}")
    print("  " + "─" * 50)

    results = []
    for sk in tm_skews:
        for sl in soft_lims:
            for wd in wides:
                t = TraderParam(tm_skew=sk, tm_soft_limit=sl, tm_wide=wd)
                d2, d1 = run_both(t)
                p2 = d2.get("TOMATOES", 0.0)
                p1 = d1.get("TOMATOES", 0.0)
                avg = (p2 + p1) / 2
                results.append((avg, sk, sl, wd, p2, p1))
                print(f"  {sk:>5.1f}  {sl:>5}  {wd:>5}  {p2:>+8.0f}  {p1:>+8.0f}  {avg:>+8.0f}")

    results.sort(reverse=True)
    print(f"\n  Top 5:")
    print(f"  {'skew':>5}  {'soft':>5}  {'wide':>5}  {'day-2':>8}  {'day-1':>8}  {'avg':>8}")
    print("  " + "─" * 50)
    for avg, sk, sl, wd, p2, p1 in results[:5]:
        print(f"  {sk:>5.1f}  {sl:>5}  {wd:>5}  {p2:>+8.0f}  {p1:>+8.0f}  {avg:>+8.0f}")

    best = results[0]
    print(f"\n  Best: skew={best[1]}, soft_limit={best[2]}, wide={best[3]}  →  avg {best[0]:+.0f}")
    return best[1], best[2], best[3]


# ── patch trader.py ───────────────────────────────────────────────────────────

TRADER_PATH = os.path.join(os.path.dirname(__file__), "trader.py")


def _sub(src: str, pattern: str, replacement: str) -> str:
    return re.sub(pattern, replacement, src, count=1, flags=re.MULTILINE)


def patch_trader(em_skew, em_soft, em_wide, tm_skew, tm_soft, tm_wide):
    with open(TRADER_PATH) as f:
        src = f.read()

    src = _sub(src, r"^SOFT_LIMIT\s*=\s*\d+.*",
               f"SOFT_LIMIT = {min(em_soft, tm_soft)}    # start clearing above |position| = this")
    src = _sub(src, r"^EM_SKEW\s*=\s*[\d.]+.*",
               f"EM_SKEW = {em_skew}      # inventory skew factor")
    src = _sub(src, r"^TM_SKEW\s*=\s*[\d.]+.*",
               f"TM_SKEW = {tm_skew}      # inventory skew factor")

    # Wide spread values are hard-coded in the Make phase
    src = _sub(src, r"wide_bid\s*=\s*fair_px\s*-\s*\d+\s*-\s*skew(\s*# EMERALDS|$)",
               f"wide_bid  = fair_px - {em_wide} - skew")
    src = _sub(src, r"wide_ask\s*=\s*fair_px\s*\+\s*\d+\s*-\s*skew(\s*# EMERALDS|$)",
               f"wide_ask  = fair_px + {em_wide} - skew")

    # Replace wide spread in TOMATOES (second occurrence)
    # Use a more targeted approach with section markers
    em_end = src.index("# ── TOMATOES")
    tm_section = src[em_end:]
    tm_section = _sub(tm_section, r"wide_bid\s*=\s*fair_px\s*-\s*\d+\s*-\s*skew",
                      f"wide_bid  = fair_px - {tm_wide} - skew")
    tm_section = _sub(tm_section, r"wide_ask\s*=\s*fair_px\s*\+\s*\d+\s*-\s*skew",
                      f"wide_ask  = fair_px + {tm_wide} - skew")
    src = src[:em_end] + tm_section

    # SOFT_LIMIT: if em_soft != tm_soft we need per-product constants
    # Replace SOFT_LIMIT usage in each section individually
    if em_soft != tm_soft:
        # Revert to shared SOFT_LIMIT line and add per-product constants
        src = _sub(src, r"^SOFT_LIMIT\s*=.*",
                   f"EM_SOFT_LIMIT = {em_soft}   # EMERALDS: clear when |pos| > this\n"
                   f"TM_SOFT_LIMIT = {tm_soft}   # TOMATOES: clear when |pos| > this")
        src = src.replace("SOFT_LIMIT", "EM_SOFT_LIMIT", 2)  # 2 uses in emeralds phase
        em_end2 = src.index("# ── TOMATOES")
        before = src[:em_end2].replace("EM_SOFT_LIMIT", "EM_SOFT_LIMIT")  # already done
        after  = src[em_end2:].replace("EM_SOFT_LIMIT", "TM_SOFT_LIMIT", 2)
        src = before + after

    with open(TRADER_PATH, "w") as f:
        f.write(src)

    print(f"\n  trader.py patched:")
    print(f"    EM_SKEW      = {em_skew}")
    print(f"    EM_SOFT_LIMIT= {em_soft},  EM wide spread = ±{em_wide}")
    print(f"    TM_SKEW      = {tm_skew}")
    print(f"    TM_SOFT_LIMIT= {tm_soft},  TM wide spread = ±{tm_wide}")


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    print("Running parameter sweep…")
    print(f"  EMERALDS: 4 skews × 3 soft_limits × 3 wides = 36 combos")
    print(f"  TOMATOES: 4 skews × 3 soft_limits × 3 wides = 36 combos")

    best_em_skew, best_em_soft, best_em_wide = sweep_emeralds()
    best_tm_skew, best_tm_soft, best_tm_wide = sweep_tomatoes()

    print("\n" + "═" * 78)
    print("  FINAL BEST PARAMS")
    print("═" * 78)
    print(f"  EMERALDS: skew={best_em_skew}, soft={best_em_soft}, wide=±{best_em_wide}")
    print(f"  TOMATOES: skew={best_tm_skew}, soft={best_tm_soft}, wide=±{best_tm_wide}")

    # Verify combined PnL
    t = TraderParam(
        em_skew=best_em_skew, em_soft_limit=best_em_soft, em_wide=best_em_wide,
        tm_skew=best_tm_skew, tm_soft_limit=best_tm_soft, tm_wide=best_tm_wide,
    )
    d2, d1 = run_both(t)
    em_avg = (d2.get("EMERALDS", 0) + d1.get("EMERALDS", 0)) / 2
    tm_avg = (d2.get("TOMATOES", 0) + d1.get("TOMATOES", 0)) / 2
    combined = sum(d2.values()) + sum(d1.values())
    print(f"\n  Verification with best params:")
    print(f"    EMERALDS avg PnL  : {em_avg:>+.0f}")
    print(f"    TOMATOES avg PnL  : {tm_avg:>+.0f}")
    print(f"    Combined (2 days) : {combined:>+.0f}")

    patch_trader(best_em_skew, best_em_soft, best_em_wide,
                 best_tm_skew, best_tm_soft, best_tm_wide)


if __name__ == "__main__":
    main()
