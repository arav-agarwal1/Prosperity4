# trader_hybrid.py
#
# Design: HYBRID of two earlier versions, baseline A and baseline B
#
# EMERALDS  — baseline A logic verbatim: fixed fair 10000, take + one passive each side.
#
# TOMATOES  — price ENGINE from baseline B (wall-mid EMA), execution STYLE from baseline A
#             (take + one passive quote each side, no make/clear phases).
#
# Key differences from both parents:
#   • Wall-mid EMA as default fair estimator (not microprice like baseline A)
#   • Execution is simple take + passive (not full take/clear/make like baseline B)
#   • Hard edge gate before aggressive taking (TM_MIN_EDGE_TICKS, default 2)
#   • Per-tick aggressive size cap (TM_MAX_AGGR_QTY_PER_TICK)
#   • Inventory managed via asymmetric passive spread, not by moving fair value
#   • Trade-flow signal deliberately excluded for now (re-add once base is stable)
#
# Toggleable via module-level constants — no code changes needed to sweep params.

import json
from typing import Dict, List, Tuple
from datamodel import OrderDepth, TradingState, Order

# ─────────────────────────────────────────────────────────────────────────────
# EMERALDS  (unchanged from baseline A)
# ─────────────────────────────────────────────────────────────────────────────
EM_FAIR           = 10_000
EM_LIMIT          = 50
EM_PASSIVE_SPREAD = 3          # resting quotes at 9997 / 10003

# ─────────────────────────────────────────────────────────────────────────────
# TOMATOES — fair value estimator
# ─────────────────────────────────────────────────────────────────────────────
TM_FAIR_MODE            = "wallmid"   # "wallmid" | "microprice" | "blend"
TM_BLEND_WALLMID_WEIGHT = 0.5         # weight on wallmid when mode == "blend"

# EMA period.  α = 2/(period+1).
# baseline B used α=0.3 ≈ period 5.7 (fast, tracks trend).
# baseline A used period=20  (slow, damps noise).
# Sweep result: period=20 + wallmid + edge=2 + spread=2 → best avg PnL (+2818).
# period=12 is next-best (+2342).  Faster periods underperform with edge=2.
TM_EMA_PERIOD = 20
TM_EMA_ALPHA  = 2 / (TM_EMA_PERIOD + 1)   # ≈ 0.095

# ─────────────────────────────────────────────────────────────────────────────
# TOMATOES — execution
# ─────────────────────────────────────────────────────────────────────────────
TM_LIMIT              = 50

# Minimum ticks of edge required before taking aggressively.
# 2 filters 1-tick noise; 1 matches baseline A behaviour; 3 is very conservative.
TM_MIN_EDGE_TICKS     = 2

# Max aggressive units per side per tick.  Prevents over-committing on spikes.
TM_MAX_AGGR_QTY       = 15

# Passive spread from fair (one bid, one ask posted with remaining capacity).
TM_PASSIVE_SPREAD     = 2      # spread=2 with edge=2 fills spillover from aggr cap

# ─────────────────────────────────────────────────────────────────────────────
# TOMATOES — inventory handling
# ─────────────────────────────────────────────────────────────────────────────
# Shift fair by (position * TM_INV_SKEW) to lean quotes toward flat.
# Keep at 0 by default — use asymmetric spread instead of moving fair.
TM_INV_SKEW           = 0.0

# Asymmetric passive spread: when long, widen bid and tighten ask so the
# inventory-reducing side is more attractively priced.
# TM_ASYM_SPREAD_MAX_ADJ ticks applied at ±full position; scales linearly.
TM_USE_ASYM_PASSIVE   = True
TM_ASYM_SPREAD_MAX_ADJ = 2            # sweep {1, 2, 3}

# Emergency soft-clear at fair (zero edge), disabled by default.
# Enable only if inventory regularly pins at the hard limit.
TM_USE_SOFT_CLEAR     = False
TM_SOFT_LIMIT         = 45            # trigger threshold (sweep {40, 45})
TM_CLEAR_QTY          = 5             # small size to avoid impact


# ─────────────────────────────────────────────────────────────────────────────
# Safety net
# ─────────────────────────────────────────────────────────────────────────────
def clamp_orders(orders: List[Order], position: int, limit: int) -> List[Order]:
    """Guarantee total buy/sell volume never exceeds remaining position capacity."""
    buys  = [o for o in orders if o.quantity > 0]
    sells = [o for o in orders if o.quantity < 0]

    max_buy  = max(0, limit - position)
    max_sell = max(0, limit + position)
    tb = sum(o.quantity  for o in buys)
    ts = sum(-o.quantity for o in sells)

    if tb > max_buy and tb > 0:
        sc = max_buy / tb
        for o in buys:  o.quantity = max(1, int(o.quantity * sc))
    if ts > max_sell and ts > 0:
        sc = max_sell / ts
        for o in sells: o.quantity = min(-1, int(o.quantity * sc))

    final: List[Order] = []; rb = rs = 0
    for o in orders:
        if o.quantity > 0 and rb + o.quantity <= max_buy:
            final.append(o); rb += o.quantity
        elif o.quantity < 0 and rs + (-o.quantity) <= max_sell:
            final.append(o); rs += (-o.quantity)
    return final


# ─────────────────────────────────────────────────────────────────────────────
# Fair value helpers
# ─────────────────────────────────────────────────────────────────────────────
def _wall_mid(od: OrderDepth) -> float:
    """Highest-volume bid level and highest-volume ask level, averaged.

    In a thick book, the wall price is where most passive liquidity sits —
    a better single-tick fair estimate than the top-of-book mid.
    baseline B used this; it out-performs microprice on trending assets.
    """
    wall_bid = max(od.buy_orders.items(),  key=lambda x: x[1])[0]
    wall_ask = min(od.sell_orders.items(), key=lambda x: x[1])[0]  # most-negative vol
    return (wall_bid + wall_ask) / 2.0


def _microprice(od: OrderDepth) -> float:
    """Volume-weighted mid using total depth on each side (baseline A method)."""
    best_bid = max(od.buy_orders)
    best_ask = min(od.sell_orders)
    bid_vol  = sum(od.buy_orders.values())
    ask_vol  = sum(abs(v) for v in od.sell_orders.values())
    total    = bid_vol + ask_vol
    if total > 0:
        return (best_bid * ask_vol + best_ask * bid_vol) / total
    return (best_bid + best_ask) / 2.0


def _fair_raw(od: OrderDepth) -> float:
    """Single tick fair estimate — mode chosen by TM_FAIR_MODE."""
    if TM_FAIR_MODE == "microprice":
        return _microprice(od)
    if TM_FAIR_MODE == "blend":
        wm = _wall_mid(od)
        mp = _microprice(od)
        return TM_BLEND_WALLMID_WEIGHT * wm + (1 - TM_BLEND_WALLMID_WEIGHT) * mp
    # default: "wallmid"
    return _wall_mid(od)


# ─────────────────────────────────────────────────────────────────────────────
# Trader
# ─────────────────────────────────────────────────────────────────────────────
class Trader:

    def bid(self) -> int:
        return 15

    def run(self, state: TradingState) -> Tuple[Dict[str, List[Order]], int, str]:
        memory: dict = json.loads(state.traderData) if state.traderData else {}
        result: Dict[str, List[Order]] = {}

        if "EMERALDS" in state.order_depths:
            em_pos = state.position.get("EMERALDS", 0)
            orders = self._trade_emeralds(state.order_depths["EMERALDS"], em_pos)
            result["EMERALDS"] = clamp_orders(orders, em_pos, EM_LIMIT)

        if "TOMATOES" in state.order_depths:
            tm_pos = state.position.get("TOMATOES", 0)
            orders, memory = self._trade_tomatoes(
                state.order_depths["TOMATOES"], tm_pos, memory
            )
            result["TOMATOES"] = clamp_orders(orders, tm_pos, TM_LIMIT)

        return result, 0, json.dumps(memory)

    # ── EMERALDS: baseline A logic, verbatim ──────────────────────────────────────

    def _trade_emeralds(self, od: OrderDepth, position: int) -> List[Order]:
        orders: List[Order] = []
        buy_cap  = max(0, EM_LIMIT - position)
        sell_cap = max(0, EM_LIMIT + position)

        for ask in sorted(od.sell_orders):
            if ask > 9999 or buy_cap <= 0: break
            qty = min(abs(od.sell_orders[ask]), buy_cap)
            orders.append(Order("EMERALDS", ask, qty))
            buy_cap -= qty

        for bid in sorted(od.buy_orders, reverse=True):
            if bid < 10001 or sell_cap <= 0: break
            qty = min(od.buy_orders[bid], sell_cap)
            orders.append(Order("EMERALDS", bid, -qty))
            sell_cap -= qty

        if buy_cap  > 0: orders.append(Order("EMERALDS", EM_FAIR - EM_PASSIVE_SPREAD,  buy_cap))
        if sell_cap > 0: orders.append(Order("EMERALDS", EM_FAIR + EM_PASSIVE_SPREAD, -sell_cap))
        return orders

    # ── TOMATOES: baseline B price engine + baseline A execution simplicity ────────────

    def _trade_tomatoes(
        self, od: OrderDepth, position: int, memory: dict
    ) -> Tuple[List[Order], dict]:

        if not od.buy_orders or not od.sell_orders:
            return [], memory

        # ── 1. Fair value: wall-mid EMA (baseline B engine) ───────────────────────
        raw = _fair_raw(od)
        prev_ema = memory.get("ema_tomatoes", raw)
        ema      = TM_EMA_ALPHA * raw + (1.0 - TM_EMA_ALPHA) * prev_ema
        memory["ema_tomatoes"] = ema

        # Inventory skew on fair (default 0 — don't move fair, use spread instead)
        fair    = ema - position * TM_INV_SKEW
        fair_px = int(fair + 0.5)   # round-half-up, consistent with baseline B

        # ── 2. Capacities ────────────────────────────────────────────────────
        buy_cap  = max(0, TM_LIMIT - position)
        sell_cap = max(0, TM_LIMIT + position)
        orders: List[Order] = []
        sim_pos = position

        # ── 3. Aggressive TAKE — gated by edge + per-tick size cap ───────────
        # Take only when the ask is at least TM_MIN_EDGE_TICKS below fair.
        # This prevents taking on 0-1 tick "noise" in a trending market.
        buy_threshold  = fair_px - TM_MIN_EDGE_TICKS   # take if ask <= this
        sell_threshold = fair_px + TM_MIN_EDGE_TICKS   # take if bid >= this

        aggr_buy = 0
        for ask in sorted(od.sell_orders):
            if ask > buy_threshold or buy_cap <= 0: break
            qty = min(abs(od.sell_orders[ask]), buy_cap, TM_MAX_AGGR_QTY - aggr_buy)
            if qty <= 0: break
            orders.append(Order("TOMATOES", ask, qty))
            buy_cap  -= qty; aggr_buy += qty; sim_pos += qty

        aggr_sell = 0
        for bid in sorted(od.buy_orders, reverse=True):
            if bid < sell_threshold or sell_cap <= 0: break
            qty = min(od.buy_orders[bid], sell_cap, TM_MAX_AGGR_QTY - aggr_sell)
            if qty <= 0: break
            orders.append(Order("TOMATOES", bid, -qty))
            sell_cap -= qty; aggr_sell += qty; sim_pos -= qty

        # ── 4. Optional soft-clear at zero edge (emergency only) ─────────────
        if TM_USE_SOFT_CLEAR:
            if sim_pos > TM_SOFT_LIMIT and sell_cap > 0:
                qty = min(sim_pos - TM_SOFT_LIMIT, sell_cap, TM_CLEAR_QTY)
                orders.append(Order("TOMATOES", fair_px, -qty))
                sell_cap -= qty; sim_pos -= qty
            elif sim_pos < -TM_SOFT_LIMIT and buy_cap > 0:
                qty = min(-sim_pos - TM_SOFT_LIMIT, buy_cap, TM_CLEAR_QTY)
                orders.append(Order("TOMATOES", fair_px, qty))
                buy_cap -= qty; sim_pos += qty

        # ── 5. Passive quotes — one bid, one ask ─────────────────────────────
        # Asymmetric spread: when long, the sell side is tightened (closer to
        # fair → more attractive → more likely to drain inventory) and the buy
        # side is widened (less likely to add).  Inverse when short.
        if TM_USE_ASYM_PASSIVE and position != 0:
            inv_frac = max(-1.0, min(1.0, position / TM_LIMIT))
            adj      = round(abs(inv_frac) * TM_ASYM_SPREAD_MAX_ADJ)
            if position > 0:
                bid_spread = TM_PASSIVE_SPREAD + adj
                ask_spread = max(1, TM_PASSIVE_SPREAD - adj)
            else:
                bid_spread = max(1, TM_PASSIVE_SPREAD - adj)
                ask_spread = TM_PASSIVE_SPREAD + adj
        else:
            bid_spread = TM_PASSIVE_SPREAD
            ask_spread = TM_PASSIVE_SPREAD

        if buy_cap  > 0: orders.append(Order("TOMATOES", fair_px - bid_spread,  buy_cap))
        if sell_cap > 0: orders.append(Order("TOMATOES", fair_px + ask_spread, -sell_cap))

        return orders, memory


# ─────────────────────────────────────────────────────────────────────────────
# Recommended parameter test order
# ─────────────────────────────────────────────────────────────────────────────
#
# Test one parameter at a time.  Compare avg PnL across BOTH days — not just
# the day with the higher number.  A combo that wins day-2 and loses day-1 is
# likely over-fit to day-2 noise.
#
# Round 1 — highest-leverage knobs (fair estimator + edge gate):
#   TM_FAIR_MODE            {"wallmid", "microprice", "blend"}
#     └─ if blend: TM_BLEND_WALLMID_WEIGHT {0.25, 0.50, 0.75}
#   TM_EMA_PERIOD           {5, 8, 12, 20}
#   TM_MIN_EDGE_TICKS       {1, 2, 3}
#
# Round 2 — quoting / inventory:
#   TM_PASSIVE_SPREAD       {2, 3, 4}
#   TM_MAX_AGGR_QTY         {8, 12, 15, 20}
#   TM_ASYM_SPREAD_MAX_ADJ  {1, 2, 3}
#
# Round 3 — optional features:
#   TM_INV_SKEW             {0.0, 0.05, 0.1}
#   TM_USE_SOFT_CLEAR       {False, True}
#     └─ if True: TM_SOFT_LIMIT {40, 45}
#
# Keep EMERALDS params fixed throughout — they are already solid.
