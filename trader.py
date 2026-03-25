# trader.py — built on baseline A.py baseline (best uploaded result ~1035 PnL)
#
# What changed vs baseline A:
#   TOMATOES — all new logic is toggleable via constants at the top:
#     • TM_FAIR_MODE: fair estimator ("microprice" | "wallmid" | "blend")
#     • TM_MIN_EDGE_TICKS: min edge required before taking aggressively (was implicit 1)
#     • TM_MAX_AGGR_QTY_PER_TICK: per-side aggressive size cap per tick (was unlimited)
#     • TM_USE_SOFT_CLEAR: drain inventory at fair when |pos| > TM_SOFT_LIMIT
#     • TM_USE_ASYM_PASSIVE: tighten passive quote toward inventory-reducing side
#     • Helper functions: get_microprice_multilevel, get_wall_mid, update_ema
#   EMERALDS — unchanged from baseline A except:
#     • EM_MAX_AGGR_QTY_PER_TICK added (set to 50 = disabled by default)

import json
from typing import Dict, List, Tuple
from datamodel import OrderDepth, TradingState, Order

# ── EMERALDS ──────────────────────────────────────────────────────────────────
EMERALDS_FAIR              = 10_000
EMERALDS_LIMIT             = 50
EMERALDS_PASSIVE_SPREAD    = 3
EM_MAX_AGGR_QTY_PER_TICK   = 50     # set < 50 to cap aggressive buys/sells per tick

# ── TOMATOES: fair estimator ──────────────────────────────────────────────────
TM_FAIR_MODE               = "microprice"   # "microprice" | "wallmid" | "blend"
TM_BLEND_WALLMID_WEIGHT    = 0.5            # weight on wallmid when mode == "blend"

# ── TOMATOES: EMA ─────────────────────────────────────────────────────────────
TM_EMA_PERIOD              = 20
TM_EMA_ALPHA               = 2 / (TM_EMA_PERIOD + 1)   # ≈ 0.0952

# ── TOMATOES: trade-flow signal ───────────────────────────────────────────────
TM_USE_TRADE_FLOW          = True
TM_FLOW_ALPHA              = 0.3    # EMA weight on latest net flow
TM_FLOW_WEIGHT             = 0.5    # ticks of fair shift per unit of smoothed flow

# ── TOMATOES: inventory and quoting ───────────────────────────────────────────
TM_INV_SKEW                = 0.1    # fair shift per unit position: fair -= pos * skew
TM_PASSIVE_SPREAD          = 3      # passive quotes this many ticks from fair

# ── TOMATOES: risk rails ──────────────────────────────────────────────────────
TM_MIN_EDGE_TICKS          = 1      # aggressive take requires >= this many ticks edge
                                    # 0 = take at fair; 1 = matches baseline A; 2 = strict
TM_MAX_AGGR_QTY_PER_TICK   = 15    # per-side aggressive size cap per tick
TM_USE_SOFT_CLEAR          = True   # drain large inventory at zero edge
TM_SOFT_LIMIT              = 35     # soft-clear triggers when |position| > this
TM_CLEAR_QTY               = 10     # max units cleared per tick

# ── TOMATOES: asymmetric passive quoting ──────────────────────────────────────
TM_USE_ASYM_PASSIVE        = True
TM_ASYM_SPREAD_MAX_ADJ     = 2      # max spread adj (ticks) applied at full position

TOMATOES_LIMIT             = 50     # position limit (used inside methods)


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_microprice_multilevel(od: OrderDepth) -> float:
    """Volume-weighted mid price using total depth on each side."""
    best_bid = max(od.buy_orders)
    best_ask = min(od.sell_orders)
    bid_vol  = sum(od.buy_orders.values())
    ask_vol  = sum(abs(v) for v in od.sell_orders.values())
    total    = bid_vol + ask_vol
    if total > 0:
        return (best_bid * ask_vol + best_ask * bid_vol) / total
    return (best_bid + best_ask) / 2.0


def get_wall_mid(od: OrderDepth) -> float:
    """Mid price of the highest-volume level on each side."""
    wall_bid = max(od.buy_orders.items(),  key=lambda x: x[1])[0]
    wall_ask = min(od.sell_orders.items(), key=lambda x: x[1])[0]  # most-negative = largest vol
    return (wall_bid + wall_ask) / 2.0


def update_ema(key: str, value: float, alpha: float, memory: dict,
               seed_with_value: bool = True) -> float:
    """Update a named EMA in memory and return the new value."""
    prev   = memory.get(key, value if seed_with_value else 0.0)
    result = alpha * value + (1.0 - alpha) * prev
    memory[key] = result
    return result


def clamp_orders(orders: List[Order], position: int, limit: int) -> List[Order]:
    """Guarantee total buy/sell volume never exceeds remaining position capacity.

    Two-pass: proportional scale-down → sequential hard-cap.
    """
    buy_orders  = [o for o in orders if o.quantity > 0]
    sell_orders = [o for o in orders if o.quantity < 0]

    max_buy  = max(0, limit - position)
    max_sell = max(0, limit + position)

    total_buy  = sum(o.quantity  for o in buy_orders)
    total_sell = sum(-o.quantity for o in sell_orders)

    if total_buy > max_buy and total_buy > 0:
        scale = max_buy / total_buy
        for o in buy_orders:
            o.quantity = max(1, int(o.quantity * scale))

    if total_sell > max_sell and total_sell > 0:
        scale = max_sell / total_sell
        for o in sell_orders:
            o.quantity = min(-1, int(o.quantity * scale))

    final: List[Order] = []
    rb = rs = 0
    for o in orders:
        if o.quantity > 0:
            if rb + o.quantity <= max_buy:
                final.append(o); rb += o.quantity
        elif o.quantity < 0:
            if rs + (-o.quantity) <= max_sell:
                final.append(o); rs += (-o.quantity)
    return final


# ── Trader ────────────────────────────────────────────────────────────────────

class Trader:

    def bid(self) -> int:
        return 15

    def run(self, state: TradingState) -> Tuple[Dict[str, List[Order]], int, str]:
        memory: dict = json.loads(state.traderData) if state.traderData else {}
        result: Dict[str, List[Order]] = {}

        if "EMERALDS" in state.order_depths:
            em_pos = state.position.get("EMERALDS", 0)
            orders = self._trade_emeralds(state.order_depths["EMERALDS"], em_pos)
            result["EMERALDS"] = clamp_orders(orders, em_pos, EMERALDS_LIMIT)

        if "TOMATOES" in state.order_depths:
            tm_pos = state.position.get("TOMATOES", 0)
            orders, memory = self._trade_tomatoes(
                state.order_depths["TOMATOES"],
                tm_pos,
                memory,
                state.market_trades.get("TOMATOES", []),
            )
            result["TOMATOES"] = orders  # already clamped inside _trade_tomatoes

        return result, 0, json.dumps(memory)

    # ── EMERALDS: unchanged from baseline A, optional per-tick aggr cap added ──────

    def _trade_emeralds(self, od: OrderDepth, position: int) -> List[Order]:
        orders: List[Order] = []
        buy_capacity  = max(0, EMERALDS_LIMIT - position)
        sell_capacity = max(0, EMERALDS_LIMIT + position)

        aggr_buy = 0
        for ask_price in sorted(od.sell_orders):
            if ask_price > 9999 or buy_capacity <= 0 or aggr_buy >= EM_MAX_AGGR_QTY_PER_TICK:
                break
            qty = min(abs(od.sell_orders[ask_price]), buy_capacity,
                      EM_MAX_AGGR_QTY_PER_TICK - aggr_buy)
            orders.append(Order("EMERALDS", ask_price, qty))
            buy_capacity -= qty
            aggr_buy     += qty

        aggr_sell = 0
        for bid_price in sorted(od.buy_orders, reverse=True):
            if bid_price < 10001 or sell_capacity <= 0 or aggr_sell >= EM_MAX_AGGR_QTY_PER_TICK:
                break
            qty = min(od.buy_orders[bid_price], sell_capacity,
                      EM_MAX_AGGR_QTY_PER_TICK - aggr_sell)
            orders.append(Order("EMERALDS", bid_price, -qty))
            sell_capacity -= qty
            aggr_sell     += qty

        if buy_capacity > 0:
            orders.append(Order("EMERALDS", EMERALDS_FAIR - EMERALDS_PASSIVE_SPREAD,  buy_capacity))
        if sell_capacity > 0:
            orders.append(Order("EMERALDS", EMERALDS_FAIR + EMERALDS_PASSIVE_SPREAD, -sell_capacity))

        return orders

    # ── TOMATOES: fair estimator + risk rails + asymmetric passive ────────────

    def _trade_tomatoes(
        self,
        od: OrderDepth,
        position: int,
        memory: dict,
        market_trades: List = None,
    ) -> Tuple[List[Order], dict]:

        if market_trades is None:
            market_trades = []
        if not od.buy_orders or not od.sell_orders:
            return [], memory

        orig_position = position

        # 1. Fair value estimate
        micro   = get_microprice_multilevel(od)
        wallmid = get_wall_mid(od)
        if TM_FAIR_MODE == "wallmid":
            fair_raw = wallmid
        elif TM_FAIR_MODE == "blend":
            fair_raw = TM_BLEND_WALLMID_WEIGHT * wallmid + (1 - TM_BLEND_WALLMID_WEIGHT) * micro
        else:  # "microprice"
            fair_raw = micro

        # 2. EMA of fair estimate
        ema = update_ema("ema_tomatoes", fair_raw, TM_EMA_ALPHA, memory)

        # 3. Trade flow signal
        if TM_USE_TRADE_FLOW:
            net_flow    = sum(t.quantity if t.buyer else -t.quantity for t in market_trades)
            smooth_flow = (TM_FLOW_ALPHA * net_flow
                           + (1 - TM_FLOW_ALPHA) * memory.get("trade_flow", 0.0))
            memory["trade_flow"] = smooth_flow
        else:
            smooth_flow = 0.0

        # 4. Composite fair: EMA + flow tilt + inventory skew
        fair    = ema + TM_FLOW_WEIGHT * smooth_flow - TM_INV_SKEW * position
        fair_px = int(round(fair))

        buy_cap  = max(0, TOMATOES_LIMIT - position)
        sell_cap = max(0, TOMATOES_LIMIT + position)
        orders: List[Order] = []
        sim_pos = position   # track post-aggressive position for soft-clear

        # 5. Aggressive TAKE — gated by edge and per-tick size cap
        buy_threshold  = fair_px - TM_MIN_EDGE_TICKS
        sell_threshold = fair_px + TM_MIN_EDGE_TICKS
        aggr_buy_used  = 0

        for ask_price in sorted(od.sell_orders):
            if ask_price > buy_threshold or buy_cap <= 0:
                break
            take_qty = min(abs(od.sell_orders[ask_price]), buy_cap,
                           TM_MAX_AGGR_QTY_PER_TICK - aggr_buy_used)
            if take_qty <= 0:
                break
            orders.append(Order("TOMATOES", ask_price, take_qty))
            buy_cap       -= take_qty
            aggr_buy_used += take_qty
            sim_pos       += take_qty

        aggr_sell_used = 0
        for bid_price in sorted(od.buy_orders, reverse=True):
            if bid_price < sell_threshold or sell_cap <= 0:
                break
            take_qty = min(od.buy_orders[bid_price], sell_cap,
                           TM_MAX_AGGR_QTY_PER_TICK - aggr_sell_used)
            if take_qty <= 0:
                break
            orders.append(Order("TOMATOES", bid_price, -take_qty))
            sell_cap        -= take_qty
            aggr_sell_used  += take_qty
            sim_pos         -= take_qty

        # 6. Soft clear — drain large inventory at zero edge
        if TM_USE_SOFT_CLEAR:
            if sim_pos > TM_SOFT_LIMIT and sell_cap > 0:
                qty = min(sim_pos - TM_SOFT_LIMIT, sell_cap, TM_CLEAR_QTY)
                orders.append(Order("TOMATOES", fair_px, -qty))
                sell_cap -= qty
                sim_pos  -= qty
            elif sim_pos < -TM_SOFT_LIMIT and buy_cap > 0:
                qty = min(-sim_pos - TM_SOFT_LIMIT, buy_cap, TM_CLEAR_QTY)
                orders.append(Order("TOMATOES", fair_px, qty))
                buy_cap += qty
                sim_pos += qty

        # 7. Passive quotes — symmetric or asymmetric based on flag
        if TM_USE_ASYM_PASSIVE and position != 0:
            inv_frac = max(-1.0, min(1.0, position / TOMATOES_LIMIT))
            adj      = round(abs(inv_frac) * TM_ASYM_SPREAD_MAX_ADJ)
            if position > 0:
                # Long: widen buy (harder to buy more), tighten sell (easier to drain)
                bid_spread  = TM_PASSIVE_SPREAD + adj
                ask_spread  = max(1, TM_PASSIVE_SPREAD - adj)
            else:
                # Short: tighten buy (easier to cover), widen sell (harder to go shorter)
                bid_spread  = max(1, TM_PASSIVE_SPREAD - adj)
                ask_spread  = TM_PASSIVE_SPREAD + adj
        else:
            bid_spread  = TM_PASSIVE_SPREAD
            ask_spread  = TM_PASSIVE_SPREAD

        if buy_cap > 0:
            orders.append(Order("TOMATOES", fair_px - bid_spread,  buy_cap))
        if sell_cap > 0:
            orders.append(Order("TOMATOES", fair_px + ask_spread, -sell_cap))

        return clamp_orders(orders, orig_position, TOMATOES_LIMIT), memory


# ── Tuning guide ──────────────────────────────────────────────────────────────
#
# Tune in this order (one at a time, compare avg PnL across both days):
#
# Priority 1 — Risk rails (biggest impact on drawdown)
#   TM_MIN_EDGE_TICKS       test {0, 1, 2}     default=1
#   TM_MAX_AGGR_QTY_PER_TICK test {10, 15, 20}  default=15
#   TM_USE_SOFT_CLEAR       test {True, False}  default=True
#   TM_SOFT_LIMIT           test {25, 35, 45}   default=35
#
# Priority 2 — Fair estimator (drives which prices look mispriced)
#   TM_FAIR_MODE            test {"microprice", "blend", "wallmid"}
#   TM_BLEND_WALLMID_WEIGHT test {0.25, 0.50, 0.75} (only when blend)
#
# Priority 3 — Passive quoting style
#   TM_PASSIVE_SPREAD       test {2, 3, 4}      default=3
#   TM_USE_ASYM_PASSIVE     test {True, False}  default=True
#   TM_ASYM_SPREAD_MAX_ADJ  test {1, 2, 3}      default=2
#
# Priority 4 — EMA and flow (likely already near-optimal from baseline A)
#   TM_EMA_PERIOD           test {10, 20, 30}   default=20
#   TM_FLOW_WEIGHT          test {0.0, 0.25, 0.5, 1.0}  default=0.5
#   TM_FLOW_ALPHA           test {0.1, 0.3, 0.5}        default=0.3
#
# Keep EMERALDS constants unchanged — passive spread of 3 worked well.


# ── Test commands ─────────────────────────────────────────────────────────────
#
# Compare against baseline A baseline:
#   python backtester.py --quiet --no-plot          # trader.py (this file)
#
# Sweep TM_MIN_EDGE_TICKS:
#   Edit TM_MIN_EDGE_TICKS to 0, 1, 2 and re-run backtester each time.
#
# Sweep TM_FAIR_MODE:
#   Set TM_FAIR_MODE = "microprice" | "blend" | "wallmid" and re-run.
#   For "blend", also vary TM_BLEND_WALLMID_WEIGHT in {0.25, 0.5, 0.75}.
#
# Sweep TM_MAX_AGGR_QTY_PER_TICK:
#   Set to 10, 15, 20 and re-run.
#
# Sweep TM_PASSIVE_SPREAD:
#   Set to 2, 3, 4 and re-run.
#
# Track per-run: total PnL, TOMATOES PnL, max TOMATOES drawdown.
