import json
from typing import Dict, List, Tuple
from datamodel import OrderDepth, TradingState, Order

# ── Shared constants ──────────────────────────────────────────────────────────
LIMIT       = 50
SOFT_LIMIT  = 35    # clear inventory above this; every tick at ±50 misses half the book
CLEAR_QTY   = 10    # max units cleared per tick at zero edge

# ── EMERALDS ──────────────────────────────────────────────────────────────────
EM_FAIR        = 10_000.0
EM_HALF_SPREAD = 3
EM_SKEW_FACTOR = 0.3

# ── TOMATOES ──────────────────────────────────────────────────────────────────
# Wall Mid (highest-volume bid/ask) fed into EMA for noise filtering.
# Raw Wall Mid is too noisy for this trending asset; smoothing preserves the
# accuracy advantage over simple mid-price while avoiding whipsaw takes.
TM_ALPHA       = 0.3     # EMA of Wall Mid (α=0.3 ≈ period-5.7 EMA)
TM_HALF_SPREAD = 2
TM_SKEW_FACTOR = 0.1     # light skew — primary inventory control is EMA lag + Clear


def clamp_orders(orders: List[Order], position: int, limit: int) -> List[Order]:
    """Guarantee combined order volume never exceeds remaining position capacity."""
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
        if o.quantity > 0 and rb + o.quantity <= max_buy:
            final.append(o); rb += o.quantity
        elif o.quantity < 0 and rs + (-o.quantity) <= max_sell:
            final.append(o); rs += (-o.quantity)
    return final


class Trader:

    def bid(self) -> int:
        return 15

    def run(self, state: TradingState) -> Tuple[Dict[str, List[Order]], int, str]:
        memory: dict = json.loads(state.traderData) if state.traderData else {}
        result: Dict[str, List[Order]] = {}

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

    # ── EMERALDS: Take → Clear → Make around fixed fair value 10,000 ──────────

    def _trade_emeralds(self, od: OrderDepth, position: int) -> List[Order]:
        if not od.buy_orders or not od.sell_orders:
            return []

        fair     = EM_FAIR
        fair_px  = int(fair)
        buy_cap  = max(0, LIMIT - position)
        sell_cap = max(0, LIMIT + position)
        sim_pos  = position
        orders: List[Order] = []

        # Phase 1: TAKE — grab every mispriced order across all book levels
        for ask in sorted(od.sell_orders):
            if ask >= fair or buy_cap <= 0:
                break
            qty = min(abs(od.sell_orders[ask]), buy_cap)
            orders.append(Order("EMERALDS", ask, qty))
            buy_cap -= qty
            sim_pos += qty

        for bid in sorted(od.buy_orders, reverse=True):
            if bid <= fair or sell_cap <= 0:
                break
            qty = min(od.buy_orders[bid], sell_cap)
            orders.append(Order("EMERALDS", bid, -qty))
            sell_cap -= qty
            sim_pos -= qty

        # Phase 2: CLEAR — zero-edge order to free capacity when near limit
        if sim_pos > SOFT_LIMIT and sell_cap > 0:
            qty = min(sim_pos - SOFT_LIMIT, sell_cap, CLEAR_QTY)
            orders.append(Order("EMERALDS", fair_px, -qty))
            sell_cap -= qty
            sim_pos -= qty
        elif sim_pos < -SOFT_LIMIT and buy_cap > 0:
            qty = min(-sim_pos - SOFT_LIMIT, buy_cap, CLEAR_QTY)
            orders.append(Order("EMERALDS", fair_px, qty))
            buy_cap -= qty
            sim_pos += qty

        # Phase 3: MAKE — rest remaining capacity at fair ± half_spread,
        # skewed by inventory to lean toward flat position
        skew   = int(sim_pos * EM_SKEW_FACTOR)
        bid_px = fair_px - EM_HALF_SPREAD - skew
        ask_px = fair_px + EM_HALF_SPREAD - skew

        if buy_cap > 0:
            orders.append(Order("EMERALDS", bid_px, buy_cap))
        if sell_cap > 0:
            orders.append(Order("EMERALDS", ask_px, -sell_cap))

        return clamp_orders(orders, position, LIMIT)

    # ── TOMATOES: Take → Clear → Make around EMA of Wall Mid ─────────────────

    def _trade_tomatoes(
        self, od: OrderDepth, position: int, memory: dict
    ) -> Tuple[List[Order], dict]:
        if not od.buy_orders or not od.sell_orders:
            return [], memory

        # Wall Mid: average the highest-volume price level on each side.
        # This is the best single-tick estimate of fair value (used by all
        # top-3 global teams in Prosperity 2 and 3).  We feed it into an EMA
        # to smooth tick-to-tick noise on the trending TOMATOES product.
        wall_bid = max(od.buy_orders.items(),  key=lambda x:      x[1])[0]
        wall_ask = min(od.sell_orders.items(), key=lambda x:      x[1])[0]
        wall_mid = (wall_bid + wall_ask) / 2.0

        prev_ema = memory.get("ema", wall_mid)
        ema = TM_ALPHA * wall_mid + (1.0 - TM_ALPHA) * prev_ema
        memory["ema"] = ema

        fair     = ema
        fair_px  = int(fair + 0.5)
        buy_cap  = max(0, LIMIT - position)
        sell_cap = max(0, LIMIT + position)
        sim_pos  = position
        orders: List[Order] = []

        # Phase 1: TAKE — aggressively capture all book levels mispriced vs EMA
        for ask in sorted(od.sell_orders):
            if ask >= fair or buy_cap <= 0:
                break
            qty = min(abs(od.sell_orders[ask]), buy_cap)
            orders.append(Order("TOMATOES", ask, qty))
            buy_cap -= qty
            sim_pos += qty

        for bid in sorted(od.buy_orders, reverse=True):
            if bid <= fair or sell_cap <= 0:
                break
            qty = min(od.buy_orders[bid], sell_cap)
            orders.append(Order("TOMATOES", bid, -qty))
            sell_cap -= qty
            sim_pos -= qty

        # Phase 2: CLEAR — flatten extreme inventory at zero edge
        if sim_pos > SOFT_LIMIT and sell_cap > 0:
            qty = min(sim_pos - SOFT_LIMIT, sell_cap, CLEAR_QTY)
            orders.append(Order("TOMATOES", fair_px, -qty))
            sell_cap -= qty
            sim_pos -= qty
        elif sim_pos < -SOFT_LIMIT and buy_cap > 0:
            qty = min(-sim_pos - SOFT_LIMIT, buy_cap, CLEAR_QTY)
            orders.append(Order("TOMATOES", fair_px, qty))
            buy_cap -= qty
            sim_pos += qty

        # Phase 3: MAKE — passive quotes at EMA ± half_spread with inventory skew
        skew   = int(sim_pos * TM_SKEW_FACTOR)
        bid_px = fair_px - TM_HALF_SPREAD - skew
        ask_px = fair_px + TM_HALF_SPREAD - skew

        if buy_cap > 0:
            orders.append(Order("TOMATOES", bid_px, buy_cap))
        if sell_cap > 0:
            orders.append(Order("TOMATOES", ask_px, -sell_cap))

        return clamp_orders(orders, position, LIMIT), memory
