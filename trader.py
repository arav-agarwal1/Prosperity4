import json
from typing import Dict, List, Tuple
from datamodel import OrderDepth, TradingState, Order

# ── Shared constants ──────────────────────────────────────────────────────────
LIMIT      = 50
SOFT_LIMIT = 25    # start clearing inventory above |position| = 25
CLEAR_QTY  = 20    # clear up to 20 units per tick

# ── EMERALDS ──────────────────────────────────────────────────────────────────
EM_FAIR = 10_000.0
EM_SKEW = 1.0      # inventory skew factor

# ── TOMATOES ──────────────────────────────────────────────────────────────────
TM_SKEW = 0.5      # inventory skew factor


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

    # ── EMERALDS: Take → Clear at fair±1 → Make two levels ───────────────────

    def _trade_emeralds(self, od: OrderDepth, position: int) -> List[Order]:
        if not od.buy_orders or not od.sell_orders:
            return []

        orig_position = position
        fair    = EM_FAIR
        fair_px = int(fair)
        buy_cap  = max(0, LIMIT - position)
        sell_cap = max(0, LIMIT + position)
        orders: List[Order] = []

        # Phase 1: TAKE — grab every mispriced level
        for ask_price in sorted(od.sell_orders.keys()):
            if ask_price >= fair or buy_cap <= 0:
                break
            vol = min(abs(od.sell_orders[ask_price]), buy_cap)
            if vol > 0:
                orders.append(Order("EMERALDS", ask_price, vol))
                buy_cap  -= vol
                position += vol

        for bid_price in sorted(od.buy_orders.keys(), reverse=True):
            if bid_price <= fair or sell_cap <= 0:
                break
            vol = min(od.buy_orders[bid_price], sell_cap)
            if vol > 0:
                orders.append(Order("EMERALDS", bid_price, -vol))
                sell_cap -= vol
                position -= vol

        # Phase 2: CLEAR — flatten extreme inventory at fair±1 (1 tick of edge)
        if position > SOFT_LIMIT and sell_cap > 0:
            qty = min(position - SOFT_LIMIT, sell_cap, CLEAR_QTY)
            orders.append(Order("EMERALDS", fair_px + 1, -qty))
            sell_cap -= qty
            position -= qty
        elif position < -SOFT_LIMIT and buy_cap > 0:
            qty = min(-position - SOFT_LIMIT, buy_cap, CLEAR_QTY)
            orders.append(Order("EMERALDS", fair_px - 1, qty))
            buy_cap  -= qty
            position += qty

        # Phase 3: MAKE — two levels per side with inventory skew
        skew     = int(position * EM_SKEW)
        best_bid = max(od.buy_orders.keys())
        best_ask = min(od.sell_orders.keys())

        penny_bid = min(best_bid + 1, fair_px - 1) - skew
        penny_ask = max(best_ask - 1, fair_px + 1) - skew
        wide_bid  = fair_px - 4 - skew
        wide_ask  = fair_px + 4 - skew

        if buy_cap > 0:
            penny_qty = max(1, int(buy_cap * 0.6))
            wide_qty  = buy_cap - penny_qty
            if penny_qty > 0 and penny_bid < fair_px:
                orders.append(Order("EMERALDS", penny_bid, penny_qty))
            if wide_qty > 0 and wide_bid < fair_px:
                orders.append(Order("EMERALDS", wide_bid, wide_qty))

        if sell_cap > 0:
            penny_qty = max(1, int(sell_cap * 0.6))
            wide_qty  = sell_cap - penny_qty
            if penny_qty > 0 and penny_ask > fair_px:
                orders.append(Order("EMERALDS", penny_ask, -penny_qty))
            if wide_qty > 0 and wide_ask > fair_px:
                orders.append(Order("EMERALDS", wide_ask, -wide_qty))

        return clamp_orders(orders, orig_position, LIMIT)

    # ── TOMATOES: Take → Clear at fair±1 → Make two levels (raw wall mid) ────

    def _trade_tomatoes(
        self, od: OrderDepth, position: int, memory: dict
    ) -> Tuple[List[Order], dict]:
        if not od.buy_orders or not od.sell_orders:
            return [], memory

        orig_position = position

        # Wall Mid: highest-volume bid and ask levels (raw, no EMA)
        wall_bid = max(od.buy_orders.items(),  key=lambda x: x[1])[0]
        wall_ask = min(od.sell_orders.items(), key=lambda x: x[1])[0]
        fair    = (wall_bid + wall_ask) / 2.0
        fair_px = int(round(fair))

        buy_cap  = max(0, LIMIT - position)
        sell_cap = max(0, LIMIT + position)
        orders: List[Order] = []

        # Phase 1: TAKE — grab every mispriced level
        for ask_price in sorted(od.sell_orders.keys()):
            if ask_price >= fair or buy_cap <= 0:
                break
            vol = min(abs(od.sell_orders[ask_price]), buy_cap)
            if vol > 0:
                orders.append(Order("TOMATOES", ask_price, vol))
                buy_cap  -= vol
                position += vol

        for bid_price in sorted(od.buy_orders.keys(), reverse=True):
            if bid_price <= fair or sell_cap <= 0:
                break
            vol = min(od.buy_orders[bid_price], sell_cap)
            if vol > 0:
                orders.append(Order("TOMATOES", bid_price, -vol))
                sell_cap -= vol
                position -= vol

        # Phase 2: CLEAR — flatten extreme inventory at fair±1
        if position > SOFT_LIMIT and sell_cap > 0:
            qty = min(position - SOFT_LIMIT, sell_cap, CLEAR_QTY)
            orders.append(Order("TOMATOES", fair_px + 1, -qty))
            sell_cap -= qty
            position -= qty
        elif position < -SOFT_LIMIT and buy_cap > 0:
            qty = min(-position - SOFT_LIMIT, buy_cap, CLEAR_QTY)
            orders.append(Order("TOMATOES", fair_px - 1, qty))
            buy_cap  -= qty
            position += qty

        # Phase 3: MAKE — two levels per side with inventory skew
        skew     = int(position * TM_SKEW)
        best_bid = max(od.buy_orders.keys())
        best_ask = min(od.sell_orders.keys())

        penny_bid = min(best_bid + 1, fair_px - 1) - skew
        penny_ask = max(best_ask - 1, fair_px + 1) - skew
        wide_bid  = fair_px - 3 - skew
        wide_ask  = fair_px + 3 - skew

        if buy_cap > 0:
            penny_qty = max(1, int(buy_cap * 0.6))
            wide_qty  = buy_cap - penny_qty
            if penny_qty > 0 and penny_bid < fair_px:
                orders.append(Order("TOMATOES", penny_bid, penny_qty))
            if wide_qty > 0 and wide_bid < fair_px:
                orders.append(Order("TOMATOES", wide_bid, wide_qty))

        if sell_cap > 0:
            penny_qty = max(1, int(sell_cap * 0.6))
            wide_qty  = sell_cap - penny_qty
            if penny_qty > 0 and penny_ask > fair_px:
                orders.append(Order("TOMATOES", penny_ask, -penny_qty))
            if wide_qty > 0 and wide_ask > fair_px:
                orders.append(Order("TOMATOES", wide_ask, -wide_qty))

        return clamp_orders(orders, orig_position, LIMIT), memory
