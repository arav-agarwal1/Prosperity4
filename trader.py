import json
from typing import Dict, List, Tuple
from datamodel import OrderDepth, TradingState, Order

# ── EMERALDS ──────────────────────────────────────────────────────────────────
EMERALDS_FAIR           = 10_000   # price never deviates more than ±4 from this
EMERALDS_LIMIT          = 50       # position limit
EMERALDS_PASSIVE_SPREAD = 3        # passive quote distance from fair value

# ── TOMATOES ──────────────────────────────────────────────────────────────────
TOMATOES_LIMIT          = 50
TOMATOES_PERIOD         = 20                           # EMA reacts within ~20 iterations
TOMATOES_ALPHA          = 2 / (TOMATOES_PERIOD + 1)   # = 0.0952...
TOMATOES_INV_SKEW       = 0.1    # skewed_fair = ema - position * skew
TOMATOES_PASSIVE_SPREAD = 3      # passive quotes sit this many ticks from skewed_fair


def clamp_orders(orders: List[Order], position: int, limit: int) -> List[Order]:
    """Guarantee total buy/sell volume never exceeds remaining position capacity.

    Two-pass approach:
      Pass 1 — proportionally scale down whichever side is over-budget.
      Pass 2 — sequential hard-cap to absorb any rounding residual.
    """
    buy_orders  = [o for o in orders if o.quantity > 0]
    sell_orders = [o for o in orders if o.quantity < 0]

    max_buy  = max(0, limit - position)
    max_sell = max(0, limit + position)

    total_buy  = sum(o.quantity       for o in buy_orders)
    total_sell = sum(-o.quantity      for o in sell_orders)

    if total_buy > max_buy and total_buy > 0:
        scale = max_buy / total_buy
        for o in buy_orders:
            o.quantity = max(1, int(o.quantity * scale))

    if total_sell > max_sell and total_sell > 0:
        scale = max_sell / total_sell
        for o in sell_orders:
            o.quantity = min(-1, int(o.quantity * scale))

    final_orders: List[Order] = []
    running_buy  = 0
    running_sell = 0
    for o in orders:
        if o.quantity > 0:
            if running_buy + o.quantity <= max_buy:
                final_orders.append(o)
                running_buy += o.quantity
        elif o.quantity < 0:
            if running_sell + (-o.quantity) <= max_sell:
                final_orders.append(o)
                running_sell += (-o.quantity)

    return final_orders


class Trader:

    def bid(self) -> int:
        # Required by Round 2; ignored in tutorial round.
        return 15

    def run(self, state: TradingState) -> Tuple[Dict[str, List[Order]], int, str]:
        # All persistent state lives in traderData only — no instance variables.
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
            result["TOMATOES"] = clamp_orders(orders, tm_pos, TOMATOES_LIMIT)

        return result, 0, json.dumps(memory)

    # ── EMERALDS: aggressive market making around fair value 10000 ────────────

    def _trade_emeralds(self, od: OrderDepth, position: int) -> List[Order]:
        orders: List[Order] = []

        buy_capacity  = max(0, EMERALDS_LIMIT - position)
        sell_capacity = max(0, EMERALDS_LIMIT + position)

        # Take every ask strictly below fair value (mispriced; guaranteed profit).
        for ask_price in sorted(od.sell_orders):
            if ask_price > 9999 or buy_capacity <= 0:
                break
            qty = min(abs(od.sell_orders[ask_price]), buy_capacity)
            orders.append(Order("EMERALDS", ask_price, qty))
            buy_capacity -= qty

        # Take every bid strictly above fair value.
        for bid_price in sorted(od.buy_orders, reverse=True):
            if bid_price < 10001 or sell_capacity <= 0:
                break
            qty = min(od.buy_orders[bid_price], sell_capacity)
            orders.append(Order("EMERALDS", bid_price, -qty))
            sell_capacity -= qty

        # Rest the remaining capacity at fair ± PASSIVE_SPREAD.
        # Live exchange bots cross these, earning us the spread.
        if buy_capacity > 0:
            orders.append(Order("EMERALDS", EMERALDS_FAIR - EMERALDS_PASSIVE_SPREAD, buy_capacity))
        if sell_capacity > 0:
            orders.append(Order("EMERALDS", EMERALDS_FAIR + EMERALDS_PASSIVE_SPREAD, -sell_capacity))

        return orders

    # ── TOMATOES: EMA fair value + inventory skew + microstructure signals ────

    def _trade_tomatoes(
        self,
        od: OrderDepth,
        position: int,
        memory: dict,
        market_trades: List = None,
    ) -> Tuple[List[Order], dict]:

        if market_trades is None:
            market_trades = []

        # Need both sides to compute a price.
        if not od.buy_orders or not od.sell_orders:
            return [], memory

        best_bid = max(od.buy_orders)
        best_ask = min(od.sell_orders)

        # Signal 1 — Volume-Weighted Mid Price.
        # Weights each side's best price by the opposing side's depth:
        # heavy ask-side volume → price tilted toward best_bid (selling pressure).
        bid_vol   = sum(od.buy_orders.values())
        ask_vol   = sum(abs(v) for v in od.sell_orders.values())
        total_vol = bid_vol + ask_vol
        if total_vol > 0:
            mid_price = (best_bid * ask_vol + best_ask * bid_vol) / total_vol
        else:
            mid_price = (best_bid + best_ask) / 2.0

        # EMA of mid_price; seeded with current price on first tick.
        prev_ema = memory.get("ema_tomatoes", mid_price)
        ema = TOMATOES_ALPHA * mid_price + (1.0 - TOMATOES_ALPHA) * prev_ema
        memory["ema_tomatoes"] = ema

        # Signal 3 — Trade Flow momentum.
        # Net signed volume this tick: buys are positive, sells are negative.
        # Exponentially smoothed; shifts skewed_fair slightly toward momentum.
        net_flow   = sum(t.quantity if t.buyer else -t.quantity for t in market_trades)
        prev_flow  = memory.get("trade_flow", 0.0)
        smooth_flow = 0.3 * net_flow + 0.7 * prev_flow
        memory["trade_flow"] = smooth_flow

        # Skewed fair value: inventory skew pulls fair toward flat,
        # trade-flow nudge tilts it toward recent momentum.
        skewed_fair = round(ema - position * TOMATOES_INV_SKEW + smooth_flow * 0.5)

        buy_capacity  = max(0, TOMATOES_LIMIT - position)
        sell_capacity = max(0, TOMATOES_LIMIT + position)
        orders: List[Order] = []

        # Aggressively take mispriced orders across all book levels.
        for ask_price in sorted(od.sell_orders):
            if ask_price >= skewed_fair or buy_capacity <= 0:
                break
            qty = min(abs(od.sell_orders[ask_price]), buy_capacity)
            orders.append(Order("TOMATOES", ask_price, qty))
            buy_capacity -= qty

        for bid_price in sorted(od.buy_orders, reverse=True):
            if bid_price <= skewed_fair or sell_capacity <= 0:
                break
            qty = min(od.buy_orders[bid_price], sell_capacity)
            orders.append(Order("TOMATOES", bid_price, -qty))
            sell_capacity -= qty

        # Passive quotes around skewed_fair with remaining capacity.
        if buy_capacity > 0:
            orders.append(Order("TOMATOES", skewed_fair - TOMATOES_PASSIVE_SPREAD, buy_capacity))
        if sell_capacity > 0:
            orders.append(Order("TOMATOES", skewed_fair + TOMATOES_PASSIVE_SPREAD, -sell_capacity))

        return orders, memory
