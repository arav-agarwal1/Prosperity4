import json
from datamodel import OrderDepth, TradingState, Order

# ── EMERALDS ──────────────────────────────────────────────────────────────────
EMERALDS_FAIR  = 10_000   # price never deviates more than ±4 from this
EMERALDS_LIMIT = 50       # position limit
EMERALDS_PASSIVE_SPREAD = 3    # passive quote distance from fair value

# ── TOMATOES ──────────────────────────────────────────────────────────────────
TOMATOES_LIMIT         = 50
TOMATOES_PERIOD        = 20                          # fast EMA — reacts within ~20 iterations
TOMATOES_ALPHA         = 2 / (TOMATOES_PERIOD + 1)  # = 0.0952...
TOMATOES_INV_SKEW      = 0.1   # skewed_fair = ema - position * skew
                                # long 20 → fair drops 4 ticks (eager to sell)
                                # short 20 → fair rises 4 ticks (eager to buy)
TOMATOES_PASSIVE_SPREAD = 3    # passive quotes sit this many ticks from skewed_fair


def clamp_orders(orders, position, limit):
    """Ensure total buy/sell volume doesn't exceed position limits.
    If it does, proportionally reduce order sizes."""
    buy_orders = [o for o in orders if o.quantity > 0]
    sell_orders = [o for o in orders if o.quantity < 0]

    max_buy = limit - position
    max_sell = limit + position

    total_buy = sum(o.quantity for o in buy_orders)
    total_sell = sum(-o.quantity for o in sell_orders)

    # If total buy volume exceeds limit, scale down proportionally
    if total_buy > max_buy:
        if total_buy > 0:
            scale = max_buy / total_buy
            for o in buy_orders:
                o.quantity = max(1, int(o.quantity * scale))

    # If total sell volume exceeds limit, scale down proportionally
    if total_sell > max_sell:
        if total_sell > 0:
            scale = max_sell / total_sell
            for o in sell_orders:
                o.quantity = min(-1, int(o.quantity * scale))

    # Final check - remove any orders that would still violate
    final_orders = []
    running_buy = 0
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

    def run(self, state: TradingState):
        # All state is stored in traderData — the Lambda is stateless between calls.
        memory = json.loads(state.traderData) if state.traderData else {}

        result: dict[str, list[Order]] = {}

        if "EMERALDS" in state.order_depths:
            em_pos = state.position.get("EMERALDS", 0)
            orders = self._trade_emeralds(state.order_depths["EMERALDS"], em_pos)
            result["EMERALDS"] = clamp_orders(orders, em_pos, EMERALDS_LIMIT)

        if "TOMATOES" in state.order_depths:
            tm_pos = state.position.get("TOMATOES", 0)
            orders, memory = self._trade_tomatoes(
                state.order_depths["TOMATOES"], tm_pos, memory,
                state.market_trades.get("TOMATOES", []),
            )
            result["TOMATOES"] = clamp_orders(orders, tm_pos, TOMATOES_LIMIT)

        return result, 0, json.dumps(memory)

    # ── EMERALDS: aggressive market making around fair value 10000 ────────────

    def _trade_emeralds(self, od: OrderDepth, position: int) -> list[Order]:
        orders: list[Order] = []

        # How many units we can still buy / sell before hitting the ±50 limit.
        # We deduct from these counters as we add each order.
        buy_capacity  = max(0, EMERALDS_LIMIT - position)
        sell_capacity = max(0, EMERALDS_LIMIT + position)

        # STEP 1A — buy everything offered below fair value.
        # Any ask at 9999 or below is mispriced; take it all.
        for ask_price in sorted(od.sell_orders):        # cheapest first
            if ask_price > 9999 or buy_capacity <= 0:
                break
            qty = min(abs(od.sell_orders[ask_price]), buy_capacity)
            orders.append(Order("EMERALDS", ask_price, qty))
            buy_capacity -= qty

        # STEP 1B — sell everything bid above fair value.
        # Any bid at 10001 or above is mispriced; hit it all.
        for bid_price in sorted(od.buy_orders, reverse=True):   # highest first
            if bid_price < 10001 or sell_capacity <= 0:
                break
            qty = min(od.buy_orders[bid_price], sell_capacity)
            orders.append(Order("EMERALDS", bid_price, -qty))
            sell_capacity -= qty

        # STEP 2 — resting quotes with remaining capacity.
        # Bids at 9998 and asks at 10002 sit inside the ~16-tick spread.
        # Exchange bots cross to fill them, earning us 2 ticks each side.
        if buy_capacity > 0:
            orders.append(Order("EMERALDS", EMERALDS_FAIR - EMERALDS_PASSIVE_SPREAD,  buy_capacity))
        if sell_capacity > 0:
            orders.append(Order("EMERALDS", EMERALDS_FAIR + EMERALDS_PASSIVE_SPREAD, -sell_capacity))

        return orders

    # ── TOMATOES: fast EMA + inventory skew ──────────────────────────────────

    def _trade_tomatoes(
        self, od: OrderDepth, position: int, memory: dict,
        market_trades: list = [],
    ) -> tuple[list[Order], dict]:

        # Need at least one bid and one ask to compute a mid price.
        if not od.buy_orders or not od.sell_orders:
            return [], memory

        best_bid = max(od.buy_orders)
        best_ask = min(od.sell_orders)

        # SIGNAL 1 — Volume-Weighted Mid Price (VWMP).
        # Weights best_bid/ask by the opposing side's volume:
        #   more ask volume → market absorbing buys → price pressure upward
        #   more bid volume → market absorbing sells → price pressure downward
        bid_vol = sum(od.buy_orders.values())
        ask_vol = sum(abs(v) for v in od.sell_orders.values())
        total_vol = bid_vol + ask_vol
        if total_vol > 0:
            mid_price = (best_bid * ask_vol + best_ask * bid_vol) / total_vol
        else:
            mid_price = (best_bid + best_ask) / 2

        # STEP 1 — update EMA.
        # On the very first iteration traderData is empty, so memory has no
        # "ema_tomatoes" key.  We seed the EMA with the current mid price.
        prev_ema = memory.get("ema_tomatoes", mid_price)
        ema = TOMATOES_ALPHA * mid_price + (1 - TOMATOES_ALPHA) * prev_ema
        memory["ema_tomatoes"] = ema   # save for next iteration

        # STEP 2 — compute skewed fair value.
        # We shift the fair value in the direction that reduces our inventory:
        #   long  (+pos) → shift down → we become more eager to sell
        #   short (-pos) → shift up   → we become more eager to buy
        # This prevents getting stuck in a large losing position.

        # SIGNAL 3 — Trade Flow momentum.
        # Net signed volume from market_trades this tick:
        #   buyer present  → buy-initiated trade → bullish  (+qty)
        #   seller present → sell-initiated trade → bearish (-qty)
        # Exponentially smoothed to reduce noise; scaled by 0.5 to
        # shift skewed_fair slightly toward momentum direction.
        net_flow = sum(
            t.quantity if t.buyer else -t.quantity
            for t in market_trades
        )
        prev_flow = memory.get("trade_flow", 0.0)
        smooth_flow = 0.3 * net_flow + 0.7 * prev_flow
        memory["trade_flow"] = smooth_flow

        skewed_fair = round(ema - position * TOMATOES_INV_SKEW + smooth_flow * 0.5)

        # How many units we can still buy / sell (same pattern as EMERALDS).
        buy_capacity  = max(0, TOMATOES_LIMIT - position)
        sell_capacity = max(0, TOMATOES_LIMIT + position)

        orders: list[Order] = []

        # STEP 3A — aggressively buy asks priced below skewed_fair.
        for ask_price in sorted(od.sell_orders):        # cheapest ask first
            if ask_price >= skewed_fair or buy_capacity <= 0:
                break
            qty = min(abs(od.sell_orders[ask_price]), buy_capacity)
            orders.append(Order("TOMATOES", ask_price, qty))
            buy_capacity -= qty

        # STEP 3B — aggressively sell bids priced above skewed_fair.
        for bid_price in sorted(od.buy_orders, reverse=True):   # highest bid first
            if bid_price <= skewed_fair or sell_capacity <= 0:
                break
            qty = min(od.buy_orders[bid_price], sell_capacity)
            orders.append(Order("TOMATOES", bid_price, -qty))
            sell_capacity -= qty

        # STEP 4 — passive orders with remaining capacity.
        # Quote 2 ticks around skewed_fair.  Because skewed_fair is already
        # shifted by inventory, these quotes automatically lean toward
        # reducing our position even when the market is quiet.
        if buy_capacity > 0:
            orders.append(Order("TOMATOES",
                                skewed_fair - TOMATOES_PASSIVE_SPREAD,
                                buy_capacity))
        if sell_capacity > 0:
            orders.append(Order("TOMATOES",
                                skewed_fair + TOMATOES_PASSIVE_SPREAD,
                                -sell_capacity))

        return orders, memory
