import json
from datamodel import OrderDepth, TradingState, Order


# ── EMERALDS constants ────────────────────────────────────────────────────────
EMERALDS_FAIR  = 10_000   # price never really leaves this value
EMERALDS_LIMIT = 50       # max position in either direction
EMERALDS_PASSIVE_SPREAD = 2  # we post resting orders this many ticks from fair value

# ── TOMATOES constants ────────────────────────────────────────────────────────
TOMATOES_LIMIT  = 50      # max position in either direction
TOMATOES_PERIOD = 100     # EMA look-back period — slow EMA acts as long-run fair value
TOMATOES_ALPHA  = 2 / (TOMATOES_PERIOD + 1)   # EMA smoothing factor (~0.020)
TOMATOES_PASSIVE_SPREAD = 1  # passive orders sit this many ticks from the EMA
# Aggressive threshold: only take an ask if ask < EMA - AGGR_TICKS (and vice versa).
# A value of 1 filters out fills right at the midpoint where edge is smallest.
TOMATOES_AGGR_TICKS = 1


class Trader:

    def bid(self) -> int:
        # Required by Round 2 — ignored in the tutorial round.
        return 15

    def run(self, state: TradingState):
        # ── 1. Restore persisted state ────────────────────────────────────────
        # traderData is echoed back to us by the exchange each iteration.
        # We store a JSON dict so we can persist values like the TOMATOES EMA.
        memory = json.loads(state.traderData) if state.traderData else {}

        # ── 2. Trade each product ─────────────────────────────────────────────
        result: dict[str, list[Order]] = {}

        if "EMERALDS" in state.order_depths:
            result["EMERALDS"] = self._trade_emeralds(
                state.order_depths["EMERALDS"],
                state.position.get("EMERALDS", 0),
            )

        if "TOMATOES" in state.order_depths:
            orders, memory = self._trade_tomatoes(
                state.order_depths["TOMATOES"],
                state.position.get("TOMATOES", 0),
                memory,
            )
            result["TOMATOES"] = orders

        # ── 3. Persist state for next tick ────────────────────────────────────
        memory["last_timestamp"] = state.timestamp
        traderData = json.dumps(memory)

        return result, 0, traderData

    # ── EMERALDS strategy ─────────────────────────────────────────────────────

    def _trade_emeralds(self, od: OrderDepth, position: int) -> list[Order]:
        orders: list[Order] = []

        # Capacity = how many units we can still buy (or sell) before hitting ±LIMIT.
        # Invariant: sum(buy qtys) <= buy_capacity  → position + total_buy  <= +LIMIT
        #            sum(sell qtys) <= sell_capacity → position - total_sell >= -LIMIT
        # Both capacities share a single counter that aggressive orders deduct from
        # first; the passive order then uses whatever is left.  This guarantees the
        # exchange pre-check never rejects either side.
        # max(0, ...) is a defensive clamp in case position somehow exceeds the limit.
        buy_capacity  = max(0, EMERALDS_LIMIT - position)
        sell_capacity = max(0, EMERALDS_LIMIT + position)

        # Aggressive buys: take every ask BELOW fair value
        for ask_price in sorted(od.sell_orders):        # cheapest first
            if ask_price >= EMERALDS_FAIR or buy_capacity <= 0:
                break
            qty = min(abs(od.sell_orders[ask_price]), buy_capacity)
            orders.append(Order("EMERALDS", ask_price, qty))
            buy_capacity -= qty

        # Aggressive sells: hit every bid ABOVE fair value
        for bid_price in sorted(od.buy_orders, reverse=True):   # highest first
            if bid_price <= EMERALDS_FAIR or sell_capacity <= 0:
                break
            qty = min(od.buy_orders[bid_price], sell_capacity)
            orders.append(Order("EMERALDS", bid_price, -qty))
            sell_capacity -= qty

        # Passive orders: resting bids/asks around fair value
        if buy_capacity > 0:
            orders.append(Order("EMERALDS",
                                EMERALDS_FAIR - EMERALDS_PASSIVE_SPREAD,
                                buy_capacity))
        if sell_capacity > 0:
            orders.append(Order("EMERALDS",
                                EMERALDS_FAIR + EMERALDS_PASSIVE_SPREAD,
                                -sell_capacity))

        return orders

    # ── TOMATOES strategy ─────────────────────────────────────────────────────

    def _trade_tomatoes(
        self,
        od: OrderDepth,
        position: int,
        memory: dict,
    ) -> tuple[list[Order], dict]:

        orders: list[Order] = []

        # ── Compute mid_price from the order book ──────────────────────────
        # We need at least one bid and one ask to form a mid price.
        if not od.buy_orders or not od.sell_orders:
            return orders, memory

        best_bid = max(od.buy_orders)
        best_ask = min(od.sell_orders)
        mid_price = (best_bid + best_ask) / 2

        # ── Update the EMA ─────────────────────────────────────────────────
        # On the very first iteration there is no previous EMA, so we
        # seed it with the current mid price (a common initialisation choice).
        prev_ema = memory.get("ema_tomatoes", mid_price)
        ema = TOMATOES_ALPHA * mid_price + (1 - TOMATOES_ALPHA) * prev_ema
        memory["ema_tomatoes"] = ema   # save for next iteration

        # ── Debug output ───────────────────────────────────────────────────
        print(
            f"  TOMATOES | mid={mid_price:.1f}  ema={ema:.2f}  "
            f"pos={position}  bid={best_bid}  ask={best_ask}"
        )

        # ── Position capacity ──────────────────────────────────────────────
        # Same invariant as EMERALDS: aggressive orders draw down first,
        # passive order gets the remainder.  Total buy (or sell) across ALL
        # orders in this tick is guaranteed <= capacity by construction.
        buy_capacity  = max(0, TOMATOES_LIMIT - position)
        sell_capacity = max(0, TOMATOES_LIMIT + position)

        # ── Aggressive buys: take every ask sufficiently below the EMA ───────
        # Require ask < EMA - AGGR_TICKS to filter out fills at the midpoint
        # where the edge is smallest.
        buy_threshold = ema - TOMATOES_AGGR_TICKS
        for ask_price in sorted(od.sell_orders):        # cheapest ask first
            if ask_price >= buy_threshold or buy_capacity <= 0:
                break
            qty = min(abs(od.sell_orders[ask_price]), buy_capacity)
            orders.append(Order("TOMATOES", ask_price, qty))
            buy_capacity -= qty
            print(f"    -> aggressive BUY  {qty} @ {ask_price}  (ema={ema:.2f})")

        # ── Aggressive sells: hit every bid sufficiently above the EMA ─────
        sell_threshold = ema + TOMATOES_AGGR_TICKS
        for bid_price in sorted(od.buy_orders, reverse=True):   # highest bid first
            if bid_price <= sell_threshold or sell_capacity <= 0:
                break
            qty = min(od.buy_orders[bid_price], sell_capacity)
            orders.append(Order("TOMATOES", bid_price, -qty))
            sell_capacity -= qty
            print(f"    -> aggressive SELL {qty} @ {bid_price}  (ema={ema:.2f})")

        # ── Passive orders: resting quotes around the EMA ──────────────────
        # We round to the nearest integer because prices must be ints.
        passive_bid = round(ema) - TOMATOES_PASSIVE_SPREAD
        passive_ask = round(ema) + TOMATOES_PASSIVE_SPREAD

        if buy_capacity > 0:
            orders.append(Order("TOMATOES", passive_bid, buy_capacity))
            print(f"    -> passive  BID  {buy_capacity} @ {passive_bid}")

        if sell_capacity > 0:
            orders.append(Order("TOMATOES", passive_ask, -sell_capacity))
            print(f"    -> passive  ASK  {sell_capacity} @ {passive_ask}")

        return orders, memory
