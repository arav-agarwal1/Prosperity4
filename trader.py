import json
from datamodel import OrderDepth, TradingState, Order


EMERALDS_FAIR  = 10_000   # price never really leaves this value
EMERALDS_LIMIT = 50       # max position in either direction
PASSIVE_SPREAD = 2        # we post resting orders this many ticks from fair value


class Trader:

    def bid(self) -> int:
        # Required by Round 2 — ignored in the tutorial round.
        return 15

    def run(self, state: TradingState):
        # ── 1. Restore persisted state ────────────────────────────────────────
        memory = json.loads(state.traderData) if state.traderData else {}

        # ── 2. Trade each product ─────────────────────────────────────────────
        result: dict[str, list[Order]] = {}

        if "EMERALDS" in state.order_depths:
            result["EMERALDS"] = self._trade_emeralds(
                state.order_depths["EMERALDS"],
                state.position.get("EMERALDS", 0),
            )

        # ── 3. Persist state for next tick ────────────────────────────────────
        memory["last_timestamp"] = state.timestamp
        traderData = json.dumps(memory)

        return result, 0, traderData

    # ── EMERALDS strategy ─────────────────────────────────────────────────────

    def _trade_emeralds(self, od: OrderDepth, position: int) -> list[Order]:
        orders: list[Order] = []

        # How much room do we have to buy / sell before hitting the position limit?
        # buy_capacity  = how many more units we can buy  (goes to 0 at +50)
        # sell_capacity = how many more units we can sell (goes to 0 at -50)
        buy_capacity  = EMERALDS_LIMIT - position
        sell_capacity = EMERALDS_LIMIT + position   # position is negative when short

        # ── Aggressive buys: take every ask BELOW fair value ──────────────────
        # sell_orders uses negative quantities by exchange convention,
        # so abs() gives the actual volume available at each level.
        for ask_price in sorted(od.sell_orders):          # cheapest ask first
            if ask_price >= EMERALDS_FAIR:
                break                                     # nothing cheap left
            if buy_capacity <= 0:
                break                                     # position limit reached

            available = abs(od.sell_orders[ask_price])
            qty = min(available, buy_capacity)            # never exceed capacity
            orders.append(Order("EMERALDS", ask_price, qty))
            buy_capacity -= qty

        # ── Aggressive sells: hit every bid ABOVE fair value ──────────────────
        for bid_price in sorted(od.buy_orders, reverse=True):  # highest bid first
            if bid_price <= EMERALDS_FAIR:
                break                                     # nothing overpriced
            if sell_capacity <= 0:
                break

            available = od.buy_orders[bid_price]
            qty = min(available, sell_capacity)
            orders.append(Order("EMERALDS", bid_price, -qty))  # negative = sell
            sell_capacity -= qty

        # ── Passive orders: post resting bids/asks around fair value ──────────
        # These sit in the book and get filled whenever a bot crosses our price.
        # We only post them if we still have capacity left after aggressive fills.
        passive_bid = EMERALDS_FAIR - PASSIVE_SPREAD   # e.g. 9,998
        passive_ask = EMERALDS_FAIR + PASSIVE_SPREAD   # e.g. 10,002

        if buy_capacity > 0:
            orders.append(Order("EMERALDS", passive_bid, buy_capacity))

        if sell_capacity > 0:
            orders.append(Order("EMERALDS", passive_ask, -sell_capacity))

        return orders
