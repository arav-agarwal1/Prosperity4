import json
from datamodel import OrderDepth, TradingState, Order

# ── EMERALDS ──────────────────────────────────────────────────────────────────
EMERALDS_FAIR           = 10_000   # stable fair value
EMERALDS_LIMIT          = 50
EMERALDS_PASSIVE_SPREAD = 2        # resting quotes this many ticks from fair value

# ── TOMATOES ──────────────────────────────────────────────────────────────────
TOMATOES_LIMIT          = 50
TOMATOES_PERIOD         = 100      # slow EMA acts as long-run fair value
TOMATOES_ALPHA          = 2 / (TOMATOES_PERIOD + 1)   # ≈ 0.020
TOMATOES_AGGR_TICKS     = 1        # minimum distance from EMA to trade aggressively
TOMATOES_PASSIVE_SPREAD = 1        # resting quotes this many ticks from EMA
MOMENTUM_WINDOW         = 5        # ticks of price history for momentum signal
MOMENTUM_WEIGHT         = 2.0      # threshold shift per 1-tick/iter momentum
POSITION_SENSITIVITY    = 0.05     # threshold shift per unit of open position
INVENTORY_SKEW_MAX      = 0.0      # max quote skew at full position (0 = disabled)


class Trader:

    def bid(self) -> int:
        # Required by Round 2; ignored in tutorial round.
        return 15

    def run(self, state: TradingState):
        # All persistent state lives in traderData (Lambda is stateless).
        memory = json.loads(state.traderData) if state.traderData else {}

        result: dict[str, list[Order]] = {}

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

    # ── EMERALDS: fixed fair-value market making ───────────────────────────────

    def _trade_emeralds(self, od: OrderDepth, position: int) -> list[Order]:
        orders: list[Order] = []

        # Capacity ensures total buy (sell) volume never breaches the limit.
        # Aggressive orders consume capacity first; passive gets the remainder.
        buy_capacity  = max(0, EMERALDS_LIMIT - position)
        sell_capacity = max(0, EMERALDS_LIMIT + position)

        # Aggressive: take any ask below fair value / hit any bid above it.
        for ask_price in sorted(od.sell_orders):
            if ask_price >= EMERALDS_FAIR or buy_capacity <= 0: break
            qty = min(abs(od.sell_orders[ask_price]), buy_capacity)
            orders.append(Order("EMERALDS", ask_price, qty))
            buy_capacity -= qty

        for bid_price in sorted(od.buy_orders, reverse=True):
            if bid_price <= EMERALDS_FAIR or sell_capacity <= 0: break
            qty = min(od.buy_orders[bid_price], sell_capacity)
            orders.append(Order("EMERALDS", bid_price, -qty))
            sell_capacity -= qty

        # Passive: resting quotes capture spread when bots cross to us.
        if buy_capacity > 0:
            orders.append(Order("EMERALDS",
                                EMERALDS_FAIR - EMERALDS_PASSIVE_SPREAD,
                                buy_capacity))
        if sell_capacity > 0:
            orders.append(Order("EMERALDS",
                                EMERALDS_FAIR + EMERALDS_PASSIVE_SPREAD,
                                -sell_capacity))
        return orders

    # ── TOMATOES: EMA mean-reversion with momentum + position skew ────────────

    def _trade_tomatoes(
        self, od: OrderDepth, position: int, memory: dict
    ) -> tuple[list[Order], dict]:

        if not od.buy_orders or not od.sell_orders:
            return [], memory

        best_bid = max(od.buy_orders)
        best_ask = min(od.sell_orders)
        bid_vol  = od.buy_orders[best_bid]
        ask_vol  = abs(od.sell_orders[best_ask])

        # Signal 1 — microprice: weight each side by the opposite side's volume.
        # Heavy ask volume → price tilts toward bid (bearish), and vice versa.
        total_vol = bid_vol + ask_vol
        mid = ((best_bid * ask_vol + best_ask * bid_vol) / total_vol
               if total_vol > 0 else (best_bid + best_ask) / 2)

        # EMA fair value (seeded with current mid on first iteration).
        ema = (TOMATOES_ALPHA * mid
               + (1 - TOMATOES_ALPHA) * memory.get("ema_tomatoes", mid))
        memory["ema_tomatoes"] = ema

        # Signal 2 — momentum: average price change over the last N mids.
        # Positive momentum shifts thresholds up (follow the trend).
        history = memory.get("tm_history", [])
        history.append(mid)
        if len(history) > MOMENTUM_WINDOW:
            history = history[-MOMENTUM_WINDOW:]
        memory["tm_history"] = history
        momentum = ((history[-1] - history[0]) / MOMENTUM_WINDOW
                    if len(history) >= MOMENTUM_WINDOW else 0.0)

        # Signal 3 — position skew: long position lowers both thresholds
        # (easier to sell, harder to buy) to encourage mean-reversion.
        mom_adj = momentum * MOMENTUM_WEIGHT
        pos_adj = position * POSITION_SENSITIVITY
        buy_threshold  = ema - TOMATOES_AGGR_TICKS + mom_adj - pos_adj
        sell_threshold = ema + TOMATOES_AGGR_TICKS + mom_adj - pos_adj

        buy_capacity  = max(0, TOMATOES_LIMIT - position)
        sell_capacity = max(0, TOMATOES_LIMIT + position)

        orders: list[Order] = []

        for ask_price in sorted(od.sell_orders):
            if ask_price >= buy_threshold or buy_capacity <= 0: break
            qty = min(abs(od.sell_orders[ask_price]), buy_capacity)
            orders.append(Order("TOMATOES", ask_price, qty))
            buy_capacity -= qty

        for bid_price in sorted(od.buy_orders, reverse=True):
            if bid_price <= sell_threshold or sell_capacity <= 0: break
            qty = min(od.buy_orders[bid_price], sell_capacity)
            orders.append(Order("TOMATOES", bid_price, -qty))
            sell_capacity -= qty

        # Signal 4 — inventory skew on passive quotes: slide both quotes
        # toward the direction that reduces open position.
        # (INVENTORY_SKEW_MAX = 0 keeps this disabled; raise to activate.)
        skew        = (position / TOMATOES_LIMIT) * INVENTORY_SKEW_MAX
        passive_mid = round(ema - skew)
        if buy_capacity > 0:
            orders.append(Order("TOMATOES",
                                passive_mid - TOMATOES_PASSIVE_SPREAD,
                                buy_capacity))
        if sell_capacity > 0:
            orders.append(Order("TOMATOES",
                                passive_mid + TOMATOES_PASSIVE_SPREAD,
                                -sell_capacity))

        return orders, memory
