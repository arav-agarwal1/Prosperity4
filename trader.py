import json
from datamodel import OrderDepth, TradingState, Order


# ── EMERALDS constants ────────────────────────────────────────────────────────
EMERALDS_FAIR           = 10_000
EMERALDS_LIMIT          = 50
EMERALDS_PASSIVE_SPREAD = 2

# ── TOMATOES constants ────────────────────────────────────────────────────────
TOMATOES_LIMIT          = 50
TOMATOES_PERIOD         = 100     # slow EMA → long-run fair value
TOMATOES_ALPHA          = 2 / (TOMATOES_PERIOD + 1)   # ≈ 0.020
TOMATOES_AGGR_TICKS     = 1       # only fill if price is at least this far from EMA
TOMATOES_PASSIVE_SPREAD = 1       # passive quotes this many ticks from fair value

# Signal 2: Momentum
# We track the last MOMENTUM_WINDOW mid prices and compute the average
# price change per tick.  A positive momentum shifts both buy and sell
# thresholds upward (follow the trend: more willing to buy, less to sell).
MOMENTUM_WINDOW = 5
MOMENTUM_WEIGHT = 2.0   # ticks of threshold shift per 1-tick/iter momentum

# Signal 3: Position-aware thresholds
# The further we are from flat, the more we shade thresholds to mean-revert.
# Example: long 30, sens=0.05 → thresholds shift down by 30*0.05 = 1.5 ticks,
# making sell triggers easier and buy triggers harder.
POSITION_SENSITIVITY = 0.05   # threshold shift per unit of position

# Signal 4: Inventory skew on passive quotes
# When long, slide passive quotes downward to attract sellers.
# Set to 0 — had no effect on this dataset (passive orders are resting and
# rarely fill in backtesting); keep the knob for live tuning.
INVENTORY_SKEW_MAX = 0.0   # max ticks of quote skew at full position


class Trader:

    def bid(self) -> int:
        # Required by Round 2 — ignored in the tutorial round.
        return 15

    def run(self, state: TradingState):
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

        memory["last_timestamp"] = state.timestamp
        return result, 0, json.dumps(memory)

    # ── EMERALDS ──────────────────────────────────────────────────────────────

    def _trade_emeralds(self, od: OrderDepth, position: int) -> list[Order]:
        orders: list[Order] = []

        # Capacity invariant: sum(buy qtys) <= buy_capacity so that
        # position + total_buy <= LIMIT (and symmetric for sells).
        buy_capacity  = max(0, EMERALDS_LIMIT - position)
        sell_capacity = max(0, EMERALDS_LIMIT + position)

        # Aggressive: take anything mispriced vs fixed fair value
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

        # Passive: rest at fair ± spread; filled by bots on the live exchange
        if buy_capacity  > 0:
            orders.append(Order("EMERALDS",
                                EMERALDS_FAIR - EMERALDS_PASSIVE_SPREAD,
                                buy_capacity))
        if sell_capacity > 0:
            orders.append(Order("EMERALDS",
                                EMERALDS_FAIR + EMERALDS_PASSIVE_SPREAD,
                                -sell_capacity))
        return orders

    # ── TOMATOES ──────────────────────────────────────────────────────────────

    def _trade_tomatoes(
        self, od: OrderDepth, position: int, memory: dict
    ) -> tuple[list[Order], dict]:

        if not od.buy_orders or not od.sell_orders:
            return [], memory

        best_bid = max(od.buy_orders)
        best_ask = min(od.sell_orders)
        bid_vol  = od.buy_orders[best_bid]
        ask_vol  = abs(od.sell_orders[best_ask])

        # ── Signal 1: VWAP microprice ──────────────────────────────────────
        # Weight each side by the opposite side's volume.
        # More ask volume (more sellers) → price tilts toward bid (bearish).
        # More bid volume (more buyers)  → price tilts toward ask (bullish).
        total_vol = bid_vol + ask_vol
        if total_vol > 0:
            mid = (best_bid * ask_vol + best_ask * bid_vol) / total_vol
        else:
            mid = (best_bid + best_ask) / 2

        # ── EMA fair value ─────────────────────────────────────────────────
        prev_ema = memory.get("ema_tomatoes", mid)
        ema      = TOMATOES_ALPHA * mid + (1 - TOMATOES_ALPHA) * prev_ema
        memory["ema_tomatoes"] = ema

        # ── Signal 2: Momentum ─────────────────────────────────────────────
        # Append mid to a rolling window; compute avg change per iteration.
        history = memory.get("tm_history", [])
        history.append(mid)
        if len(history) > MOMENTUM_WINDOW:
            history = history[-MOMENTUM_WINDOW:]
        memory["tm_history"] = history

        if len(history) >= MOMENTUM_WINDOW:
            momentum = (history[-1] - history[0]) / MOMENTUM_WINDOW
        else:
            momentum = 0.0  # not enough data yet

        # ── Signal 3: Position-aware thresholds ───────────────────────────
        # If we're long, lower both thresholds: easier to sell, harder to buy.
        # If we're short, raise both: easier to buy, harder to sell.
        pos_adjustment = position * POSITION_SENSITIVITY
        mom_adjustment = momentum * MOMENTUM_WEIGHT

        # Threshold to BUY aggressively: buy if ask < buy_threshold
        # Threshold to SELL aggressively: sell if bid > sell_threshold
        buy_threshold  = ema - TOMATOES_AGGR_TICKS + mom_adjustment - pos_adjustment
        sell_threshold = ema + TOMATOES_AGGR_TICKS + mom_adjustment - pos_adjustment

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

        # ── Signal 4: Inventory skew on passive quotes ─────────────────────
        # Slide both passive quotes toward the side that reduces our position.
        # Positive position → shift quotes down (encourage sales).
        # INVENTORY_SKEW_MAX = 0 disables this; increase to activate.
        skew        = (position / TOMATOES_LIMIT) * INVENTORY_SKEW_MAX
        passive_mid = round(ema - skew)
        passive_bid = passive_mid - TOMATOES_PASSIVE_SPREAD
        passive_ask = passive_mid + TOMATOES_PASSIVE_SPREAD

        if buy_capacity  > 0:
            orders.append(Order("TOMATOES", passive_bid,  buy_capacity))
        if sell_capacity > 0:
            orders.append(Order("TOMATOES", passive_ask, -sell_capacity))

        return orders, memory
