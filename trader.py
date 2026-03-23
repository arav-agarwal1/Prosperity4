import json
from datamodel import OrderDepth, TradingState, Order


class Trader:

    def bid(self) -> int:
        # Required by Round 2 — the exchange calls this to get your bid fee.
        # For the tutorial round it is ignored, but it must exist.
        return 15

    def run(self, state: TradingState):
        # ── 1. Restore any data we saved from the previous iteration ─────────
        # traderData is a plain string the exchange passes back to us each tick.
        # We use JSON so we can store structured data (dicts, lists, etc.).
        if state.traderData:
            memory = json.loads(state.traderData)
        else:
            memory = {}   # first iteration — nothing stored yet

        # ── 2. Print the current order book for every product ─────────────────
        # order_depths is a dict: { product_name: OrderDepth }
        # OrderDepth has:
        #   buy_orders  → { price: quantity }  (positive quantities)
        #   sell_orders → { price: quantity }  (negative quantities, exchange convention)
        print(f"=== timestamp {state.timestamp} ===")
        for product, od in state.order_depths.items():
            best_bid = max(od.buy_orders)  if od.buy_orders  else None
            best_ask = min(od.sell_orders) if od.sell_orders else None
            position = state.position.get(product, 0)
            print(
                f"  {product}: "
                f"best_bid={best_bid}  best_ask={best_ask}  "
                f"position={position}"
            )

        # ── 3. Build the orders dict ──────────────────────────────────────────
        # result maps each product we want to trade → list of Order objects.
        # Order(symbol, price, quantity):
        #   quantity > 0  →  buy order
        #   quantity < 0  →  sell order
        # An empty dict means "do nothing this tick".
        result: dict[str, list[Order]] = {}

        # ── 4. Save anything we want to remember for next tick ────────────────
        # Whatever we put in memory will arrive back in state.traderData next
        # iteration.  Keep it small — the exchange has a size limit.
        memory["last_timestamp"] = state.timestamp
        traderData = json.dumps(memory)

        # ── 5. Return the three required values ──────────────────────────────
        # result      — our orders (empty for now)
        # conversions — number of conversion requests (0 = none, tutorial only)
        # traderData  — string the exchange echoes back next tick
        return result, 0, traderData
