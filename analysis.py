"""
Prosperity 4 Tutorial Round — Data Analysis
Produces PNG plots and prints strategy insights.

Usage:
  cd prosperity4/
  python analysis.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless — no display required
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from statsmodels.tsa.stattools import adfuller

# ── helpers ──────────────────────────────────────────────────────────────────

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DAYS = [-2, -1]
ROUND = 0


def load_prices() -> pd.DataFrame:
    frames = []
    for day in DAYS:
        path = os.path.join(DATA_DIR, f"prices_round_{ROUND}_day_{day}.csv")
        df = pd.read_csv(path, sep=";")
        # day column may already exist; use the file's day value
        df["day"] = day
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    # continuous x across days: day -2 → rank 1, day -1 → rank 2
    day_rank = {d: i for i, d in enumerate(sorted(df["day"].unique()))}
    df["t"] = df["day"].map(day_rank) * 1_000_000 + df["timestamp"]
    df["spread"] = df["ask_price_1"] - df["bid_price_1"]
    return df


def load_trades() -> pd.DataFrame:
    frames = []
    for day in DAYS:
        path = os.path.join(DATA_DIR, f"trades_round_{ROUND}_day_{day}.csv")
        df = pd.read_csv(path, sep=";")
        df["day"] = day
        day_rank = {-2: 0, -1: 1}
        df["t"] = df["day"].map(day_rank) * 1_000_000 + df["timestamp"]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# ── plot helpers ──────────────────────────────────────────────────────────────

def savefig(name: str):
    path = os.path.join(os.path.dirname(__file__), name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  saved {name}")


# ── plot 1: mid price over time ───────────────────────────────────────────────

def plot_mid_price(prices: pd.DataFrame, trades: pd.DataFrame):
    products = sorted(prices["product"].unique())
    fig, axes = plt.subplots(len(products), 1, figsize=(16, 4 * len(products)))
    if len(products) == 1:
        axes = [axes]

    for ax, prod in zip(axes, products):
        p = prices[prices["product"] == prod].sort_values("t")
        ax.plot(p["t"], p["mid_price"], lw=0.7, color="steelblue", label="mid price")

        # overlay trade prices
        tr = trades[trades["symbol"] == prod].sort_values("t")
        if not tr.empty:
            ax.scatter(tr["t"], tr["price"], s=8, color="crimson",
                       alpha=0.5, zorder=3, label="trade price")

        # EMERALDS: draw fair-value line at 10000
        if prod == "EMERALDS":
            ax.axhline(10000, color="gold", lw=1, ls="--", label="fair value 10000")

        ax.set_title(f"{prod} — mid price over time", fontsize=12)
        ax.set_ylabel("price")
        ax.legend(fontsize=8)

    axes[-1].set_xlabel("continuous time (day×1e6 + timestamp)")
    plt.tight_layout()
    savefig("plot_mid_price.png")


# ── plot 2: bid-ask spread over time ─────────────────────────────────────────

def plot_spread(prices: pd.DataFrame):
    products = sorted(prices["product"].unique())
    fig, axes = plt.subplots(len(products), 1, figsize=(16, 3 * len(products)))
    if len(products) == 1:
        axes = [axes]

    for ax, prod in zip(axes, products):
        p = prices[prices["product"] == prod].sort_values("t")
        ax.plot(p["t"], p["spread"], lw=0.7, color="darkorange")
        ax.set_title(f"{prod} — bid-ask spread", fontsize=12)
        ax.set_ylabel("spread")

    axes[-1].set_xlabel("continuous time")
    plt.tight_layout()
    savefig("plot_spread.png")


# ── plot 3: volume at best bid/ask ────────────────────────────────────────────

def plot_best_volume(prices: pd.DataFrame):
    products = sorted(prices["product"].unique())
    fig, axes = plt.subplots(len(products), 1, figsize=(16, 3 * len(products)))
    if len(products) == 1:
        axes = [axes]

    for ax, prod in zip(axes, products):
        p = prices[prices["product"] == prod].sort_values("t")
        ax.fill_between(p["t"], p["bid_volume_1"].fillna(0),
                        alpha=0.5, color="green", label="bid vol 1")
        ax.fill_between(p["t"], -p["ask_volume_1"].fillna(0),
                        alpha=0.5, color="red", label="ask vol 1")
        ax.axhline(0, color="black", lw=0.5)
        ax.set_title(f"{prod} — volume at best bid/ask", fontsize=12)
        ax.set_ylabel("volume (bid +, ask −)")
        ax.legend(fontsize=8)

    axes[-1].set_xlabel("continuous time")
    plt.tight_layout()
    savefig("plot_best_volume.png")


# ── plot 4: trade volume histogram ───────────────────────────────────────────

def plot_trade_histogram(trades: pd.DataFrame):
    products = sorted(trades["symbol"].unique())
    fig, axes = plt.subplots(1, len(products), figsize=(7 * len(products), 4))
    if len(products) == 1:
        axes = [axes]

    for ax, prod in zip(axes, products):
        tr = trades[trades["symbol"] == prod]
        ax.hist(tr["quantity"], bins=30, color="steelblue", edgecolor="white")
        ax.set_title(f"{prod} — trade quantity distribution", fontsize=12)
        ax.set_xlabel("quantity")
        ax.set_ylabel("count")

    plt.tight_layout()
    savefig("plot_trade_histogram.png")


# ── plot 5: mean-reversion analysis (EMERALDS) ───────────────────────────────

def plot_mean_reversion(prices: pd.DataFrame):
    """
    For EMERALDS: deviation from 10000 + autocorrelation.
    For TOMATOES: rolling mean to show trending behaviour.
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 8))

    # EMERALDS deviation
    em = prices[prices["product"] == "EMERALDS"].sort_values("t")
    dev = em["mid_price"] - 10000
    axes[0, 0].plot(em["t"], dev, lw=0.7, color="steelblue")
    axes[0, 0].axhline(0, color="black", lw=0.8, ls="--")
    axes[0, 0].set_title("EMERALDS — deviation from 10000")
    axes[0, 0].set_ylabel("deviation")

    # EMERALDS autocorrelation
    lags = range(1, 51)
    acf = [dev.autocorr(lag=l) for l in lags]
    axes[0, 1].bar(lags, acf, color="steelblue")
    axes[0, 1].axhline(0, color="black", lw=0.8)
    axes[0, 1].set_title("EMERALDS — autocorrelation of deviation")
    axes[0, 1].set_xlabel("lag (ticks)")
    axes[0, 1].set_ylabel("ACF")

    # TOMATOES price + rolling mean
    tm = prices[prices["product"] == "TOMATOES"].sort_values("t")
    roll = tm["mid_price"].rolling(200, min_periods=1).mean()
    axes[1, 0].plot(tm["t"], tm["mid_price"], lw=0.5, color="tomato", label="mid price")
    axes[1, 0].plot(tm["t"], roll, lw=1.5, color="darkred", label="200-tick rolling mean")
    axes[1, 0].set_title("TOMATOES — mid price + trend")
    axes[1, 0].set_ylabel("price")
    axes[1, 0].legend(fontsize=8)

    # TOMATOES daily returns / changes
    tm2 = tm.copy()
    tm2["delta"] = tm2["mid_price"].diff()
    axes[1, 1].hist(tm2["delta"].dropna(), bins=40, color="tomato", edgecolor="white")
    axes[1, 1].set_title("TOMATOES — distribution of price changes")
    axes[1, 1].set_xlabel("Δ mid_price")

    plt.tight_layout()
    savefig("plot_mean_reversion.png")


# ── summary statistics ────────────────────────────────────────────────────────

def print_stats(prices: pd.DataFrame, trades: pd.DataFrame):
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)

    for prod in sorted(prices["product"].unique()):
        p = prices[prices["product"] == prod]
        tr = trades[trades["symbol"] == prod]

        mp = p["mid_price"]
        sp = p["spread"]

        print(f"\n{'─'*40}")
        print(f"  {prod}")
        print(f"{'─'*40}")
        print(f"  Mid price  — mean: {mp.mean():.2f}  std: {mp.std():.4f}  "
              f"min: {mp.min():.2f}  max: {mp.max():.2f}")
        print(f"  Spread     — mean: {sp.mean():.2f}  std: {sp.std():.4f}  "
              f"min: {sp.min():.2f}  max: {sp.max():.2f}")

        if prod == "EMERALDS":
            threshold = 10000
            above = (mp > threshold).mean() * 100
            below = (mp < threshold).mean() * 100
            at    = (mp == threshold).mean() * 100
            print(f"  vs 10000   — above: {above:.1f}%  below: {below:.1f}%  at: {at:.1f}%")

            # ADF test for stationarity
            try:
                adf_stat, adf_p, *_ = adfuller(mp.dropna(), maxlag=10)
                print(f"  ADF test   — stat: {adf_stat:.4f}  p-value: {adf_p:.6f}  "
                      f"{'STATIONARY ✓' if adf_p < 0.05 else 'non-stationary'}")
            except Exception as e:
                print(f"  ADF test   — skipped ({e})")

        if not tr.empty:
            print(f"  Trades     — count: {len(tr)}  "
                  f"avg qty: {tr['quantity'].mean():.2f}  "
                  f"total vol: {tr['quantity'].sum()}")


# ── strategy insights ─────────────────────────────────────────────────────────

def print_strategy_insights(prices: pd.DataFrame):
    print("\n" + "=" * 70)
    print("STRATEGY INSIGHTS")
    print("=" * 70)

    em = prices[prices["product"] == "EMERALDS"]
    tm = prices[prices["product"] == "TOMATOES"]

    em_spread = (em["ask_price_1"] - em["bid_price_1"]).mean()
    tm_spread = (tm["ask_price_1"] - tm["bid_price_1"]).mean()
    em_std = em["mid_price"].std()
    tm_std = tm["mid_price"].std()

    print(f"""
EMERALDS
  Fair value   : 10000 (rock-solid — barely deviates)
  Avg spread   : {em_spread:.1f}  |  Price std: {em_std:.4f}
  Strategy     : MARKET MAKING / MEAN REVERSION
    • Always quote at 9998/10002 (or tighter) to capture the spread.
    • If mid dips below 9999 → buy aggressively; above 10001 → sell.
    • The spread is wide relative to price movement — pure market-making
      profit is reliable here.  Max position 20 (typical round limit).

TOMATOES
  Avg spread   : {tm_spread:.1f}  |  Price std: {tm_std:.4f}
  Strategy     : MOMENTUM / TREND-FOLLOWING
    • Price drifts in multi-day trends; pure market-making is risky.
    • Track 50–200 tick rolling mean: go long when price > rolling mean,
      short when below.
    • Watch for reversals at round numbers (5000, 5050, etc.).
    • Tighter inventory management needed — don't hold large positions
      overnight if the trend is unclear.
""")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    try:
        from statsmodels.tsa.stattools import adfuller as _  # noqa
    except ImportError:
        import subprocess, sys
        subprocess.check_call([sys.executable, "-m", "pip", "install",
                               "statsmodels", "--quiet"])

    print("Loading data…")
    prices = load_prices()
    trades = load_trades()
    print(f"  {len(prices)} price rows, {len(trades)} trade rows across days {DAYS}")

    print("\nGenerating plots…")
    plot_mid_price(prices, trades)
    plot_spread(prices)
    plot_best_volume(prices)
    plot_trade_histogram(trades)
    plot_mean_reversion(prices)

    print_stats(prices, trades)
    print_strategy_insights(prices)

    print("\nDone.  PNG files written to prosperity4/")


if __name__ == "__main__":
    main()
