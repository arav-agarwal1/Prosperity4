"""
Data analysis and visualization for IMC Prosperity 4.

Usage:
  python analysis.py --round 0 --days -2 -1 [--product RAINFOREST_RESIN]
"""

import argparse
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import pandas as pd


def load_prices_df(round_num: int, days: list, data_dir: str = "data") -> pd.DataFrame:
    frames = []
    for day in days:
        path = os.path.join(data_dir, f"prices_round_{round_num}_day_{day}.csv")
        if not os.path.exists(path):
            print(f"[WARN] Missing {path}")
            continue
        df = pd.read_csv(path, sep=";")
        df["day"] = day
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_trades_df(round_num: int, days: list, data_dir: str = "data") -> pd.DataFrame:
    frames = []
    for day in days:
        path = os.path.join(data_dir, f"trades_round_{round_num}_day_{day}.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path, sep=";")
        df["day"] = day
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def plot_mid_price(prices_df: pd.DataFrame, product: str = None):
    """Plot mid_price over time, optionally filtered to one product."""
    df = prices_df.copy()
    if product:
        df = df[df["product"] == product]

    products = df["product"].unique() if not product else [product]
    fig, axes = plt.subplots(len(products), 1, figsize=(14, 4 * len(products)), squeeze=False)

    for ax, prod in zip(axes[:, 0], products):
        sub = df[df["product"] == prod].sort_values(["day", "timestamp"])
        # Create a continuous x-axis across days
        sub = sub.copy()
        sub["x"] = sub["day"].rank(method="dense") * 1e6 + sub["timestamp"]
        ax.plot(sub["x"], sub["mid_price"], lw=0.8, label=prod)
        ax.set_title(f"{prod} — mid price")
        ax.set_ylabel("price")
        ax.legend()

    axes[-1, 0].set_xlabel("time (day×1e6 + timestamp)")
    plt.tight_layout()
    plt.savefig("mid_prices.png", dpi=150)
    print("Saved mid_prices.png")
    plt.show()


def plot_spread(prices_df: pd.DataFrame, product: str = None):
    """Plot bid-ask spread over time."""
    df = prices_df.copy()
    if product:
        df = df[df["product"] == product]

    if "ask_price_1" not in df.columns or "bid_price_1" not in df.columns:
        print("[WARN] Spread columns not found.")
        return

    products = df["product"].unique()
    fig, axes = plt.subplots(len(products), 1, figsize=(14, 3 * len(products)), squeeze=False)

    for ax, prod in zip(axes[:, 0], products):
        sub = df[df["product"] == prod].dropna(subset=["bid_price_1", "ask_price_1"]).copy()
        sub["spread"] = sub["ask_price_1"] - sub["bid_price_1"]
        sub["x"] = sub["day"].rank(method="dense") * 1e6 + sub["timestamp"]
        ax.plot(sub["x"], sub["spread"], lw=0.8, color="orange", label=f"{prod} spread")
        ax.set_title(f"{prod} — bid-ask spread")
        ax.set_ylabel("spread")
        ax.legend()

    axes[-1, 0].set_xlabel("time")
    plt.tight_layout()
    plt.savefig("spreads.png", dpi=150)
    print("Saved spreads.png")
    plt.show()


def plot_trade_volume(trades_df: pd.DataFrame, product: str = None):
    """Bar chart of trade volume by timestamp bucket."""
    df = trades_df.copy()
    if product:
        df = df[df["symbol"] == product]
    if df.empty:
        print("[WARN] No trade data.")
        return

    df["bucket"] = (df["timestamp"] // 1000) * 1000
    vol = df.groupby(["day", "symbol", "bucket"])["quantity"].sum().reset_index()

    symbols = vol["symbol"].unique()
    fig, axes = plt.subplots(len(symbols), 1, figsize=(14, 3 * len(symbols)), squeeze=False)

    for ax, sym in zip(axes[:, 0], symbols):
        sub = vol[vol["symbol"] == sym]
        ax.bar(range(len(sub)), sub["quantity"], width=0.8, label=sym)
        ax.set_title(f"{sym} — trade volume per 1k-tick bucket")
        ax.set_ylabel("quantity")
        ax.legend()

    axes[-1, 0].set_xlabel("bucket index")
    plt.tight_layout()
    plt.savefig("trade_volume.png", dpi=150)
    print("Saved trade_volume.png")
    plt.show()


def summary_stats(prices_df: pd.DataFrame):
    """Print summary statistics per product."""
    if prices_df.empty:
        print("No price data loaded.")
        return
    cols = ["mid_price"] + [c for c in prices_df.columns if "price" in c and c != "mid_price"]
    cols = [c for c in cols if c in prices_df.columns]
    print(prices_df.groupby("product")[cols].describe().to_string())


def main():
    parser = argparse.ArgumentParser(description="Prosperity 4 analysis")
    parser.add_argument("--round", type=int, default=0)
    parser.add_argument("--days", type=int, nargs="+", default=[-2, -1])
    parser.add_argument("--product", type=str, default=None, help="Filter to one product")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument(
        "--plots",
        nargs="+",
        choices=["mid", "spread", "volume", "all"],
        default=["all"],
    )
    args = parser.parse_args()

    prices_df = load_prices_df(args.round, args.days, args.data_dir)
    trades_df = load_trades_df(args.round, args.days, args.data_dir)

    summary_stats(prices_df)

    show_all = "all" in args.plots
    if show_all or "mid" in args.plots:
        plot_mid_price(prices_df, args.product)
    if show_all or "spread" in args.plots:
        plot_spread(prices_df, args.product)
    if show_all or "volume" in args.plots:
        plot_trade_volume(trades_df, args.product)


if __name__ == "__main__":
    main()
