"""
Command-line interface for the option pricing tool.

Usage
-----
    python -m src.cli                        # interactive prompt
    python -m src.cli --ticker AAPL          # non-interactive
    python -m src.cli --ticker TCS.NS --strike-pct 1.10 --T 0.5 --N 500000
"""

import argparse
import sys

from src.market_data import fetch_price_history, estimate_volatility, latest_spot
from src.pricing import black_scholes_call, monte_carlo_call
from src.visualisation import plot_payoff_distribution, plot_mc_convergence


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Black-Scholes & Monte Carlo European call option pricer.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--ticker", type=str, default=None,
                        help="Yahoo Finance ticker (e.g. RELIANCE.NS, AAPL).")
    parser.add_argument("--period", type=str, default="1y",
                        help="Historical data window passed to yfinance.")
    parser.add_argument("--strike-pct", type=float, default=1.05,
                        help="Strike as a multiple of spot (e.g. 1.05 = 5%% OTM).")
    parser.add_argument("--T", type=float, default=0.25,
                        help="Time to expiry in years.")
    parser.add_argument("--r", type=float, default=0.06,
                        help="Risk-free rate (annualised, continuously compounded).")
    parser.add_argument("--N", type=int, default=200_000,
                        help="Number of Monte Carlo paths.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility.")
    parser.add_argument("--save-plots", action="store_true",
                        help="Save plots to PNG files instead of displaying them.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    # ── Ticker ──────────────────────────────────────────────────────────────
    ticker = args.ticker
    if ticker is None:
        ticker = input("Enter stock ticker (e.g. RELIANCE.NS, TCS.NS, AAPL): ").strip()
    if not ticker:
        print("No ticker supplied. Exiting.", file=sys.stderr)
        sys.exit(1)

    # ── Market data ─────────────────────────────────────────────────────────
    print(f"\nFetching data for {ticker} …", flush=True)
    try:
        data = fetch_price_history(ticker, period=args.period)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    sigma = estimate_volatility(data)
    S0 = latest_spot(data)
    K = S0 * args.strike_pct

    # ── Pricing ──────────────────────────────────────────────────────────────
    mc_price, se, discounted = monte_carlo_call(S0, K, args.r, sigma, args.T, args.N, args.seed)
    bs_price = black_scholes_call(S0, K, args.r, sigma, args.T)

    # ── Output ───────────────────────────────────────────────────────────────
    print(f"\n{'─'*46}")
    print(f"  Ticker     : {ticker}")
    print(f"  Spot       : {S0:>12.4f}")
    print(f"  Strike     : {K:>12.4f}  ({args.strike_pct:.0%} of spot)")
    print(f"  Volatility : {sigma:>12.2%}  (annualised, historical)")
    print(f"  Expiry     : {args.T} yr   |  r = {args.r:.2%}")
    print(f"{'─'*46}")
    print(f"  Monte Carlo  : {mc_price:>10.4f}  ± {se:.4f}  (N={args.N:,})")
    print(f"  Black-Scholes: {bs_price:>10.4f}")
    print(f"{'─'*46}\n")

    # ── Visualisations ───────────────────────────────────────────────────────
    dist_path = f"{ticker.replace('.', '_')}_payoff_dist.png" if args.save_plots else None
    conv_path = f"{ticker.replace('.', '_')}_convergence.png" if args.save_plots else None

    plot_payoff_distribution(discounted, mc_price, ticker, save_path=dist_path)
    plot_mc_convergence(discounted, bs_price, ticker, save_path=conv_path)


if __name__ == "__main__":
    main()
