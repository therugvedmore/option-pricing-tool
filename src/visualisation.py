"""
Visualisation helpers for option pricing results.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


def plot_payoff_distribution(
    discounted: np.ndarray,
    mc_price: float,
    ticker: str,
    save_path: str | None = None,
) -> None:
    """
    Histogram of discounted Monte Carlo payoffs with the mean marked.

    Args:
        discounted: Array of per-path discounted payoffs.
        mc_price:   Monte Carlo price estimate (mean of *discounted*).
        ticker:     Ticker symbol used in the plot title.
        save_path:  If given, save the figure to this path instead of displaying.
    """
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(discounted, bins=80, alpha=0.75, color="#4A90D9", edgecolor="none")
    ax.axvline(mc_price, color="#E74C3C", linewidth=1.8, linestyle="--",
               label=f"MC mean  {mc_price:.4f}")
    ax.set_title(f"Monte Carlo Payoff Distribution  ·  {ticker}", fontsize=13, pad=12)
    ax.set_xlabel("Discounted payoff", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.legend(fontsize=10)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved → {save_path}")
    else:
        plt.show()
    plt.close(fig)


def plot_mc_convergence(
    discounted: np.ndarray,
    bs_price: float,
    ticker: str,
    checkpoints: list[int] | None = None,
    save_path: str | None = None,
) -> None:
    """
    Running Monte Carlo estimate vs. the Black-Scholes price (convergence plot).

    Args:
        discounted:  Array of per-path discounted payoffs (in simulation order).
        bs_price:    Closed-form Black-Scholes price.
        ticker:      Ticker symbol used in the plot title.
        checkpoints: List of simulation counts at which to evaluate the running mean.
                     Defaults to a log-spaced grid up to len(discounted).
        save_path:   If given, save the figure to this path instead of displaying.
    """
    N = len(discounted)
    if checkpoints is None:
        checkpoints = [100, 500, 1_000, 5_000, 20_000, 100_000, N]
    checkpoints = [n for n in checkpoints if n <= N]
    if N not in checkpoints:
        checkpoints.append(N)

    estimates = [np.mean(discounted[:n]) for n in checkpoints]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(checkpoints, estimates, marker="o", linewidth=1.8,
            color="#4A90D9", label="Monte Carlo estimate")
    ax.axhline(bs_price, color="#E74C3C", linewidth=1.6, linestyle="--",
               label=f"Black-Scholes  {bs_price:.4f}")
    ax.set_xscale("log")
    ax.set_xlabel("Number of simulations (log scale)", fontsize=11)
    ax.set_ylabel("Estimated option price", fontsize=11)
    ax.set_title(f"MC Convergence vs. Black-Scholes  ·  {ticker}", fontsize=13, pad=12)
    ax.legend(fontsize=10)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved → {save_path}")
    else:
        plt.show()
    plt.close(fig)
