"""
Core option pricing models: Black-Scholes and Monte Carlo.
"""

import math
import numpy as np


def norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution function."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black_scholes_call(S0: float, K: float, r: float, sigma: float, T: float) -> float:
    """
    Compute European call option price via the Black-Scholes formula.

    Args:
        S0:    Current spot price.
        K:     Strike price.
        r:     Continuously compounded risk-free rate (annualised).
        sigma: Annualised volatility of the underlying.
        T:     Time to expiry in years.

    Returns:
        Theoretical call price.
    """
    if T <= 0:
        return max(S0 - K, 0.0)
    d1 = (math.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S0 * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)


def monte_carlo_call(
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    N: int = 200_000,
    seed: int = 42,
) -> tuple[float, float, np.ndarray]:
    """
    Price a European call option via Geometric Brownian Motion Monte Carlo.

    Args:
        S0:    Current spot price.
        K:     Strike price.
        r:     Continuously compounded risk-free rate (annualised).
        sigma: Annualised volatility of the underlying.
        T:     Time to expiry in years.
        N:     Number of simulation paths.
        seed:  Random seed for reproducibility.

    Returns:
        Tuple of (price estimate, standard error, array of discounted payoffs).
    """
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(N)
    ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * math.sqrt(T) * Z)
    payoff = np.maximum(ST - K, 0.0)
    discounted = np.exp(-r * T) * payoff
    price = discounted.mean()
    se = discounted.std(ddof=1) / np.sqrt(N)
    return price, se, discounted
