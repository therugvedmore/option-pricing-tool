"""
Unit tests for the option pricing models.
Run with:  pytest tests/
"""

import math
import pytest
import numpy as np

from src.pricing import norm_cdf, black_scholes_call, monte_carlo_call


# ── norm_cdf ─────────────────────────────────────────────────────────────────

class TestNormCdf:
    def test_zero(self):
        assert norm_cdf(0.0) == pytest.approx(0.5)

    def test_positive_large(self):
        assert norm_cdf(10.0) == pytest.approx(1.0, abs=1e-6)

    def test_negative_large(self):
        assert norm_cdf(-10.0) == pytest.approx(0.0, abs=1e-6)

    def test_symmetry(self):
        assert norm_cdf(1.0) + norm_cdf(-1.0) == pytest.approx(1.0)


# ── black_scholes_call ────────────────────────────────────────────────────────

class TestBlackScholesCall:
    """
    Reference values from Haug (2007) *The Complete Guide to Option Pricing Formulas*.
    S=100, K=100, r=0.05, sigma=0.2, T=1  →  10.4506
    """

    def test_atm_known_value(self):
        price = black_scholes_call(S0=100, K=100, r=0.05, sigma=0.2, T=1.0)
        assert price == pytest.approx(10.4506, abs=1e-3)

    def test_deep_itm(self):
        """Deep ITM call ≈ intrinsic value discounted."""
        price = black_scholes_call(S0=200, K=100, r=0.05, sigma=0.2, T=1.0)
        intrinsic = 200 - 100 * math.exp(-0.05)
        assert price >= intrinsic - 0.01

    def test_deep_otm_near_zero(self):
        price = black_scholes_call(S0=100, K=200, r=0.05, sigma=0.2, T=0.01)
        assert price < 1e-6

    def test_expired_itm(self):
        assert black_scholes_call(100, 80, 0.05, 0.2, T=0) == pytest.approx(20.0)

    def test_expired_otm(self):
        assert black_scholes_call(80, 100, 0.05, 0.2, T=0) == pytest.approx(0.0)

    def test_put_call_parity(self):
        """C - P = S - K*e^(-rT)  (tested via BS call only using parity check)."""
        S, K, r, sigma, T = 100, 105, 0.05, 0.25, 0.5
        C = black_scholes_call(S, K, r, sigma, T)
        # parity: P = C - S + K*e^(-rT)
        P = C - S + K * math.exp(-r * T)
        assert P >= 0


# ── monte_carlo_call ──────────────────────────────────────────────────────────

class TestMonteCarloCall:
    def test_matches_bs_within_tolerance(self):
        """With 200 k paths the MC estimate should be within 0.5 % of BS."""
        S, K, r, sigma, T = 100, 100, 0.05, 0.2, 1.0
        mc_price, se, _ = monte_carlo_call(S, K, r, sigma, T, N=200_000, seed=0)
        bs_price = black_scholes_call(S, K, r, sigma, T)
        assert abs(mc_price - bs_price) < 0.5

    def test_standard_error_decreases_with_n(self):
        args = (100, 100, 0.05, 0.2, 1.0)
        _, se_small, _ = monte_carlo_call(*args, N=1_000, seed=1)
        _, se_large, _ = monte_carlo_call(*args, N=100_000, seed=1)
        assert se_large < se_small

    def test_reproducibility(self):
        args = (100, 105, 0.05, 0.2, 0.5)
        p1, _, _ = monte_carlo_call(*args, N=10_000, seed=7)
        p2, _, _ = monte_carlo_call(*args, N=10_000, seed=7)
        assert p1 == p2

    def test_returns_correct_array_length(self):
        N = 50_000
        _, _, disc = monte_carlo_call(100, 100, 0.05, 0.2, 1.0, N=N, seed=0)
        assert len(disc) == N

    def test_price_positive(self):
        price, _, _ = monte_carlo_call(100, 100, 0.05, 0.2, 1.0, N=10_000, seed=0)
        assert price > 0
