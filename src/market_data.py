"""
Fetch market data and estimate realised volatility from Yahoo Finance.
"""

import numpy as np
import pandas as pd
import yfinance as yf


def fetch_price_history(ticker: str, period: str = "1y") -> pd.DataFrame:
    """
    Download OHLCV history for *ticker* over the given *period*.

    Args:
        ticker: Yahoo Finance ticker symbol (e.g. 'RELIANCE.NS', 'AAPL').
        period: Look-back window accepted by yfinance (e.g. '1y', '6mo').

    Returns:
        DataFrame of price history.

    Raises:
        ValueError: If no data is returned for the given ticker.
    """
    data = yf.download(ticker, period=period, progress=False, auto_adjust=True)
    if data.empty:
        raise ValueError(f"No data found for ticker '{ticker}'. Check the symbol and try again.")
    return data


def estimate_volatility(data: pd.DataFrame, trading_days: int = 252) -> float:
    """
    Estimate annualised historical volatility from log daily returns.

    Args:
        data:         DataFrame that contains a 'Close' column.
        trading_days: Number of trading days in a year (default 252).

    Returns:
        Annualised volatility as a decimal (e.g. 0.25 = 25 %).
    """
    log_returns = np.log(data["Close"] / data["Close"].shift(1)).dropna()
    return float(log_returns.std() * np.sqrt(trading_days))


def latest_spot(data: pd.DataFrame) -> float:
    """Return the most recent closing price as a Python float."""
    return float(data["Close"].iloc[-1])
