"""Data loading and preprocessing utilities for the stock network project."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
import yfinance as yf


DEFAULT_TICKERS = [
    "AAPL",
    "MSFT",
    "GOOGL",
    "AMZN",
    "META",
    "NVDA",
    "TSLA",
    "JPM",
    "BAC",
    "GS",
    "V",
    "MA",
    "JNJ",
    "PFE",
    "UNH",
    "XOM",
    "CVX",
    "WMT",
    "DIS",
    "KO",
]

DEFAULT_START_DATE = "2023-01-01"
DEFAULT_END_DATE = "2024-01-01"
DEFAULT_CACHE_DIR = Path("cache")


@dataclass
class MarketDataConfig:
    tickers: list[str]
    start_date: str = DEFAULT_START_DATE
    end_date: str = DEFAULT_END_DATE
    cache_dir: Path = DEFAULT_CACHE_DIR


def normalize_tickers(tickers: Iterable[str]) -> list[str]:
    """Normalize ticker strings, preserve order, and drop duplicates or empties."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for ticker in tickers:
        value = ticker.strip().upper()
        if value and value not in seen:
            cleaned.append(value)
            seen.add(value)
    return cleaned


def get_cache_path(config: MarketDataConfig) -> Path:
    """Build a deterministic cache path from the active market data configuration."""
    safe_tickers = "-".join(config.tickers)
    filename = f"prices_{config.start_date}_{config.end_date}_{safe_tickers}.csv"
    return config.cache_dir / filename


def load_prices_from_cache(config: MarketDataConfig) -> pd.DataFrame | None:
    """Load cached price data if available."""
    cache_path = get_cache_path(config)
    if not cache_path.exists():
        return None
    prices = pd.read_csv(cache_path, index_col=0, parse_dates=True)
    if prices.empty:
        return None
    return prices


def save_prices_to_cache(prices: pd.DataFrame, config: MarketDataConfig) -> Path:
    """Save downloaded prices to the local cache directory."""
    config.cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = get_cache_path(config)
    prices.to_csv(cache_path)
    return cache_path


def download_adjusted_close(config: MarketDataConfig) -> pd.DataFrame:
    """Download adjusted close prices for the configured ticker list."""
    data = yf.download(
        tickers=config.tickers,
        start=config.start_date,
        end=config.end_date,
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        raise ValueError("No price data was returned. Check the date range and tickers.")

    if "Adj Close" in data:
        prices = data["Adj Close"]
    elif "Close" in data:
        prices = data["Close"]
    else:
        raise ValueError("Could not find adjusted close or close prices in the response.")

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=config.tickers[0])

    prices = prices.dropna(axis=1, how="all").dropna(axis=0, how="all")
    if prices.empty:
        raise ValueError("Price data was empty after cleaning.")

    return prices


def get_price_data(
    config: MarketDataConfig,
    use_cache: bool = True,
    refresh_cache: bool = False,
) -> tuple[pd.DataFrame, str]:
    """Return price data and indicate whether it came from cache or download."""
    if use_cache and not refresh_cache:
        cached_prices = load_prices_from_cache(config)
        if cached_prices is not None:
            return cached_prices, "cache"

    prices = download_adjusted_close(config)
    if use_cache:
        save_prices_to_cache(prices, config)
    return prices, "download"


def compute_daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Convert price data into daily percentage returns."""
    returns = prices.pct_change().dropna(how="all")
    returns = returns.dropna(axis=1, how="all").fillna(0)
    if returns.empty:
        raise ValueError("Returns data is empty after preprocessing.")
    return returns


def build_correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Compute the pairwise correlation matrix across stocks."""
    correlation_matrix = returns.corr()
    if correlation_matrix.empty:
        raise ValueError("Correlation matrix is empty.")
    return correlation_matrix
