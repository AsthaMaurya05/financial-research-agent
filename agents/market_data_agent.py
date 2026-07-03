"""
Market Data Agent
------------------
Responsibility: given a stock ticker, fetch current price and key
fundamentals so the Reasoning Agent has hard numbers to work with.

Uses Finnhub's REST API (https://finnhub.io) - needs a free API key
stored in your .env file as FINNHUB_API_KEY.

Note: this agent originally used the `yfinance` library, which scrapes
Yahoo Finance rather than calling an official API. That worked fine
locally, but Yahoo aggressively rate-limits requests coming from shared
cloud server IP ranges (like Hugging Face Spaces, AWS, etc.) - so it
broke specifically once deployed, even though nothing in the code was
wrong. Switching to a real, authenticated API like Finnhub avoids that
class of problem entirely, which matters for anything meant to run on
a server rather than just your own machine.
"""

import os
from dataclasses import dataclass
from typing import Optional

import requests
from dotenv import load_dotenv

load_dotenv()

FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY")
BASE_URL = "https://finnhub.io/api/v1"


@dataclass
class MarketSnapshot:
    ticker: str
    company_name: str
    current_price: Optional[float]
    currency: str
    market_cap: Optional[float]
    pe_ratio: Optional[float]
    fifty_two_week_high: Optional[float]
    fifty_two_week_low: Optional[float]
    percent_change_1mo: Optional[float]  # note: Finnhub's free tier only
    # gives same-day change, not a true 1-month lookback (that needs a
    # paid plan for historical candles) - so this field actually holds
    # today's % change. Kept the same field name so nothing downstream
    # (reasoning_agent.py, the frontend) needs to change, but the label
    # shown to the user is updated to say "today" instead of "1-month".


def _get(endpoint: str, params: dict) -> dict:
    if not FINNHUB_API_KEY:
        raise RuntimeError(
            "FINNHUB_API_KEY not found in environment. Add it to your .env file - "
            "get a free key at finnhub.io/register."
        )
    params["token"] = FINNHUB_API_KEY
    response = requests.get(f"{BASE_URL}/{endpoint}", params=params, timeout=10)
    response.raise_for_status()
    return response.json()


def get_market_snapshot(ticker: str) -> MarketSnapshot:
    """
    Fetch a snapshot of a stock's current price and key fundamentals.

    Parameters
    ----------
    ticker : str
        Stock ticker symbol, e.g. "TSLA", "AAPL". Finnhub's free tier
        covers US-listed stocks well; international tickers may need a
        different symbol format or aren't covered on the free plan.
    """
    quote = _get("quote", {"symbol": ticker})
    profile = _get("stock/profile2", {"symbol": ticker})
    metrics = _get("stock/metric", {"symbol": ticker, "metric": "all"}).get("metric", {})

    return MarketSnapshot(
        ticker=ticker,
        company_name=profile.get("name", ticker),
        current_price=quote.get("c"),  # "c" = current price
        currency=profile.get("currency", "USD"),
        market_cap=profile.get("marketCapitalization"),  # already in millions
        pe_ratio=metrics.get("peBasicExclExtraTTM"),
        fifty_two_week_high=metrics.get("52WeekHigh"),
        fifty_two_week_low=metrics.get("52WeekLow"),
        percent_change_1mo=quote.get("dp"),  # "dp" = percent change today
    )


if __name__ == "__main__":
    # Manual smoke test: run `python agents/market_data_agent.py` directly.
    snapshot = get_market_snapshot("TSLA")
    print(snapshot)