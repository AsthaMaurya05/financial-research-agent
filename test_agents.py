"""
Quick smoke test for Phase 2 agents.

Run this after setting up your .env file to confirm both agents work
before we wire them into the orchestrator + sentiment agent in Phase 3.

Usage:
    python test_agents.py
"""

from agents.market_data_agent import get_market_snapshot
from agents.news_agent import get_recent_news


def main():
    ticker = "TSLA"
    company_name = "Tesla"

    print(f"--- Market data for {ticker} ---")
    snapshot = get_market_snapshot(ticker)
    print(snapshot)

    print(f"\n--- Recent news for {company_name} ---")
    news = get_recent_news(company_name, max_results=5)
    for item in news:
        print(f"[{item.published_at[:10]}] {item.title}  ({item.source})")


if __name__ == "__main__":
    main()