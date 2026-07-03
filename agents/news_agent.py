"""
News Agent
----------
Responsibility: given a company name, fetch a handful of recent news
headlines so the Sentiment Agent has something to score.

Uses NewsAPI (https://newsapi.org) - needs a free API key stored in
your .env file as NEWSAPI_KEY. See .env.example.
"""

import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import List, Optional

import requests
from dotenv import load_dotenv

load_dotenv()  # reads variables from a local .env file into the environment

NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")
NEWSAPI_URL = "https://newsapi.org/v2/everything"


@dataclass
class NewsItem:
    title: str
    source: str
    published_at: str
    url: str
    description: Optional[str]


def get_recent_news(query: str, days_back: int = 7, max_results: int = 10) -> List[NewsItem]:
    """
    Fetch recent news headlines matching a query.

    Parameters
    ----------
    query : str
        Search term. Use the company name, e.g. "Tesla" - NewsAPI does
        full-text search over articles, it doesn't understand ticker
        symbols like "TSLA".
    days_back : int
        How many days back to search.
    max_results : int
        Max number of articles to return.
    """
    if not NEWSAPI_KEY:
        raise RuntimeError(
            "NEWSAPI_KEY not found in environment. Copy .env.example to .env "
            "and add your key from newsapi.org."
        )

    from_date = (datetime.utcnow() - timedelta(days=days_back)).strftime("%Y-%m-%d")

    params = {
        "q": query,
        "from": from_date,
        "sortBy": "relevancy",
        "language": "en",
        "pageSize": max_results,
        "apiKey": NEWSAPI_KEY,
    }

    response = requests.get(NEWSAPI_URL, params=params, timeout=10)
    response.raise_for_status()  # raises an exception on a failed request instead of failing silently
    data = response.json()

    articles = []
    for item in data.get("articles", []):
        articles.append(
            NewsItem(
                title=item["title"],
                source=item["source"]["name"],
                published_at=item["publishedAt"],
                url=item["url"],
                description=item.get("description"),
            )
        )
    return articles


if __name__ == "__main__":
    # Manual smoke test: run `python agents/news_agent.py` directly
    # from the project root to confirm this agent works on its own.
    news = get_recent_news("Tesla")
    for n in news:
        print(f"[{n.published_at}] {n.title} ({n.source})")