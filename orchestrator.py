"""
Orchestrator
------------
The entry point for the whole Financial Research Agent. Given a ticker
and a company name, it runs the full pipeline in order:

    market data -> news -> sentiment (LoRA model) -> reasoning (LLM)

This is deliberately plain, linear Python control flow rather than a
heavyweight agent framework. At this scale, a straightforward function
IS the orchestration logic - it's easy to read, easy to debug, and
easy to explain in an interview. If you outgrow this later (e.g. the
LLM needs to dynamically decide *which* agents to call based on the
user's question), that's when a framework like LangGraph starts to
earn its added complexity. Knowing when NOT to reach for a framework
is itself a signal worth having.
"""

from collections import Counter

from agents.market_data_agent import get_market_snapshot
from agents.news_agent import get_recent_news
from agents.reasoning_agent import generate_report
from agents.sentiment_agent import get_sentiment_batch


def run_research(ticker: str, company_name: str) -> dict:
    print(f"[1/4] Fetching market data for {ticker}...")
    snapshot = get_market_snapshot(ticker)
    print(f"      {snapshot.company_name}: {snapshot.current_price} {snapshot.currency}")

    print(f"[2/4] Fetching recent news for {company_name}...")
    news = get_recent_news(company_name, max_results=15)
    all_headlines = [item.title for item in news]
    print(f"      Found {len(all_headlines)} headlines")

    # Relevance filter: NewsAPI's "relevancy" search matches on the full
    # article body, not just the headline - so it happily returns articles
    # that only mention the company in passing (e.g. an iPhone story that
    # namedrops Tesla once). We only want to score sentiment on headlines
    # that are actually ABOUT the company, so we keep only headlines that
    # mention the company name or ticker directly. This is a simple,
    # deterministic filter - no LLM call needed, which matters because it
    # runs on every headline, every request.
    headlines = [
        h for h in all_headlines
        if company_name.lower() in h.lower() or ticker.lower() in h.lower()
    ]
    dropped = len(all_headlines) - len(headlines)
    if dropped:
        print(f"      Filtered out {dropped} headlines not directly about {company_name}")

    print(f"[3/4] Scoring sentiment on {len(headlines)} headlines...")
    sentiment_results = get_sentiment_batch(headlines)
    for headline, result in zip(headlines, sentiment_results):
        print(f"      {result.label:>9} ({result.confidence:.0%})  |  {headline}")

    # Aggregate individual scores into counts the reasoning agent can
    # reference without needing to re-read every single headline itself.
    sentiment_summary = Counter(r.label for r in sentiment_results)

    print("[4/4] Generating research report...")
    report = generate_report(
        company_name=company_name,
        ticker=ticker,
        market_snapshot=snapshot,
        sentiment_summary=dict(sentiment_summary),
        headlines=headlines,
    )

    # Structured return value: everything the pipeline produced, in one
    # place. The CLI block below prints just the report for a quick read;
    # the API (Phase 4) serves this whole dict as JSON so a frontend can
    # render the market data and per-headline sentiment, not just the text.
    return {
        "ticker": ticker,
        "company_name": company_name,
        "market_data": {
            "company_name": snapshot.company_name,
            "current_price": snapshot.current_price,
            "currency": snapshot.currency,
            "market_cap": snapshot.market_cap,
            "pe_ratio": snapshot.pe_ratio,
            "fifty_two_week_high": snapshot.fifty_two_week_high,
            "fifty_two_week_low": snapshot.fifty_two_week_low,
            "percent_change_1mo": snapshot.percent_change_1mo,
        },
        "headlines": [
            {"text": h, "label": r.label, "confidence": r.confidence}
            for h, r in zip(headlines, sentiment_results)
        ],
        "sentiment_summary": dict(sentiment_summary),
        "headlines_dropped": dropped,
        "report": report,
    }


if __name__ == "__main__":
    ticker = input("Ticker (e.g. TSLA): ").strip().upper()
    company_name = input("Company name for news search (e.g. Tesla): ").strip()

    result = run_research(ticker, company_name)

    print("\n" + "=" * 60)
    print("RESEARCH REPORT")
    print("=" * 60)
    print(result["report"])