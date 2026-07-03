"""
Reasoning Agent
---------------
Synthesizes market data + news sentiment into a final, readable report
using an LLM (Groq's hosted Llama 3.3 70B). This is the one part of the
pipeline that genuinely needs language understanding and judgment -
everything upstream (price data, headline fetching, sentiment scoring)
is deterministic and doesn't need an LLM at all.
"""

import os

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

_client = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY not found in .env. Get a free key at console.groq.com."
            )
        _client = Groq(api_key=api_key)
    return _client


def generate_report(company_name, ticker, market_snapshot, sentiment_summary, headlines) -> str:
    """
    Parameters
    ----------
    company_name : str
    ticker : str
    market_snapshot : MarketSnapshot
        From the Market Data Agent.
    sentiment_summary : dict
        Aggregated label counts, e.g. {"positive": 3, "neutral": 5, "negative": 2}
    headlines : list[str]
        The raw headlines that were scored, included so the model has context
        beyond just the counts.
    """
    client = _get_client()
    total = sum(sentiment_summary.values()) or 1

    prompt = f"""You are a financial research assistant. Write a concise, objective
research summary for {company_name} ({ticker}) using ONLY the data provided below.
Do not invent numbers, events, or opinions that aren't supported by this data.

MARKET DATA:
- Current price: {market_snapshot.current_price} {market_snapshot.currency}
- 52-week range: {market_snapshot.fifty_two_week_low} - {market_snapshot.fifty_two_week_high}
- P/E ratio: {market_snapshot.pe_ratio}
- 1-day price change: {market_snapshot.percent_change_1mo}%

NEWS SENTIMENT (from {total} recent headlines, scored by a fine-tuned classifier):
- Positive: {sentiment_summary.get('positive', 0)}
- Neutral: {sentiment_summary.get('neutral', 0)}
- Negative: {sentiment_summary.get('negative', 0)}

HEADLINES ANALYZED:
{chr(10).join(f"- {h}" for h in headlines)}

Note: some headlines may be tangential to financial performance (product
news, regulation, unrelated topics) rather than direct earnings/outlook
signals. Weigh them accordingly, and explicitly say if the news signal
looks weak, mixed, or not very informative for investment purposes.

Write 3-4 short paragraphs:
1. Price and valuation snapshot
2. What the news sentiment suggests
3. Any tension or agreement between price action and sentiment
4. A neutral closing note - this is a summary of signals, not investment advice
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=600,
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    # This file depends on the other agents' output shapes, so it's easiest
    # to smoke-test it through orchestrator.py rather than standalone.
    print("Run orchestrator.py to test the full pipeline including this agent.")