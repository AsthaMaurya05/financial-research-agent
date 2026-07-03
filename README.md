# Financial Research Agent

A multi-agent AI system that researches a stock in real time: it pulls live market data, gathers and filters recent news, scores sentiment using a LoRA fine-tuned model trained from scratch, and synthesizes everything into a readable research note using an LLM.

**Live demo:** https://huggingface.co/spaces/Astha2700/financial-research-agent
*(Free-tier hosting — the first request after a period of inactivity may take 30-60s to wake up.)*

---

## Why this project

Most "AI agent" student projects wrap a single LLM call in a loop and call it agentic. This project is built around a different idea: **not every step in a pipeline needs an LLM.** Fetching a stock price, pulling headlines, and scoring sentiment are narrow, repeatable tasks — so they're handled by fast, deterministic, purpose-built components. The one genuinely open-ended task — turning numbers and headlines into a coherent, honest research note — is the only step that calls an LLM.

The sentiment scoring specifically uses a **parameter-efficient fine-tuned model (LoRA)** rather than an API call, which is the core technical demonstration of this project: taking a general-purpose pretrained model and specializing it for a narrow domain task, cheaply, and deploying it to run locally with no per-request cost.

---

## Architecture

```
                     User query (ticker + company name)
                                   │
                                   ▼
                          ┌─────────────────┐
                          │   Orchestrator   │   plain Python control flow -
                          └────────┬─────────┘   no framework needed at this scale
                    ┌──────────────┼──────────────┐
                    ▼              ▼              │
          ┌──────────────┐ ┌──────────────┐       │
          │ Market Data  │ │ News Agent   │       │
          │ Agent        │ │ (NewsAPI +   │       │
          │ (Finnhub)    │ │ relevance    │       │
          └──────┬───────┘ │ filter)      │       │
                 │         └──────┬───────┘       │
                 │                ▼                │
                 │        ┌──────────────┐         │
                 │        │ Sentiment    │         │
                 │        │ Agent        │         │
                 │        │ (LoRA-tuned  │         │
                 │        │ DistilBERT)  │         │
                 │        └──────┬───────┘         │
                 └────────────┐  │  ┌───────────────┘
                               ▼  ▼
                       ┌──────────────────┐
                       │  Reasoning Agent  │   Groq / Llama 3.3 70B -
                       │  (LLM synthesis)  │   the only agent that calls an LLM
                       └────────┬──────────┘
                                ▼
                         Research report
```

---

## The LoRA fine-tuned sentiment model

Trained in `notebooks/lora_financial_sentiment.ipynb` on Google Colab (T4 GPU).

- **Base model:** `distilbert-base-uncased` — a general-purpose English model with no finance-specific knowledge
- **Dataset:** [Financial PhraseBank](https://huggingface.co/datasets/lmassaron/FinancialPhraseBank) (`sentences_allagree` subset) — financial sentences labeled positive/negative/neutral by finance professionals
- **Method:** LoRA (Low-Rank Adaptation) via HuggingFace PEFT — the base model's weights stay frozen; only small rank-decomposition adapter matrices injected into the attention layers (`q_lin`, `v_lin`) are trained

**Results:**

| Metric | Value |
|---|---|
| Trainable parameters | 740,355 / 67,696,134 (**1.09%**) |
| Accuracy | 0.85 |
| Macro F1 | 0.83 |
| Adapter size on disk | ~3.7 MB |

For comparison: full fine-tuning of the same model would train 100% of ~67M parameters and produce a checkpoint hundreds of MB in size. This adapter gets close to that level of task performance while training roughly 1% of the parameters, in about 10 minutes on a free-tier GPU.

The trained adapter runs entirely locally at inference time — no external API call, no per-request cost — which is what lets the Sentiment Agent score every headline in a request without hitting rate limits or incurring LLM API costs.

---

## Tech stack

| Layer | Tools |
|---|---|
| Sentiment model | PyTorch, HuggingFace Transformers, PEFT (LoRA) |
| Market data | Finnhub API |
| News | NewsAPI |
| Reasoning / synthesis | Groq API (Llama 3.3 70B) |
| Backend | FastAPI |
| Frontend | Vanilla HTML/CSS/JS |
| Deployment | Docker, Hugging Face Spaces |

---

## Project structure

```
financial_research_agent/
├── agents/
│   ├── market_data_agent.py    # Finnhub: price, market cap, P/E, 52-week range
│   ├── news_agent.py           # NewsAPI: recent headlines
│   ├── sentiment_agent.py      # Loads the LoRA adapter, scores text locally
│   └── reasoning_agent.py      # Groq LLM: synthesizes everything into a report
├── frontend/
│   └── index.html              # Dashboard UI
├── lora-financial-sentiment-adapter/   # Trained LoRA weights (~3.7MB)
├── notebooks/
│   └── lora_financial_sentiment.ipynb  # Training notebook (run on Colab)
├── orchestrator.py             # Ties all agents together
├── api.py                      # FastAPI app, serves both the API and frontend
├── requirements.txt
├── Dockerfile
└── .env.example
```

---

## Running it locally

**1. Clone and set up a virtual environment**
```bash
git clone <your-repo-url>
cd financial_research_agent
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**2. Add your API keys**

Copy `.env.example` to `.env` and fill in:
```
NEWSAPI_KEY=your_newsapi_key       # newsapi.org
GROQ_API_KEY=your_groq_key         # console.groq.com
FINNHUB_API_KEY=your_finnhub_key   # finnhub.io
```
All three have free tiers.

**3. Run**
```bash
uvicorn api:app --reload
```
Visit `http://127.0.0.1:8000` — the frontend is served from the same app.

**Or run the pipeline directly from the terminal**, without the web UI:
```bash
python orchestrator.py
```

---

## Retraining the sentiment model

Open `notebooks/lora_financial_sentiment.ipynb` in Google Colab, set the runtime to a T4 GPU, and run all cells. It downloads the dataset, applies LoRA to `distilbert-base-uncased`, trains, evaluates, and saves the adapter — about 10-15 minutes end to end. Download the resulting `lora-financial-sentiment-adapter/` folder and place it in the project root to use your own retrained version.

---

## Design decisions worth knowing about

- **Relevance filtering:** NewsAPI's relevancy search matches against full article bodies, not just headlines, so it returns articles that only mention the company in passing. The orchestrator filters to headlines that directly mention the company name or ticker before scoring sentiment — a simple, deterministic filter rather than an LLM call, since it runs on every headline in every request.
- **Why not yfinance:** an earlier version used `yfinance`, which scrapes Yahoo Finance rather than calling an official API. It worked locally but broke once deployed, because Yahoo aggressively rate-limits requests from shared cloud IP ranges. Finnhub, an authenticated API, doesn't have this problem — a good example of something that only surfaces once you actually deploy, not in local development.
- **Why a plain orchestrator instead of a framework** (LangGraph, CrewAI, etc.): at this scale, the control flow is simple and linear enough that a framework would add complexity without adding capability. If a future version needed the LLM to dynamically decide *which* agents to call based on the query, that's the point where a framework would start to earn its cost.

---

## Known limitations

- Finnhub's free tier gives same-day price change, not a true 1-month lookback (that requires a paid plan for historical candle data).
- The relevance filter is a simple keyword match, not semantic — it can still miss context-dependent relevance.
- Hosted on a free-tier Hugging Face Space, which sleeps after inactivity (cold start delay on first request).

---

## License

MIT
