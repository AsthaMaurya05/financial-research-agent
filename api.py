"""
API
---
Wraps the orchestrator in a FastAPI web service. This is what turns
your project from "a script I run in a terminal" into "a service a
frontend, or anyone else, can call" - the same shape as how this would
actually be deployed in a real product.

Run with:
    uvicorn api:app --reload

Then visit http://127.0.0.1:8000/docs for an interactive API explorer
that FastAPI generates automatically - useful for testing without a
frontend at all.
"""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from orchestrator import run_research

app = FastAPI(title="Financial Research Agent")

# CORS: kept permissive since the frontend is now served from this same
# app anyway (same-origin requests don't even need CORS) - this just
# covers the case of testing the API directly from a different origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ResearchRequest(BaseModel):
    ticker: str
    company_name: str


@app.get("/health")
def health():
    """Simple endpoint to confirm the API is up - useful for deployment checks."""
    return {"status": "ok"}


@app.post("/research")
def research(req: ResearchRequest):
    """
    Run the full agent pipeline for a given ticker + company name and
    return everything it produced as JSON: market data, per-headline
    sentiment, and the final synthesized report.
    """
    try:
        return run_research(req.ticker.strip().upper(), req.company_name.strip())
    except Exception as e:
        # Anything that goes wrong inside the pipeline (bad ticker, API
        # rate limit, etc.) becomes a proper HTTP error instead of a raw
        # Python traceback leaking to whoever's calling this.
        raise HTTPException(status_code=500, detail=str(e))


# Serve the frontend from the same app, at the root path. This means
# locally AND once deployed, there's exactly one URL for the whole
# project - no separate frontend host, no cross-origin requests to
# worry about. StaticFiles(html=True) automatically serves index.html
# when someone visits "/".
frontend_path = Path(__file__).parent / "frontend"
app.mount("/", StaticFiles(directory=frontend_path, html=True), name="frontend")