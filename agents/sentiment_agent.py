"""
Sentiment Agent
---------------
Loads the LoRA-fine-tuned sentiment classifier trained in Phase 1 and
uses it to score financial news headlines as positive / negative / neutral.

This does NOT call any external API - it runs the model locally on your
own machine. CPU is fine for inference (unlike training, which is why we
needed a GPU for Phase 1 but not for this).
"""

import os
from dataclasses import dataclass
from typing import List

import torch
from dotenv import load_dotenv
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from peft import PeftModel

load_dotenv()

BASE_MODEL_NAME = "distilbert-base-uncased"
# Point this at wherever you placed the adapter folder you downloaded from Colab.
# Default assumes it sits in the project root, next to this file's parent folder.
ADAPTER_PATH = os.getenv("LORA_ADAPTER_PATH", "./lora-financial-sentiment-adapter")

LABEL_NAMES = ["negative", "neutral", "positive"]  # must match the order used in Phase 1 training

# Loaded once and cached, instead of reloading from disk on every call -
# loading a model is relatively slow, scoring one sentence with an
# already-loaded model is fast.
_tokenizer = None
_model = None


@dataclass
class SentimentResult:
    label: str
    confidence: float


def _load_model():
    global _tokenizer, _model
    if _model is not None:
        return

    if not os.path.isdir(ADAPTER_PATH):
        raise RuntimeError(
            f"Couldn't find the LoRA adapter at '{ADAPTER_PATH}'. "
            "Copy the lora-financial-sentiment-adapter folder you downloaded "
            "from Colab into your project root, or set LORA_ADAPTER_PATH in .env."
        )

    _tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH)

    # Recreate the same base architecture we trained on top of...
    base_model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL_NAME, num_labels=len(LABEL_NAMES)
    )
    # ...then attach the small trained LoRA weights on top of it. This is the
    # inference-time mirror of get_peft_model() from the training notebook -
    # instead of creating new, randomly-initialized adapters, we're loading
    # back the ones you already trained.
    _model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    _model.eval()  # inference mode: turns off dropout and other training-only behavior


def get_sentiment(text: str) -> SentimentResult:
    """Score a single piece of text (e.g. a news headline)."""
    _load_model()

    inputs = _tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
    with torch.no_grad():
        logits = _model(**inputs).logits

    probs = torch.softmax(logits, dim=-1)[0]
    pred_id = int(torch.argmax(probs))

    return SentimentResult(label=LABEL_NAMES[pred_id], confidence=float(probs[pred_id]))


def get_sentiment_batch(texts: List[str]) -> List[SentimentResult]:
    """Convenience wrapper to score a list of headlines at once."""
    return [get_sentiment(t) for t in texts]


if __name__ == "__main__":
    # Manual smoke test: run `python agents/sentiment_agent.py` directly.
    for headline in [
        "Tesla stock surges after record quarterly deliveries beat expectations",
        "Company shares plunge amid regulatory investigation into accounting practices",
        "The firm's board will meet next Tuesday to discuss quarterly results",
    ]:
        result = get_sentiment(headline)
        print(f"{result.label:>9} ({result.confidence:.1%})  |  {headline}")
