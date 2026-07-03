# Hugging Face Spaces (Docker SDK) runs whatever this file describes.
# We're just packaging up the same app you've been running locally with
# `uvicorn api:app` - nothing about the code changes for deployment,
# only how it gets started.

FROM python:3.11-slim

WORKDIR /app

# Copy dependency list first and install - Docker caches this layer, so
# rebuilds are fast when you only change your Python code, not your
# dependencies.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Now copy everything else: agents/, frontend/, api.py, orchestrator.py,
# and the lora-financial-sentiment-adapter/ folder with your trained model.
COPY . .

# Hugging Face Spaces expects the app to listen on port 7860.
EXPOSE 7860

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "7860"]
