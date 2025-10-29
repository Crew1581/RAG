FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY tasks /app/tasks

RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir faiss-cpu fastembed onnxruntime requests python-telegram-bot==20.8

# default command can be overridden in compose
CMD ["python", "tasks/task4/rag_repl.py", "--index-dir", "/app/tasks/task3/index", "--model", "BAAI/bge-base-en-v1.5", "--top-k", "5", "--query", "Что такое Synth Flux?"]
