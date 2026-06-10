FROM python:3.11-slim

# Create a non-root user as recommended by HF Spaces docs
RUN useradd -m -u 1000 user && \
    apt-get update && apt-get install -y --no-install-recommends curl tzdata && \
    rm -rf /var/lib/apt/lists/*

USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR $HOME/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY --chown=user main_bot.py dashboard.html .

ENV PORT=7860
EXPOSE 7860

# Extended start-period: Capital.com login + scheduler init can take time
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=5 \
  CMD curl -f http://localhost:${PORT}/health || exit 1

CMD uvicorn main_bot:app --host 0.0.0.0 --port ${PORT} --log-level info --timeout-keep-alive 75
