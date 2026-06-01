FROM python:3.11-slim

WORKDIR /app

# Install system deps (curl for health checks, tzdata for timezone)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    tzdata \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application
COPY main_bot.py .

# Expose port (default 7860 for HF Spaces, Render injects its own PORT)
EXPOSE 7860

# Health check — pings every 60s, keeps the process alive on free-tier platforms
HEALTHCHECK --interval=60s --timeout=10s --start-period=15s --retries=3 \
  CMD curl -fsS http://localhost:${PORT:-7860}/health || exit 1

# Run with uvicorn directly (more reliable than python main_bot.py for containers)
CMD ["sh", "-c", "uvicorn main_bot:app --host 0.0.0.0 --port ${PORT:-7860} --log-level info"]
