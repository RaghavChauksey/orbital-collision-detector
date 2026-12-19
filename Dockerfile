FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install runtime dependencies first for better layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source (data/ and secrets excluded by .dockerignore)
COPY config.py ./
COPY src/ ./src/
COPY api/ ./api/
COPY dashboard/ ./dashboard/
RUN mkdir -p /app/data /app/models

EXPOSE 8000 8501

# Default command runs the FastAPI service (overridden for dashboard in docker-compose.yml)
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
