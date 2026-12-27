FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DATA_DIR=/app/app_data \
    API_BASE_URL=http://127.0.0.1:8000 \
    PORT=7860

WORKDIR /app

COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

COPY config.py start.sh ./
RUN chmod +x /app/start.sh
COPY src/ ./src/
COPY api/ ./api/
COPY dashboard/ ./dashboard/
COPY docs/ ./docs/
COPY app_data/ ./app_data/

EXPOSE 7860

CMD ["/app/start.sh"]
