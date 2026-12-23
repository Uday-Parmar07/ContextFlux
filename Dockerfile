# Non-root gateway with local token counting and no baked-in credentials.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src/contextflux/ ./src/contextflux/
RUN python -m pip install --no-cache-dir '.[tokens]' \
    && useradd --system --no-create-home --uid 10001 contextflux

USER contextflux
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=2).close()"]
CMD ["python", "-m", "uvicorn", "contextflux.gateway.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
