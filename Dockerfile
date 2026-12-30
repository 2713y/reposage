FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/backend

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

COPY pyproject.toml uv.lock README.md ./
COPY backend ./backend
COPY scripts ./scripts

RUN uv sync --frozen --no-dev

RUN git clone --depth 1 https://github.com/encode/httpx.git /app/workspace/httpx \
    && rm -rf /app/workspace/httpx/.git

EXPOSE 8000

CMD ["uv", "run", "python", "scripts/start_prod.py"]
