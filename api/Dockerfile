# Build from the repository root:  docker build -f api/Dockerfile .
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]"
# The fixed income engine, pinned to a release tag of its public repository.
ARG BONDLAB_VERSION=v0.3.1
RUN pip install --no-cache-dir "bondlab @ https://github.com/blessedshoh/bondlab/archive/refs/tags/${BONDLAB_VERSION}.tar.gz"
# The backtest lab, pinned to a release tag. --no-deps: its only heavy dependency is bondlab,
# already installed above at its own pin, so pip must not resolve a second copy.
ARG BACKTESTLAB_VERSION=v0.1.0
RUN pip install --no-cache-dir --no-deps "backtestlab @ https://github.com/blessedshoh/backtestlab/archive/refs/tags/${BACKTESTLAB_VERSION}.tar.gz"
# --no-deps skips version floors, so check the whole set resolves.
RUN pip check

COPY api ./api

EXPOSE 8080
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8080"]
