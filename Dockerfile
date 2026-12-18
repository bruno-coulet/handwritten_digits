FROM python:3.12-slim

# Copie uniquement le binaire uv depuis l'image officielle
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONPATH=/app/src

WORKDIR /app

# Installation des dépendances d'abord (meilleur cache Docker)
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

# Copie du code applicatif (et plus tard checkpoints/ si embarqué dans l'image)
COPY README.md ./
COPY src/ ./src/
RUN uv sync --locked --no-dev

EXPOSE 8080

CMD ["uv", "run", "--no-sync", "gunicorn", "-b", "0.0.0.0:8080", "handwritten_digits.app:app"]