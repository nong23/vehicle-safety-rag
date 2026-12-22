# The app and its one-time setup job (see docker-compose.yml). Ollama runs on the host.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# Dependencies first, in their own layer, so a code change doesn't reinstall them.
COPY pyproject.toml ./
RUN mkdir -p src/vsrag && touch src/vsrag/__init__.py && pip install . && pip uninstall -y vsrag

COPY src ./src
RUN pip install --no-deps .

# NHTSA downloads and the embedding model are cached in /app/data (a volume).
EXPOSE 8000
CMD ["uvicorn", "vsrag.api:app", "--host", "0.0.0.0", "--port", "8000"]
