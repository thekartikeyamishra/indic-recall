# Search-only site. The model and index are built into the image, so it starts fast, needs no
# volume, and cannot be changed by visitors.
# Build from the project root:  docker build -f deploy/bharatai/Dockerfile -t bharatai-search .
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts/get_e5.py ./scripts/get_e5.py
RUN pip install --no-cache-dir ".[e5]" && python scripts/get_e5.py
COPY deploy/bharatai/schemes.jsonl deploy/bharatai/site.json ./
ENV INDICRECALL_EMBEDDER=e5 \
    INDICRECALL_PUBLIC=1 \
    INDICRECALL_GROUP_BY=scheme \
    INDICRECALL_MIN_SIMILARITY=0.80 \
    INDICRECALL_SITE=/app/site.json \
    PORT=8080
RUN indicrecall add schemes.jsonl && useradd --create-home app && chown -R app data
USER app
EXPOSE 8080
HEALTHCHECK --start-period=20s CMD ["python", "-c", "import os, urllib.request as u; u.urlopen('http://127.0.0.1:' + os.environ['PORT'] + '/health', timeout=3)"]
CMD ["indicrecall", "serve", "--host", "0.0.0.0"]
