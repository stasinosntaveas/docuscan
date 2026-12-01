# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DOCUSCAN_MODEL_DIR=/opt/docuscan/models \
    DOCUSCAN_DATABASE_URL=sqlite:////data/docuscan.db \
    DOCUSCAN_STORAGE_DIR=/data/files

RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng tesseract-ocr-osd fonts-dejavu-core libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[postgres]"

# Bake the trained models into the image so containers start instantly and identically.
RUN DOCUSCAN_SECRET_KEY=build docuscan train --docs 4000 --model-dir "$DOCUSCAN_MODEL_DIR"

RUN useradd --create-home --uid 10001 docuscan && mkdir -p /data && chown docuscan /data
USER docuscan
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')" || exit 1
CMD ["docuscan", "serve", "--host", "0.0.0.0", "--port", "8000"]
