# syntax=docker/dockerfile:1

# ---------------------------------------------------------------------------
# Builder: install the Python dependencies into an isolated virtualenv.
# ---------------------------------------------------------------------------
FROM python:3.10.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Bake the NLTK "stopwords" corpus into the image so the container never needs
# network access at start-up (see ensure_stopwords in src/text_preprocessing.py).
RUN python -m nltk.downloader -d /usr/share/nltk_data stopwords

# ---------------------------------------------------------------------------
# Runtime: copy the virtualenv and the application code only.
# ---------------------------------------------------------------------------
FROM python:3.10.12-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NLTK_DATA=/usr/share/nltk_data \
    TF_CPP_MIN_LOG_LEVEL=2

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /usr/share/nltk_data /usr/share/nltk_data

COPY main.py ./
COPY src/ ./src/
COPY model_files/ ./model_files/

# model.keras is not versioned: it is expected either in model_files/ (copied
# above, when present) or mounted here as a volume. See README section 5.
RUN mkdir -p /app/_local_model_files

RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/').read()"

# Same entry point as the published ghcr.io/lamjoun/tweetsentimentapi image.
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
