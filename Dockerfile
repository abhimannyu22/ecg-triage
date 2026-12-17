# ECG Triage API: FastAPI + ONNX Runtime on the CPU. No PyTorch, no dataset.
#   docker build -t ecg-triage .
#   docker run -p 8000:8000 ecg-triage        then open http://localhost:8000/docs
FROM python:3.13-slim

LABEL org.opencontainers.image.source="https://github.com/abhimannyu22/ecg-triage" \
      org.opencontainers.image.description="ECG Triage API (research and educational use only, not a medical device)" \
      org.opencontainers.image.licenses="CC-BY-4.0"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# 1. Pinned libraries first, so this layer is cached when only our code changes.
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

# 2. Our package (its dependencies are already installed above).
COPY pyproject.toml .
COPY src ./src
RUN pip install --no-deps . && rm -rf src build

# 3. The model and the example ECGs. The build fails if the model is not the released one.
COPY web/model/ecg_int8.onnx model/ecg_int8.onnx
COPY samples ./samples
RUN echo "edad0840d24d74afb1a4442f282e8e6d2df1cad5f55f8312737318ccdde57247  model/ecg_int8.onnx" | sha256sum --check

ENV ECG_TRIAGE_MODEL=/app/model/ecg_int8.onnx \
    ECG_TRIAGE_SAMPLES=/app/samples

# 4. Run as an ordinary user, not root.
RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "ecg_triage.api:app", "--host", "0.0.0.0", "--port", "8000"]
