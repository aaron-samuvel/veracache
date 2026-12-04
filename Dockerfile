FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 FASTEMBED_CACHE_PATH=/app/.models
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY veracache ./veracache
COPY results/calibration.json ./results/calibration.json
# pre-download the embedding model so the container starts offline
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/all-MiniLM-L6-v2')"
RUN useradd -m vc && chown -R vc /app
USER vc
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import httpx,sys; sys.exit(httpx.get('http://127.0.0.1:8000/health').status_code!=200)"
CMD ["python", "-m", "veracache.app"]
