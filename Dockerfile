FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    USE_LOCAL_CLASSIFIER=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Patch Streamlit's static index.html & favicon so link previews (LinkedIn, Slack, etc.)
# show "Contract Copilot" and our custom icon instead of "Streamlit".
RUN python scripts/patch_meta.py

# Fetch the v2.1 quantized INT8 ONNX classifier (~67 MB) from GitHub Releases at build time
# so model binaries stay out of Git history. Set MODEL_URL="" to build v1.1 without ONNX.
ARG MODEL_URL="https://github.com/bonddenisyo/Contract_helper/releases/download/v2.1-model/cuad_classifier_v2.1.zip"
RUN if [ -n "$MODEL_URL" ]; then \
      python -c "import os, pathlib, urllib.request, zipfile; \
        url = os.environ.get('MODEL_URL') or '$MODEL_URL'; \
        urllib.request.urlretrieve(url, '/tmp/cuad_classifier.zip'); \
        pathlib.Path('/app/models').mkdir(parents=True, exist_ok=True); \
        zipfile.ZipFile('/tmp/cuad_classifier.zip').extractall('/app/models')" && \
      rm -f /tmp/cuad_classifier.zip; \
    fi

# Run as a non-root user; the audit log lives in /app/data.
RUN useradd --create-home appuser && mkdir -p /app/data && chown -R appuser /app
USER appuser

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\",\"8080\")}/_stcore/health')" || exit 1

CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0"]
