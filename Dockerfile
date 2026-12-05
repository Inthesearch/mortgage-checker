# Mortgage Checker: the Streamlit app and its test/eval suites in one image.
# Build:  docker build -t mortgage-checker .
# Run:    docker run --rm -p 8501:8501 --env-file .env mortgage-checker
# Tests:  docker run --rm mortgage-checker python -m pytest -q
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first, so a code change doesn't reinstall everything.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Only what the app, the tests and the evals need. No keys: they come in at run time.
COPY app.py pytest.ini sources.yaml ./
COPY src/ src/
COPY data/ data/
COPY docs/ docs/
COPY evals/ evals/
COPY tests/ tests/

# Run as a normal user, not root.
RUN useradd --create-home --uid 1000 app && chown -R app:app /app
USER app

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"

# LLM_PROVIDER is not set here on purpose: pass it with --env-file or -e.
# The code defaults to ollama; inside Docker that needs OLLAMA_HOST=http://host.docker.internal:11434.
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
