
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Install application dependencies
COPY requirements-serve.txt .

RUN pip install --no-cache-dir -r requirements-serve.txt

# Install CPU-only PyTorch
RUN pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cpu

# Copy backend and model source code
COPY app/ ./app/
COPY src/ ./src/

# Production model files are supplied by GitHub Actions
# Download the model from the GitHub release
ARG MODEL_URL=https://github.com/sivalatejasri-dot/TicketRouter_EL/releases/download/model-v1.0.0/ticketrouter-model-v1.zip
RUN python -c "import urllib.request, zipfile; urllib.request.urlretrieve('${MODEL_URL}', '/tmp/m.zip'); zipfile.ZipFile('/tmp/m.zip').extractall('models')" \
 && rm /tmp/m.zip \
 && test -f models/config.json && test -f models/model.pt && test -f models/featurizer.json

# Render provides PORT at runtime
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
