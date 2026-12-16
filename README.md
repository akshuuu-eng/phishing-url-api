# Phishing URL Detection API

A FastAPI service that classifies URLs as `phishing` or `legit` using a TF-IDF vectorizer and a trained Keras neural network.

## Repository Structure

```
phishing-url-api-main/
├── main.py             # FastAPI application, validation, and endpoints
├── start.sh            # Production startup script (loads .env, uses $PORT or 10000)
├── install.sh          # Linux/macOS installer
├── install.ps1         # Windows PowerShell installer
├── Dockerfile          # Non-root container image with /health check
├── .dockerignore       # Docker build exclusions
├── .env.example        # Environment variable template
├── pyproject.toml      # Project metadata, dependencies & pytest config
├── requirements.txt    # Python dependencies (tensorflow-cpu on Linux)
├── models/
│   ├── .gitkeep
│   ├── phish_detector.h5   # (Provide your trained Keras model)
│   └── vectorizer.pkl      # (Provide your pickled TF-IDF vectorizer)
└── tests/
    └── test_api.py     # API unit tests

```

## Installation

### Linux / macOS

```
./install.sh

```

### Windows (PowerShell)

```
.\install.ps1

```

### Manual Setup

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

```

> **Model Artifacts Required:** Place your trained `phish_detector.h5` and `vectorizer.pkl` inside `models/` (or point `MODEL_PATH` and `VECTORIZER_PATH` to their locations) before starting the live server.

## Configuration

Copy `.env.example` to `.env` to customize runtime settings. Both `main.py` (via `python-dotenv`) and `start.sh` load `.env` automatically:

| Variable | Default | Description | 
| ----- | ----- | ----- | 
| `PORT` | `10000` | Port bound by `start.sh` | 
| `ALLOWED_ORIGINS` | `*` | Comma-separated CORS origins | 
| `MODEL_PATH` | `models/phish_detector.h5` | Path to Keras `.h5` model | 
| `VECTORIZER_PATH` | `models/vectorizer.pkl` | Path to pickled TF-IDF vectorizer | 
| `LOG_LEVEL` | `INFO` | Application logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) | 

## Running the API

**Local / Production script:**

```
source .venv/bin/activate
./start.sh

```

**Development mode (auto-reload):**

```
uvicorn main:app --reload --port 8000

```

**Docker:**
The container runs as a non-root user (`appuser`) and includes a built-in `/health` `HEALTHCHECK`:

```
docker build -t phishing-url-api .
docker run -p 10000:10000 phishing-url-api

```

Once running, interactive Swagger docs are available at `http://localhost:10000/docs` (or port `8000` in dev mode).

## API Endpoints

* `GET /` — Service status message

* `GET /health` — Readiness check (`{"status": "ok", "model_loaded": true}`)

* `POST /predict` — Classify a single URL (1–2048 chars, valid domain or IPv4 host, no internal whitespace)

* `POST /predict/batch` — Classify up to 100 URLs in a single vectorized pass

### Single URL (`POST /predict`)

```
curl -X POST "http://localhost:10000/predict" \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com/login"}'

```

Response:

```
{
  "url": "https://example.com/login",
  "phishing_probability": 0.12,
  "prediction": "legit"
}

```

### Batch URLs (`POST /predict/batch`)

```
curl -X POST "http://localhost:10000/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{"urls": ["https://phish.example.com/login", "https://example.com"]}'

```

Response:

```
{
  "count": 2,
  "results": [
    {
      "url": "https://phish.example.com/login",
      "phishing_probability": 0.91,
      "prediction": "phishing"
    },
    {
      "url": "https://example.com",
      "phishing_probability": 0.08,
      "prediction": "legit"
    }
  ]
}

```

Returns `422` for malformed/oversized URLs and `503` if model artifacts are not loaded.

## Running Tests

```
pip install -e ".[dev]"
pytest -v

```