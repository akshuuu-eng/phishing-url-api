from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse
import logging
import os
import pickle
import re

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from pydantic import BaseModel, Field, field_validator

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("phishing_url_api")

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
_DOMAIN_OR_IP_RE = re.compile(r"^[A-Za-z0-9.-]+\.[A-Za-z]{2,}$|^(\d{1,3}\.){3}\d{1,3}$")


def _resolve_artifact(env_var: str, filename: str) -> Path:
    custom = os.getenv(env_var)
    if custom:
        return Path(custom)
    in_models = MODELS_DIR / filename
    if in_models.exists():
        return in_models
    return BASE_DIR / filename


MODEL_PATH = _resolve_artifact("MODEL_PATH", "phish_detector.h5")
VECTORIZER_PATH = _resolve_artifact("VECTORIZER_PATH", "vectorizer.pkl")

ml_state = {"model": None, "vectorizer": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = _resolve_artifact("MODEL_PATH", "phish_detector.h5")
    vectorizer_path = _resolve_artifact("VECTORIZER_PATH", "vectorizer.pkl")

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}. Place phish_detector.h5 in models/ or set MODEL_PATH."
        )
    if not vectorizer_path.exists():
        raise FileNotFoundError(
            f"Vectorizer file not found: {vectorizer_path}. Place vectorizer.pkl in models/ or set VECTORIZER_PATH."
        )

    try:
        import tensorflow as tf
        ml_state["model"] = tf.keras.models.load_model(model_path)
    except Exception as exc:
        logger.exception("Failed to load Keras model from %s", model_path)
        raise RuntimeError(f"Failed to load Keras model from {model_path}: {exc}") from exc

    try:
        with open(vectorizer_path, "rb") as f:
            ml_state["vectorizer"] = pickle.load(f)
    except Exception as exc:
        logger.exception("Failed to load vectorizer from %s", vectorizer_path)
        raise RuntimeError(f"Failed to load vectorizer from {vectorizer_path}: {exc}") from exc

    logger.info("Loaded model and vectorizer successfully.")
    try:
        yield
    finally:
        ml_state.clear()


app = FastAPI(
    title="Phishing URL Detection API",
    version="1.0.0",
    lifespan=lifespan,
)

raw_origins = os.getenv("ALLOWED_ORIGINS", "*")
allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]
allow_credentials = "*" not in allowed_origins

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _validate_url_string(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("URL must not be empty or whitespace")
    if len(cleaned) > 2048:
        raise ValueError("URL must not exceed 2048 characters")
    if any(ch.isspace() for ch in cleaned):
        raise ValueError("URL must not contain internal whitespace")

    parsed = urlparse(cleaned if "://" in cleaned else f"http://{cleaned}")
    host = (parsed.hostname or "").strip(".")
    if not host or not _DOMAIN_OR_IP_RE.match(host):
        raise ValueError("URL must contain a valid domain or IPv4 host")
    return cleaned


class URLInput(BaseModel):
    url: str = Field(..., min_length=1, max_length=2048)

    @field_validator("url")
    @classmethod
    def url_must_be_valid(cls, value: str) -> str:
        return _validate_url_string(value)


class BatchURLInput(BaseModel):
    urls: list[str] = Field(..., min_length=1, max_length=100)

    @field_validator("urls")
    @classmethod
    def urls_must_be_valid(cls, values: list[str]) -> list[str]:
        return [_validate_url_string(v) for v in values]


def _score_urls(urls: list[str]) -> list[float]:
    model = ml_state.get("model")
    vectorizer = ml_state.get("vectorizer")
    if model is None or vectorizer is None:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded")

    features = vectorizer.transform(urls).toarray().astype(np.float32, copy=False)
    # Prefer direct call for Keras models (lower overhead than .predict on small batches)
    if hasattr(model, "predict"):
        raw_preds = model.predict(features, verbose=0)
    else:
        raw_preds = model(features, training=False)
    arr = np.asarray(raw_preds, dtype=np.float32).reshape(-1)
    return [float(p) for p in arr]


@app.post("/predict")
def predict(data: URLInput):
    prediction = _score_urls([data.url])[0]
    result = "phishing" if prediction > 0.5 else "legit"

    return {
        "url": data.url,
        "phishing_probability": prediction,
        "prediction": result,
    }


@app.post("/predict/batch")
def predict_batch(data: BatchURLInput):
    probs = _score_urls(data.urls)
    results = [
        {
            "url": url,
            "phishing_probability": prob,
            "prediction": "phishing" if prob > 0.5 else "legit",
        }
        for url, prob in zip(data.urls, probs)
    ]
    return {"count": len(results), "results": results}


@app.get("/health")
def health():
    loaded = ml_state.get("model") is not None and ml_state.get("vectorizer") is not None
    return {"status": "ok" if loaded else "loading", "model_loaded": loaded}


@app.get("/")
def home():
    return {"message": "Phishing URL Detection API is running!"}
