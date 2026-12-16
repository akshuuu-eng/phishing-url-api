import asyncio
import numpy as np
from fastapi.testclient import TestClient
import main


class DummyVectorizer:
    def transform(self, urls):
        class _Arr:
            def toarray(self_inner):
                return np.array([[0.5, 0.5] for _ in urls], dtype=np.float32)
        return _Arr()


class DummyModel:
    def __init__(self, probs=None):
        self.probs = probs

    def predict(self, features, verbose=0):
        if self.probs is not None:
            return np.array([[p] for p in self.probs[:len(features)]], dtype=np.float32)
        return np.array([[0.85] for _ in range(len(features))], dtype=np.float32)


def test_home_and_health():
    main.ml_state["model"] = DummyModel()
    main.ml_state["vectorizer"] = DummyVectorizer()
    client = TestClient(main.app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "running" in r_home.json()["message"].lower()

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["model_loaded"] is True


def test_health_and_predict_when_unloaded():
    main.ml_state["model"] = None
    main.ml_state["vectorizer"] = None
    client = TestClient(main.app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json() == {"status": "loading", "model_loaded": False}

    r_pred = client.post("/predict", json={"url": "https://example.com"})
    assert r_pred.status_code == 503


def test_predict_phishing_legit_and_boundary():
    main.ml_state["vectorizer"] = DummyVectorizer()
    client = TestClient(main.app)

    main.ml_state["model"] = DummyModel([0.85])
    r_phish = client.post("/predict", json={"url": "https://phish.example.com"})
    assert r_phish.status_code == 200
    assert r_phish.json()["prediction"] == "phishing"
    assert abs(r_phish.json()["phishing_probability"] - 0.85) < 1e-5

    main.ml_state["model"] = DummyModel([0.15])
    r_legit = client.post("/predict", json={"url": "https://legit.example.com"})
    assert r_legit.status_code == 200
    assert r_legit.json()["prediction"] == "legit"

    main.ml_state["model"] = DummyModel([0.5])
    r_boundary = client.post("/predict", json={"url": "https://boundary.example.com"})
    assert r_boundary.status_code == 200
    assert r_boundary.json()["prediction"] == "legit"


def test_url_validation_rejects_invalid_inputs():
    main.ml_state["model"] = DummyModel()
    main.ml_state["vectorizer"] = DummyVectorizer()
    client = TestClient(main.app)

    for bad_url in ["   ", "not a url", "https://bad url.com", "a" * 2049, "localhost"]:
        r_bad = client.post("/predict", json={"url": bad_url})
        assert r_bad.status_code == 422, f"Expected 422 for {bad_url!r}, got {r_bad.status_code}"


def test_predict_batch():
    main.ml_state["model"] = DummyModel([0.9, 0.2])
    main.ml_state["vectorizer"] = DummyVectorizer()
    client = TestClient(main.app)

    r_batch = client.post("/predict/batch", json={"urls": ["https://evil.example.com", "https://safe.example.com"]})
    assert r_batch.status_code == 200
    body = r_batch.json()
    assert body["count"] == 2
    assert body["results"][0]["prediction"] == "phishing"
    assert body["results"][1]["prediction"] == "legit"

    r_empty = client.post("/predict/batch", json={"urls": []})
    assert r_empty.status_code == 422


def test_lifespan_raises_when_artifacts_missing(monkeypatch=None):
    async def _run():
        async with main.lifespan(main.app):
            pass

    raised = False
    try:
        asyncio.run(_run())
    except FileNotFoundError:
        raised = True
    assert raised, "Expected FileNotFoundError when model artifacts are missing"
