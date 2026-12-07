import importlib

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(model_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    import phish.api as api
    importlib.reload(api)
    return TestClient(api.app)


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_predict_phishing_and_legit(client):
    bad = client.post("/predict", json={"url": "http://paypal-verify-account.xyz/login"}).json()
    good = client.post("/predict", json={"url": "https://python.org/downloads"}).json()
    assert bad["verdict"] == "phishing" and bad["phishing_probability"] > good["phishing_probability"]
    assert good["verdict"] == "legitimate"
    assert "no HTTPS" in bad["red_flags"]


def test_allowlist_matches_site_not_subdomains(client):
    assert client.post("/predict", json={"url": "https://www.google.com/"}).json()["verdict"] == "known_site"
    assert client.post("/predict", json={"url": "https://evil.google.com.top/"}).json()["verdict"] != "known_site"


def test_batch_and_validation(client):
    r = client.post("/predict/batch", json={"urls": ["github.com", "secure-login-apple.top"]})
    assert r.status_code == 200 and len(r.json()) == 2
    assert client.post("/predict", json={"url": "http://"}).status_code == 422
