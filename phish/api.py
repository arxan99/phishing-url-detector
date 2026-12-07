"""FastAPI service that scores URLs.

    uvicorn phish.api:app --port 8000
    curl -X POST localhost:8000/predict -H 'content-type: application/json' -d '{"url": "http://paypal-account-verify.xyz/login"}'
"""

from __future__ import annotations

import os
from functools import lru_cache

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .data import hostname
from .features import red_flags

MODEL_PATH = os.environ.get("MODEL_PATH", "results/model.joblib")

app = FastAPI(title="Phishing URL Detector", version="0.1.0",
              description="Scores a URL's hostname with an ML model trained on the PhiUSIIL dataset.")


class URLIn(BaseModel):
    url: str = Field(..., min_length=1, max_length=2048, examples=["http://paypal-account-verify.xyz/login"])


class BatchIn(BaseModel):
    urls: list[str] = Field(..., min_length=1, max_length=500)


class Verdict(BaseModel):
    url: str
    host: str
    verdict: str                 # phishing | legitimate | known_site
    phishing_probability: float
    threshold: float
    red_flags: list[str]


@lru_cache(maxsize=1)
def bundle() -> dict:
    return joblib.load(MODEL_PATH)


def _hosts_ok(urls: list[str]) -> list[str]:
    hosts = [hostname(u) for u in urls]
    bad = [u for u, h in zip(urls, hosts, strict=True) if not h]
    if bad:
        raise HTTPException(status_code=422, detail=f"could not find a hostname in: {bad[:3]}")
    return hosts


def score(urls: list[str]) -> list[Verdict]:
    b = bundle()
    hosts = _hosts_ok(urls)
    probs = b["model"].predict(hosts)
    out = []
    for url, host, p in zip(urls, hosts, probs, strict=True):
        known = host.removeprefix("www.") in b["allowlist"]
        verdict = "known_site" if known else ("phishing" if p >= b["threshold"] else "legitimate")
        out.append(Verdict(url=url, host=host, verdict=verdict, phishing_probability=round(float(p), 4),
                           threshold=round(b["threshold"], 4), red_flags=red_flags(url)))
    return out


@app.get("/health")
def health() -> dict:
    b = bundle()
    return {"status": "ok", "allowlist_sites": len(b["allowlist"]), "tranco_list_id": b["tranco_list_id"]}


@app.post("/predict", response_model=Verdict)
def predict(body: URLIn) -> Verdict:
    return score([body.url])[0]


@app.post("/predict/batch", response_model=list[Verdict])
def predict_batch(body: BatchIn) -> list[Verdict]:
    return score(body.urls)
