FROM python:3.12-slim AS train
WORKDIR /app
COPY pyproject.toml README.md ./
COPY phish ./phish
RUN pip install --no-cache-dir .
# downloads PhiUSIIL + Tranco and trains the model (~3-4 minutes)
RUN python -m phish.data data && python -m phish.train data results

FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY phish ./phish
RUN pip install --no-cache-dir .
COPY --from=train /app/results/model.joblib ./results/model.joblib

RUN useradd --create-home appuser
USER appuser

ENV MODEL_PATH=/app/results/model.joblib
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "phish.api:app", "--host", "0.0.0.0", "--port", "8000"]
