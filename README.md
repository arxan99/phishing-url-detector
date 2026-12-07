# Phishing URL Detector

A machine-learning model that scores URLs for phishing, served as a FastAPI service in Docker.

It is also a case study in a common trap: **a 99.7%-accurate phishing model that is useless in practice**. Below is how
that model is found out, and how the shipped model is evaluated so its numbers mean something.

```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
     -d '{"url": "http://paypal.com.verify-acct.top/login"}'
```
```json
{
  "url": "http://paypal.com.verify-acct.top/login",
  "host": "paypal.com.verify-acct.top",
  "verdict": "phishing",
  "phishing_probability": 0.9992,
  "threshold": 0.5764,
  "red_flags": ["brand name used outside its own domain", "login/verify-style words in the host", "no HTTPS"]
}
```

## Results

The test set has 50,691 hostnames (23,680 phishing). It is split by registered domain, so no website has URLs in both
training and test.

The **real-world false-alarm rate** is measured on 8,411 popular, legitimate sites that no model trained on: Tranco
ranks 10,001–20,000, minus any domain in the dataset. The subdomain version adds a common subdomain to each site, for
example `mail.` or `accounts.`.

| Model | Accuracy | Precision | Recall | ROC-AUC | False alarms, popular sites | False alarms, their subdomains |
| --- | --- | --- | --- | --- | --- | --- |
| 1. Naive: raw URL, random split | 99.7% | 99.99% | 99.4% | 0.999 | **99.3%** | not tested |
| 2. Hostname only, grouped split | 89.9% | 97.1% | 80.8% | 0.946 | 16.6% | 86.8% |
| 3. + popular domains as training data | 86.0% | 99.6% | 70.4% | 0.934 | 0.86% | 0.10% |
| **4. Shipped: + tuned threshold + top-site allowlist** | **85.3%** | **99.8%** | **68.8%** | **0.934** | **0.52%** | **0.08%** |

**The shipped model** flags about 69% of phishing hosts. When it does flag one, it is right 99.8% of the time, and it
raises false alarms on about 1 in 200 popular real sites. Lowering the threshold to 0.30 catches 77.5% of phishing hosts,
at the cost of more false alarms. For a tool that warns people, precision matters most: a warning that is usually wrong
gets ignored.

### Why the 99.7% model is wrong

In the PhiUSIIL dataset, **every one of the 134,850 legitimate URLs is a bare `https://www.<domain>` homepage**. Phishing
URLs have paths, use `http://` or lack `www.`. A model trained on raw URLs learns that formatting, not phishing:

| URL (all legitimate) | Naive model's phishing probability |
| --- | --- |
| `https://accounts.google.com/signin` | 1.00 |
| `https://github.com/arxan99` | 1.00 |
| `http://example.com` | 1.00 |
| `https://onlinesbi.sbi/` | 0.98 |
| `https://en.wikipedia.org/wiki/Phishing` | 0.91 |

Written as `https://<site>/`, 99.3% of the popular test sites are flagged. Written as `https://www.<site>`, only 0.07%
are. Same sites, different formatting.

### What each fix addressed

- **Hostname only (model 2).** Every URL is reduced to its hostname: no scheme, no `www.`, no path. Train and test are
  split by registered domain. Accuracy drops to an honest 90%. But the model flagged 17% of popular sites and 87% of
  their subdomains, because the dataset's legitimate sites are mostly small, have no subdomains, and never include big
  brands, while phishing URLs constantly copy brand names.
- **Popular domains as training data (model 3).** I added 134,241 legitimate hostnames from Tranco ranks 20,001–120,000,
  half of them with a common subdomain such as `mail.`, `accounts.` or `docs.`. False alarms fell from 17% to 0.9%. Recall
  dropped 10 points, a trade I accepted.
- **Threshold and allowlist (model 4).**
  - The alert threshold is tuned on a separate validation band (Tranco ranks 130,001–140,000) for at most 1% false alarms.
    It is never tuned on the reported numbers.
  - The Tranco top 10,000 sites are allowlisted, but only the site itself (`google.com`, `www.google.com`), never its
    subdomains. An earlier version trusted subdomains of top sites too, and 379 test phishing hosts walked straight
    through on site builders like `myportfolio.com` and `godaddysites.com`, which give subdomains to anyone. With
    exact-site matching that fell to 18. Most of those are legitimate services that phishing kits use, such as IP-lookup
    APIs (`ip-api.com`, `ipinfo.io`), file and link sharing (`mediafire.com`, `1drv.ms`, `linktr.ee`) and dynamic DNS.
    The site itself is not a phishing page there, so this is closer to label noise than a missed attack.

## How it works

```
URL ─► hostname ─► top-10k site? ── yes ─► "known_site"
       (no scheme,      │
        www., path)     no
                        ▼
              ┌─ logistic regression on character 2–5-grams ─┐
              │                                              ├─ average ─► ≥ threshold? ─► phishing / legitimate
              └─ XGBoost on 17 hostname features + TLD ──────┘
URL ─► red flags (IP host, '@' trick, punycode, brand outside its domain, free hosting, shortener, no HTTPS, …)
```

- **Character n-grams** capture look-alike and keyword patterns (`paypa1`, `-verify-`, `secure-login`).
- **Hand-crafted features** (see [`phish/features.py`](phish/features.py)): length, number of labels, digits, hyphens,
  entropy, longest consonant run, IP host, punycode, brand name outside its own registered domain, login/verify words,
  free hosting platform, and the TLD.
- **Red flags** are rule-based explanations returned with every verdict. They help a person understand the score but
  are not model inputs.
- **Hosting platforms** (`web.app`, `github.io`, `pages.dev`, ...) are handled with the private section of the Public
  Suffix List, so `evil.web.app` is treated as its own site and never inherits `web.app`'s reputation.

## Known limitations

- **Hostname only.** The model does not fetch the page. Phishing on a legitimate but compromised site, or in a path on
  a trusted host, is invisible to it.
- **Personal pages on hosting platforms score high.** `arxan99.github.io` scores 0.98, because github.io subdomains are
  common in the phishing data. A few legitimate subdomains are also flagged, for example `outlook.live.com` (0.78).
- **The dataset is a snapshot.** PhiUSIIL was collected in 2023. Phishing domains change constantly, so a real
  deployment would retrain on fresh feeds such as PhishTank or OpenPhish.
- **The subdomain test is constructed.** It adds common subdomains to real popular sites, so it is a sanity check, not
  a measurement on observed traffic.

## Data

- **PhiUSIIL Phishing URL Dataset**: A. Prasad and S. Chandra, *Computers & Security* 136 (2024) 103545,
  doi:10.1016/j.cose.2023.103545. UCI Machine Learning Repository, dataset 967, licence CC BY 4.0. It has 235,795 URLs.
  After reducing them to hostnames and removing duplicates and hosts labelled both ways: 219,036 hostnames (84,244
  phishing).
- **Tranco top-sites list**, list ID `8PN5V` (generated 2026-12-06) from [tranco-list.eu](https://tranco-list.eu).
  V. Le Pochat et al., "Tranco: A Research-Oriented Top Sites Ranking Hardened Against Manipulation", NDSS 2019.

Neither dataset is stored in this repo. `python -m phish.data data/` downloads both.

## Quick start

```bash
pip install -e ".[dev]"

python -m phish.data data/            # download PhiUSIIL + Tranco
python -m phish.train data/ results/  # all four experiments -> results/metrics.json, results/model.joblib (~3 min)

uvicorn phish.api:app --port 8000     # then open http://localhost:8000/docs
```

Docker (the build downloads both datasets and trains the model, about 4 minutes):

```bash
docker build -t phishing-url-detector .
docker run -p 8000:8000 phishing-url-detector
```

API:

| Method | Path | Body | Returns |
| --- | --- | --- | --- |
| GET | `/health` | | status, allowlist size, Tranco list ID |
| POST | `/predict` | `{"url": "..."}` | verdict, probability, threshold, red flags |
| POST | `/predict/batch` | `{"urls": ["...", "..."]}` (up to 500) | a list of verdicts |

## Project layout

```
phish/data.py       download, hostname normalisation, registered-domain and platform-aware site extraction
phish/features.py   hostname features and red-flag explanations
phish/model.py      HostModel: char n-gram logistic regression + XGBoost, averaged
phish/train.py      the four experiments, threshold tuning and the final model
phish/api.py        FastAPI service
tests/              feature, training-helper and API tests (a tiny model is trained in the test fixture)
```

## Tests

```bash
pytest -q
```

CI runs lint and tests on Python 3.10 and 3.12, then builds the Docker image and smoke-tests the running container.
