"""Train the phishing URL models and run every evaluation reported in the README.

Experiments, in the order the README tells them:

1. naive      - character n-grams of the raw URL, random split. Scores ~99.7% but has
                learned dataset shortcuts (see README), so it is evaluated, never shipped.
2. host_only  - the same idea on the normalised hostname, split by registered domain.
3. augmented  - adds popular real domains (Tranco ranks 20,001-120,000) as extra legitimate
                examples, because PhiUSIIL's legitimate set contains almost no well-known sites.
                Half of them get a common subdomain (mail., accounts., docs., ...), because the
                PhiUSIIL legitimate set has almost no subdomains and the model would flag any.
4. shipped    - augmented models with a tuned alert threshold, plus an allowlist of the Tranco top
                10,000 sites. The allowlist matches the site itself (google.com, www.google.com) and
                never its subdomains, because site builders and cloud hosts hand out subdomains to
                anyone. Subdomains are always scored by the model.

The alert threshold is tuned on a separate validation band of popular sites (Tranco ranks
130,001-140,000) to allow at most 1% false alarms, so it is not tuned on the reported numbers.

Real-world false-alarm check: Tranco ranks 10,001-20,000 are never used for training or the
allowlist. Every model is scored on them; all are real, popular, legitimate sites.

    python -m phish.train data/ results/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .data import CSV, load, load_tranco, registered_domain, site
from .model import HostModel, char_vectorizer

SEED = 7
ALLOWLIST_SIZE = 10_000
FPR_BAND = (10_000, 20_000)          # held-out popular sites, for the real-world false-alarm rate
AUGMENT_BAND = (20_000, 120_000)     # extra legitimate training examples
COMMON_SUBDOMAINS = ["mail", "m", "accounts", "login", "account", "docs", "support", "help", "shop", "blog", "en", "app",
                     "api", "my", "secure", "portal", "news", "store", "web", "auth", "id", "signin", "drive", "maps",
                     "cloud", "dev", "static", "cdn", "pay", "checkout", "community", "forum", "careers", "status"]
VALIDATION_BAND = (130_000, 140_000)  # popular sites used only to tune the alert threshold
TARGET_FALSE_ALARM_RATE = 0.01
SUBDOMAIN_SHARE = 0.5
PROBES = ["https://accounts.google.com/signin", "https://github.com/arxan99", "https://en.wikipedia.org/wiki/Phishing",
          "http://example.com", "https://www.amazon.in/gp/cart", "https://onlinesbi.sbi/"]


# --------------------------------------------------------------------------- metrics

def scores(y, p, threshold: float = 0.5) -> dict:
    yhat = (np.asarray(p) >= threshold).astype(int)
    return {"accuracy": round(accuracy_score(y, yhat), 4), "precision": round(precision_score(y, yhat), 4),
            "recall": round(recall_score(y, yhat), 4), "f1": round(f1_score(y, yhat), 4),
            "roc_auc": round(roc_auc_score(y, p), 4)}


def false_alarm_rate(p, threshold: float = 0.5) -> float:
    return round(float((np.asarray(p) >= threshold).mean()), 4)


# --------------------------------------------------------------------------- helpers

def with_subdomains(domains, seed: int = SEED) -> list[str]:
    """Each domain, plus a common-subdomain variant for SUBDOMAIN_SHARE of them."""
    rng = np.random.default_rng(seed)
    out = list(domains)
    for d in domains:
        if rng.random() < SUBDOMAIN_SHARE:
            out.append(f"{rng.choice(COMMON_SUBDOMAINS)}.{d}")
    return out


def subdomain_variants(domains, seed: int = SEED + 1) -> list[str]:
    rng = np.random.default_rng(seed)
    return [f"{rng.choice(COMMON_SUBDOMAINS)}.{d}" for d in domains]


def allowlisted(hosts, allowlist: set[str]) -> np.ndarray:
    """True only for the allowlisted site itself or its www. form, never other subdomains."""
    return np.array([(h.removeprefix("www.")) in allowlist for h in hosts])


def tune_threshold(model: HostModel, val_hosts: list[str]) -> float:
    """Lowest threshold that flags at most TARGET_FALSE_ALARM_RATE of the validation sites."""
    return float(np.quantile(model.predict(val_hosts), 1 - TARGET_FALSE_ALARM_RATE))


# --------------------------------------------------------------------------- experiments

def train(data_dir: str | Path, out_dir: str | Path) -> dict:
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics: dict = {}

    tranco = load_tranco(data_dir / "tranco.csv")
    top_sites = set(tranco.iloc[:ALLOWLIST_SIZE].map(site))
    df = load(data_dir / CSV)
    metrics["data"] = {"hosts": len(df), "phishing": int(df["phishing"].sum()), "legitimate": int((df["phishing"] == 0).sum()),
                       "registered_domains": int(df["domain"].nunique())}

    # Popular, legitimate sites the models never see in training: the real-world false-alarm test.
    known = set(df["domain"])
    fpr_hosts = tranco.iloc[FPR_BAND[0]:FPR_BAND[1]]
    fpr_hosts = fpr_hosts[~fpr_hosts.map(registered_domain).isin(known)].tolist()
    fpr_sub_hosts = subdomain_variants(fpr_hosts)
    val_hosts = tranco.iloc[VALIDATION_BAND[0]:VALIDATION_BAND[1]]
    val_hosts = with_subdomains(val_hosts[~val_hosts.map(registered_domain).isin(known)].tolist(), seed=SEED + 2)

    # 1. naive: raw URLs, random split
    raw = pd.read_csv(data_dir / CSV, usecols=["URL", "label"])
    raw_tr, raw_te = train_test_split(raw, test_size=0.2, random_state=SEED, stratify=raw["label"])
    vec = char_vectorizer("char")
    naive = LogisticRegression(max_iter=2000, C=4).fit(vec.fit_transform(raw_tr["URL"]), 1 - raw_tr["label"])
    metrics["naive"] = {
        "test": scores(1 - raw_te["label"], naive.predict_proba(vec.transform(raw_te["URL"]))[:, 1]),
        # same popular sites written the way most real links look (no "www.", a path)
        "popular_site_false_alarm_rate": false_alarm_rate(
            naive.predict_proba(vec.transform([f"https://{h}/" for h in fpr_hosts]))[:, 1]),
        # ...and written exactly like the dataset's legitimate URLs
        "popular_site_false_alarm_rate_www_form": false_alarm_rate(
            naive.predict_proba(vec.transform(["https://www." + h for h in fpr_hosts]))[:, 1]),
        "probes": dict(zip(PROBES, np.round(naive.predict_proba(vec.transform(PROBES))[:, 1], 3).tolist(), strict=True)),
    }

    # 2. host only: normalised hostname, grouped split so no registered domain is on both sides
    tr_idx, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(df, groups=df["domain"]))
    tr, te = df.iloc[tr_idx], df.iloc[te_idx]
    host_only = HostModel().fit(tr["host"], tr["phishing"].to_numpy())
    p_lr, p_xgb = host_only.predict_parts(te["host"])
    metrics["host_only"] = {
        "test_logistic_regression": scores(te["phishing"], p_lr),
        "test_xgboost": scores(te["phishing"], p_xgb),
        "test": scores(te["phishing"], (p_lr + p_xgb) / 2),
        "popular_site_false_alarm_rate": false_alarm_rate(host_only.predict(fpr_hosts)),
        "popular_subdomain_false_alarm_rate": false_alarm_rate(host_only.predict(fpr_sub_hosts)),
    }

    # 3. augmented: add popular domains as legitimate training data (none from the test split or the FPR band)
    test_domains = set(te["domain"])
    extra = tranco.iloc[AUGMENT_BAND[0]:AUGMENT_BAND[1]]
    extra = extra[~extra.map(registered_domain).isin(known | test_domains)]
    extra_hosts = with_subdomains(extra.tolist())
    aug_hosts = pd.concat([tr["host"], pd.Series(extra_hosts)], ignore_index=True)
    aug_y = np.concatenate([tr["phishing"].to_numpy(), np.zeros(len(extra_hosts), dtype=int)])
    augmented = HostModel().fit(aug_hosts, aug_y)
    p_aug = augmented.predict(te["host"])
    p_fpr = augmented.predict(fpr_hosts)
    p_fpr_sub = augmented.predict(fpr_sub_hosts)
    metrics["augmented"] = {"extra_legitimate_hosts": len(extra_hosts), "test": scores(te["phishing"], p_aug),
                            "popular_site_false_alarm_rate": false_alarm_rate(p_fpr),
                            "popular_subdomain_false_alarm_rate": false_alarm_rate(p_fpr_sub)}

    # 4. shipped: tuned threshold + allowlist of top sites (exact site only)
    threshold = tune_threshold(augmented, val_hosts)
    allowlist = top_sites
    allowed = allowlisted(te["host"], allowlist)
    p_ship = np.where(allowed, 0.0, p_aug)
    metrics["shipped"] = {
        "threshold": round(threshold, 4),
        "test": scores(te["phishing"], p_ship, threshold),
        "test_hosts_allowlisted": int(allowed.sum()),
        "phishing_hosts_wrongly_allowlisted": int((allowed & (te["phishing"].to_numpy() == 1)).sum()),
        # the FPR band lies outside the allowlist by construction
        "popular_site_false_alarm_rate": false_alarm_rate(p_fpr, threshold),
        "popular_subdomain_false_alarm_rate": false_alarm_rate(p_fpr_sub, threshold),
        "recall_by_threshold": {f"{t:.2f}": round(float((p_ship[te["phishing"].to_numpy() == 1] >= t).mean()), 4)
                                for t in (0.3, 0.5, threshold)},
    }

    # Final model for the API: augmented recipe on all PhiUSIIL hosts.
    all_extra = tranco.iloc[AUGMENT_BAND[0]:AUGMENT_BAND[1]]
    all_extra = with_subdomains(all_extra[~all_extra.map(registered_domain).isin(known)].tolist())
    final = HostModel().fit(pd.concat([df["host"], pd.Series(all_extra)], ignore_index=True),
                            np.concatenate([df["phishing"].to_numpy(), np.zeros(len(all_extra), dtype=int)]))
    final_threshold = tune_threshold(final, val_hosts)
    joblib.dump({"model": final, "allowlist": top_sites, "threshold": final_threshold, "tranco_list_id": "8PN5V"},
                out_dir / "model.joblib", compress=3)
    metrics["final_model"] = {"threshold": round(final_threshold, 4), "training_hosts": int(len(df) + len(all_extra))}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    data = sys.argv[1] if len(sys.argv) > 1 else "data"
    out = sys.argv[2] if len(sys.argv) > 2 else "results"
    print(json.dumps(train(data, out), indent=2))
