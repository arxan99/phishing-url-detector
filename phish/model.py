"""The hostname classifier used by training and by the API."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from .features import NUMERIC_FEATURES, host_features

SEED = 7
N_TLDS = 80


def char_vectorizer(analyzer: str = "char_wb", min_df: int = 3) -> TfidfVectorizer:
    return TfidfVectorizer(analyzer=analyzer, ngram_range=(2, 5), min_df=min_df, max_features=300_000, sublinear_tf=True)


class HostModel:
    """Average of (a) logistic regression on hostname character n-grams and
    (b) XGBoost on hand-crafted hostname features + top-level domain."""

    def __init__(self, min_df: int = 3):
        self.min_df = min_df

    def fit(self, hosts: pd.Series, y: np.ndarray) -> HostModel:
        self.vec = char_vectorizer(min_df=self.min_df)
        self.lr = LogisticRegression(max_iter=3000, C=4).fit(self.vec.fit_transform(hosts), y)
        feats = pd.DataFrame([host_features(h) for h in hosts])
        self.tlds = feats["tld"].value_counts().head(N_TLDS).index.tolist()
        self.xgb = XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.1, subsample=0.9, colsample_bytree=0.8,
                                 eval_metric="logloss", random_state=SEED).fit(self._tabular(feats), y)
        return self

    def _tabular(self, feats: pd.DataFrame) -> pd.DataFrame:
        tld = pd.Categorical(feats["tld"].where(feats["tld"].isin(self.tlds), "other"), categories=self.tlds + ["other"])
        return pd.concat([feats[NUMERIC_FEATURES].reset_index(drop=True),
                          pd.get_dummies(tld, prefix="tld").astype(int).reset_index(drop=True)], axis=1)

    def predict_parts(self, hosts) -> tuple[np.ndarray, np.ndarray]:
        hosts = list(hosts)
        p_lr = self.lr.predict_proba(self.vec.transform(hosts))[:, 1]
        p_xgb = self.xgb.predict_proba(self._tabular(pd.DataFrame([host_features(h) for h in hosts])))[:, 1]
        return p_lr, p_xgb

    def predict(self, hosts) -> np.ndarray:
        p_lr, p_xgb = self.predict_parts(hosts)
        return (p_lr + p_xgb) / 2
