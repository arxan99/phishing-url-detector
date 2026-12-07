import joblib
import numpy as np
import pandas as pd
import pytest

from phish.model import HostModel

LEGIT = ["example.com", "wikipedia.org", "github.com", "python.org", "mozilla.org", "bbc.co.uk", "irctc.co.in",
         "mail.example.com", "docs.python.org", "news.bbc.co.uk", "stackoverflow.com", "kernel.org"] * 4
PHISH = ["paypal-verify-account.xyz", "secure-login-apple.top", "microsoft-office365-auth.click", "bank-update.info",
         "login.paypal.com.secure-check.top", "netflix-billing-help.xyz", "wallet-metamask-unlock.top",
         "verify-icloud-id.click", "chase-secure-signin.info", "amazon-prime-renew.top", "dhl-parcel-fee.xyz",
         "sbi-kyc-update.click"] * 4


@pytest.fixture(scope="session")
def model_path(tmp_path_factory):
    hosts = pd.Series(LEGIT + PHISH)
    y = np.array([0] * len(LEGIT) + [1] * len(PHISH))
    model = HostModel(min_df=1).fit(hosts, y)
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    joblib.dump({"model": model, "allowlist": {"google.com"}, "threshold": 0.5, "tranco_list_id": "test"}, path)
    return path
