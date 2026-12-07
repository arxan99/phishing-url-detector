"""Download and prepare the PhiUSIIL phishing URL dataset.

Dataset: A. Prasad and S. Chandra, "PhiUSIIL: A diverse security profile empowered phishing URL
detection framework based on similarity index and incremental learning", Computers & Security,
2024. UCI Machine Learning Repository, dataset 967, licence CC BY 4.0.
In the CSV, label 1 = legitimate and 0 = phishing; here ``phishing`` = 1 means phishing.

    python -m phish.data data/
"""

from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import tldextract

URL = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
CSV = "PhiUSIIL_Phishing_URL_Dataset.csv"

TRANCO_URL = "https://tranco-list.eu/download/{list_id}/1000000"
TRANCO_LIST_ID = "8PN5V"   # Tranco list of 2026-12-06 (30-day average, 2026-11-07 to 2026-12-06)

# Offline public-suffix list snapshot bundled with tldextract: no network calls at runtime.
_extract = tldextract.TLDExtract(suffix_list_urls=())
# Same, but treating hosting platforms (web.app, github.io, ...) as suffixes, so that
# "evil.web.app" is its own site and does not inherit web.app's reputation.
_extract_private = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)


def download(out_dir: str | Path) -> Path:
    """Fetch PhiUSIIL and the Tranco top-sites list into out_dir (skipped if already there)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    target = out / CSV
    if not target.exists():
        with urllib.request.urlopen(URL, timeout=120) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extract(CSV, out)
    tranco = out / "tranco.csv"
    if not tranco.exists():
        with urllib.request.urlopen(TRANCO_URL.format(list_id=TRANCO_LIST_ID), timeout=120) as r:
            tranco.write_bytes(r.read())
    return target


def load_tranco(path: str | Path) -> pd.Series:
    """Tranco domains in rank order (index 0 = rank 1)."""
    return pd.read_csv(path, header=None, names=["rank", "domain"])["domain"].str.lower()


def site(host: str) -> str:
    """Site identity for the allowlist: like registered_domain, but hosting-platform aware."""
    ext = _extract_private(host)
    return ".".join(p for p in (ext.domain, ext.suffix) if p) or host


def hostname(url: str) -> str:
    """Lower-cased hostname without scheme, credentials, port or a leading 'www.'."""
    url = url.strip()
    if "://" not in url:
        url = "http://" + url
    host = (urlsplit(url).hostname or "").rstrip(".")
    return host.removeprefix("www.")


def registered_domain(host: str) -> str:
    """e.g. 'login.secure.example.co.uk' -> 'example.co.uk'. Used to keep a site's URLs on one side of the split."""
    ext = _extract(host)
    return ".".join(p for p in (ext.domain, ext.suffix) if p) or host


def load(csv_path: str | Path) -> pd.DataFrame:
    """One row per URL with: url, host, registered domain, phishing (1/0)."""
    df = pd.read_csv(csv_path, usecols=["URL", "label"]).rename(columns={"URL": "url"})
    df["phishing"] = 1 - df.pop("label")
    df["host"] = df["url"].map(hostname)
    df["domain"] = df["host"].map(registered_domain)
    df = df[df["host"] != ""]
    # The same hostname can appear more than once (with different paths); keep one label per host,
    # and drop hosts labelled both ways.
    label_counts = df.groupby("host")["phishing"].nunique()
    df = df[df["host"].map(label_counts) == 1].drop_duplicates("host")
    return df.reset_index(drop=True)


if __name__ == "__main__":
    print(download(sys.argv[1] if len(sys.argv) > 1 else "data"))
