"""Hand-crafted features from a hostname, plus red-flag explanations from the full URL."""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from urllib.parse import urlsplit

from .data import _extract, hostname

BRANDS = ["paypal", "apple", "icloud", "microsoft", "office365", "outlook", "amazon", "netflix", "google", "facebook",
          "instagram", "whatsapp", "linkedin", "dhl", "fedex", "usps", "chase", "wellsfargo", "bankofamerica", "metamask",
          "coinbase", "binance", "steam", "adobe", "dropbox", "docusign", "sbi", "hdfc", "icici", "paytm", "irs"]
RISKY_WORDS = ["login", "signin", "verify", "secure", "account", "update", "confirm", "support", "wallet", "auth",
               "billing", "recover", "unlock", "webscr", "bank", "pay", "claim", "bonus", "free", "gift"]
HOSTING_SUFFIXES = ["repl.co", "web.app", "firebaseapp.com", "pages.dev", "workers.dev", "netlify.app", "vercel.app",
                    "github.io", "glitch.me", "herokuapp.com", "000webhostapp.com", "weebly.com", "wixsite.com",
                    "ngrok.io", "ngrok-free.app", "blogspot.com", "sites.google.com", "azurewebsites.net", "ipfs"]
SHORTENERS = {"bit.ly", "tinyurl.com", "is.gd", "t.co", "rb.gy", "shorturl.at", "cutt.ly", "ow.ly", "goo.gl", "tiny.cc",
              "lnkd.in", "forms.gle", "s.id", "rebrand.ly", "t.ly"}
VOWELS = set("aeiou")

NUMERIC_FEATURES = [
    "host_len", "n_labels", "longest_label", "n_digits", "digit_ratio", "n_hyphens", "entropy", "vowel_ratio",
    "max_consonant_run", "is_ip", "punycode", "brand_in_host", "brand_not_registered", "risky_words", "hosting_platform",
    "tld_len", "subdomain_len",
]


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def host_features(host: str) -> dict:
    ext = _extract(host)
    labels = host.split(".")
    letters = re.sub(r"[^a-z]", "", host)
    registered = ext.domain
    brands_here = [b for b in BRANDS if b in host]
    return {
        "host_len": len(host),
        "n_labels": len(labels),
        "longest_label": max((len(p) for p in labels), default=0),
        "n_digits": sum(c.isdigit() for c in host),
        "digit_ratio": sum(c.isdigit() for c in host) / max(1, len(host)),
        "n_hyphens": host.count("-"),
        "entropy": _entropy(host),
        "vowel_ratio": sum(c in VOWELS for c in letters) / max(1, len(letters)),
        "max_consonant_run": max((len(r) for r in re.findall(r"[b-df-hj-np-tv-z]+", host)), default=0),
        "is_ip": int(_is_ip(host)),
        "punycode": int("xn--" in host),
        "brand_in_host": int(bool(brands_here)),
        # a brand name that is not the site's own registered name, e.g. paypal.com.verify-acct.top
        "brand_not_registered": int(any(b != registered for b in brands_here)),
        "risky_words": sum(w in host for w in RISKY_WORDS),
        "hosting_platform": int(any(host == s or host.endswith("." + s) or s in host for s in HOSTING_SUFFIXES)),
        "tld_len": len(ext.suffix),
        "subdomain_len": len(ext.subdomain),
        "tld": ext.suffix or "(none)",
    }


def red_flags(url: str) -> list[str]:
    """Human-readable warning signs from the whole URL. These explain a verdict; they are not model inputs."""
    raw = url.strip()
    parts = urlsplit(raw if "://" in raw else "http://" + raw)
    host = hostname(raw)
    f = host_features(host)
    flags = []
    if f["is_ip"]:
        flags.append("host is a bare IP address")
    if "@" in parts.netloc:
        flags.append("'@' in the address hides the real host")
    if f["punycode"]:
        flags.append("punycode host (possible look-alike characters)")
    if f["brand_not_registered"]:
        flags.append("brand name used outside its own domain")
    if host in SHORTENERS:
        flags.append("link shortener hides the real destination")
    if f["hosting_platform"]:
        flags.append("hosted on a free site-hosting platform")
    if f["n_labels"] >= 5:
        flags.append(f"many subdomains ({f['n_labels'] - 2})")
    if f["risky_words"]:
        flags.append("login/verify-style words in the host")
    if parts.scheme == "http":
        flags.append("no HTTPS")
    if len(raw) > 100:
        flags.append(f"very long URL ({len(raw)} characters)")
    return flags
