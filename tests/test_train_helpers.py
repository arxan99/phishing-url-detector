from phish.train import allowlisted, with_subdomains


def test_allowlist_is_exact_site_only():
    allow = {"google.com", "myportfolio.com"}
    assert allowlisted(["google.com", "www.google.com", "accounts.google.com", "evil.myportfolio.com"], allow).tolist() == \
        [True, True, False, False]


def test_subdomain_augmentation_keeps_every_domain():
    out = with_subdomains(["a.com", "b.com", "c.com", "d.com"])
    assert {"a.com", "b.com", "c.com", "d.com"} <= set(out) and len(out) >= 4
