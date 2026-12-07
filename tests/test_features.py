from phish.data import hostname, registered_domain, site
from phish.features import host_features, red_flags


def test_hostname_normalisation():
    assert hostname("HTTPS://www.Example.com:8443/a?b=1") == "example.com"
    assert hostname("example.com/path") == "example.com"
    assert hostname("http://user@evil.top/") == "evil.top"


def test_registered_domain_and_platform_aware_site():
    assert registered_domain("login.secure.example.co.uk") == "example.co.uk"
    assert site("evil.web.app") == "evil.web.app"          # hosting platform: each subdomain is its own site
    assert site("accounts.google.com") == "google.com"


def test_brand_outside_own_domain():
    assert host_features("paypal.com")["brand_not_registered"] == 0
    assert host_features("paypal.com.verify-acct.top")["brand_not_registered"] == 1
    assert host_features("192.168.1.10")["is_ip"] == 1
    assert host_features("xn--pypal-4ve.com")["punycode"] == 1


def test_red_flags():
    flags = red_flags("http://paypal.com.verify-acct.top/login")
    assert "no HTTPS" in flags and "brand name used outside its own domain" in flags
    assert "'@' in the address hides the real host" in red_flags("https://google.com@evil.top/")
    assert red_flags("https://github.com/arxan99") == []
