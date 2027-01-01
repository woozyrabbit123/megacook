"""Loopback-only plain-HTTP providers.

Zenith's decision (30 Dec): plain HTTP providers are allowed ONLY on loopback —
127.0.0.0/8 or ::1 for a literal address, or the literal name localhost when every
address it resolves to is loopback. Every other plain-HTTP endpoint stays rejected,
and a hostname that resolves off the loopback interface (or a rebinding-style name)
is refused.
"""
import socket

import pytest

from megacook.config import ConfigError, validate

LOCAL = "bigz-local"


def local_cfg(cfg, url):
    cfg["extra_providers"] = {LOCAL: url}
    cfg["providers"][LOCAL] = {
        "enabled": True,
        "base_url": url.rstrip("/"),
        "api_key_env": "BIGZ_LOCAL_LLM_KEY",
        "models": [{"id": "bigz-local", "free": True, "rpm": 60, "daily": 5000}],
    }
    return cfg


def fake_gai(*addrs):
    def _gai(host, port, *a, **k):
        return [(socket.AF_INET6 if ":" in ip else socket.AF_INET,
                 socket.SOCK_STREAM, 6, "", (ip, 0)) for ip in addrs]
    return _gai


def test_loopback_ipv4_provider_passes(cfg):
    out = validate(local_cfg(cfg, "http://127.0.0.1:8743/v1"))
    assert out["providers"][LOCAL]["base_url"] == "http://127.0.0.1:8743/v1"


def test_loopback_ipv6_provider_passes(cfg):
    out = validate(local_cfg(cfg, "http://[::1]:8743/v1"))
    assert out["providers"][LOCAL]["base_url"] == "http://[::1]:8743/v1"


def test_loopback_provider_trailing_slash_normalised(cfg):
    out = validate(local_cfg(cfg, "http://127.0.0.1:8743/v1/"))
    assert out["providers"][LOCAL]["base_url"] == "http://127.0.0.1:8743/v1"


def test_localhost_name_allowed_only_when_it_resolves_loopback(cfg, monkeypatch):
    monkeypatch.setattr("megacook.config.socket.getaddrinfo", fake_gai("127.0.0.1", "::1"))
    out = validate(local_cfg(cfg, "http://localhost:8743/v1"))
    assert out["providers"][LOCAL]["base_url"] == "http://localhost:8743/v1"


@pytest.mark.parametrize("addrs", [
    ("192.168.1.10",),                    # LAN
    ("10.0.0.5",),                        # private
    ("127.0.0.1", "192.168.1.10"),        # mixed: one loopback is not enough
    ("93.184.216.34",),                   # public
    ("169.254.169.254",),                 # cloud metadata
    ("0.0.0.0",),
])
def test_localhost_name_resolving_off_loopback_fails(cfg, monkeypatch, addrs):
    monkeypatch.setattr("megacook.config.socket.getaddrinfo", fake_gai(*addrs))
    with pytest.raises(ConfigError, match="loopback"):
        validate(local_cfg(cfg, "http://localhost:8743/v1"))


def test_localhost_name_that_does_not_resolve_fails(cfg, monkeypatch):
    def boom(*a, **k):
        raise socket.gaierror("no resolution")
    monkeypatch.setattr("megacook.config.socket.getaddrinfo", boom)
    with pytest.raises(ConfigError, match="loopback"):
        validate(local_cfg(cfg, "http://localhost:8743/v1"))


@pytest.mark.parametrize("url", [
    "http://192.168.1.10:8743/v1",         # 192.168.x
    "http://10.0.0.5:8743/v1",             # 10.x
    "http://172.16.0.5:8743/v1",           # 172.16.x
    "http://0.0.0.0:8743/v1",              # all interfaces
    "http://169.254.169.254/latest",       # metadata
    "http://api.example.com/v1",           # plain-http public host
    "http://127.0.0.1.evil.example/v1",    # rebinding-style name resolving off loopback
    "http://localhost.example.com/v1",     # lookalike name
    "http://localhost.:8743/v1",           # trailing dot, not the literal name
    "http://127.0.0.1@evil.example/v1",    # userinfo trick (also rejected as credentials)
    "http://[::2]:8743/v1",                # IPv6 not loopback
    "http://[fe80::1]:8743/v1",            # link-local
])
def test_plain_http_non_loopback_fails(cfg, url):
    with pytest.raises(ConfigError):
        validate(local_cfg(cfg, url))


def test_plain_http_loopback_with_query_or_fragment_fails(cfg):
    for url in ("http://127.0.0.1:8743/v1?x=1", "http://127.0.0.1:8743/v1#frag"):
        with pytest.raises(ConfigError):
            validate(local_cfg(cfg, url))


def test_https_extra_provider_still_allowed(cfg):
    out = validate(local_cfg(cfg, "https://api.example.com/v1"))
    assert out["providers"][LOCAL]["base_url"] == "https://api.example.com/v1"


def test_plain_http_rebinding_name_never_resolves(cfg, monkeypatch):
    # A name that is not "localhost" must be refused before any DNS lookup happens,
    # so a rebinding host cannot pass by resolving to 127.0.0.1 at check time.
    def fail_if_called(*a, **k):
        raise AssertionError("DNS must not be consulted for a non-localhost name")
    monkeypatch.setattr("megacook.config.socket.getaddrinfo", fail_if_called)
    with pytest.raises(ConfigError, match="loopback"):
        validate(local_cfg(cfg, "http://rebind.example:8743/v1"))
