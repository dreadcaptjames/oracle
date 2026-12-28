"""Safety net: tests must never reach the internet.

The build machines that run these tests have internet access, so a test that accidentally triggers a real
download (an image model, the image engine, a language model) would pull gigabytes and run for hours. Any
request to a host other than this computer fails straight away instead. Tests that talk to their own local
fake servers (127.0.0.1) are unaffected, and tests that replace urlopen with a fake keep working."""
import urllib.parse
import urllib.request

import pytest

_real_urlopen = urllib.request.urlopen


def _local_only(url, *a, **k):
    full = url.full_url if hasattr(url, "full_url") else str(url)
    host = (urllib.parse.urlsplit(full).hostname or "").lower()
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise urllib.error.URLError(f"tests may not reach the internet ({host})")
    return _real_urlopen(url, *a, **k)


@pytest.fixture(autouse=True)
def _no_internet(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", _local_only)


@pytest.fixture(autouse=True)
def _fresh_search_memory():
    from oracle import search
    search.clear_cache()  # memory and disk
    search._pace.update(last=0.0, cool_until=0.0)
    yield


@pytest.fixture(autouse=True)
def _no_searxng_setup(monkeypatch):
    """Searches in tests never install or start the meta search engine."""
    from oracle import metasearch
    monkeypatch.setattr(metasearch, "ensure_background", lambda: None)


@pytest.fixture(autouse=True)
def _no_code_browser(monkeypatch):
    """ORACLE Code's browser check would install Chromium; tests stand in for it (or patch it themselves)."""
    from oracle import codecheck
    monkeypatch.setattr(codecheck, "browser", lambda base, entry, progress=None: ([], None))


@pytest.fixture(autouse=True)
def _no_comfy(monkeypatch):
    """Pictures in tests use the built-in engine unless a test turns ComfyUI on (an Easy AI Images install on
    the test machine must not be picked up)."""
    monkeypatch.setenv("ORACLE_COMFY", "0")
