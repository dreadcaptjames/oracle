"""Design engine: detection, routing, repair endpoint, saving."""
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from oracle import Oracle
from oracle.server import make_handler
from oracle.solvers import design
from oracle.solvers.design import DesignSolver, first_html, save_design, wants_design

F = "```"
PAGE = "<!DOCTYPE html><html lang='en'><head><title>Ember Coffee</title></head><body><h1>Hi</h1></body></html>"


@pytest.mark.parametrize("q", ["design a landing page for a coffee shop", "make a login form", "create a logo for ORACLE",
                               "build a dashboard for tracking workouts", "write html and css for a responsive navbar"])
def test_detects_design_requests(q):
    assert wants_design(q)


@pytest.mark.parametrize("q", ["what is css?", "explain flexbox", "design patterns in java explained",
                               "system design for a url shortener", "write a python function that returns the nth prime",
                               "What is 2^10?", "Is 97 prime?"])
def test_leaves_other_requests_alone(q):
    assert not wants_design(q)


def test_extracts_html():
    assert first_html(f"Here:\n{F}html\n{PAGE}\n{F}\n- notes") == PAGE
    assert first_html("no fence " + PAGE + " trailing") == PAGE


class FakeLLM:
    model = "general"

    def __init__(self):
        self.prompts = []

    def available(self):
        return True

    def generate(self, prompt, system=None, model=None, temperature=0.2, on_token=None):
        self.prompts.append(prompt)
        fixed = "Automated checks" in prompt
        out = f"{F}html\n{PAGE.replace('Hi', 'Fixed' if fixed else 'Hi')}\n{F}\n- Warm palette"
        if on_token:
            on_token(out)
        return out


def test_routes_to_design_and_returns_a_draft():
    o = Oracle(use_llm=False)
    o.llm = FakeLLM()
    a = o.ask("design a landing page for a coffee shop")
    assert a.format == "design" and a.meta["kind"] == "draft" and a.meta["html"].startswith("<!DOCTYPE")
    assert "Warm palette" in a.answer


def test_fix_sends_issues_and_returns_new_html():
    llm = FakeLLM()
    out = DesignSolver(llm, "coder").fix("a page", PAGE, ["[Contrast] p: 1.9:1 (needs 4.5:1)"])
    assert out["changed"] and "Fixed" in out["html"] and "1.9:1" in llm.prompts[-1]


def test_save_design(tmp_path, monkeypatch):
    monkeypatch.setattr(design, "designs_dir", lambda: tmp_path)
    p = save_design(PAGE)
    assert p.parent == tmp_path and p.name.startswith("ember-coffee-") and p.read_text() == PAGE


def test_server_design_endpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(design, "designs_dir", lambda: tmp_path)
    o = Oracle(use_llm=False)
    o.llm = FakeLLM()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(o))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"

    def post(path, body):
        req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req).read())
    try:
        fixed = post("/api/design/fix", {"question": "a page", "html": PAGE, "issues": ["[Basics] missing viewport"]})
        assert fixed["changed"] and "Fixed" in fixed["html"]
        saved = post("/api/design/save", {"html": PAGE})
        assert saved["path"].startswith(str(tmp_path))
    finally:
        srv.shutdown()
