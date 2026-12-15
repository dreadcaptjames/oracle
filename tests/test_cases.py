import json
import time

from oracle import cases, setup


class FakeLLM:
    model = "small"

    def __init__(self):
        self.calls = []

    def available(self):
        return True

    def generate(self, prompt, system="", model=None, temperature=0.2, **kw):
        self.calls.append((system, model))
        if system.startswith(cases.EXTRACT_SYSTEM):
            return json.dumps({"facts": [
                {"fact": "Sam says he left at 9pm", "who": ["Sam"], "when": "9pm", "where": "home",
                 "kind": "statement", "quote": "I left at 9pm"},
                {"fact": "Invented fact", "who": ["Sam"], "quote": "words that are not there"}]})
        if system.startswith(cases.CONTRA_SYSTEM):
            return "<think>{compare}</think>" + json.dumps({"contradictions": [
                {"facts": ["F1", "F2"], "issue": "times differ", "severity": "high"},
                {"facts": ["F1", "F2", "F3"], "issue": "dupe-ish"}, {"facts": ["F77"], "issue": "made up"}]})
        if system.startswith(cases.CRITIC_SYSTEM):
            return json.dumps({"holds": "dupe" not in prompt, "severity": "low"})
        if system.startswith(cases.ANALYSE_SYSTEM):
            return json.dumps({"details": [], "questions": [{"question": "Phone records?"}]})
        if system.startswith(cases.THEORY_SYSTEM):
            return '```json\n{"verdict": "weak", "summary": "s", "for": [{"facts": ["F1"], "why": "w"}], "against": []}\n```'
        return "Sam left at 9pm [F1]."


def _wait(cid):
    for _ in range(200):
        if not cases.busy(cid):
            return
        time.sleep(0.02)


def test_case_reads_evidence_and_keeps_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(cases, "model_for", lambda llm, on_status=None: "big")
    src = tmp_path / "abcdef0123-statement.txt"
    src.write_text("Statement: I left at 9pm and went straight home.")
    c = cases.create("The Missing Car")
    assert c["id"] == "the-missing-car" and cases.create("The Missing Car")["id"] == "the-missing-car-2"
    c = cases.add_files(c["id"], [src])
    assert c["files"][0]["name"] == "statement.txt"
    llm = FakeLLM()
    cases.analyse(c["id"], llm)
    _wait(c["id"])
    c = cases.load(c["id"])
    assert c["status"] == "done", c["message"]
    f1, f2 = c["facts"]
    assert (f1["id"], f1["verified"], f1["source"]) == ("F1", True, "statement.txt")
    assert f2["verified"] is False and "couldn't be found" in c["message"]
    assert c["timeline"][0]["facts"] == ["F1"]          # sorted by code from the facts' times
    assert len(c["contradictions"]) == 1                # made-up ids dropped; the critic rejected the other
    assert c["contradictions"][0]["checked"] and c["contradictions"][0]["severity"] == "low"
    assert c["questions"][0]["question"] == "Phone records?"
    assert c["people"][0]["name"] == "Sam"
    assert all(m == "big" for _, m in llm.calls)
    cases.test_theory(c["id"], "Sam lied", llm)
    _wait(c["id"])
    th = cases.load(c["id"])["theories"][0]
    assert th["verdict"] == "weak" and th["for"][0]["facts"] == ["F1"]
    cases.ask(c["id"], "When did Sam leave?", llm)
    _wait(c["id"])
    assert "[F1]" in cases.load(c["id"])["qa"][0]["a"]
    c = cases.remove_file(c["id"], "statement.txt")
    assert c["facts"] == [] and c["files"] == []
    cases.delete(c["id"])
    assert cases.load(c["id"]) is None


def test_photo_flags_and_quotes():
    assert cases.quote_found("I  LEFT at “9pm”", "Statement: i left at 9pm.")
    assert not cases.quote_found("x", "x")
    flags = cases.photo_flags({"size": "1x1"})
    assert "No camera information" in flags[0]
    flags = cases.photo_flags({"Make": "Apple", "Software": "Adobe Photoshop 25", "DateTimeOriginal": "a", "DateTime": "b"})
    assert any("editing software" in f for f in flags) and any("Changed after" in f for f in flags)


def test_exif_reads_camera_data(tmp_path):
    from PIL import Image
    im = Image.new("RGB", (8, 8))
    ex = Image.Exif()
    ex[271], ex[272], ex[305] = "Canon", "EOS", "GIMP 2.10"
    p = tmp_path / "p.jpg"
    im.save(p, exif=ex)
    m = cases.exif_of(p)
    assert m["Make"] == "Canon" and m["size"] == "8×8"
    assert any("editing" in f for f in cases.photo_flags(m))


def test_gmail_thread_becomes_text_and_attachments(monkeypatch):
    import base64
    from oracle import connections as cn
    enc = lambda b: base64.urlsafe_b64encode(b).decode().rstrip("=")  # noqa: E731
    thread = {"messages": [{"id": "m1", "payload": {
        "headers": [{"name": "From", "value": "Dana <d@x.com>"}, {"name": "Subject", "value": "The lease?"},
                    {"name": "Received", "value": "from mail.x.com"}, {"name": "X-Spam", "value": "no"}],
        "mimeType": "multipart/mixed", "parts": [
            {"mimeType": "text/html", "body": {"data": enc(b"<p>Hi &amp; bye</p>")}},
            {"mimeType": "application/pdf", "filename": "lease.pdf", "body": {"attachmentId": "a1", "size": 3}}]}}]}
    calls = []

    def fake(method, url, *a, **k):
        calls.append(url)
        return ({"data": enc(b"PDF")} if "/attachments/" in url else thread), {}
    monkeypatch.setattr(cn, "_drive", fake)
    (name, text), (aname, data) = cn.gmail_fetch("abc123")
    text = text.decode()
    assert name == "Email - The lease_.txt" and "From: Dana <d@x.com>" in text and "Received: from mail.x.com" in text
    assert "X-Spam" not in text and "Hi & bye" in text and "Attachments: lease.pdf" in text
    assert (aname, data) == ("lease.pdf", b"PDF")
    assert len(cn.gmail_fetch("abc123", attachments=False)) == 1


def test_drive_exports_google_docs(monkeypatch):
    from oracle import connections as cn
    urls = []

    def fake(method, url, *a, **k):
        urls.append(url)
        if "/export?" in url:
            return b"doc text", {}
        return {"name": "Notes", "mimeType": "application/vnd.google-apps.document"}, {}
    monkeypatch.setattr(cn, "_drive", fake)
    assert cn.drive_fetch("1234567890abc") == ("Notes.txt", b"doc text")
    assert "text%2Fplain" in urls[-1]


def test_code_checks():
    from oracle import casecheck as cc
    import datetime as dt
    assert cc.parse_when("12 March 2024, 9:15pm") == (dt.date(2024, 3, 12), 21 * 60 + 15)
    assert cc.parse_when("2024-03-12T08:05") == (dt.date(2024, 3, 12), 485)
    assert cc.parse_when("March 3, 2024") == (dt.date(2024, 3, 3), None)
    assert cc.parse_when("around 9pm") == (None, 21 * 60) and cc.parse_when("that evening") == (None, None)
    f = lambda i, **k: dict({"id": i, "fact": "", "quote": "", "who": [], "when": "", "where": "", "source": "a"}, **k)
    facts = [f("F1", fact="Sam left the bar", who=["Sam"], when="12 March 2024 9:40pm", where="The Anchor bar", source="a.txt"),
             f("F2", fact="Sam was at home", who=["Sam"], when="12 March 2024 9:30pm", where="home", source="b.txt"),
             f("F3", fact="Sam left work", who=["Sam"], when="12 March 2024 6pm", where="", source="c.txt"),
             f("F4", fact="Sam left work", who=["Sam"], when="12 March 2024 8pm", where="", source="d.txt"),
             f("F5", fact="Call from +1 (555) 201-3344 paid $1,200.00", source="a.txt"),
             f("F6", fact="Number 555-201-3344 belongs to Jo, owed $1200", source="b.txt")]
    assert [t["facts"][0] for t in cc.timeline(facts)] == ["F3", "F4", "F2", "F1"]
    co = cc.rule_conflicts(facts)
    assert any(set(x["facts"]) == {"F1", "F2"} and x["severity"] == "high" for x in co)
    assert any(set(x["facts"]) == {"F3", "F4"} for x in co)
    kinds = {e["kind"] for e in cc.shared_identifiers(facts)}
    assert {"phone", "amount"} <= kinds
    assert cc.groups(facts)[0][0] == "everything about Sam"
    assert [x["id"] for x in cc.relevant(facts, "Where was Sam at home?", limit=2)] == ["F1", "F2"] or \
        "F2" in [x["id"] for x in cc.relevant(facts, "Where was Sam at home?", limit=2)]
