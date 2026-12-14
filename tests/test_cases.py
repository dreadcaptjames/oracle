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
        if system == cases.EXTRACT_SYSTEM:
            return json.dumps({"facts": [
                {"fact": "Sam says he left at 9pm", "who": ["Sam"], "when": "9pm", "where": "home",
                 "kind": "statement", "quote": "I left at 9pm"},
                {"fact": "Invented fact", "who": [], "quote": "words that are not there"}]})
        if system == cases.ANALYSE_SYSTEM:
            return json.dumps({"timeline": [{"when": "9pm", "what": "Sam leaves", "facts": ["F1", "F99"]}],
                               "contradictions": [{"facts": ["F1", "F2"], "issue": "times differ", "severity": "high"},
                                                  {"facts": ["F77"], "issue": "made up"}],
                               "details": [], "questions": [{"question": "Phone records?"}]})
        if system == cases.THEORY_SYSTEM:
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
    assert c["timeline"][0]["facts"] == ["F1"]          # unknown ids dropped
    assert len(c["contradictions"]) == 1                # contradiction citing nothing real dropped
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
