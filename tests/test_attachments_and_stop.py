"""Stopping work, and questions that come with photos, videos and documents."""
import io
import json
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from oracle import Oracle, attachments as att, jobs
from oracle.core import Answer
from oracle.server import make_handler


# ---------------------------------------------------------------- stop

@pytest.mark.skipif(sys.platform == "win32", reason="uses a POSIX sleep")
def test_cancel_kills_tracked_programs_and_stops_the_job():
    got = {}

    def worker():
        jobs.begin()
        try:
            p = jobs.track(subprocess.Popen(["sleep", "30"], start_new_session=True))
            p.wait()
            jobs.check()
            got["result"] = "finished"
        except jobs.Cancelled:
            got["result"] = "stopped"
            got["rc"] = p.returncode
        finally:
            jobs.end()
    t = threading.Thread(target=worker); t.start(); time.sleep(0.4)
    t0 = time.time()
    assert jobs.cancel() == 1
    t.join(5)
    assert got["result"] == "stopped" and got["rc"] != 0 and time.time() - t0 < 3


def test_threads_without_a_job_are_never_stopped():
    jobs.cancel()
    jobs.check()  # no job on this thread: nothing to stop


def test_cancelled_is_not_swallowed_by_ordinary_error_handlers():
    with pytest.raises(jobs.Cancelled):
        try:
            raise jobs.Cancelled("stopped")
        except Exception:
            pytest.fail("a generic handler caught the Stop")


def test_stop_interrupts_a_streaming_answer(monkeypatch):
    class Slow(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b'{"models":[{"name":"m"}]}')
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"])); self.send_response(200); self.end_headers()
            if self.path == "/api/show":
                self.wfile.write(b'{"model_info":{"llama.context_length":8192}}'); return
            try:
                for i in range(200):
                    self.wfile.write(json.dumps({"response": f"{i} "}).encode() + b"\n"); self.wfile.flush(); time.sleep(0.05)
            except Exception:
                pass
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("OLLAMA_HOST", f"http://127.0.0.1:{srv.server_port}")
    from oracle.solvers.llm import LocalLLMSolver
    llm = LocalLLMSolver(model="m", host=f"http://127.0.0.1:{srv.server_port}")
    got, tokens = {}, []

    def worker():
        jobs.begin()
        try:
            llm.generate("go", on_token=tokens.append)
            got["r"] = "finished"
        except jobs.Cancelled:
            got["r"] = "stopped"
        finally:
            jobs.end()
    t = threading.Thread(target=worker); t.start()
    end = time.time() + 10  # slow machines (CI) can take a while to send the first words
    while not tokens and time.time() < end:
        time.sleep(0.05)
    time.sleep(0.2)
    jobs.cancel(); t.join(3)
    srv.shutdown()
    assert got["r"] == "stopped" and 0 < len(tokens) < 50


# ---------------------------------------------------------------- reading files

def _docx(path, text):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/document.xml", '<w:document xmlns:w="x"><w:body><w:p><w:r><w:t>' + text +
                   '</w:t></w:r></w:p><w:p><w:r><w:t>Second &amp; last</w:t></w:r></w:p></w:body></w:document>')


def _pdf(path, lines):
    """A minimal valid PDF with one page of text per line (no PDF library needed)."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for line in lines:
        stream = f"BT /F1 12 Tf 72 720 Td ({line}) Tj ET".encode()
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream.decode()}\nendstream")
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {len(objs)} 0 R "
                    "/Resources << /Font << /F1 3 0 R >> >> >>")
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offs = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offs.append(len(out)); out += f"{i} 0 obj\n{o}\nendobj\n".encode()
    x = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offs).encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF".encode()
    Path(path).write_bytes(out)


def test_kinds_and_safe_names():
    assert [att.kind_of(n) for n in ("a.PNG", "b.mov", "c.pdf", "d.py", "e.mp3", "f.exe")] == \
        ["image", "video", "document", "document", "audio", "other"]
    assert att.safe_name("../../etc/passwd") == "passwd" and att.safe_name("C:\\x\\evil?.txt") == "evil_.txt"


def test_reads_documents(tmp_path, monkeypatch):
    monkeypatch.setattr(att.setup, "data_dir", lambda: tmp_path)
    _docx(tmp_path / "n.docx", "Ship on Friday")
    (tmp_path / "w.txt").write_bytes("caf\xe9 au lait".encode("cp1252"))
    assert "Ship on Friday" in att.text_of(tmp_path / "n.docx") and "Second & last" in att.text_of(tmp_path / "n.docx")
    assert att.text_of(tmp_path / "w.txt") == "café au lait"
    pytest.importorskip("pypdf")
    _pdf(tmp_path / "r.pdf", ["Revenue grew 14 percent", "Churn fell to 3 percent"])
    t = att.text_of(tmp_path / "r.pdf")
    assert "[page 1]" in t and "Revenue grew 14 percent" in t and "[page 2]" in t


def test_save_and_load(tmp_path, monkeypatch):
    monkeypatch.setattr(att.setup, "data_dir", lambda: tmp_path)
    info = att.save("../notes.txt", io.BytesIO(b"hello"), 5)
    assert info["name"] == "notes.txt" and info["kind"] == "document" and info["supported"]
    assert att.load([info["id"], "nonsense", "0123456789ab"])[0]["path"].read_text() == "hello"
    with pytest.raises(att.AttachmentError):
        att.save("big.bin", io.BytesIO(b""), att.MAX_UPLOAD + 1)


# ---------------------------------------------------------------- routing

class SeeingLLM:
    model = "general"

    def __init__(self):
        self.calls = []

    def available(self):
        return True

    def generate(self, prompt, system=None, model=None, temperature=0.2, on_token=None, images=None):
        self.calls.append({"prompt": prompt, "model": model, "images": len(images or [])})
        return "```python\ndef mean(xs):\n    return sum(xs) / len(xs)\n```" if "Proposed solution" not in prompt \
            and "def mean" in prompt else "an answer"


@pytest.fixture
def oracle_with_files(tmp_path, monkeypatch):
    monkeypatch.setattr(att.setup, "data_dir", lambda: tmp_path)
    o = Oracle(use_llm=False, auto_setup=False, web=False)
    o.llm = SeeingLLM()
    o.auto_setup = False

    def add(name, data):
        return att.save(name, io.BytesIO(data), len(data))["id"]
    png = bytes.fromhex("89504e470d0a1a0a0000000d4948445200000001000000010806000000"
                        "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082")
    return o, add, png


def test_photo_goes_to_the_vision_model(oracle_with_files, monkeypatch):
    o, add, png = oracle_with_files
    a = o.ask("what is this?", attachments=[add("p.png", png), add("t.mp3", b"ID3")])
    assert a.meta["kind"] == "vision" and o.llm.calls[-1]["images"] == 1
    assert any("t.mp3" in r for r in a.reasoning) and [x["name"] for x in a.meta["attachments"]] == ["p.png", "t.mp3"]


def test_documents_are_read_and_cited(oracle_with_files):
    o, add, _ = oracle_with_files
    a = o.ask("summarise", attachments=[add("notes.txt", b"The launch moved to Friday.")])
    assert a.meta["kind"] == "read" and "The launch moved to Friday." in o.llm.calls[-1]["prompt"]
    assert "Read notes.txt" in a.reasoning[0]


def test_code_with_fix_goes_to_the_coding_engine(oracle_with_files, monkeypatch):
    o, add, _ = oracle_with_files
    seen = {}
    monkeypatch.setattr(Oracle, "_code", lambda self, q, t, s: seen.setdefault("q", q) and Answer("ok", "code:x", 1, []))
    o.ask("fix the bug", attachments=[add("bug.py", b"def mean(xs):\n    return sum(xs) / len(xs) + 1\n")])
    assert "len(xs) + 1" in seen["q"]


def test_restyle_and_animate_route_with_the_picture(oracle_with_files, monkeypatch):
    o, add, png = oracle_with_files
    from oracle.solvers import image as image_solver, video as video_solver
    got = {}
    monkeypatch.setattr(image_solver.ImageSolver, "solve",
                        lambda self, q, on_status=None, init_image=None, base=None: got.setdefault("img", init_image) and Answer("i", "image", 1, []))
    monkeypatch.setattr(video_solver.VideoSolver, "solve",
                        lambda self, q, on_status=None, init_image=None, base=None: got.setdefault("vid", init_image) and Answer("v", "video", 1, []))
    pid = add("photo.png", png)
    o.ask("turn this into a watercolor painting", attachments=[pid])
    o.ask("animate this", attachments=[pid])
    assert got["img"].endswith("photo.png") and got["vid"].endswith("photo.png")


def test_upload_endpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(att.setup, "data_dir", lambda: tmp_path)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Oracle(use_llm=False)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    try:
        req = urllib.request.Request(base + "/api/upload", b"col\n1\n", {"X-Filename": "..%2F..%2Fdata.csv"})
        info = json.loads(urllib.request.urlopen(req).read())
        assert info["name"] == "data.csv" and info["kind"] == "document"
        assert urllib.request.urlopen(base + info["url"]).read() == b"col\n1\n"
        cancel = json.loads(urllib.request.urlopen(urllib.request.Request(base + "/api/cancel", b"{}")).read())
        assert cancel == {"stopped": 0}
    finally:
        srv.shutdown()


def test_dropped_desktop_paths_are_copied_in(tmp_path, monkeypatch):
    monkeypatch.setattr(att.setup, "data_dir", lambda: tmp_path)
    src = tmp_path / "my notes.txt"
    src.write_bytes(b"hello")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Oracle(use_llm=False)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    try:
        body = json.dumps({"uris": ["file://" + str(src).replace(" ", "%20"), "file:///nope/x.txt"]}).encode()
        req = urllib.request.Request(base + "/api/upload-path", body, {"Content-Type": "application/json"})
        out = json.loads(urllib.request.urlopen(req).read())["files"]
        assert out[0]["name"] == "my_notes.txt" or out[0]["name"] == "my notes.txt"
        assert urllib.request.urlopen(base + urllib.parse.quote(out[0]["url"])).read() == b"hello" and "error" in out[1]
        bad = urllib.request.Request(base + "/api/upload-path", body, {"Content-Type": "text/plain"})
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(bad)
    finally:
        srv.shutdown()
