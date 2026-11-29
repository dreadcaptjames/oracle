"""Run model-written Python in a separate, locked-down process.

Best-effort isolation (not a security boundary against a determined attacker):
- a fresh process in an empty temporary folder, with a minimal environment
- a hard wall-clock timeout (the whole process tree is killed)
- CPU, memory and file-size limits where the OS supports them (Linux/macOS)
- a Python audit hook that blocks network access, starting programs, ctypes,
  and writing/deleting files outside the temporary folder

Tests are plain `def test_*():` functions using assert; each is run and
reported separately.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap

PYTEST_SHIM = r'''
"""Minimal stand-in for the parts of pytest that generated tests commonly use."""
import math as _math, re as _re

class _Raises:
    def __init__(self, exc, match=None):
        self.exc, self.match, self.value = exc, match, None
    def __enter__(self):
        return self
    def __exit__(self, et, ev, tb):
        if et is None:
            raise AssertionError(f"DID NOT RAISE {getattr(self.exc, '__name__', self.exc)}")
        if not issubclass(et, self.exc):
            return False
        if self.match and not _re.search(self.match, str(ev)):
            raise AssertionError(f"exception message {str(ev)!r} does not match {self.match!r}")
        self.value = ev
        return True

def raises(exc, *args, match=None, **kw):
    if args:  # pytest.raises(Exc, func, *args)
        with _Raises(exc, match):
            args[0](*args[1:], **kw)
        return None
    return _Raises(exc, match)

class approx:
    def __init__(self, expected, rel=1e-6, abs=1e-12):
        self.expected, self.rel, self.abs = expected, rel, abs
    def _close(self, a, b):
        return _math.isclose(a, b, rel_tol=self.rel, abs_tol=self.abs)
    def __eq__(self, other):
        e = self.expected
        if isinstance(e, (list, tuple)):
            return len(e) == len(other) and all(self._close(x, y) for x, y in zip(other, e))
        if isinstance(e, dict):
            return e.keys() == other.keys() and all(self._close(other[k], e[k]) for k in e)
        return self._close(other, e)
    def __repr__(self):
        return f"approx({self.expected!r})"

class _Mark:
    def parametrize(self, names, values, **kw):
        names = [n.strip() for n in names.split(",")] if isinstance(names, str) else list(names)
        def deco(fn):
            fn.__oracle_params__ = getattr(fn, "__oracle_params__", []) + [(names, list(values))]
            return fn
        return deco
    def __getattr__(self, name):  # skip, xfail, slow, ...: no-op markers
        return lambda *a, **k: (a[0] if a and callable(a[0]) and not k else (lambda f: f))
mark = _Mark()

def fail(msg=""):
    raise AssertionError(msg)

def fixture(*a, **k):
    return a[0] if a and callable(a[0]) else (lambda f: f)
'''

HARNESS = r'''
import io, json, os, sys, time, traceback
RESULT_PATH = sys.argv[1]
_out = open(RESULT_PATH, "w", encoding="utf-8")   # opened before the hook is installed
_prog = open(RESULT_PATH + ".running", "w", encoding="utf-8")  # which test is running (for timeouts)
TMP = os.path.realpath(os.getcwd())

def _inside(p):
    try:
        p = os.fsdecode(p) if isinstance(p, bytes) else p
        if isinstance(p, int):
            return True
        return os.path.realpath(p).startswith(TMP)
    except Exception:
        return False

_BLOCK_PREFIX = ("socket.", "subprocess.", "os.system", "os.exec", "os.spawn", "os.posix_spawn",
                 "os.fork", "os.forkpty", "os.kill", "os.killpg", "ctypes.", "winreg.",
                 "_winapi.", "webbrowser.", "pty.", "os.startfile", "sys.addaudithook",
                 "urllib.Request", "http.client.connect", "ftplib.", "smtplib.", "poplib.",
                 "imaplib.", "telnetlib.", "nntplib.")
_PATH_EVENTS = {"os.remove", "os.rmdir", "os.rename", "os.mkdir", "os.chmod", "os.chown",
                "os.truncate", "os.symlink", "os.link", "shutil.rmtree", "shutil.move",
                "shutil.copyfile", "os.utime", "os.removexattr", "os.setxattr"}
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC

_BLOCK_MODULES = {"ctypes", "_ctypes", "cffi", "_winapi", "winreg", "_posixsubprocess", "pty", "mmap"}

def _hook(event, args):
    if event == "import" and args and str(args[0]).split(".")[0] in _BLOCK_MODULES:
        raise ImportError(f"sandbox: importing {args[0]} is not allowed")
    if event.startswith(_BLOCK_PREFIX) and event != "socket.gethostname":
        raise PermissionError(f"sandbox: {event} is not allowed")
    if event == "open":
        path, mode, flags = (list(args) + [None, None, None])[:3]
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or \
                  (isinstance(flags, int) and flags & _WRITE_FLAGS)
        if writing and not _inside(path):
            raise PermissionError(f"sandbox: writing {path!r} is not allowed")
    elif event in _PATH_EVENTS:
        for a in args[:2]:
            if isinstance(a, (str, bytes, os.PathLike)) and not _inside(a):
                raise PermissionError(f"sandbox: {event} on {a!r} is not allowed")

sys.path.insert(0, TMP)  # our pytest stand-in (and only our files) shadow anything installed
import inspect, itertools, pathlib
report = {"compiled": False, "load_error": None, "tests": [], "stdout": ""}
buf = io.StringIO()
real_stdout, real_stderr = sys.stdout, sys.stderr
sys.stdout = sys.stderr = buf
sys.stdin = io.StringIO("")
sys.addaudithook(_hook)
ns = {"__name__": "solution"}
try:
    src = open("solution.py", encoding="utf-8").read()
    code = compile(src, "solution.py", "exec")
    report["compiled"] = True
    exec(code, ns)
except BaseException as e:
    report["load_error"] = "".join(traceback.format_exception_only(type(e), e)).strip()
if report["load_error"] is None and os.path.exists("tests.py"):
    try:
        exec(compile(open("tests.py", encoding="utf-8").read(), "tests.py", "exec"), ns)
    except BaseException as e:
        report["load_error"] = "tests: " + "".join(traceback.format_exception_only(type(e), e)).strip()
    def cases(name, fn):
        params = getattr(fn, "__oracle_params__", None)
        if not params:
            yield name, {}
            return
        groups = []
        for names, values in params:
            groups.append([dict(zip(names, v if len(names) > 1 else [v])) for v in values])
        for i, combo in enumerate(itertools.product(*groups)):
            kw = {}
            for d in combo:
                kw.update(d)
            yield f"{name}[{i}]", kw
    runs = []
    for name in [n for n in list(ns) if n.startswith("test_") and callable(ns[n])]:
        runs.extend((label, ns[name], kw) for label, kw in cases(name, ns[name]))
    for k, (name, fn, kw) in enumerate(runs):
        _prog.seek(0); _prog.truncate(); _prog.write(name); _prog.flush()
        try:
            sig = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            sig = {}
        if "tmp_path" in sig and "tmp_path" not in kw:
            d = pathlib.Path(TMP, f"tmp_{k}"); d.mkdir(exist_ok=True); kw = dict(kw, tmp_path=d)
        try:
            fn(**kw)
            report["tests"].append({"name": name, "ok": True})
        except BaseException as e:
            tb = traceback.extract_tb(e.__traceback__)
            where = next((f"line {f.lineno}: {f.line}" for f in reversed(tb) if f.filename == "tests.py"), "")
            msg = "".join(traceback.format_exception_only(type(e), e)).strip()
            report["tests"].append({"name": name, "ok": False, "error": f"{msg}  [{where}]".strip()})
report["stdout"] = buf.getvalue()[-4000:]
_out.write(json.dumps(report)); _out.close()
'''


def _limits(cpu_seconds):
    def apply():
        try:
            import resource
            for res, val in ((resource.RLIMIT_CPU, cpu_seconds), (resource.RLIMIT_FSIZE, 20 << 20),
                             (resource.RLIMIT_AS, 1 << 30)):
                try:
                    resource.setrlimit(res, (val, val))
                except (ValueError, OSError):
                    pass  # e.g. RLIMIT_AS on macOS
        except ImportError:
            pass
    return apply


def interpreter():
    """Command prefix that runs a Python file. The bundled app runs itself in sandbox mode."""
    if getattr(sys, "frozen", False):
        return [sys.executable, "--oracle-sandbox"]
    return [sys.executable, "-I", "-B"]


def run_python(solution: str, tests: str | None = None, timeout: float = 10.0) -> dict:
    """Returns {passed, failed, total, tests:[{name, ok, error}], load_error, stdout, timed_out}."""
    tmp = tempfile.mkdtemp(prefix="oracle-sandbox-")
    try:
        with open(os.path.join(tmp, "solution.py"), "w", encoding="utf-8") as f:
            f.write(solution)
        if tests:
            with open(os.path.join(tmp, "tests.py"), "w", encoding="utf-8") as f:
                f.write(tests)
        with open(os.path.join(tmp, "harness.py"), "w", encoding="utf-8") as f:
            f.write(HARNESS)
        with open(os.path.join(tmp, "pytest.py"), "w", encoding="utf-8") as f:
            f.write(PYTEST_SHIM)
        result_path = os.path.join(tmp, "result.json")
        env = {"PYTHONIOENCODING": "utf-8", "TMP": tmp, "TEMP": tmp, "TMPDIR": tmp, "HOME": tmp}
        for k in ("SYSTEMROOT", "PATH"):
            if k in os.environ:
                env[k] = os.environ[k]
        kw = {"cwd": tmp, "env": env, "stdin": subprocess.DEVNULL,
              "stdout": subprocess.DEVNULL, "stderr": subprocess.PIPE}
        if sys.platform == "win32":
            kw["creationflags"] = 0x08000000 | 0x00000200  # no window, new process group
        else:
            kw["preexec_fn"] = _limits(int(timeout) + 1)
            kw["start_new_session"] = True
        from . import jobs
        p = jobs.track(subprocess.Popen(interpreter() + [os.path.join(tmp, "harness.py"), result_path], **kw))
        timed_out = False
        try:
            _, err = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_tree(p)
            err = b""
        jobs.check()
        report = {"compiled": False, "load_error": None, "tests": [], "stdout": ""}
        if os.path.exists(result_path) and os.path.getsize(result_path):
            with open(result_path, encoding="utf-8") as f:
                report = json.load(f)
        elif timed_out:
            running = ""
            if os.path.exists(result_path + ".running"):
                with open(result_path + ".running", encoding="utf-8") as f:
                    running = f.read().strip()
            where = f" while running {running}" if running else " while loading the code"
            report["load_error"] = f"timed out after {timeout:g}s{where} (infinite loop or too slow?)"
        else:
            tail = (err or b"").decode("utf-8", "replace").strip().splitlines()[-3:]
            report["load_error"] = "the program crashed the interpreter" + (": " + " ".join(tail) if tail else "")
        passed = sum(t["ok"] for t in report["tests"])
        report.update(passed=passed, failed=len(report["tests"]) - passed,
                      total=len(report["tests"]), timed_out=timed_out)
        return report
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _kill_tree(p):
    try:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
        else:
            import signal
            os.killpg(p.pid, signal.SIGKILL)
    except Exception:
        p.kill()
    try:
        p.wait(timeout=5)
    except Exception:
        pass


def summarize(report: dict) -> str:
    if report.get("load_error"):
        return f"could not run: {report['load_error']}"
    if not report["total"]:
        return "ran without errors (no tests)"
    lines = [f"{report['passed']}/{report['total']} tests passed"]
    lines += [f"✗ {t['name']}: {t['error']}" for t in report["tests"] if not t["ok"]]
    return "\n".join(lines)


def dedent(s: str) -> str:
    return textwrap.dedent(s).strip() + "\n"
