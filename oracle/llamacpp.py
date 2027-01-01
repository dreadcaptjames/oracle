"""llama.cpp, fetched on demand for running one chat model across two computers (see oracle/pool.py).

Only two of its programs are used: llama-server (on the computer that asks) and ggml-rpc-server (on the
computer that lends its graphics card). The build that suits this computer's card is downloaded from
llama.cpp's own GitHub releases into ORACLE's big-files folder.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from . import setup

RELEASES = os.environ.get("ORACLE_LLAMA_RELEASES", "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest")
SERVER = ("llama-server",)
RPC = ("ggml-rpc-server", "rpc-server")  # renamed upstream; older builds used the short name


class LlamaError(RuntimeError):
    pass


def root() -> Path:
    from .storage import big_dir
    d = big_dir() / "llamacpp"
    d.mkdir(parents=True, exist_ok=True)
    return d


def runtime_dir() -> Path:
    return root() / "runtime"


def find(names, base: Path | None = None) -> Path | None:
    base = base or runtime_dir()
    if not base.exists():
        return None
    for n in names:
        for cand in (n + ".exe", n) if sys.platform == "win32" else (n,):
            for p in sorted(base.rglob(cand)):
                if p.is_file():
                    if sys.platform != "win32":
                        try:
                            p.chmod(0o755)  # archives don't always keep the executable bit
                        except OSError:
                            pass
                    return p
    return None


def pick(assets: list, g: dict) -> list:
    """Release assets for this computer: the program archive, plus the CUDA runtime beside it for NVIDIA."""
    names = {a["name"]: a for a in assets}

    def get(*must, avoid=(), ext=(".zip", ".tar.gz")):
        for n in sorted(names):
            low = n.lower()
            if low.endswith(ext) and all(m in low for m in must) and not any(x in low for x in avoid):
                return names[n]
    vendor = (g or {}).get("vendor")
    arch = "arm64" if setup._arch() != "amd64" else "x64"
    if sys.platform == "win32":
        if vendor == "nvidia":
            main = get("bin-win-cuda-12", arch, avoid=("cudart",)) or get("bin-win-cuda", arch, avoid=("cudart",))
            if main:
                ver = main["name"].lower().split("bin-win-cuda-", 1)[1].split("-", 1)[0]
                rt = get("cudart", f"win-cuda-{ver}", arch)
                return [main] + ([rt] if rt else [])
        if vendor in ("amd", "intel", "nvidia"):
            main = get("bin-win-vulkan", arch)
            if main:
                return [main]
        main = get("bin-win-cpu", arch)
        return [main] if main else []
    if sys.platform == "darwin":
        main = get("bin-macos-arm64") if arch == "arm64" else get("bin-macos-x64")
        return [main] if main else []
    if vendor == "nvidia":
        main = get("bin-ubuntu-cuda-12", arch, avoid=("cudart",)) or get("bin-ubuntu-cuda", arch, avoid=("cudart",))
        if main:
            ver = main["name"].lower().split("bin-ubuntu-cuda-", 1)[1].split("-", 1)[0]
            rt = get("cudart", f"ubuntu-cuda-{ver}", arch)
            return [main] + ([rt] if rt else [])
    if vendor in ("amd", "intel", "nvidia"):  # Vulkan runs on almost every recent card
        main = get("bin-ubuntu-vulkan", arch)
        if main:
            return [main]
    main = get(f"bin-ubuntu-{arch}.") or get("bin-ubuntu", arch, avoid=("vulkan", "cuda", "rocm", "sycl", "openvino",
                                                                           "zdnn", "cudart"))
    return [main] if main else []


def latest_release() -> dict:
    req = urllib.request.Request(RELEASES, headers={"User-Agent": "oracle-engine", "Accept": "application/vnd.github+json"})
    return json.loads(urllib.request.urlopen(req, timeout=30).read())


def _unpack(archive: Path, dest: Path):
    if archive.name.endswith(".tar.gz"):
        with tarfile.open(archive) as t:
            t.extractall(dest, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(dest)
    else:
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
    archive.unlink(missing_ok=True)


def install(rel: dict, progress=None) -> Path:
    from . import imagegen
    picks = pick(rel.get("assets", []), imagegen._runtime_gpu())
    if not picks:
        raise LlamaError("no llama.cpp build for this computer in release " + str(rel.get("tag_name")))
    dest = runtime_dir()
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    for a in picks:
        f = root() / a["name"]
        imagegen.download(a["browser_download_url"], f, progress, f"downloading llama.cpp ({a['name']})")
        _unpack(f, dest)
    srv, rpc = find(SERVER, dest), find(RPC, dest)
    if not srv or not rpc:
        raise LlamaError("the llama.cpp download had no llama-server / rpc-server in it")
    for lib in list(dest.rglob("*.dll")) + list(dest.rglob("*.so*")) + list(dest.rglob("*.dylib")):
        if lib.is_file() and lib.parent != srv.parent and not (srv.parent / lib.name).exists():
            shutil.copy2(lib, srv.parent / lib.name)  # CUDA runtime libraries must sit next to the programs
    (dest / "oracle-version.json").write_text(json.dumps({"tag": rel.get("tag_name"),
                                                         "assets": [a["name"] for a in picks]}))
    return dest


def ensure(progress=None) -> tuple:
    """(llama-server, rpc-server) paths, downloading llama.cpp first if it isn't here yet."""
    srv, rpc = find(SERVER), find(RPC)
    if not srv or not rpc:
        setup._say(progress, "getting llama.cpp (used to run one chat model across two computers)")
        install(latest_release(), progress)
        srv, rpc = find(SERVER), find(RPC)
    return srv, rpc
