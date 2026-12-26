"""Speed work: per-answer timing, reusing the loaded context size, the helper model, the disk web cache,
the speed test's advice, painting previews and painting a written prompt as written."""
from pathlib import Path

from oracle import benchmark, devices, imagegen, perf, search
from oracle.solvers import llm as L


def test_timing_summary_groups_by_kind():
    rec = perf.start("q")
    try:
        perf.from_ollama({"load_duration": 4e9, "prompt_eval_count": 100, "prompt_eval_duration": 1e9,
                          "eval_count": 380, "eval_duration": 10e9}, "m", "language model", 12.0)
        perf.add("painting", 9.0, model="x", steps=8)
    finally:
        out = perf.finish(rec)
    kinds = [p["kind"] for p in out["parts"]]
    assert kinds[:2] == ["language model", "painting"]
    lm = out["parts"][0]
    assert lm["calls"] == 1 and round(lm["load"]) == 4 and lm["tokens"] == 380
    assert "38 tokens/s" in out["line"] and "painting" in out["line"]
    assert perf.recent()[0]["line"] == out["line"]


def test_timing_off_without_a_record():
    assert perf.current() is None
    perf.add("painting", 1.0)  # no answer being timed: nothing happens, nothing breaks


def make(monkeypatch, trained=131072, cap=32768):
    s = L.LocalLLMSolver(model="m")
    monkeypatch.setattr(s, "trained_context", lambda model=None: trained)
    monkeypatch.setattr(L, "memory_cap", lambda: cap)
    return s


def test_num_ctx_reuses_a_bigger_loaded_size(monkeypatch):
    s = make(monkeypatch)
    monkeypatch.setattr(L, "_loaded_size", lambda host, model: 16384)
    assert s.num_ctx(500) == 16384  # already loaded bigger: no reload just to shrink
    assert s.num_ctx(20000) == 24576  # needs more: grows
    monkeypatch.setattr(L, "_loaded_size", lambda host, model: 131072)
    assert s.num_ctx(500) == 8192  # above what memory allows now: not reused


def test_helper_status_reasons(monkeypatch):
    monkeypatch.setattr(imagegen, "gpu", lambda: {"vendor": "nvidia", "vram_mb": 16000})
    monkeypatch.setattr(devices, "cpu", lambda task: False)
    monkeypatch.setattr(devices.setup, "recommended_model", lambda: "qwen3.5:9b")
    monkeypatch.delenv("ORACLE_MODEL", raising=False)
    monkeypatch.setattr(devices, "installed_models", lambda: set())
    assert devices.helper_status()["why"] == "not downloaded yet" and devices.helper_model() == ""
    monkeypatch.setattr(devices, "installed_models", lambda: {devices.HELPER_MODEL})
    assert devices.helper_status()["active"] and devices.helper_model() == devices.HELPER_MODEL
    monkeypatch.setattr(imagegen, "gpu", lambda: {"vendor": "nvidia", "vram_mb": 8000})
    assert not devices.helper_status()["active"]
    monkeypatch.setattr(imagegen, "gpu", lambda: {"vendor": "nvidia", "vram_mb": 16000})
    devices.set_helper("off")
    try:
        assert devices.helper_status()["why"] == "turned off"
    finally:
        devices.set_helper("auto")


def test_web_cache_survives_a_restart():
    search._remember("page", "https://example.com/x", "hello")
    with search._cache_lock:
        search._cache.clear()  # as after a restart: memory empty, disk kept
    assert search._cached("page", "https://example.com/x", 3600) == "hello"
    assert search.clear_cache() >= 1
    assert search._cached("page", "https://example.com/x", 3600) is None


def test_speed_test_advice():
    slow = benchmark.advice({"gpu": {"vendor": "nvidia", "vram_mb": 8192}, "ram_gb": 12,
                             "cold": {"load": 40}, "warm": {"tps": 5}})
    text = " ".join(slow)
    assert "slow drive" in text and "tokens/s" in text and "system memory" in text
    assert benchmark.advice({"gpu": {}, "ram_gb": 32})[0].startswith("No usable graphics card")


def test_preview_marker_only_when_the_preview_changes(tmp_path):
    pv = tmp_path / "pic.preview.png"
    seen = [0.0]
    assert imagegen._with_preview("step 1", pv, seen) == "step 1"  # not written yet
    pv.write_bytes(b"x")
    first = imagegen._with_preview("step 2", pv, seen)
    assert first.endswith(imagegen.PREVIEW_MARK.format("pic.preview.png"))
    assert imagegen._with_preview("step 3", pv, seen) == "step 3"  # unchanged since


def test_paint_it_skips_the_rewrite(monkeypatch):
    from oracle.solvers.image import ImageSolver
    s = ImageSolver(None)
    monkeypatch.setattr(s, "write_prompt", lambda *a, **k: (_ for _ in ()).throw(AssertionError("rewrote it")))
    monkeypatch.setattr(s, "look_up", lambda *a, **k: "")
    st = s.plan("a lighthouse at dusk, oil painting", verbatim={"prompt": "a lighthouse at dusk, oil painting",
                                                                "negative": "blurry", "shape": "portrait"})
    assert "a lighthouse at dusk, oil painting" in st["prompt"] and "blurry" in st["negative"]
    assert st["height"] > st["width"]
