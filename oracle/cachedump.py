"""Clear ORACLE's caches ("clear the pipes") when it feels bogged down.

What it clears, all of it rebuilt automatically the next time it's needed:
  * remembered web searches and pages read;
  * small lookup caches (image tool help text, fonts);
  * the language and image models held in memory (Ollama unloads them, freeing RAM and graphics memory;
    the next question loads the model again, which takes a few seconds);
  * the private search engine (SearXNG) is restarted, so a stuck engine or a rested one starts fresh;
  * DuckDuckGo's 15-minute rest after a human check is lifted.
Nothing you made or saved is touched: chats, projects, learned subjects, settings, downloaded models and
transcripts all stay.
"""
from __future__ import annotations

import gc


def clear(server_state: dict | None = None) -> dict:
    done, freed = [], 0
    from . import search
    with search._cache_lock:
        freed = len(search._cache)
        search._cache.clear()
    search._pace["cool_until"] = 0.0
    done.append(f"forgot {freed} remembered searches and pages")
    try:
        from . import imagegen
        imagegen._HELP_CACHE.clear()
        imagegen.free_gpu_memory()
        done.append("unloaded the models from memory")
    except Exception:
        pass
    try:
        from . import typefaces
        for name in dir(typefaces):
            f = getattr(typefaces, name)
            if hasattr(f, "cache_clear"):
                f.cache_clear()
    except Exception:
        pass
    try:
        from . import metasearch
        if metasearch._state.get("proc") is not None or metasearch._state.get("status") == "failed":
            metasearch.stop()
            metasearch._state.update(status="off", failed_at=0, error=None)
            metasearch.ensure_background()
            done.append("restarted the search engine")
    except Exception:
        pass
    gc.collect()
    return {"ok": True, "note": "Cache cleared: " + "; ".join(done) + "."}
