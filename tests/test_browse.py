import json

import pytest

from oracle import browse


def test_understanding_requests():
    assert browse.wants_browse("go to Civitai and find a good model for comic book characters")
    assert browse.wants_browse("on Hugging Face, find a small speech model")
    assert browse.wants_browse("visit example.com and look for their pricing")
    assert not browse.wants_browse("what is the capital of France?")
    assert browse.site_of("go to civitai.com and find x")[0] == "Civitai"
    assert browse.site_of("go on hugging face and find x")[0] == "Hugging Face"
    assert browse.site_of("visit shop.example.co.uk and find a kettle")[2] == "shop.example.co.uk"


CIVITAI = {"items": [
    {"id": 101, "name": "Comic Panel Style", "type": "LORA", "tags": ["comic", "style"],
     "stats": {"downloadCount": 52000, "rating": 4.9, "thumbsUpCount": 3100}, "creator": {"username": "artist1"},
     "modelVersions": [{"baseModel": "SDXL 1.0"}]},
    {"id": 202, "name": "Inkverse Comics XL", "type": "Checkpoint", "tags": ["comic", "anime"],
     "stats": {"downloadCount": 88000, "rating": 4.8, "thumbsUpCount": 5000}, "creator": {"username": "artist2"},
     "modelVersions": [{"baseModel": "Illustrious"}]}]}


class LLM:
    def __init__(self):
        self.prompts = []

    def generate(self, prompt, system="", **k):
        self.prompts.append((system[:40], prompt))
        if system.startswith("Plan a search"):
            return json.dumps({"goal": "a model for comic book characters", "queries": ["comic book", "comic style"],
                               "kind": "", "good_means": "rating and downloads"})
        return ("**Top pick: [Inkverse Comics XL](https://civitai.com/models/202)** [2], a checkpoint on Illustrious, "
                "88k downloads. Also [Comic Panel Style](https://civitai.com/models/101) [1]. "
                "And [Fake](https://civitai.com/models/999).")


def test_civitai_end_to_end(monkeypatch):
    urls = []
    monkeypatch.setattr(browse, "_get_json", lambda url, timeout=20: urls.append(url) or CIVITAI)
    llm = LLM()
    a = browse.BrowseSolver(llm, "m").solve("go to Civitai and find a good model for comic book characters")
    assert all("civitai.com/api/v1/models" in u and "nsfw=false" in u for u in urls) and len(urls) == 2
    assert "https://civitai.com/models/202" in a.answer and a.meta["cited"] == [1, 2]
    assert "models/999" not in a.answer  # a link that wasn't really found is removed
    listing = llm.prompts[-1][1]
    assert "downloads: 88000" in listing and "base model: Illustrious" in listing


def test_without_a_model_still_returns_links(monkeypatch):
    monkeypatch.setattr(browse, "_get_json", lambda url, timeout=20: CIVITAI)
    a = browse.BrowseSolver(None).solve("go to civitai and find comic book models")
    assert "[Inkverse Comics XL](https://civitai.com/models/202)" in a.answer
    assert a.answer.index("Inkverse") < a.answer.index("Comic Panel")  # most downloaded first


def test_other_sites_are_browsed(monkeypatch):
    from oracle import search
    monkeypatch.setattr(search, "search", lambda q, n=6: ([{"title": "Kettle A", "url": "https://shop.example.com/k/a",
                                                            "snippet": "1.7L kettle"},
                                                           {"title": "Elsewhere", "url": "https://other.com/x", "snippet": ""}],
                                                          "test"))
    pages = {}

    def fake_read(url, render=True):
        pages[url] = True
        return {"url": url, "title": "page " + url, "text": "Kettles: A 1.7L $30, B 1L $20",
                "links": [("Kettle B", "https://shop.example.com/k/b"), ("Off site", "https://ads.com/z")]}
    monkeypatch.setattr(browse, "read_page", fake_read)
    a = browse.BrowseSolver(None).solve("visit shop.example.com and find a cheap kettle")
    assert "shop.example.com/k/a" in a.answer and "other.com" not in a.answer
    assert all("shop.example.com" in u for u in pages)  # never leaves the site


def test_unknown_site():
    a = browse.BrowseSolver(None).solve("find me something nice")
    assert "Which website" in a.answer


def test_civitai_retries_with_plain_search(monkeypatch):
    calls = []

    def flaky(url, timeout=20):
        calls.append(url)
        if "sort=" in url:
            raise OSError("HTTP 400")
        return CIVITAI
    monkeypatch.setattr(browse, "_get_json", flaky)
    assert len(browse.civitai("comic", "Checkpoint")) == 2 and "sort=" not in calls[-1]


def test_sites_named_in_words(monkeypatch):
    from oracle import search
    assert browse.wants_browse("look up the Wacom website and find the cheapest drawing tablet")
    assert browse.wants_browse("look up ArtStation and browse it for sci-fi concept art")
    assert browse.wants_browse("browse https://example.com/shop and find a kettle")
    assert browse.named_site("look up the Wacom website and find a tablet") == "Wacom"
    assert browse.named_site("look up ArtStation and browse it") == "ArtStation"
    monkeypatch.setattr(search, "search", lambda q, n=6: ([
        {"title": "Wacom - Wikipedia", "url": "https://en.wikipedia.org/wiki/Wacom"},
        {"title": "Wacom | Pen tablets", "url": "https://www.wacom.com/en-us"}], "test"))
    assert browse.resolve_site("Wacom") == ("Wacom", "https://www.wacom.com", "www.wacom.com")
    assert browse.resolve_site("civitai")[0] == "Civitai"  # known sites need no lookup


def test_look_up_then_browse(monkeypatch):
    from oracle import search
    monkeypatch.setattr(search, "search", lambda q, n=6: ([
        {"title": "ArtStation", "url": "https://www.artstation.com/", "snippet": "showcase for artists"}], "test"))
    read = []

    def fake_read(url, render=True):
        read.append(url)
        return {"url": url, "title": "ArtStation - " + url, "text": "Explore sci-fi concept art, trending projects",
                "links": [("Sci-fi", "https://www.artstation.com/channels/science_fiction")]}
    monkeypatch.setattr(browse, "read_page", fake_read)
    a = browse.BrowseSolver(None).solve("look up ArtStation and browse it")
    assert read and read[0] == "https://www.artstation.com" and "artstation.com" in a.answer
    assert all("artstation.com" in u for u in read)


def test_starts_at_a_given_link(monkeypatch):
    from oracle import search
    monkeypatch.setattr(search, "search", lambda q, n=6: ([], "test"))
    read = []
    monkeypatch.setattr(browse, "read_page", lambda url, render=True: read.append(url) or {
        "url": url, "title": "Shop", "text": "Kettle A $30", "links": []})
    browse.BrowseSolver(None).solve("browse https://shop.example.com/kitchen/kettles and find the cheapest")
    assert read[0] == "https://shop.example.com/kitchen/kettles"
