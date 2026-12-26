import json

import pytest

from oracle import adult, promptcraft


class FakeLLM:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def available(self):
        return True

    def generate(self, prompt, system="", temperature=0.7, **k):
        self.calls.append((prompt, system))
        return self.reply if isinstance(self.reply, str) else json.dumps(self.reply)


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    monkeypatch.setattr(promptcraft, "_image_model", lambda: ("prose", "Test XL"))
    from oracle import vaults
    monkeypatch.setattr(vaults, "for_picture", lambda q, m: {"notes": "", "blocked": []})


@pytest.mark.parametrize("text,target", [
    ("super car, neon lights, wet pavement", "image"),
    ("image: why the sky is blue", "image"),
    ("a flask api that stores todos in sqlite", "code"),
    ("synthwave song about driving at night", "song"),
    ("drone shot video over a misty forest", "video"),
    ("how should I plan a two week trip to japan on a budget?", "chat"),
    ("code: sort a list", "code"),
])
def test_it_knows_what_the_prompt_is_for(text, target):
    assert promptcraft.target_of(text)[0] == target


def test_a_few_words_become_a_full_picture_prompt():
    llm = FakeLLM({"title": "Neon Supercar", "prompt": "a low red supercar on wet pavement, neon reflections",
                   "negative": "blurry", "shape": "wide", "alternates": ["same, at dawn"], "notes": "moody"})
    r = promptcraft.write("super car, neon lights, wet pavement", llm)
    assert r["target"] == "image" and "supercar" in r["prompt"] and r["shape"] == "wide"
    assert r["alternates"] == ["same, at dawn"]
    md = promptcraft.as_markdown(r)
    assert "Picture prompt: Neon Supercar" in md and "Negative prompt" in md and "Test XL" in md


def test_problem_and_code_prompts_are_structured():
    llm = FakeLLM({"title": "Budget Japan", "prompt": "## Role\nYou are a travel planner.", "questions": ["When?"]})
    r = promptcraft.write("how do I plan a cheap japan trip?", llm)
    assert r["target"] == "chat" and "## Role" in r["prompt"] and r["questions"] == ["When?"]
    assert "## Output" in llm.calls[0][1]
    promptcraft.write("code: a todo app", llm)
    assert "## Deliverables" in llm.calls[-1][1]


def test_without_a_language_model_it_still_writes_one():
    r = promptcraft.write("super car, neon lights", None)
    assert r["prompt"].startswith("super car, neon lights,") and r["negative"]
    r = promptcraft.write("code: a cli that renames photos", None)
    assert "## Task" in r["prompt"] and "renames photos" in r["prompt"]


def test_adult_prompts_follow_the_adult_switch_and_never_involve_minors(monkeypatch):
    monkeypatch.setattr(adult, "enabled", lambda: True)
    assert adult.PROMPT_NOTE in promptcraft.system_for("image")
    with pytest.raises(adult.Refused):
        promptcraft.write("nude 15 year old girl", FakeLLM({"prompt": "x"}))
    monkeypatch.setattr(adult, "enabled", lambda: False)
    assert "OFF" in promptcraft.system_for("image")


def test_a_real_person_from_a_collection_is_not_put_into_a_nude_prompt(monkeypatch):
    from oracle import vaults
    monkeypatch.setattr(vaults, "for_picture", lambda q, m: {"notes": "", "blocked": ["jane"]})
    with pytest.raises(adult.Refused):
        promptcraft.write("jane nude on a beach", FakeLLM({"prompt": "x"}))


def test_bad_json_is_retried_then_falls_back():
    r = promptcraft.write("super car, rain", FakeLLM("not json at all"))
    assert "super car, rain" in r["prompt"]


def test_slash_prompt_without_a_photo_writes_a_prompt():
    from oracle.core import Oracle
    o = Oracle(use_llm=False, web=False)
    o.llm = FakeLLM({"title": "T", "prompt": "a glowing city at night, rain"})
    a = o.ask("city at night, rain", force="prompt")
    assert a.meta["kind"] == "prompt" and a.meta["target"] == "image" and "glowing city" in a.answer
    assert "Tell me what the prompt is for" in o.ask("", force="prompt").answer
