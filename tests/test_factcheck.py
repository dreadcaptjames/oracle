from oracle import webanswer

SRC = [{"n": 1, "title": "A", "url": "https://a", "text": "The bridge opened in 1932."}]


def test_check_returns_corrected_answer():
    out, n = webanswer.check("when?", "The bridge opened in 1931 and cost $9m [1].", SRC,
                             lambda p, s: "The bridge opened in 1932 [1].\nREMOVED: 2\nFINAL ANSWER: 1932 [1]")
    assert out.startswith("The bridge opened in 1932") and n == 2 and "REMOVED" not in out


def test_check_keeps_draft_when_checker_breaks():
    assert webanswer.check("q", "A long enough draft answer about the bridge [1].", SRC, lambda p, s: "ok") == (None, 0)


def test_fact_prompt_is_strict():
    assert "Never fill a gap" in webanswer.system_prompt("fact")

import json

SRC2 = [{"n": 1, "title": "A", "url": "https://a", "text": "The Golden Gate Bridge opened to traffic on May 27, 1937. It is in San Francisco."}]


def fake(answers):
    def gen(p, s):
        if s == webanswer.CLAIMS_SYSTEM:
            return json.dumps([{"claim": "The bridge opened in 1937"}, {"claim": "It cost $35 million"},
                               {"claim": "It opened in 1936"}])
        if s == webanswer.VERIFY_ONE:
            return json.dumps(answers.pop(0))
        return "The bridge opened in 1937 [1] and cost $35 million.\nFINAL ANSWER: 1937 [1]"
    return gen


def test_quotes_must_really_be_in_the_source_and_numbers_are_checked():
    gen = fake([
        {"verdict": "supported", "source": 1, "quote": "The Golden Gate Bridge opened to traffic on May 27, 1937."},
        {"verdict": "supported", "source": 1, "quote": "The bridge cost 35 million dollars to build."},  # invented quote
        {"verdict": "contradicted", "source": 1, "quote": "opened to traffic on May 27, 1937", "correction": "1937"}])
    v = webanswer.verify("when?", "draft", SRC2, gen)
    assert [r["verdict"] for r in v["claims"]] == ["supported", "not_found", "contradicted"]
    assert "35 million" not in v["text"] and "1937 [1]" in v["text"]


def test_strip_unsourced_numbers_keeps_citations():
    out = webanswer.strip_unsourced_numbers("Opened in 1937 [1]. Built by 4000 workers [1].", {"1937"})
    assert out == "Opened in 1937 [1]."
