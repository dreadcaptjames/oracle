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
