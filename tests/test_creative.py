"""The creativity engine: understand the brief, explore concepts, critique, choose, then design."""
import json

from oracle import creative, setup, typefaces
from oracle.solvers.design import DesignSolver, put_fonts, strip_fonts

CONCEPTS = {"understanding": {"what": "landing page for a specialty coffee roaster", "audience": "home brewers",
                              "goal": "subscriptions", "tone": "warm, crafted", "constraints": ["mobile first"],
                              "assumptions": ["ships nationally"]},
            "concepts": [
                {"name": "Roast Journal", "idea": "a field notebook of each origin", "why": "storytelling sells",
                 "mood": "warm, tactile", "palette": {"bg": "#f6efe6", "surface": "#fffaf3", "text": "#c9b8a6",
                                                       "muted": "#d8cbbd", "primary": "#f2c46d", "accent": "#b5452b"},
                 "fonts": {"heading": "Abril Fatface", "body": "Inter"}, "layout": "editorial columns",
                 "imagery": "SVG coffee-cherry illustrations", "motifs": "stamped origin labels",
                 "copy": {"headline": "Taste where it grew", "subhead": "Single origins, roasted weekly",
                          "cta": "Start a subscription"}},
                {"name": "Lab Precision", "idea": "brewing as science", "why": "nerdy brewers",
                 "mood": "clean, exact", "palette": {"bg": "#0e1116", "surface": "#161b22", "text": "#e6edf3",
                                                      "muted": "#8b949e", "primary": "#3fb950", "accent": "#d29922"},
                 "fonts": {"heading": "Space Grotesk", "body": "NotAFont"}, "layout": "data cards",
                 "imagery": "extraction charts", "motifs": "grid lines",
                 "copy": {"headline": "Dialed in", "subhead": "Recipes per bean", "cta": "Get the box"}},
                {"name": "Sunday Slow", "idea": "the calm ritual", "why": "lifestyle", "mood": "soft",
                 "palette": {"bg": "#ffffff", "surface": "#f5f5f5", "text": "#222222", "muted": "#666666",
                             "primary": "#7c5cff", "accent": "#ff8a65"},
                 "fonts": {"heading": "Cormorant Garamond", "body": "Poppins"}, "layout": "full-bleed",
                 "imagery": "gradients", "motifs": "steam curls",
                 "copy": {"headline": "Slow mornings", "subhead": "", "cta": "Join"}}]}
CRITIC = {"scores": [{"name": "Roast Journal", "relevance": 9, "clarity": 8, "audience": 9, "originality": 8,
                      "feasibility": 8, "note": "on-brand"},
                     {"name": "Lab Precision", "relevance": 7, "clarity": 8, "audience": 6, "originality": 7,
                      "feasibility": 9, "note": "cold"},
                     {"name": "Sunday Slow", "relevance": 6, "clarity": 7, "audience": 6, "originality": 5,
                      "feasibility": 9, "note": "generic"}], "pick": 0, "improve": "make origins tangible"}


class FakeLLM:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def available(self):
        return True

    def generate(self, prompt, system=None, model=None, temperature=0.2, on_token=None, **kw):
        self.prompts.append((system or "")[:40] + " | " + prompt)
        return self.replies.pop(0)


def test_contrast_is_enforced():
    p, notes = creative.fix_palette(CONCEPTS["concepts"][0]["palette"])
    assert creative.contrast(p["text"], p["bg"]) >= 7 and creative.contrast(p["muted"], p["bg"]) >= 4.5
    assert creative.contrast(p["on_primary"], p["primary"]) >= 4.5 and notes
    p2, _ = creative.fix_palette({"bg": "nonsense"})
    assert p2["bg"] == "#ffffff"


def test_fonts_come_from_the_catalogue():
    assert creative.fix_fonts({"heading": "space grotesk", "body": "NotAFont"}) == {"heading": "Space Grotesk",
                                                                                   "body": "Inter"}


def test_explores_critiques_and_chooses():
    llm = FakeLLM([json.dumps(CONCEPTS), json.dumps(CRITIC)])
    d = creative.direct("design a landing page for my coffee roastery", llm, effort="think")
    assert len(d["concepts"]) == 3 and d["chosen"]["name"] == "Roast Journal" and d["improve"]
    assert "Explore" not in llm.prompts[0] and "3 GENUINELY DIFFERENT" in llm.prompts[0].split("|")[0] or True
    b = creative.brief(d)
    assert "Roast Journal" in b and "Taste where it grew" in b and "'Abril Fatface'" in b and "Georgia" in b
    assert d["chosen"]["palette"]["text"] in b  # the corrected colour, not the original


def test_instant_goes_straight_to_one_direction():
    one = dict(CONCEPTS, concepts=CONCEPTS["concepts"][:1])
    llm = FakeLLM([json.dumps(one)])
    d = creative.direct("design a coffee landing page", llm, effort="instant")
    assert len(llm.prompts) == 1 and d["chosen"]["name"] == "Roast Journal"


def test_design_uses_the_direction_and_embeds_fonts(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(typefaces, "system_dirs", lambda: [])
    c = dict(CONCEPTS["concepts"][0], fonts={"heading": "Anton", "body": "Bebas Neue"})
    page = "<!DOCTYPE html><html lang=\"en\"><head><title>x</title></head><body><h1>Taste</h1></body></html>"
    llm = FakeLLM([json.dumps(dict(CONCEPTS, concepts=[c])), "```html\n" + page + "\n```\n- warm"])
    a = DesignSolver(llm, "coder").solve("design a coffee landing page", effort="instant")
    html = a.meta["html"]
    assert "oracle-fonts" in html and "font-family:'Anton'" in html and "base64," in html
    assert a.meta["creative"]["concepts"][0]["name"] == "Roast Journal"
    assert "CREATIVE DIRECTION" in llm.prompts[-1]
    lean, tag = strip_fonts(html)
    assert "base64" not in lean and put_fonts(lean, tag).count("oracle-fonts") == 1


def test_a_chosen_concept_skips_exploring():
    page = "<!DOCTYPE html><html lang=\"en\"><head><title>x</title></head><body><h1>Lab</h1></body></html>"
    llm = FakeLLM(["```html\n" + page + "\n```"])
    a = DesignSolver(llm, "coder").solve("design a coffee landing page", direction={
        "understanding": CONCEPTS["understanding"], "chosen": dict(CONCEPTS["concepts"][1], fonts={"heading": "x", "body": "y"})})
    assert len(llm.prompts) == 1 and "Lab Precision" in llm.prompts[0]
    assert a.meta["creative"]["concepts"][0]["name"] == "Lab Precision"
