"""Text themes that adapt to what a graphic is about: a game, a show, a genre, a mood.

A theme is a complete type treatment: font, weight, case, letter spacing, colours, outline,
shadow/glow/highlight box, tilt. ORACLE picks one in this order:

  1. a known game or franchise (below): its look, recreated with free look-alike fonts.
     Official logo fonts are licensed and can't be shipped, but if you own one (or a
     fan-made version) and add it in Settings → Fonts, or it's installed on your computer,
     ORACLE uses it instead (the `prefer` names);
  2. otherwise the language model designs a theme for the topic from ORACLE's catalogue
     of ~150 free display fonts (fantasy, sci-fi, military, horror, pixel, western, script…);
  3. otherwise a keyword-matched built-in style.
"""
from __future__ import annotations

import json
import re

# effect: shadow | glow | box | none.  fill may be "gradient:#top:#bottom".
GAMES = [
    (r"assassin'?s? ?creed|\bac (valhalla|mirage|odyssey|origins|unity|shadows|black flag)\b",
     {"name": "Assassin's Creed", "font": "Cinzel", "weight": 800, "upper": True, "fill": "#f4f1ea", "accent": "#c8102e",
      "stroke": "#0b0b0b", "stroke_w": 0.04, "effect": "shadow", "tracking": 0.06, "prefer": ["Trajan Pro", "Trajan Pro 3"]}),
    (r"no man'?s sky|\bnms\b",
     {"name": "No Man's Sky", "font": "Syncopate", "upper": True, "fill": "#ffffff", "accent": "#ffb347",
      "stroke": None, "stroke_w": 0, "effect": "glow", "glow": "#ff7b39", "tracking": 0.18}),
    (r"helldivers",
     {"name": "Helldivers 2", "font": "Big Shoulders Stencil Display", "weight": 800, "upper": True, "fill": "#ffe81f",
      "accent": "#ffffff", "stroke": "#000000", "stroke_w": 0.06, "effect": "shadow", "tracking": 0.04,
      "badge_color": "#ffe81f", "prefer": ["FS Sinclair"]}),
    (r"elden ring|dark souls|demon'?s souls|\bsouls(like|borne)?\b|lies of p",
     {"name": "Souls-like", "font": "Cormorant SC", "weight": 700, "upper": True, "fill": "#e9dcb5", "accent": "#d4a64a",
      "stroke": None, "stroke_w": 0, "effect": "glow", "glow": "#000000", "tracking": 0.12}),
    (r"bloodborne",
     {"name": "Bloodborne", "font": "Grenze Gotisch", "weight": 700, "upper": False, "fill": "#e8dcc8", "accent": "#9b111e",
      "stroke": None, "stroke_w": 0, "effect": "glow", "glow": "#000000", "tracking": 0.02}),
    (r"\bhalo\b",
     {"name": "Halo", "font": "Michroma", "upper": True, "fill": "#e8f3ff", "accent": "#7fd1ff", "stroke": "#06121f",
      "stroke_w": 0.04, "effect": "glow", "glow": "#2a9df4", "tracking": 0.08, "prefer": ["Halo"]}),
    (r"destiny ?2?\b",
     {"name": "Destiny", "font": "Inter", "weight": 800, "upper": True, "fill": "#ffffff", "accent": "#ceae33",
      "stroke": None, "stroke_w": 0, "effect": "shadow", "tracking": 0.14}),
    (r"call of duty|\bcod\b|warzone|black ops|modern warfare",
     {"name": "Call of Duty", "font": "Teko", "weight": 700, "upper": True, "fill": "#ffffff", "accent": "#9bd22c",
      "stroke": "#000000", "stroke_w": 0.05, "effect": "shadow", "tracking": 0.03}),
    (r"battlefield",
     {"name": "Battlefield", "font": "Teko", "weight": 700, "upper": True, "fill": "#ffffff", "accent": "#ff6a00",
      "stroke": "#000000", "stroke_w": 0.04, "effect": "shadow", "tracking": 0.05}),
    (r"fortnite",
     {"name": "Fortnite", "font": "Luckiest Guy", "upper": True, "fill": "gradient:#ffffff:#bfe3ff", "accent": "#ffd400",
      "stroke": "#1b1464", "stroke_w": 0.1, "effect": "shadow", "tilt": 3, "prefer": ["Burbank Big Condensed Black",
                                                                                     "Burbank Big Condensed"]}),
    (r"minecraft",
     {"name": "Minecraft", "font": "Silkscreen", "upper": True, "fill": "#ffffff", "accent": "#5fd35f", "stroke": "#3a3a3a",
      "stroke_w": 0.06, "effect": "shadow", "prefer": ["Minecraft", "Minecraftia", "Minecraft Ten"]}),
    (r"valorant",
     {"name": "Valorant", "font": "Anton", "upper": True, "fill": "#ece8e1", "accent": "#ff4655", "stroke": None,
      "stroke_w": 0, "effect": "box", "box": "#ff4655", "box_text": "#0f1923", "tilt": 0, "prefer": ["Tungsten", "Valorant"]}),
    (r"apex legends|\bapex\b",
     {"name": "Apex Legends", "font": "Teko", "weight": 700, "upper": True, "fill": "#ffffff", "accent": "#da292a",
      "stroke": "#000000", "stroke_w": 0.05, "effect": "shadow", "tracking": 0.04}),
    (r"cyberpunk|2077|night city",
     {"name": "Cyberpunk 2077", "font": "Chakra Petch", "weight": 700, "upper": True, "fill": "#fcee0a", "accent": "#02d7f2",
      "stroke": "#000000", "stroke_w": 0.04, "effect": "glow", "glow": "#ff003c", "tracking": 0.04, "tilt": 0}),
    (r"starfield",
     {"name": "Starfield", "font": "Barlow Condensed", "weight": 700, "upper": True, "fill": "#ffffff", "accent": "#e8a33d",
      "stroke": None, "stroke_w": 0, "effect": "shadow", "tracking": 0.2}),
    (r"fallout|vault[- ]?tec|pip[- ]?boy",
     {"name": "Fallout", "font": "Share Tech Mono", "upper": True, "fill": "#1bff80", "accent": "#ffd23f",
      "stroke": "#002b12", "stroke_w": 0.04, "effect": "glow", "glow": "#00ff66", "tracking": 0.04,
      "prefer": ["Monofonto", "Overseer"]}),
    (r"skyrim|elder scrolls|oblivion",
     {"name": "The Elder Scrolls", "font": "Cinzel", "weight": 700, "upper": True, "fill": "#f2efe6", "accent": "#c9b37e",
      "stroke": None, "stroke_w": 0, "effect": "glow", "glow": "#000000", "tracking": 0.1, "prefer": ["Trajan Pro"]}),
    (r"witcher",
     {"name": "The Witcher", "font": "Metamorphous", "upper": True, "fill": "#e9e4d8", "accent": "#b81c1c",
      "stroke": "#0a0a0a", "stroke_w": 0.04, "effect": "shadow", "tracking": 0.05}),
    (r"\bgta\b|grand theft auto",
     {"name": "Grand Theft Auto", "font": "Rubik Mono One", "upper": True, "fill": "#ffffff", "accent": "#f7c600",
      "stroke": "#000000", "stroke_w": 0.09, "effect": "shadow", "prefer": ["Pricedown", "Pricedown Bl"]}),
    (r"red dead|\brdr ?2?\b",
     {"name": "Red Dead Redemption", "font": "Rye", "upper": True, "fill": "#f1e6d0", "accent": "#b3001b",
      "stroke": "#1a0d05", "stroke_w": 0.05, "effect": "shadow", "tracking": 0.02, "prefer": ["Chinese Rocks"]}),
    (r"resident evil|\bre ?[2-9]\b|biohazard",
     {"name": "Resident Evil", "font": "Cinzel", "weight": 700, "upper": True, "fill": "#e9e9e9", "accent": "#b00000",
      "stroke": None, "stroke_w": 0, "effect": "glow", "glow": "#4d0000", "tracking": 0.08}),
    (r"dead by daylight|\bdbd\b",
     {"name": "Dead by Daylight", "font": "Rubik Wet Paint", "upper": True, "fill": "#e8e8e8", "accent": "#c4001a",
      "stroke": None, "stroke_w": 0, "effect": "glow", "glow": "#5a0000"}),
    (r"phasmophobia|ghost hunt",
     {"name": "Phasmophobia", "font": "Special Elite", "upper": True, "fill": "#e9f5e9", "accent": "#7dff8a",
      "stroke": None, "stroke_w": 0, "effect": "glow", "glow": "#2bff6a", "tracking": 0.04}),
    (r"five nights|fnaf",
     {"name": "Five Nights at Freddy's", "font": "VT323", "upper": True, "fill": "#ffffff", "accent": "#ff3030",
      "stroke": "#000000", "stroke_w": 0.06, "effect": "glow", "glow": "#000000"}),
    (r"lethal company",
     {"name": "Lethal Company", "font": "VT323", "upper": True, "fill": "#ff5a1f", "accent": "#ffd400",
      "stroke": None, "stroke_w": 0, "effect": "glow", "glow": "#ff2a00", "tracking": 0.04}),
    (r"overwatch",
     {"name": "Overwatch", "font": "Teko", "weight": 700, "upper": True, "fill": "#ffffff", "accent": "#f99e1a",
      "stroke": "#1c2541", "stroke_w": 0.05, "effect": "shadow", "tilt": 2, "prefer": ["Big Noodle Titling",
                                                                                       "BigNoodleTitling"]}),
    (r"league of legends|\blol\b|arcane",
     {"name": "League of Legends", "font": "Marcellus SC", "upper": True, "fill": "#f0e6d2", "accent": "#c8aa6e",
      "stroke": "#010a13", "stroke_w": 0.04, "effect": "glow", "glow": "#0ac8b9", "tracking": 0.06,
      "prefer": ["Beaufort for LOL"]}),
    (r"diablo",
     {"name": "Diablo", "font": "Grenze Gotisch", "weight": 800, "upper": True, "fill": "#e8d8b0", "accent": "#d10000",
      "stroke": "#000000", "stroke_w": 0.04, "effect": "glow", "glow": "#7a0000", "prefer": ["Exocet"]}),
    (r"world of warcraft|\bwow\b|warcraft|hearthstone",
     {"name": "Warcraft", "font": "Marcellus SC", "upper": True, "fill": "gradient:#fff3b0:#d79b22", "accent": "#ffffff",
      "stroke": "#2a1500", "stroke_w": 0.06, "effect": "shadow", "prefer": ["Friz Quadrata", "Friz Quadrata Std"]}),
    (r"zelda|hyrule|tears of the kingdom|breath of the wild",
     {"name": "The Legend of Zelda", "font": "Cormorant SC", "weight": 700, "upper": True, "fill": "#f6efd9",
      "accent": "#d8b24a", "stroke": None, "stroke_w": 0, "effect": "glow", "glow": "#0b2b1a", "tracking": 0.1,
      "prefer": ["Hylia Serif"]}),
    (r"pok[eé]mon",
     {"name": "Pokémon", "font": "Bowlby One SC", "upper": True, "fill": "#ffcb05", "accent": "#ffffff",
      "stroke": "#2a75bb", "stroke_w": 0.12, "effect": "shadow", "tilt": 2, "prefer": ["Pokemon Solid"]}),
    (r"mario|nintendo switch|smash bros",
     {"name": "Super Mario", "font": "Titan One", "upper": True, "fill": "#ffffff", "accent": "#ffd400",
      "stroke": "#e4000f", "stroke_w": 0.1, "effect": "shadow", "tilt": 3}),
    (r"sonic",
     {"name": "Sonic", "font": "Russo One", "upper": True, "fill": "#ffffff", "accent": "#ffd700", "stroke": "#0b3fa8",
      "stroke_w": 0.1, "effect": "shadow", "tilt": 4}),
    (r"among us",
     {"name": "Among Us", "font": "Lilita One", "upper": True, "fill": "#ffffff", "accent": "#c51111", "stroke": "#000000",
      "stroke_w": 0.1, "effect": "shadow"}),
    (r"rocket league",
     {"name": "Rocket League", "font": "Bai Jamjuree", "weight": 700, "upper": True, "fill": "#ffffff", "accent": "#ff8a00",
      "stroke": "#0b2c6b", "stroke_w": 0.05, "effect": "glow", "glow": "#1e90ff", "tilt": 3}),
    (r"rainbow six|\br6\b|siege",
     {"name": "Rainbow Six Siege", "font": "Teko", "weight": 600, "upper": True, "fill": "#ffffff", "accent": "#f5b400",
      "stroke": None, "stroke_w": 0, "effect": "shadow", "tracking": 0.08}),
    (r"counter[- ]?strike|\bcs ?2\b|\bcsgo\b",
     {"name": "Counter-Strike", "font": "Saira Condensed", "weight": 800, "upper": True, "fill": "#ffffff",
      "accent": "#de9b35", "stroke": "#000000", "stroke_w": 0.05, "effect": "shadow"}),
    (r"sea of thieves|pirate",
     {"name": "Sea of Thieves", "font": "Pirata One", "upper": False, "fill": "gradient:#fff1c1:#d8a23a",
      "accent": "#ffffff", "stroke": "#2b1600", "stroke_w": 0.06, "effect": "shadow"}),
    (r"baldur'?s gate|\bbg3\b|dungeons (and|&) dragons|\bd&d\b",
     {"name": "Baldur's Gate", "font": "Cinzel Decorative", "weight": 700, "upper": True, "fill": "#f3e7c9",
      "accent": "#c9a227", "stroke": None, "stroke_w": 0, "effect": "glow", "glow": "#3b0a45", "tracking": 0.04}),
    (r"hollow knight|silksong",
     {"name": "Hollow Knight", "font": "Cormorant SC", "weight": 700, "upper": True, "fill": "#ffffff", "accent": "#bfe3ff",
      "stroke": None, "stroke_w": 0, "effect": "glow", "glow": "#3d6fa3", "tracking": 0.12}),
    (r"\bhades\b",
     {"name": "Hades", "font": "Cinzel Decorative", "weight": 800, "upper": True, "fill": "#ffe9b0", "accent": "#ff4d1a",
      "stroke": "#2a0000", "stroke_w": 0.05, "effect": "glow", "glow": "#b31200"}),
    (r"stardew|animal crossing|cozy",
     {"name": "Cozy farm", "font": "Fredoka", "weight": 700, "upper": False, "fill": "#fff7e0", "accent": "#7cc242",
      "stroke": "#6b3e1e", "stroke_w": 0.09, "effect": "shadow"}),
    (r"terraria",
     {"name": "Terraria", "font": "Fredoka", "weight": 700, "upper": True, "fill": "gradient:#ffffff:#b8e986",
      "accent": "#ffd400", "stroke": "#1d3b1d", "stroke_w": 0.08, "effect": "shadow"}),
    (r"subnautica",
     {"name": "Subnautica", "font": "Exo 2", "weight": 800, "upper": True, "fill": "#ffffff", "accent": "#4fe3ff",
      "stroke": None, "stroke_w": 0, "effect": "glow", "glow": "#0077b6", "tracking": 0.08}),
    (r"death stranding",
     {"name": "Death Stranding", "font": "Syncopate", "upper": True, "fill": "#f2f2f2", "accent": "#d4af37",
      "stroke": None, "stroke_w": 0, "effect": "shadow", "tracking": 0.25}),
    (r"mass effect|star citizen|elite dangerous|\bspace\b.*\bsim",
     {"name": "Space sci-fi", "font": "Orbitron", "weight": 800, "upper": True, "fill": "#ffffff", "accent": "#ff7100",
      "stroke": None, "stroke_w": 0, "effect": "glow", "glow": "#ff7100", "tracking": 0.08}),
    (r"\bdoom\b",
     {"name": "DOOM", "font": "Metal Mania", "upper": True, "fill": "gradient:#ffd27a:#c21500", "accent": "#ffffff",
      "stroke": "#1a0000", "stroke_w": 0.06, "effect": "glow", "glow": "#ff3d00"}),
    (r"\brust\b|dayz|escape from tarkov|tarkov|scum",
     {"name": "Survival", "font": "Staatliches", "upper": True, "fill": "#eae3d2", "accent": "#cd412b",
      "stroke": "#111111", "stroke_w": 0.05, "effect": "shadow", "tracking": 0.04}),
    (r"warframe",
     {"name": "Warframe", "font": "Michroma", "upper": True, "fill": "#ffffff", "accent": "#d6b25e", "stroke": None,
      "stroke_w": 0, "effect": "glow", "glow": "#a3d8ff", "tracking": 0.1}),
    (r"valheim|viking|norse|god of war",
     {"name": "Norse", "font": "Uncial Antiqua", "upper": True, "fill": "#efe6d2", "accent": "#d9a441",
      "stroke": "#120d06", "stroke_w": 0.05, "effect": "shadow", "tracking": 0.04}),
    (r"ghost of tsushima|ghost of y[oō]tei|sekiro|samurai|ninja|shogun",
     {"name": "Samurai", "font": "Yuji Syuku", "upper": False, "fill": "#f7f3ea", "accent": "#c1121f",
      "stroke": None, "stroke_w": 0, "effect": "glow", "glow": "#000000"}),
    (r"far cry",
     {"name": "Far Cry", "font": "Rubik Spray Paint", "upper": True, "fill": "#ffffff", "accent": "#ff6b00",
      "stroke": None, "stroke_w": 0, "effect": "shadow"}),
    (r"borderlands",
     {"name": "Borderlands", "font": "Bangers", "upper": True, "fill": "#ffd400", "accent": "#ffffff",
      "stroke": "#000000", "stroke_w": 0.12, "effect": "shadow", "tilt": 4}),
    (r"splatoon",
     {"name": "Splatoon", "font": "Rubik Wet Paint", "upper": True, "fill": "#e9ff00", "accent": "#ff2fd6",
      "stroke": "#120024", "stroke_w": 0.06, "effect": "shadow", "tilt": 4}),
    (r"persona ?[345]?",
     {"name": "Persona", "font": "Anton", "upper": True, "fill": "#ffffff", "accent": "#e60012", "stroke": None,
      "stroke_w": 0, "effect": "box", "box": "#000000", "box_text": "#ffffff", "tilt": 6}),
    (r"genshin|honkai|wuthering waves|zenless",
     {"name": "Anime gacha", "font": "Cinzel", "weight": 700, "upper": True, "fill": "#fffaf0", "accent": "#e2b659",
      "stroke": None, "stroke_w": 0, "effect": "glow", "glow": "#4b5fd6", "tracking": 0.08}),
    (r"cuphead|1930s|rubber ?hose",
     {"name": "Cuphead", "font": "Sancreek", "upper": True, "fill": "#f9e7b0", "accent": "#d7261e",
      "stroke": "#1a0f05", "stroke_w": 0.07, "effect": "shadow"}),
    (r"hogwarts|harry potter|wizard",
     {"name": "Wizarding", "font": "IM Fell English SC", "upper": False, "fill": "gradient:#fff6d5:#d6a940",
      "accent": "#ffffff", "stroke": None, "stroke_w": 0, "effect": "glow", "glow": "#3a2200"}),
    (r"factorio|satisfactory",
     {"name": "Factory builder", "font": "Titillium Web", "weight": 700, "upper": True, "fill": "#ffffff",
      "accent": "#ff9a00", "stroke": "#1a1a1a", "stroke_w": 0.05, "effect": "shadow"}),
    (r"palworld",
     {"name": "Palworld", "font": "Lilita One", "upper": True, "fill": "#ffffff", "accent": "#4fc3f7",
      "stroke": "#0d47a1", "stroke_w": 0.1, "effect": "shadow"}),
    (r"star wars|jedi|mandalorian",
     {"name": "Star Wars-like", "font": "Orbitron", "weight": 900, "upper": True, "fill": "#ffe81f", "accent": "#ffffff",
      "stroke": "#000000", "stroke_w": 0.03, "effect": "shadow", "tracking": 0.06, "prefer": ["Star Jedi", "SF Distant Galaxy"]}),
    (r"forza|gran turismo|need for speed|racing",
     {"name": "Racing", "font": "Racing Sans One", "upper": True, "fill": "#ffffff", "accent": "#ff1e1e",
      "stroke": "#000000", "stroke_w": 0.06, "effect": "shadow", "tilt": 4}),
    (r"\bmetal gear\b|\bmgs\b",
     {"name": "Metal Gear", "font": "Black Ops One", "upper": True, "fill": "#e6e6e6", "accent": "#d10000",
      "stroke": "#000000", "stroke_w": 0.04, "effect": "shadow", "tracking": 0.06}),
]

THEME_SYSTEM = """You are a type designer for thumbnails and posters. Design a text theme that instantly evokes
the topic (a game's logo style, a film genre, a brand mood) using ONLY fonts from the list. Consider the subject's
real visual identity: era, genre, logo shape, signature colours. Reply with JSON only:
{"name": "...", "font": "<family from the list>", "weight": 400-900 or null, "upper": true|false,
 "fill": "#hex" or "gradient:#top:#bottom", "accent": "#hex", "stroke": "#hex" or null, "stroke_w": 0-0.12,
 "effect": "shadow|glow|box|none", "glow": "#hex", "box": "#hex", "box_text": "#hex", "tilt": -6..6,
 "tracking": 0-0.25}"""


def match_game(text: str) -> dict | None:
    for pat, theme in GAMES:
        if re.search(pat, text, re.I):
            return dict(theme)
    return None


def design(topic: str, llm=None, catalog_text: str = "") -> dict | None:
    if llm is None or not llm.available():
        return None
    try:
        raw = llm.generate(f"Fonts available (family: look):\n{catalog_text}\n\nTopic: {topic}",
                           system=THEME_SYSTEM, temperature=0.4)
        m = re.search(r"\{.*\}", raw, re.S)
        t = json.loads(m.group(0)) if m else {}
        return clean(t) if t.get("font") else None
    except Exception:
        return None


HEX = re.compile(r"^#[0-9a-fA-F]{3}([0-9a-fA-F]{3})?$")


def clean(t: dict) -> dict:
    """Keep only well-formed values (a theme can come from a model or from the window)."""
    out = {}
    if isinstance(t.get("name"), str):
        out["name"] = t["name"][:60]
    if isinstance(t.get("font"), str):
        out["font"] = t["font"][:80]
    if isinstance(t.get("weight"), (int, float)) and 100 <= t["weight"] <= 1000:
        out["weight"] = int(t["weight"])
    out["upper"] = bool(t.get("upper", True))
    for k in ("fill", "accent", "stroke", "glow", "box", "box_text", "badge_color"):
        v = t.get(k)
        if isinstance(v, str) and (HEX.match(v) or (k == "fill" and re.fullmatch(r"gradient:#[0-9a-fA-F]{6}:#[0-9a-fA-F]{6}", v))):
            out[k] = v
    out.setdefault("fill", "#ffffff")
    out.setdefault("accent", "#ffd400")
    if "stroke" not in out:
        out["stroke"] = None
    out["stroke_w"] = max(0.0, min(float(t.get("stroke_w") or 0), 0.14)) if out["stroke"] else 0
    out["effect"] = t.get("effect") if t.get("effect") in ("shadow", "glow", "box", "none") else "shadow"
    if out["effect"] == "box":
        out.setdefault("box", "#ffd400")
    out["tilt"] = max(-8.0, min(float(t.get("tilt") or 0), 8.0))
    out["tracking"] = max(0.0, min(float(t.get("tracking") or 0), 0.3))
    if isinstance(t.get("prefer"), list):
        out["prefer"] = [str(x)[:60] for x in t["prefer"][:5]]
    return out
