"""Graphics with text: YouTube thumbnails, posters, covers, banners, social posts.

Image models can't spell, so ORACLE never asks them to. It paints the picture with room
left for the words, then sets the type itself, the way a designer would:

  * the right canvas for the format (a YouTube thumbnail is 1280×720, 16:9),
  * a short, punchy headline, as big as the space allows, on 1–3 balanced lines,
  * placed in the calm part of the picture, away from the subject's face and out of
    YouTube's timestamp corner (bottom right),
  * a type style that fits the topic (heavy condensed sans for most thumbnails,
    comic, gaming, horror, elegant serif, script, marker…), with an outline, a drop
    shadow or glow, and a darkening gradient behind it so it reads on any picture,
  * one emphasised word in an accent colour, an optional badge ("NEW", "PART 2") and
    an optional smaller line of subtext.

The clean background is kept, so the text can be changed and re-set in a moment
without repainting.
"""
from __future__ import annotations

import json
import re
import time
from importlib import resources
from pathlib import Path

FORMATS = {  # name: (width, height, label, size to paint at)
    "youtube": (1280, 720, "YouTube thumbnail", (1344, 768)),
    "instagram": (1080, 1080, "Instagram post", (1024, 1024)),
    "portrait": (1080, 1350, "Portrait post (4:5)", (896, 1152)),
    "story": (1080, 1920, "Story / Short / Reel cover", (768, 1344)),
    "poster": (1200, 1800, "Poster (2:3)", (832, 1216)),
    "cover": (1400, 1400, "Album / podcast cover", (1024, 1024)),
    "banner": (1500, 500, "Banner / header (3:1)", (1536, 512)),
    "channel": (2560, 1440, "YouTube channel art", (1344, 768)),
}

FONTS = {  # style font files (bundled, SIL Open Font License / Apache)
    "anton": "Anton-Regular.ttf", "bebas": "BebasNeue-Regular.ttf", "archivo": "ArchivoBlack-Regular.ttf",
    "bangers": "Bangers-Regular.ttf", "russo": "RussoOne-Regular.ttf", "creepster": "Creepster-Regular.ttf",
    "abril": "AbrilFatface-Regular.ttf", "lobster": "Lobster-Regular.ttf", "marker": "PermanentMarker-Regular.ttf",
}

# Type styles. fill/accent may be "auto" (chosen from the picture). effect: shadow | glow | box | none
STYLES = {
    "bold": {"label": "Bold (classic thumbnail)", "font": "anton", "upper": True, "fill": "#ffffff", "accent": "#ffd400",
             "stroke": "#000000", "stroke_w": 0.075, "effect": "shadow", "tilt": 0},
    "punch": {"label": "Punchy yellow", "font": "archivo", "upper": True, "fill": "#ffe600", "accent": "#ffffff",
              "stroke": "#000000", "stroke_w": 0.09, "effect": "shadow", "tilt": 0},
    "boxed": {"label": "Boxed highlight", "font": "anton", "upper": True, "fill": "#111111", "accent": "#e11d2e",
              "stroke": None, "stroke_w": 0, "effect": "box", "box": "#ffd400", "tilt": 2},
    "clean": {"label": "Clean & modern", "font": "bebas", "upper": True, "fill": "#ffffff", "accent": "auto",
              "stroke": None, "stroke_w": 0, "effect": "shadow", "tilt": 0, "tracking": 0.03},
    "comic": {"label": "Comic / fun", "font": "bangers", "upper": True, "fill": "gradient:#fff36b:#ff9d00",
              "accent": "#ff3b3b", "stroke": "#000000", "stroke_w": 0.11, "effect": "shadow", "tilt": 4,
              "tracking": 0.02},
    "gaming": {"label": "Gaming / tech (neon)", "font": "russo", "upper": True, "fill": "#ffffff", "accent": "#3df5ff",
               "stroke": "#0a0030", "stroke_w": 0.06, "effect": "glow", "glow": "#00e5ff", "tilt": 0},
    "horror": {"label": "Horror", "font": "creepster", "upper": True, "fill": "#e10600", "accent": "#ffffff",
               "stroke": "#000000", "stroke_w": 0.05, "effect": "glow", "glow": "#7a0000", "tilt": 0,
               "tracking": 0.03},
    "elegant": {"label": "Elegant serif", "font": "abril", "upper": False, "fill": "#fffaf0", "accent": "#e8c27a",
                "stroke": None, "stroke_w": 0, "effect": "shadow", "tilt": 0},
    "script": {"label": "Retro script", "font": "lobster", "upper": False, "fill": "#ffffff", "accent": "#ffcf3f",
               "stroke": "#1a1a1a", "stroke_w": 0.07, "effect": "shadow", "tilt": 5},
    "marker": {"label": "Hand-written marker", "font": "marker", "upper": True, "fill": "#ffffff", "accent": "#ffe14d",
               "stroke": "#000000", "stroke_w": 0.06, "effect": "shadow", "tilt": 3},
}

POSITIONS = ("auto", "left", "right", "top", "bottom", "center")


class GraphicError(Exception):
    pass


def _pil():
    try:
        from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageStat
    except ImportError:
        from . import setup
        if not setup.ensure_packages({"PIL": "pillow>=10"}):
            raise GraphicError("the image library (Pillow) is missing")
        from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageStat
    return Image, ImageDraw, ImageFilter, ImageFont, ImageStat


def font_path(key: str) -> str:
    name = FONTS.get(key, FONTS["anton"])
    return str(resources.files("oracle").joinpath("fonts", name))


def _rgb(h: str) -> tuple:
    h = str(h).lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    try:
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        return (255, 255, 255)


def cover_fit(img, w: int, h: int):
    """Scale to fill w×h and crop the overflow (centred)."""
    Image = _pil()[0]
    k = max(w / img.width, h / img.height)
    img = img.resize((max(w, round(img.width * k)), max(h, round(img.height * k))), Image.LANCZOS)
    x, y = (img.width - w) // 2, (img.height - h) // 2
    return img.crop((x, y, x + w, y + h))


# ---------------------------------------------------------------- where the text goes

def busy_map(img, cols: int = 6, rows: int = 4) -> list:
    """How visually busy each cell is (edge density + contrast), 0..1: text belongs in calm cells."""
    _, _, ImageFilter, _, ImageStat = _pil()
    small = img.convert("L").resize((cols * 40, rows * 40))
    edges = small.filter(ImageFilter.FIND_EDGES)
    out = []
    for r in range(rows):
        row = []
        for c in range(cols):
            box = (c * 40, r * 40, c * 40 + 40, r * 40 + 40)
            e = ImageStat.Stat(edges.crop(box)).mean[0] / 255
            s = ImageStat.Stat(small.crop(box)).stddev[0] / 128
            row.append(min(1.0, e * 2.2 + s * 0.6))
        out.append(row)
    return out


def choose_position(img, fmt: str, hint: str = "auto") -> str:
    if hint in POSITIONS and hint != "auto":
        return hint
    m = busy_map(img)
    cols, rows = len(m[0]), len(m)
    avg = lambda cells: sum(cells) / max(1, len(cells))
    wide = img.width / img.height >= 1.25
    if wide:
        left = avg([m[r][c] for r in range(rows) for c in range(cols // 2)])
        right = avg([m[r][c] for r in range(rows) for c in range(cols - cols // 2, cols)])
        return "left" if left <= right else "right"
    top = avg([m[r][c] for r in range(rows // 2) for c in range(cols)])
    bottom = avg([m[r][c] for r in range(rows - rows // 2, rows) for c in range(cols)])
    return "top" if top <= bottom else "bottom"


def text_box(w: int, h: int, fmt: str, position: str, scale: float = 1.0) -> tuple:
    """(x0, y0, x1, y1) for the headline block, keeping margins and YouTube's timestamp corner clear."""
    mx, my = round(w * 0.05), round(h * 0.07)
    wide = w / h >= 1.25
    if position in ("left", "right"):
        bw = round(w * (0.54 if fmt in ("youtube", "channel") else 0.5) * scale)
        bw = min(bw, w - 2 * mx)
        x0 = mx if position == "left" else w - mx - bw
        bottom_gap = round(h * 0.17) if fmt in ("youtube", "channel") and position == "right" else my
        return (x0, my, x0 + bw, h - bottom_gap)
    if position == "center":
        bw, bh = round((w - 2 * mx) * min(1, 0.85 * scale)), round(h * (0.5 if wide else 0.4) * scale)
        return ((w - bw) // 2, (h - bh) // 2, (w + bw) // 2, (h + bh) // 2)
    bh = round(h * (0.42 if wide else 0.3) * scale)
    bh = min(bh, h - 2 * my)
    if position == "top":
        return (mx, my, w - mx, my + bh)
    bottom_gap = round(h * 0.15) if fmt in ("youtube", "channel") else my
    return (mx, h - bottom_gap - bh, w - mx, h - bottom_gap)


def _lines_options(words: list, max_lines: int = 3) -> list:
    """Ways to break the headline into 1..max_lines lines (balanced splits only)."""
    n = len(words)
    opts = [[" ".join(words)]]
    if n >= 2 and max_lines >= 2:
        for i in range(1, n):
            opts.append([" ".join(words[:i]), " ".join(words[i:])])
    if n >= 3 and max_lines >= 3:
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                opts.append([" ".join(words[:i]), " ".join(words[i:j]), " ".join(words[j:])])
    return opts


def fit_headline(text: str, font_file, box: tuple, tracking: float = 0.0, max_size: int = 400) -> dict:
    """Largest size and line breaks that fill the box. Returns {size, lines, widths, line_h, height}.
    font_file: a path, or a function size -> font."""
    _, ImageDraw, _, ImageFont, _ = _pil()
    mk = font_file if callable(font_file) else (lambda sz: ImageFont.truetype(font_file, sz))
    bw, bh = box[2] - box[0], box[3] - box[1]
    words = text.split()
    if not words:
        raise GraphicError("there's no text to set")
    best = None
    for lines in _lines_options(words, 3 if len(words) > 2 else 2):
        lo, hi = 8, max_size
        while lo < hi:  # binary search the size
            mid = (lo + hi + 1) // 2
            f = mk(mid)
            widths = [_line_width(f, ln, mid * tracking) for ln in lines]
            asc, desc = f.getmetrics()
            line_h = round((asc + desc) * 0.92)
            if max(widths) <= bw and line_h * len(lines) <= bh:
                lo = mid
            else:
                hi = mid - 1
        f = mk(lo)
        widths = [_line_width(f, ln, lo * tracking) for ln in lines]
        asc, desc = f.getmetrics()
        line_h = round((asc + desc) * 0.92)
        # prefer bigger type; among near-equals prefer evenly long lines
        score = lo * (1 - 0.15 * (max(widths) - min(widths)) / max(1, max(widths)))
        if best is None or score > best["score"]:
            best = {"size": lo, "lines": lines, "widths": widths, "line_h": line_h,
                    "height": line_h * len(lines), "score": score}
    return best


def _line_width(font, line: str, tracking_px: float) -> int:
    if not tracking_px:
        return round(font.getlength(line))
    return round(sum(font.getlength(ch) for ch in line) + tracking_px * max(0, len(line) - 1))


# ---------------------------------------------------------------- drawing

def _draw_line(draw, xy, line, font, fill, accent_words, accent, tracking_px, stroke_w=0, stroke=None):
    """Draw a line word by word (so one word can take the accent colour), with optional letter spacing."""
    x, y = xy
    space = font.getlength(" ") + tracking_px
    for wi, word in enumerate(line.split(" ")):
        col = accent if re.sub(r"\W", "", word).lower() in accent_words else fill
        if tracking_px:
            for ch in word:
                draw.text((x, y), ch, font=font, fill=col, stroke_width=stroke_w, stroke_fill=stroke)
                x += font.getlength(ch) + tracking_px
            x -= tracking_px
        else:
            draw.text((x, y), word, font=font, fill=col, stroke_width=stroke_w, stroke_fill=stroke)
            x += font.getlength(word)
        x += space


def _layout(spec, fit, box):
    """Top-left corner of each line, aligned to the block's side."""
    align = spec.get("align") or ("left" if spec["position"] == "left" else
                                  "right" if spec["position"] == "right" else "center")
    y = box[1] + (box[3] - box[1] - fit["height"]) // 2
    if spec["position"] == "top":
        y = box[1]
    elif spec["position"] == "bottom":
        y = box[3] - fit["height"]
    out = []
    for i, (ln, lw) in enumerate(zip(fit["lines"], fit["widths"])):
        x = box[0] if align == "left" else box[2] - lw if align == "right" else box[0] + (box[2] - box[0] - lw) // 2
        out.append((x, y + i * fit["line_h"], ln, lw))
    return out, align


def _region_luma(img, box) -> float:
    _, _, _, _, ImageStat = _pil()
    return ImageStat.Stat(img.convert("L").crop(box)).mean[0] / 255


def _scrim(img, position: str, strength: float):
    """A soft dark gradient on the text side so type reads on any picture."""
    Image, ImageDraw, _, _, _ = _pil()
    w, h = img.size
    mask = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(mask)
    a = int(255 * strength)
    if position in ("left", "right"):
        span = int(w * 0.65)
        for i in range(span):
            v = int(a * (1 - i / span) ** 1.6)
            x = i if position == "left" else w - 1 - i
            d.line([(x, 0), (x, h)], fill=v)
    elif position in ("top", "bottom"):
        span = int(h * 0.6)
        for i in range(span):
            v = int(a * (1 - i / span) ** 1.6)
            y = i if position == "top" else h - 1 - i
            d.line([(0, y), (w, y)], fill=v)
    else:
        d.rectangle([0, 0, w, h], fill=int(a * 0.55))
    dark = Image.new("RGB", (w, h), (0, 0, 0))
    return Image.composite(dark, img, mask)


def render(background: Path, spec: dict, out: Path) -> dict:
    """Set the text on the background. spec: format, headline, emphasis, subtext, badge, style, position,
    size (0.6–1.3), scrim (0–1), fill/accent overrides. Returns the spec as used.
    YouTube thumbnails use the layered pro layout (thumbdesign) unless spec["layout"] == "classic"."""
    Image, ImageDraw, ImageFilter, ImageFont, _ = _pil()
    fmt = spec.get("format") if spec.get("format") in FORMATS else "youtube"
    if fmt == "youtube" and spec.get("layout", "pro") == "pro":
        from . import thumbdesign
        return thumbdesign.render(background, spec, out)
    W, H = FORMATS[fmt][:2]
    style, fpath, fweight = resolve_style(spec)
    from .typefaces import make_font
    mk = lambda sz: make_font(fpath, sz, fweight)
    img = cover_fit(Image.open(background).convert("RGB"), W, H)
    position = choose_position(img, fmt, spec.get("position", "auto"))
    headline = re.sub(r"\s+", " ", str(spec.get("headline", "")).strip())[:120]
    if style["upper"]:
        headline = headline.upper()
    emphasis = {re.sub(r"\W", "", w).lower() for w in str(spec.get("emphasis") or "").split() if w}
    scale = max(0.5, min(float(spec.get("size") or 1.0), 1.4))
    box = text_box(W, H, fmt, position, scale)
    sub = re.sub(r"\s+", " ", str(spec.get("subtext") or "").strip())[:90]
    sub_h = round((box[3] - box[1]) * 0.16) if sub else 0
    head_box = (box[0], box[1], box[2], box[3] - (sub_h + round(H * 0.02) if sub else 0))
    tracking = style.get("tracking", 0.0)
    fit = fit_headline(headline, mk, head_box, tracking, max_size=round(H * 0.42))
    if fit["height"] < (head_box[3] - head_box[1]):  # keep the subtext tucked under the headline
        slack = (head_box[3] - head_box[1]) - fit["height"]
        if position == "bottom":
            head_box = (head_box[0], head_box[1] + slack, head_box[2], head_box[3])
        elif position != "top":
            head_box = (head_box[0], head_box[1] + slack // 2, head_box[2], head_box[3] - slack // 2)
            box = (box[0], head_box[1], box[2], head_box[3] + (sub_h + round(H * 0.02) if sub else 0))
    scrim = float(spec.get("scrim", 0.55 if style["effect"] != "box" else 0.25))
    if scrim > 0:
        img = _scrim(img, position, max(0.0, min(scrim, 0.9)))
    size = fit["size"]
    font = mk(size)
    lines, align = _layout(dict(spec, position=position), fit, head_box)
    stroke_w = round(size * style["stroke_w"]) if style.get("stroke") else 0
    tracking_px = size * tracking
    luma = _region_luma(img, head_box)
    fill = spec.get("fill") or (style.get("box_text") if style["effect"] == "box" and style.get("box_text") else style["fill"])
    accent = spec.get("accent") or style["accent"]
    if accent == "auto":
        accent = "#ffd400" if luma < 0.6 else "#e11d2e"
    if fill == "#ffffff" and luma > 0.72 and not style.get("stroke") and style["effect"] != "box":
        fill = "#111111"  # pale picture, no outline: dark type reads better
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    gradient = fill.startswith("gradient:")
    solid = "#ffffff" if gradient else fill
    if style["effect"] == "box":
        pad_x, pad_y = round(size * 0.16), round(size * 0.04)
        for (x, y, ln, lw) in lines:
            top = y + round(size * 0.06)
            d.rectangle([x - pad_x, top - pad_y, x + lw + pad_x, top + fit["line_h"] - round(size * 0.04)],
                        fill=style["box"])
    text = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    td = ImageDraw.Draw(text)
    for (x, y, ln, lw) in lines:
        _draw_line(td, (x, y), ln, font, solid, emphasis, accent, tracking_px, stroke_w, style.get("stroke"))
    if gradient:  # vertical gradient through the letter fills (outline stays solid)
        c1, c2 = (_rgb(c) for c in fill.split(":")[1:3])
        top_y, bot_y = lines[0][1], lines[-1][1] + fit["line_h"]
        grad = Image.new("RGBA", (W, H))
        gd = ImageDraw.Draw(grad)
        for yy in range(H):
            t = min(1, max(0, (yy - top_y) / max(1, bot_y - top_y)))
            gd.line([(0, yy), (W, yy)], fill=tuple(round(a + (b - a) * t) for a, b in zip(c1, c2)) + (255,))
        fills = Image.new("L", (W, H), 0)
        fd = ImageDraw.Draw(fills)
        for (x, y, ln, lw) in lines:
            _draw_line(fd, (x, y), ln, font, 255, set(), 255, tracking_px)
        accent_mask = Image.new("L", (W, H), 0)
        if emphasis:
            ad = ImageDraw.Draw(accent_mask)
            for (x, y, ln, lw) in lines:
                _draw_line(ad, (x, y), ln, font, 0, emphasis, 255, tracking_px)
        fills = Image.composite(Image.new("L", (W, H), 0), fills, accent_mask)
        text = Image.composite(grad, text, fills)
    if style["effect"] == "shadow":
        sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        alpha = text.split()[3].point(lambda v: int(v * 0.8))
        sh.putalpha(alpha)
        off = max(2, round(size * 0.05))
        sh = sh.transform(sh.size, Image.AFFINE, (1, 0, -off, 0, 1, -off)).filter(ImageFilter.GaussianBlur(max(2, size * 0.04)))
        layer = Image.alpha_composite(layer, sh)
    elif style["effect"] == "glow":
        g = Image.new("RGBA", (W, H), _rgb(style.get("glow", accent)) + (0,))
        g.putalpha(text.split()[3])
        for radius in (size * 0.18, size * 0.07):
            layer = Image.alpha_composite(layer, g.filter(ImageFilter.GaussianBlur(radius)))
    layer = Image.alpha_composite(layer, text)
    # subtext: a smaller line in the same family, under the headline
    if sub:
        if style.get("_theme"):
            sf_path, sf_weight = fpath, fweight
        else:
            sf_path, sf_weight = font_path("bebas" if style["font"] in ("anton", "archivo", "bangers", "russo", "marker")
                                           else style["font"]), None
        smk = lambda sz: make_font(sf_path, sz, sf_weight)
        sbox = (box[0], head_box[3] + round(H * 0.015), box[2], head_box[3] + round(H * 0.015) + sub_h)
        sfit = fit_headline(sub.upper() if style["upper"] else sub, smk, sbox, 0.04,
                            max_size=max(10, round(size * 0.42)))
        sfont = smk(sfit["size"])
        sd = ImageDraw.Draw(layer)
        for i, (ln, lw) in enumerate(zip(sfit["lines"][:1], sfit["widths"][:1])):
            x = sbox[0] if align == "left" else sbox[2] - lw if align == "right" else sbox[0] + (sbox[2] - sbox[0] - lw) // 2
            _draw_line(sd, (x, sbox[1]), ln, sfont, "#ffffff", set(), "#ffffff", sfit["size"] * 0.04,
                       max(1, round(sfit["size"] * 0.07)), "#000000")
    if style.get("tilt"):
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        layer = layer.rotate(style["tilt"], resample=Image.BICUBIC, center=(cx, cy))  # degrees, rising to the right
    out_img = Image.alpha_composite(img.convert("RGBA"), layer)
    badge = re.sub(r"\s+", " ", str(spec.get("badge") or "").strip())[:24]
    if badge:
        out_img = _badge(out_img, badge, position, style.get("badge_color") or
                         (accent if style["effect"] != "box" else style.get("box", accent)))
    out_img.convert("RGB").save(out, optimize=True)
    used = dict(spec, format=fmt, style=spec.get("style") if spec.get("style") in STYLES else "bold",
                font_used=Path(fpath).stem,
                position=position, headline=str(spec.get("headline", "")), size=scale, scrim=scrim)
    return used


def resolve_style(spec: dict) -> tuple:
    """(style, font path, weight) from a theme (spec['theme']) or a built-in style preset."""
    from . import themes, typefaces
    t = spec.get("theme")
    if isinstance(t, dict) and t.get("font"):
        st = themes.clean(t)
        path, weight = typefaces.find(st["font"], st.get("prefer"))
        if path:
            if st.get("prefer"):  # the real logo font, if you have it, is used as-is
                real, _ = typefaces.find(None, st["prefer"])
                weight = None if real == path else st.get("weight") or weight
            else:
                weight = st.get("weight") or weight
            st["_theme"] = True
            st["font_name"] = st["font"]
            return st, path, weight
    st = dict(STYLES.get(spec.get("style"), STYLES["bold"]))
    return st, font_path(st["font"]), None


def _badge(img, text, position, color):
    """A small tilted label in the corner away from the text ("NEW", "PART 2", "100% FREE")."""
    Image, ImageDraw, ImageFilter, ImageFont, _ = _pil()
    W, H = img.size
    f = ImageFont.truetype(font_path("anton"), max(14, round(H * 0.075)))
    tw = round(f.getlength(text.upper()))
    asc, desc = f.getmetrics()
    pw, ph = tw + round(H * 0.05), asc + desc + round(H * 0.02)
    tag = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    d = ImageDraw.Draw(tag)
    d.rounded_rectangle([0, 0, pw - 1, ph - 1], radius=round(ph * 0.18), fill=_rgb(color) + (255,))
    luma = sum(c * k for c, k in zip(_rgb(color), (0.299, 0.587, 0.114))) / 255
    d.text(((pw - tw) // 2, round(H * 0.008)), text.upper(), font=f, fill="#111111" if luma > 0.6 else "#ffffff")
    tag = tag.rotate(6, expand=True, resample=Image.BICUBIC)
    m = round(W * 0.03)
    x = W - tag.width - m if position == "left" else m
    y = m
    img.alpha_composite(tag, (max(0, x), y))
    return img


# ---------------------------------------------------------------- understanding the request

_GRAPHIC = re.compile(
    r"\b(thumbnails?|yt thumb|posters?|flyers?|banners?|cover art|album cover|podcast cover|book cover|"
    r"instagram (post|story)|ig post|insta(gram)? story|story graphic|social( media)? (post|graphic)|title card|"
    r"header image|channel art|twitter header|x header|linkedin banner|event graphic|quote card|youtube art|"
    r"reel cover|shorts? cover)\b", re.I)
_TEXT = re.compile(r"(\"[^\"]{1,120}\"|“[^”]{1,120}”|'[^']{2,120}'|\bthat says\b|\bwith (the )?(text|title|words?|caption)\b|"
                   r"\b(text|title|caption|headline) (reads|saying|that reads)\b)", re.I)


def wants_graphic(question: str) -> bool:
    from .solvers.image import wants_image
    from .intent import wants_text_about
    q = question.strip()
    if wants_text_about(q):
        return False
    if _GRAPHIC.search(q):
        return not re.search(r"\b(html|css|react|component|website|landing page|code)\b", q, re.I)
    return bool(_TEXT.search(q)) and wants_image(q)


def format_of(question: str) -> str:
    q = question.lower()
    for pat, fmt in ((r"channel art|channel banner|youtube art", "channel"), (r"thumbnail|yt thumb|youtube", "youtube"),
                     (r"\bstory\b|\breel\b|\bshorts?\b|tiktok", "story"), (r"poster|flyer|book cover|event graphic", "poster"),
                     (r"album|podcast|cover art|spotify", "cover"),
                     (r"banner|header|linkedin|twitter|\bx header", "banner"),
                     (r"portrait post|4:5", "portrait"), (r"instagram|ig post|social|quote card", "instagram")):
        if re.search(pat, q):
            return fmt
    return "youtube"


def style_of(question: str) -> str:
    q = question.lower()
    for pat, st in ((r"horror|scary|creepy|haunted|halloween|ghost|zombie", "horror"),
                    (r"gaming|game|minecraft|fortnite|esports|valorant|cyber|tech|hacker|neon|sci-?fi", "gaming"),
                    (r"comic|cartoon|kids|funny|meme|silly|fun\b", "comic"),
                    (r"wedding|luxury|elegant|fashion|beauty|classy|perfume|jewel", "elegant"),
                    (r"retro|vintage|80s|70s|diner|surf", "script"),
                    (r"vlog|diy|handmade|journal|travel", "marker"),
                    (r"minimal|clean|modern|podcast|business|finance|productivity", "clean"),
                    (r"versus|\bvs\b|challenge|reaction|shocking|insane|exposed", "punch")):
        if re.search(pat, q):
            return st
    return "bold"


def quoted_text(question: str) -> str | None:
    m = re.search(r"\"([^\"]{1,120})\"|“([^”]{1,120})”|'([^']{2,120})'", question)
    if m:
        return next(g for g in m.groups() if g)
    m = re.search(r"\b(?:that says|saying|with the (?:text|title|words?)|text reads|title reads)\s*:?\s*(.+?)(?:[.!?]|$|\s+(?:in|with|on|and)\s)",
                  question, re.I)
    return m.group(1).strip(" '\"") if m else None


def labelled(question: str) -> dict:
    """Text the user labelled: title "…", subtitle "…", tag/badge/banner "…" (several allowed), and LIVE."""
    q = question
    grab = lambda pat: [next(g for g in m.groups() if g) for m in re.finditer(  # noqa: E731
        pat + r"\s*(?:of|is|:|=)?\s*(?:\"([^\"]{1,80})\"|“([^”]{1,80})”|'([^']{1,80})')", q, re.I)]
    out = {}
    t = grab(r"\b(?:title|headline|main text|big text)")
    if t:
        out["headline"] = t[0]
    st = grab(r"\b(?:subtitle|sub-?title|subtext|tagline|planet|location|map|level)")
    if st:
        out["subtext"] = st[0]
    tags = grab(r"\b(?:tag|badge|banner|label|corner)")
    if re.search(r"\b(live|livestream|live stream|streaming now|on air)\b", q, re.I):
        tags = ["LIVE"] + [x for x in tags if x.upper() != "LIVE"]
    if tags:
        out["badges"] = [{"text": x} for x in tags]
    return out


PLAN_SYSTEM = """You are an expert thumbnail and graphic designer. Plan a graphic for the user's request.
Rules for great thumbnails/graphics:
- Headline: 1-5 words, punchy and curiosity-driving; never repeat the whole video title. If the user gave exact text,
  use it EXACTLY.
- emphasis: the one most important word of the headline (it gets the accent colour), or "".
- subtext: optional short second line (0-6 words) or "" (on YouTube thumbnails it sits in a pill under the title:
  a place, level, episode or mission name works well). badge: optional tiny label like "NEW", "PART 2", "FREE" or "".
- scene_left / scene_right: for YouTube thumbnails, two contrasting halves of one epic background, each a vivid
  concrete scene from the topic's world (e.g. "a burning jungle battlefield, soldiers firing, red smoke" /
  "an alien invasion, a huge UFO with a tractor beam, purple lightning, zombie hordes"); "" for a single scene.
- badges: for YouTube thumbnails, 0-2 corner tags as a list, e.g. ["LIVE", "MAJOR ORDER"]: include "LIVE" only for a
  stream; the other tag names the event/mode/episode. emphasis may be several words (they get the accent colour).
- style: one of bold, punch, boxed, clean, comic, gaming, horror, elegant, script, marker — pick what suits the topic.
- image_prompt: the picture only, NO text or letters in it. One clear subject (an expressive face or a hero object),
  bold colours, high contrast, simple uncluttered background, dramatic lighting. Place the subject on the
  subject_side third and leave the other side clean and empty for the text.
- subject_side: "right" (text goes left) or "left" (text goes right), or "center" for posters/covers with text on top/bottom.
Reply with JSON only:
{"headline": "...", "emphasis": "...", "subtext": "...", "badge": "...", "badges": [], "style": "...",
 "image_prompt": "...", "scene_left": "...", "scene_right": "...", "subject_side": "right|left|center"}"""


def plan(question: str, llm=None, fmt: str | None = None) -> dict:
    fmt = fmt or format_of(question)
    exact = quoted_text(question)
    spec = {"format": fmt, "headline": exact or "", "emphasis": "", "subtext": "", "badge": "",
            "style": style_of(question), "position": "auto", "size": 1.0, "image_prompt": "", "expanded": False}
    from . import taste
    style = taste.for_request(question)
    sbrief = taste.brief(style, "graphic") if style else ""
    if style:
        spec["style_profile"] = style["name"]
    if llm is not None and llm.available():
        try:
            raw = llm.generate(f"Format: {FORMATS[fmt][2]} ({FORMATS[fmt][0]}x{FORMATS[fmt][1]})\nRequest: {question}"
                               + (f"\n\n{sbrief}" if sbrief else ""),
                               system=PLAN_SYSTEM, temperature=0.5)
            m = re.search(r"\{.*\}", raw, re.S)
            data = json.loads(m.group(0)) if m else {}
            for k in ("headline", "emphasis", "subtext", "badge", "image_prompt"):
                if isinstance(data.get(k), str):
                    spec[k] = data[k].strip()
            if data.get("style") in STYLES:
                spec["style"] = data["style"]
            for k in ("scene_left", "scene_right"):
                if isinstance(data.get(k), str) and data[k].strip():
                    spec[k] = data[k].strip()[:300]
            if isinstance(data.get("badges"), list):
                spec["badges"] = [{"text": str(b)[:24]} for b in data["badges"] if str(b).strip()][:2]
            side = data.get("subject_side")
            if side in ("left", "right"):
                spec["position"] = "right" if side == "left" else "left"
            spec["expanded"] = True
        except Exception:
            pass
    if exact:
        spec["headline"] = exact  # the user's words, exactly
    spec.update(labelled(question))  # title "…", subtitle "…", tag "…", LIVE: the user's words win
    from . import thumbbg
    split = thumbbg.split_of(question)
    if split:  # "fire on the left and the Illuminate on the right": the user's scenes win
        spec["scene_left"], spec["scene_right"] = split
    if fmt == "youtube":
        spec["layout"] = "pro"
        from . import logos
        spec["logo"] = logos.match(question)
    from . import themes
    theme = None
    if style and (style.get("summary") or {}).get("typography") and llm is not None:
        from .typefaces import catalog_text  # the learned lettering wins over a game's usual look
        theme = themes.design(question + "\n\n" + sbrief, llm, catalog_text())
    theme = theme or themes.match_game(question)
    if theme is None and llm is not None:
        from .typefaces import catalog_text
        theme = themes.design(question + (f"\n\n{sbrief}" if sbrief else ""), llm, catalog_text())
    if theme is None and style:  # no language model: at least the learned colours
        s = style["summary"]
        theme = themes.clean({"name": style["name"], "font": "Anton", "upper": True, "fill": s.get("light", "#ffffff"),
                              "accent": s.get("accent", "#ffd400"), "stroke": s.get("dark", "#000000"),
                              "stroke_w": 0.05, "effect": "shadow"})
    if theme:
        spec["theme"] = theme
        if fmt == "youtube" and not spec.get("logo"):
            from . import logos
            spec["logo"] = logos.match(str(theme.get("name", "")))
    if not spec["headline"]:
        words = re.sub(r"^\s*(make|create|design|generate|give me|draw)\s+(me\s+)?(an?\s+)?", "", question, flags=re.I)
        words = re.sub(_GRAPHIC.pattern, "", words, flags=re.I)
        words = re.sub(r"\b(for|about|of|on|a|an|the|my|video|youtube)\b", " ", words, flags=re.I)
        spec["headline"] = " ".join(words.split()[:4]) or "WATCH THIS"
    if not spec["image_prompt"]:
        topic = re.sub(_TEXT.pattern, "", question, flags=re.I)
        spec["image_prompt"] = (f"{topic}, one clear subject, bold saturated colours, dramatic lighting, high contrast, "
                                "simple clean background")
        if style:
            spec["image_prompt"] += ", " + taste.prompt_words(style)
    return spec


def composition(spec: dict) -> str:
    pos = spec.get("position", "auto")
    side = {"left": "subject on the right third of the frame, the left side empty and uncluttered",
            "right": "subject on the left third of the frame, the right side empty and uncluttered",
            "top": "subject in the lower part of the frame, empty sky or plain space at the top",
            "bottom": "subject in the upper part of the frame, plain space at the bottom"}.get(pos, "")
    if not side and spec.get("format") in ("poster", "story", "cover", "portrait"):
        side = "subject in the lower two thirds, clean empty space at the top"
    return side


NO_TEXT = "text, letters, words, typography, caption, watermark, logo, signature, title, subtitles"


def stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")
