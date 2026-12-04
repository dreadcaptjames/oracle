"""Pro YouTube thumbnail layout: layered like a designer would build it in Photoshop.

  background  colour-graded (contrast, saturation), sharpened, vignetted, darkened behind the title
  logo        a saved logo (PNG with transparency) in the top-left corner, e.g. the game's logo
  badges      a glowing red LIVE pill with a broadcast icon, and banner tags (yellow slanted banner with an
              emblem, e.g. MAJOR ORDER) in the top corners
  title       huge, slanted, two-colour (the emphasis words in the accent colour), heavy black outline, grunge
              texture, drop shadow, across the bottom
  stripe      an accent slash under the title
  subtitle    a dark pill with an outline and an icon, under the stripe (e.g. a planet icon + ALAIRT III)

Everything is drawn here, not painted by the image model, so the words are always crisp and spelled right.
spec keys used (all optional except headline): headline, emphasis (words in the accent colour), subtext,
subtitle_icon, badges [{text, kind: live|banner|tag, color, icon}], badge (legacy single badge), logo (file
name in the logo library), fill, accent, stripe, size, theme (font/colours), grunge (0-1), skew (degrees).
"""
from __future__ import annotations

import math
import random
import re
from pathlib import Path

ICONS = ("live", "planet", "globe", "skull", "star", "bolt", "flame", "crown", "target", "shield", "none")


def _pil():
    from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter
    return Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter


def _rgb(h, default=(255, 255, 255)):
    from .graphics import _rgb as g
    try:
        return g(h)
    except Exception:
        return default


# ---------------------------------------------------------------- icons (drawn, so they scale cleanly)

def icon(name: str, size: int, color="#ffffff"):
    Image, _, ImageDraw, _, _ = _pil()
    s = size * 4  # draw big, shrink for smooth edges
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c = _rgb(color) + (255,)
    w = max(4, s // 12)
    m = s // 2
    if name == "live":
        d.ellipse([m - s * .12, m - s * .12, m + s * .12, m + s * .12], fill=c)
        for r in (.27, .42):
            box = [m - s * r, m - s * r, m + s * r, m + s * r]
            d.arc(box, 135, 225, fill=c, width=w)
            d.arc(box, -45, 45, fill=c, width=w)
    elif name == "planet":
        d.ellipse([s * .26, s * .26, s * .74, s * .74], fill=c)
        ring = Image.new("RGBA", (s, s), (0, 0, 0, 0))
        ImageDraw.Draw(ring).ellipse([s * .04, s * .40, s * .96, s * .60], outline=c, width=w)
        ring = ring.rotate(-20, resample=Image.BICUBIC)
        cut = Image.new("RGBA", (s, s), (0, 0, 0, 0))
        ImageDraw.Draw(cut).ellipse([s * .26, s * .26, s * .74, s * .74], fill=(0, 0, 0, 255))
        im.alpha_composite(ring)
        top = Image.new("RGBA", (s, s), (0, 0, 0, 0))
        ImageDraw.Draw(top).pieslice([s * .26, s * .26, s * .74, s * .74], 200, 340, fill=c)
        im.alpha_composite(top)
    elif name == "globe":
        d.ellipse([s * .1, s * .1, s * .9, s * .9], outline=c, width=w)
        d.ellipse([s * .32, s * .1, s * .68, s * .9], outline=c, width=w)
        d.line([s * .1, m, s * .9, m], fill=c, width=w)
        d.line([m, s * .1, m, s * .9], fill=c, width=w)
    elif name == "skull":
        d.ellipse([s * .18, s * .1, s * .82, s * .7], fill=c)
        d.rectangle([s * .32, s * .55, s * .68, s * .86], fill=c)
        for x in (.34, .66):
            d.ellipse([s * (x - .1), s * .32, s * (x + .1), s * .52], fill=(0, 0, 0, 0))
        for x in (.42, .5, .58):
            d.line([s * x, s * .72, s * x, s * .86], fill=(0, 0, 0, 0), width=max(2, w // 2))
    elif name == "star":
        pts = [(m + s * .45 * math.sin(math.pi * k / 5) * (1 if k % 2 == 0 else .42),
                m - s * .45 * math.cos(math.pi * k / 5) * (1 if k % 2 == 0 else .42)) for k in range(10)]
        d.polygon(pts, fill=c)
    elif name == "bolt":
        d.polygon([(s * .58, s * .04), (s * .18, s * .56), (s * .46, s * .56), (s * .38, s * .96), (s * .82, s * .4),
                   (s * .54, s * .4)], fill=c)
    elif name == "flame":
        d.polygon([(m, s * .04), (s * .78, s * .45), (s * .8, s * .7), (m, s * .96), (s * .2, s * .7), (s * .26, s * .4),
                   (s * .4, s * .55)], fill=c)
    elif name == "crown":
        d.polygon([(s * .1, s * .78), (s * .1, s * .28), (s * .32, s * .52), (m, s * .18), (s * .68, s * .52),
                   (s * .9, s * .28), (s * .9, s * .78)], fill=c)
    elif name == "target":
        for r, f in ((.45, True), (.32, False), (.19, True)):
            d.ellipse([m - s * r, m - s * r, m + s * r, m + s * r], fill=c if f else (0, 0, 0, 0))
    elif name == "shield":
        d.polygon([(m, s * .06), (s * .88, s * .2), (s * .82, s * .6), (m, s * .95), (s * .18, s * .6), (s * .12, s * .2)],
                  fill=c)
    # "none" or unknown: empty
    return im.resize((size, size), Image.LANCZOS)


def icon_for(text: str, theme: dict | None = None) -> str:
    t = (text or "").lower()
    for pat, ic in ((r"\blive\b|stream", "live"), (r"planet|moon|world|system|sector|\b[ivx]+$", "planet"),
                    (r"order|war|front|campaign|mission", "globe"), (r"boss|death|kill|dead|skull", "skull"),
                    (r"win|victory|champion|king|queen|rank", "crown"), (r"fire|burn|hot|flame", "flame"),
                    (r"fast|speed|power|update|patch", "bolt"), (r"new|best|top|rated", "star")):
        if re.search(pat, t):
            return ic
    return "star"


# ---------------------------------------------------------------- pieces

def _font(spec, size, kind="title"):
    from .graphics import font_path, resolve_style
    from .typefaces import make_font
    if kind == "title":
        st, path, weight = resolve_style(spec)
        return make_font(path, size, weight), st
    return make_font(font_path("archivo" if kind == "badge" else "anton"), size, None), None


def _text_size(font, text):
    b = font.getbbox(text)
    return b[2] - b[0], b[3] - b[1], b[1]


def _finish(img, title_top: int):
    """Colour grade + sharpen + vignette + darken behind the title, like a final Photoshop pass."""
    Image, _, ImageDraw, ImageEnhance, ImageFilter = _pil()
    W, H = img.size
    img = ImageEnhance.Contrast(img).enhance(1.12)
    img = ImageEnhance.Color(img).enhance(1.18)
    img = img.filter(ImageFilter.UnsharpMask(radius=2, percent=70, threshold=3))
    vig = Image.new("L", (W, H), 0)
    vd = ImageDraw.Draw(vig)
    for i in range(40):  # radial falloff
        k = i / 40
        vd.ellipse([-W * .25 + W * .2 * k, -H * .3 + H * .2 * k, W * 1.25 - W * .2 * k, H * 1.3 - H * .2 * k],
                   fill=round(255 * k))
    vig = vig.filter(ImageFilter.GaussianBlur(W // 18))
    dark = Image.new("RGB", (W, H), (0, 0, 0))
    img = Image.composite(img, dark, vig.point(lambda v: 110 + v * 145 // 255))
    grad = Image.new("L", (W, H), 0)
    gd = ImageDraw.Draw(grad)
    start = max(0, title_top - H // 10)
    for y in range(start, H):
        gd.line([(0, y), (W, y)], fill=min(150, round(150 * ((y - start) / max(1, H - start)) ** 1.4)))
    return Image.composite(dark, img, grad)


def _grunge(mask, amount: float, seed: int):
    """Knock small worn specks out of the letter fills (a printed, battle-worn look)."""
    Image, ImageChops, _, _, ImageFilter = _pil()
    if amount <= 0:
        return mask
    rnd = random.Random(seed)
    W, H = mask.size
    noise = Image.effect_noise((W // 3, H // 3), 90).resize((W, H), Image.BILINEAR)
    noise = noise.filter(ImageFilter.GaussianBlur(1.2))
    cut = 255 - round(70 * amount)
    holes = noise.point(lambda v: 255 if v > cut else 0)
    scratches = Image.new("L", (W, H), 0)
    from PIL import ImageDraw
    sd = ImageDraw.Draw(scratches)
    for _ in range(round(40 * amount)):
        x, y = rnd.randrange(W), rnd.randrange(H)
        sd.line([x, y, x + rnd.randrange(-60, 60), y + rnd.randrange(-6, 6)], fill=255, width=rnd.choice((1, 2)))
    holes = ImageChops.lighter(holes, scratches)
    return ImageChops.subtract(mask, holes)


def _title(spec, W, H, box_w, max_h, fill, accent, seed):
    """The big slanted two-colour title as an RGBA image (outline, grunge, shadow included)."""
    Image, _, ImageDraw, _, ImageFilter = _pil()
    headline = re.sub(r"\s+", " ", str(spec.get("headline") or "").strip())[:80] or "WATCH THIS"
    _, st = _font(spec, 100)
    if not st or st.get("upper", True):
        headline = headline.upper()
    emph = {re.sub(r"\W", "", w).lower() for w in str(spec.get("emphasis") or "").split() if w}
    words = headline.split()
    if not emph and len(words) >= 2:  # default: everything after the first word is the accent
        emph = {re.sub(r"\W", "", w).lower() for w in words[1:]}
    # one line if it fits big enough, else two balanced lines
    lines_opts = [[words]] + ([[words[:k], words[k:]] for k in range(1, len(words))] if len(words) > 1 else [])
    best = None
    for lines in lines_opts:
        lo, hi = 20, max_h
        while lo < hi:
            mid = (lo + hi + 1) // 2
            f, _ = _font(spec, mid)
            wd = max(_text_size(f, " ".join(l))[0] for l in lines)
            ht = mid * 1.0 * len(lines)
            if wd <= box_w and ht <= max_h:
                lo = mid
            else:
                hi = mid - 1
        if best is None or lo > best[0] * 1.15:
            best = (lo, lines)
    size, lines = best
    font, _ = _font(spec, size)
    stroke = max(3, round(size * 0.075))
    line_h = round(size * 1.0)
    pad = stroke * 3 + 20
    widths = [_text_size(font, " ".join(l))[0] for l in lines]
    cw, ch = max(widths) + pad * 2, line_h * len(lines) + pad * 2
    fills = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    outline = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    fd, od = ImageDraw.Draw(fills), ImageDraw.Draw(outline)
    top_off = _text_size(font, "H")[2]
    space = font.getlength(" ")
    for i, (l, lw) in enumerate(zip(lines, widths)):
        x = pad + (max(widths) - lw) / 2
        y = pad + i * line_h - top_off
        for w in l:
            col = accent if re.sub(r"\W", "", w).lower() in emph else fill
            od.text((x, y), w, font=font, fill=(0, 0, 0, 255), stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
            fd.text((x, y), w, font=font, fill=_rgb(col) + (255,))
            x += font.getlength(w) + space
    # subtle top highlight on the letters (a metallic sheen)
    sheen = Image.new("L", (cw, ch), 0)
    sd = ImageDraw.Draw(sheen)
    for y in range(ch):
        sd.line([(0, y), (cw, y)], fill=max(0, 60 - round(120 * ((y - pad) % max(1, line_h)) / line_h)))
    white = Image.new("RGBA", (cw, ch), (255, 255, 255, 0))
    white.putalpha(Image.composite(sheen, Image.new("L", (cw, ch), 0), fills.split()[3]))
    fills = Image.alpha_composite(fills, white)
    worn = _grunge(fills.split()[3], float(spec.get("grunge", 0.7)), seed)
    fills.putalpha(worn)
    t = Image.alpha_composite(outline, fills)
    shadow = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    shadow.putalpha(t.split()[3].point(lambda v: v * 3 // 4))
    shadow = shadow.filter(ImageFilter.GaussianBlur(max(3, size // 18)))
    out = Image.new("RGBA", (cw + size // 10, ch + size // 10), (0, 0, 0, 0))
    out.alpha_composite(shadow, (size // 14, size // 12))
    out.alpha_composite(t, (0, 0))
    skew = float(spec.get("skew", -10))  # negative: leaning forward, like italic
    k = math.tan(math.radians(-skew))
    extra = round(abs(k) * out.height)
    out = out.transform((out.width + extra, out.height), Image.AFFINE, (1, k, -extra if k > 0 else 0, 0, 1, 0),
                        resample=Image.BICUBIC)
    return out, size, pad + line_h * len(lines)  # where the letters end (to sit the title on the stripe)


def _stripe(width, height, color):
    """An accent slash with tapered, zig-zag ends."""
    Image, _, ImageDraw, _, ImageFilter = _pil()
    im = Image.new("RGBA", (width, height * 3), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    h, y = height, height
    c = _rgb(color) + (255,)
    d.polygon([(0, y + h * .6), (width * .06, y), (width * .94, y), (width, y + h * .3), (width * .97, y + h),
               (width * .5, y + h * .85), (width * .04, y + h)], fill=c)
    d.polygon([(width * .94, y), (width * .99, y - h * .9), (width * .985, y + h * .2)], fill=c)  # spark
    glow = Image.new("RGBA", im.size, c[:3] + (0,))
    glow.putalpha(im.split()[3])
    out = Image.alpha_composite(glow.filter(ImageFilter.GaussianBlur(height)), im)
    return out


def _pill(text, height, fill_bg, outline, text_color, icon_name, glow=None):
    Image, _, ImageDraw, _, ImageFilter = _pil()
    f, _ = _font({}, round(height * 0.62), "badge")
    tw, th, toff = _text_size(f, text)
    ic = round(height * 0.62) if icon_name and icon_name != "none" else 0
    padx = round(height * 0.42)
    w = padx * 2 + tw + (ic + round(height * 0.22) if ic else 0)
    g = round(height * 0.5) if glow else 4
    im = Image.new("RGBA", (w + g * 2, height + g * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    box = [g, g, g + w - 1, g + height - 1]
    if glow:
        gl = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(gl).rounded_rectangle(box, radius=height // 3, fill=_rgb(glow) + (220,))
        im = Image.alpha_composite(im, gl.filter(ImageFilter.GaussianBlur(g * 0.7)))
        d = ImageDraw.Draw(im)
    bw = max(2, height // 14)
    d.rounded_rectangle(box, radius=height // 3, fill=_rgb(fill_bg) + (235,), outline=_rgb(outline) + (255,), width=bw)
    x = g + padx
    if ic:
        im.alpha_composite(icon(icon_name, ic, text_color), (x, g + (height - ic) // 2))
        x += ic + round(height * 0.22)
    d.text((x, g + (height - th) / 2 - toff), text, font=f, fill=_rgb(text_color) + (255,))
    return im


def _banner(text, height, color, text_color, icon_name):
    """A slanted banner tag with a round emblem on its left (like MAJOR ORDER)."""
    Image, _, ImageDraw, _, ImageFilter = _pil()
    f, _ = _font({}, round(height * 0.6), "badge")
    tw, th, toff = _text_size(f, text)
    em = round(height * 1.25)
    w = em // 2 + round(height * 0.5) + tw + round(height * 0.9)
    pad = round(height * 0.3)
    im = Image.new("RGBA", (w + em // 2 + pad * 2, em + pad * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    y0 = pad + (em - height) // 2
    x0 = pad + em // 2
    sl = height * 0.35
    poly = [(x0, y0), (x0 + w, y0), (x0 + w - sl, y0 + height), (x0, y0 + height)]
    shadow = Image.new("RGBA", im.size, (0, 0, 0, 0))
    ImageDraw.Draw(shadow).polygon([(x + 6, y + 8) for x, y in poly], fill=(0, 0, 0, 170))
    im = Image.alpha_composite(im, shadow.filter(ImageFilter.GaussianBlur(6)))
    d = ImageDraw.Draw(im)
    d.polygon(poly, fill=_rgb(color) + (255,), outline=(0, 0, 0, 255), width=max(2, height // 12))
    d.text((x0 + em // 2 + round(height * 0.35), y0 + (height - th) / 2 - toff), text, font=f,
           fill=_rgb(text_color) + (255,))
    # emblem: a dark hexagon ring with the icon inside
    cx, cy, r = pad + em // 2, pad + em // 2, em // 2
    hexa = [(cx + r * math.cos(math.radians(60 * k + 30)), cy + r * math.sin(math.radians(60 * k + 30))) for k in range(6)]
    d.polygon(hexa, fill=(17, 17, 17, 255), outline=_rgb(color) + (255,), width=max(3, em // 14))
    ic = round(em * 0.55)
    im.alpha_composite(icon(icon_name or "globe", ic, "#ffffff"), (cx - ic // 2, cy - ic // 2))
    return im


def _logo(name: str | None, max_w: int, max_h: int):
    if not name:
        return None
    from . import logos
    p = logos.path(name)
    if not p:
        return None
    Image = _pil()[0]
    im = Image.open(p).convert("RGBA")
    k = min(max_w / im.width, max_h / im.height)
    return im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)


def badges_of(spec: dict) -> list:
    out = []
    for b in spec.get("badges") or []:
        if isinstance(b, dict) and str(b.get("text", "")).strip():
            out.append(b)
        elif isinstance(b, str) and b.strip():
            out.append({"text": b.strip()})
    if not out and str(spec.get("badge") or "").strip():
        out.append({"text": str(spec["badge"]).strip()})
    for b in out:
        b["text"] = re.sub(r"\s+", " ", str(b["text"]).strip()).upper()[:24]
        b.setdefault("kind", "live" if b["text"] in ("LIVE", "LIVE NOW", "ON AIR") else "banner")
    return out[:3]


# ---------------------------------------------------------------- the whole thumbnail

def render(background: Path, spec: dict, out: Path) -> dict:
    from .graphics import FORMATS, cover_fit, resolve_style
    Image = _pil()[0]
    W, H = FORMATS["youtube"][:2]
    st, fpath, _ = resolve_style(spec)
    seed = abs(hash(str(spec.get("headline")))) % 10_000
    # white title with the emphasis words in the theme's strongest colour (white "THE", yellow "FINAL PUSH")
    cols = [c for c in (st.get("fill"), st.get("accent")) if isinstance(c, str) and c.startswith("#")]
    sat = lambda c: max(_rgb(c)) - min(_rgb(c))  # noqa: E731
    vivid = max(cols, key=sat) if cols and max(sat(c) for c in cols) > 60 else "#ffd400"
    fill = spec.get("fill") or "#ffffff"
    accent = spec.get("accent") or vivid
    stripe_c = spec.get("stripe") or "#e11d2e"
    scale = max(0.6, min(float(spec.get("size") or 1.0), 1.3))
    title, tsize, glyph_bottom = _title(spec, W, H, round(W * 0.9 * scale), round(H * 0.24 * scale), fill, accent, seed)
    sub = re.sub(r"\s+", " ", str(spec.get("subtext") or "").strip())[:40].upper()
    pill_h = round(H * 0.075)
    stripe_h = round(H * 0.022)
    bottom = H - round(H * 0.035)
    pill_y = bottom - pill_h if sub else bottom
    stripe_y = pill_y - stripe_h - round(H * 0.012) if sub else bottom - stripe_h
    title_y = stripe_y - stripe_h - glyph_bottom + round(tsize * 0.06)
    img = cover_fit(Image.open(background).convert("RGB"), W, H)
    img = _finish(img, title_y + round(tsize * 0.3)).convert("RGBA")
    if spec.get("subject"):  # the cut-out person, big in the middle, lit by the scene; the title goes over them
        from . import cutout, imagegen
        sp = imagegen.images_dir() / Path(str(spec["subject"])).name
        if sp.is_file():
            img = cutout.place(img, sp, spec.get("subject_side", "center"))
    # title + stripe + subtitle, centred at the bottom
    sw = min(W - round(W * 0.06), round(title.width * 0.92))
    stripe = _stripe(sw, stripe_h, stripe_c)
    img.alpha_composite(stripe, ((W - sw) // 2, stripe_y - stripe_h))
    img.alpha_composite(title, ((W - title.width) // 2, max(0, title_y)))
    if sub:
        pill = _pill(sub, pill_h, "#101010", accent, "#ffffff", spec.get("subtitle_icon") or icon_for(sub, st))
        img.alpha_composite(pill, ((W - pill.width) // 2, pill_y - 4))
    # top corners: logo + LIVE on the left, banner tags on the right
    m = round(W * 0.025)
    left_y = m
    logo = _logo(spec.get("logo"), round(W * 0.36), round(H * 0.2))
    if logo:
        img.alpha_composite(logo, (m, left_y))
        left_y += logo.height + round(H * 0.02)
    right_y = m
    for b in badges_of(spec):
        if b["kind"] == "live":
            p = _pill(b["text"], round(H * 0.085), b.get("color") or "#d0101c", "#ff4d57", "#ffffff",
                      b.get("icon") or "live", glow=b.get("color") or "#ff1a2a")
            x = m + (logo.width - p.width) // 2 if logo and logo.width > p.width else m - round(H * 0.02)
            img.alpha_composite(p, (max(0, x), left_y))
            left_y += p.height
        else:
            bn = _banner(b["text"], round(H * 0.075), b.get("color") or accent, "#111111",
                         b.get("icon") or icon_for(b["text"], st))
            img.alpha_composite(bn, (W - bn.width - m + round(H * 0.02), right_y))
            right_y += bn.height
    img.convert("RGB").save(out, optimize=True)
    return dict(spec, format="youtube", layout="pro", position="bottom", font_used=Path(fpath).stem,
                headline=str(spec.get("headline", "")), size=scale, scrim=0.0)
