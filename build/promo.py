"""ChannelX 13 s square promo, built on the motion-skill card-montage / saas-promo idioms.

One continuous object: two words collide -> melt -> dot -> card -> panel -> tall card
-> collapse -> blue line -> pixel-mosaic logo.

1080x1080, 60 fps, silent.  Render at 2x for shapes/type, downscale LANCZOS.
"""
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.ndimage import gaussian_filter, distance_transform_edt, binary_fill_holes

W = 1080
S = 2
W2 = W * S
FPS = 60
N = 780                     # 13.000 s
HERE = os.path.dirname(os.path.abspath(__file__))
FONTDIR = os.path.join(HERE, "fonts")

# ---------------------------------------------------------------- palette
def _c(*v):
    return np.array(v, np.float32) / 255.0

BASE      = _c(11, 14, 20)
GLOW      = _c(96, 170, 250)
INK       = _c(242, 244, 248)
SECOND    = _c(150, 160, 176)
CARD_TOP  = _c(43, 48, 58)
CARD_BOT  = _c(22, 26, 32)
BORDER    = _c(74, 84, 100)
ACCENT    = _c(47, 125, 246)
ACCENT2   = _c(0, 186, 124)
CYAN      = _c(0, 200, 240)
VIOLET    = _c(124, 96, 255)
LOGOCOL   = _c(245, 246, 250)
BRANDRED  = _c(0xFF, 0x2A, 0x24)   # .wm b{color:#ff2a24} on channelsbase.channel-x.workers.dev

# ---------------------------------------------------------------- easing
def cl(x, a=0.0, b=1.0):
    return a if x < a else (b if x > b else x)

def quad_in(t):  t = cl(t); return t * t
def quad_out(t): t = cl(t); return 1 - (1 - t) ** 2
def quad_inout(t):
    t = cl(t)
    return 2 * t * t if t < .5 else 1 - 2 * (1 - t) ** 2

def cubic_in(t):  t = cl(t); return t ** 3
def cubic_out(t): t = cl(t); return 1 - (1 - t) ** 3
def cubic_inout(t):
    t = cl(t)
    return 4 * t ** 3 if t < .5 else 1 - 4 * (1 - t) ** 3

def quart_out(t): t = cl(t); return 1 - (1 - t) ** 4
def power4_out(t): return 1 - (1 - cl(t)) ** 4
def power3_in(t): return cl(t) ** 3
def power3_out(t): return 1 - (1 - cl(t)) ** 3
def power2_out(t): return 1 - (1 - cl(t)) ** 2
def power2_inout(t): return quad_inout(t)
def power1_inout(t): return quad_inout(t)
def power3_inout(t): return cubic_inout(t)
def power1_out(t): return cl(t)

def expo_out(t):
    t = cl(t)
    return 1.0 if t >= 1 else 1 - 2 ** (-10 * t)

def expo_in(t):
    t = cl(t)
    return 0.0 if t <= 0 else 2 ** (10 * (t - 1))

def back_out(t, c1=1.70158):
    t = cl(t) - 1
    return 1 + (c1 + 1) * t ** 3 + c1 * t ** 2

def sine_inout(t): t = cl(t); return -(math.cos(math.pi * t) - 1) / 2

def smoothstep(t): t = cl(t); return t * t * (3 - 2 * t)
def smootherstep(t): t = cl(t); return t ** 3 * (t * (6 * t - 15) + 10)

def _bez(a, b, c, d, n=512):
    ts = np.linspace(0, 1, n)
    x = 3 * a * ts * (1 - ts) ** 2 + 3 * c * ts ** 2 * (1 - ts) + ts ** 3
    y = 3 * b * ts * (1 - ts) ** 2 + 3 * d * ts ** 2 * (1 - ts) + ts ** 3
    return x, y

def _mkbez(a, b, c, d):
    x, y = _bez(a, b, c, d)
    def f(t):
        t = cl(t)
        return float(np.interp(t, x, y))
    return f

e_OUT     = _mkbez(.16, 1, .3, 1)      # card-montage six-curve library
e_INOUT   = _mkbez(.65, 0, .35, 1)
e_SOFT    = _mkbez(.22, 1, .36, 1)

# monotone cubic through the measured counter points (card-montage technique 13)
_CNT_T = np.array([-.05, 0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0, 1.1])
_CNT_V = np.array([0, .044, .186, .436, .627, .745, .828, .887, .926, .956, .975, .99, 1.0])

def counter_curve(t):
    t = cl(t, -0.05, 1.1)
    return float(np.interp(t, _CNT_T, _CNT_V))

# ---------------------------------------------------------------- fonts / text
_fonts = {}
def font(weight, size):
    k = (weight, size)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(f"{FONTDIR}/Inter-{weight}.ttf", max(1, int(round(size * S))))
    return _fonts[k]

_tspr = {}
def text_sprite(text, size, weight=700, color=INK, tracking=0.0):
    """Return (rgb HxWx3 float, alpha HxW float, asc, ink_w, ink_h). 1x resolution."""
    key = (text, size, weight, tuple(int(c) for c in color), tracking)
    if key in _tspr:
        return _tspr[key]
    f = font(weight, size)
    adv = [f.getlength(ch) for ch in text]
    total = sum(adv) + tracking * S * max(0, len(text) - 1)
    asc, desc = f.getmetrics()
    w = int(math.ceil(total)) + 6
    h = asc + desc + 6
    img = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(img)
    x = 3.0
    for ch, a in zip(text, adv):
        d.text((x, 3), ch, font=f, fill=255)
        x += a + tracking * S
    img = img.resize((max(1, w // S), max(1, h // S)), Image.LANCZOS)
    a = np.asarray(img, np.float32) / 255.0
    rgb = np.empty(a.shape + (3,), np.float32)
    rgb[:] = color
    ys, xs = np.nonzero(a > 0.15)
    ink_w = (xs.max() - xs.min() + 1) if len(xs) else 0
    ink_h = (ys.max() - ys.min() + 1) if len(ys) else 0
    out = (rgb, a, asc / S, ink_w, ink_h)
    _tspr[key] = out
    return out

def text_sprite_x(text, size, weight=700, color=INK, xcolor=BRANDRED, tracking=0.0):
    """Same sprite as text_sprite, but the last glyph is set in the brand red.
    Geometry is identical, so widths and layout do not move."""
    rgb, a, asc, iw, ih = text_sprite(text, size, weight, color, tracking)
    if xcolor is None or len(text) < 2:
        return rgb, a, asc, iw, ih
    f = font(weight, size)
    adv = [f.getlength(ch) for ch in text]
    xs = (3.0 + sum(adv[:-1]) + tracking * S * (len(text) - 1)) / float(S)
    rgb = rgb.copy()
    rgb[:, max(0, int(round(xs))):] = np.asarray(xcolor, np.float32)
    return rgb, a, asc, iw, ih

def text_w(text, size, weight=700, tracking=0.0):
    return text_sprite(text, size, weight, INK, tracking)[0].shape[1]

# ---------------------------------------------------------------- compositing
def blit(dst, rgb, a, cx, cy, alpha=1.0, clip_mask=None):
    if alpha <= 0.002:
        return
    h, w = a.shape
    x0 = int(round(cx - w / 2.0)); y0 = int(round(cy - h / 2.0))
    x1 = x0 + w; y1 = y0 + h
    dx0 = max(0, x0); dy0 = max(0, y0)
    dx1 = min(dst.shape[1], x1); dy1 = min(dst.shape[0], y1)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    sx0 = dx0 - x0; sy0 = dy0 - y0
    aa = a[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)] * alpha
    if clip_mask is not None:
        aa = aa * clip_mask[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)]
    rr = rgb[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)]
    reg = dst[dy0:dy1, dx0:dx1]
    a3 = aa[..., None]
    dst[dy0:dy1, dx0:dx1] = reg * (1 - a3) + rr * a3

def blit_tl(dst, rgb, a, x0, y0, alpha=1.0, clip_mask=None):
    blit(dst, rgb, a, x0 + a.shape[1] / 2.0, y0 + a.shape[0] / 2.0, alpha, clip_mask)

def add_rgb(dst, rgb, a, cx, cy, alpha=1.0):
    """additive light"""
    if alpha <= 0.002:
        return
    h, w = a.shape
    x0 = int(round(cx - w / 2.0)); y0 = int(round(cy - h / 2.0))
    dx0 = max(0, x0); dy0 = max(0, y0)
    dx1 = min(dst.shape[1], x0 + w); dy1 = min(dst.shape[0], y0 + h)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    sx0 = dx0 - x0; sy0 = dy0 - y0
    aa = a[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0), None] * alpha
    dst[dy0:dy1, dx0:dx1] += rgb[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)] * aa

def resize_spr(rgb, a, s):
    if abs(s - 1.0) < 0.004:
        return rgb, a
    h, w = a.shape
    nh = max(1, int(round(h * s))); nw = max(1, int(round(w * s)))
    arr = np.dstack([np.clip(rgb, 0, 1) * 255, np.clip(a, 0, 1) * 255]).astype(np.uint8)
    im = Image.fromarray(arr, "RGBA").resize((nw, nh), Image.LANCZOS)
    o = np.asarray(im, np.float32) / 255.0
    return o[..., :3], o[..., 3]

# ---------------------------------------------------------------- background
def _make_bg():
    yy, xx = np.mgrid[0:W, 0:W].astype(np.float32)
    g = np.clip((yy - (W - 560)) / 560.0, 0, 1) ** 1.7
    horiz = 1 - 0.28 * ((xx / W - 0.5) * 2) ** 2
    alpha = (g * horiz * 0.42)[..., None]
    bg = BASE + (GLOW - BASE) * alpha
    # soft centre lift
    r = np.hypot(xx - 540, yy - 470) / 760.0
    c = np.exp(-(r ** 2) * 2.2)[..., None]
    bg = bg + (ACCENT * 0.10) * c
    return np.clip(bg, 0, 1).astype(np.float32)

BG0 = _make_bg()

def _make_ambient():
    img = Image.new("L", (W, W + 240), 0)
    d = ImageDraw.Draw(img)
    rng = np.random.RandomState(7)
    for ci, x in enumerate([34, 78, 122, W - 34, W - 78, W - 122]):
        edge = 1.0 - (abs(x - W / 2) - (W / 2 - 122)) / 120.0
        edge = cl(edge, 0.15, 1.0)
        a0 = (0.045 + 0.075 * ((ci % 3) / 2.0)) * edge
        y = 0
        while y < W + 240:
            rr = 2.0 + 0.9 * ((ci + y) % 3) / 2.0
            d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=int(255 * a0))
            y += 36
    return np.asarray(img, np.float32) / 255.0

AMB = _make_ambient()

def bg_frame(f):
    br = 1 + 0.035 * sine_inout(((f / FPS) / 2.8) % 1.0) * 2 - 0.035
    dst = BG0 * br
    gf = 1.0 - 0.55 * smoothstep((f - 96) / 80.0)
    dst = BASE + (dst - BASE) * gf
    t = f / FPS
    off = int(round(t * 11.0)) % AMB.shape[0]
    col = np.roll(AMB, -off, axis=0)[:W]
    wave = 0.62 + 0.38 * np.sin(0.9 * t + 0.012 * np.arange(W, dtype=np.float32) + 1.3)
    dst += (np.array([150, 190, 235], np.float32) / 255.0) * 0.95 * col[..., None] * wave[:, None, None]
    return np.clip(dst, 0, 1)

# ---------------------------------------------------------------- cards & icons
def _rgba(c, a=255):
    return (int(c[0] * 255), int(c[1] * 255), int(c[2] * 255), int(a))

def make_card(w, h, r, draw_fn=None, top=None, bot=None, border_a=140):
    top = CARD_TOP if top is None else top
    bot = CARD_BOT if bot is None else bot
    w2, h2 = max(2, int(round(w * S))), max(2, int(round(h * S)))
    r2 = min(r * S, min(w2, h2) / 2.0)
    mask = Image.new("L", (w2, h2), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, w2 - 1, h2 - 1], radius=r2, fill=255)
    yy = np.linspace(0, 1, h2, dtype=np.float32)[:, None, None]
    grad = (top[None, None, :] * (1 - yy) + bot[None, None, :] * yy)
    grad = np.clip(np.repeat(grad, w2, axis=1) * 255, 0, 255).astype(np.uint8)
    img = Image.new("RGBA", (w2, h2), (0, 0, 0, 0))
    img.paste(Image.fromarray(grad, "RGB").convert("RGBA"), (0, 0), mask)
    d = ImageDraw.Draw(img)
    if draw_fn is not None:
        draw_fn(d, w2, h2, S)
    d.rounded_rectangle([0, 0, w2 - 1, h2 - 1], radius=r2,
                        outline=_rgba(BORDER, border_a), width=max(1, int(S)))
    im = img.resize((max(1, w2 // S), max(1, h2 // S)), Image.LANCZOS)
    o = np.asarray(im, np.float32) / 255.0
    return o[..., :3], o[..., 3]

def _icon(d, kind, x, y, sz, col, s):
    lw = max(1, int(2.2 * s))
    c = _rgba(col, 255)
    if kind == "bars":
        for i, hh in enumerate([0.45, 0.75, 1.0]):
            bx = x + sz * (0.12 + i * 0.28)
            d.rounded_rectangle([bx, y + sz * (1 - hh), bx + sz * 0.16, y + sz],
                                radius=sz * 0.06, fill=c)
    elif kind == "wallet":
        d.rounded_rectangle([x, y + sz * 0.18, x + sz, y + sz * 0.85], radius=sz * 0.14, outline=c, width=lw)
        d.line([x + sz * 0.62, y + sz * 0.18, x + sz * 0.62, y + sz * 0.85], fill=c, width=lw)
        d.ellipse([x + sz * 0.74, y + sz * 0.44, x + sz * 0.84, y + sz * 0.56], fill=c)
    elif kind == "grid":
        for i in range(2):
            for j in range(2):
                d.rounded_rectangle([x + i * sz * 0.56, y + j * sz * 0.56,
                                     x + i * sz * 0.56 + sz * 0.40, y + j * sz * 0.56 + sz * 0.40],
                                    radius=sz * 0.09, fill=c)
    elif kind == "bell":
        d.arc([x + sz * 0.08, y + sz * 0.02, x + sz * 0.92, y + sz * 0.86], 180, 360, fill=c, width=lw)
        d.line([x + sz * 0.08, y + sz * 0.44, x + sz * 0.08, y + sz * 0.74], fill=c, width=lw)
        d.line([x + sz * 0.92, y + sz * 0.44, x + sz * 0.92, y + sz * 0.74], fill=c, width=lw)
        d.line([x + sz * 0.02, y + sz * 0.74, x + sz * 0.98, y + sz * 0.74], fill=c, width=lw)
        d.ellipse([x + sz * 0.44, y + sz * 0.82, x + sz * 0.56, y + sz * 0.94], fill=c)
    elif kind == "doc":
        d.rounded_rectangle([x + sz * 0.10, y, x + sz * 0.90, y + sz], radius=sz * 0.12, outline=c, width=lw)
        for i in range(3):
            d.line([x + sz * 0.24, y + sz * (0.28 + i * 0.22), x + sz * 0.76, y + sz * (0.28 + i * 0.22)],
                   fill=c, width=max(1, int(1.6 * s)))
    elif kind == "offline":
        d.arc([x + sz * 0.04, y + sz * 0.16, x + sz * 0.96, y + sz * 0.84], 150, 390, fill=c, width=lw)
        d.line([x + sz * 0.10, y + sz * 0.90, x + sz * 0.90, y + sz * 0.10], fill=c, width=lw)
    elif kind == "shield":
        d.polygon([(x + sz * 0.5, y), (x + sz * 0.94, y + sz * 0.20), (x + sz * 0.94, y + sz * 0.56),
                   (x + sz * 0.5, y + sz), (x + sz * 0.06, y + sz * 0.56), (x + sz * 0.06, y + sz * 0.20)],
                  outline=c, width=lw)
        d.line([x + sz * 0.28, y + sz * 0.50, x + sz * 0.44, y + sz * 0.66], fill=c, width=lw)
        d.line([x + sz * 0.44, y + sz * 0.66, x + sz * 0.72, y + sz * 0.34], fill=c, width=lw)
    elif kind == "spark":
        d.line([x + sz * 0.5, y, x + sz * 0.5, y + sz], fill=c, width=lw)
        d.line([x, y + sz * 0.5, x + sz, y + sz * 0.5], fill=c, width=lw)
        d.polygon([(x + sz * 0.5, y + sz * 0.18), (x + sz * 0.62, y + sz * 0.5),
                   (x + sz * 0.5, y + sz * 0.82), (x + sz * 0.38, y + sz * 0.5)], fill=c)

MODULES = [("Transactions", "bars"), ("Cash", "wallet"), ("Matrix", "grid"), ("Alerts", "bell"),
           ("Reports", "doc"), ("Offline", "offline"), ("Audit", "shield"), ("Advisor", "spark")]

_cardcache = {}
def module_card(idx):
    if idx in _cardcache:
        return _cardcache[idx]
    title, kind = MODULES[idx]
    def draw(d, w2, h2, s):
        _icon(d, kind, 24 * s, 26 * s, 46 * s, INK, s)
        d.text((22 * s, 92 * s), title, font=font(700, 28), fill=_rgba(INK))
        for i, ww in enumerate([128, 92]):
            d.rounded_rectangle([24 * s, (136 + i * 18) * s, (24 + ww) * s, (136 + i * 18) * s + 6 * s],
                                radius=3 * s, fill=_rgba(BORDER, 210))
    spr = make_card(232, 232, 232 * 0.21, draw)
    _cardcache[idx] = spr
    return spr

# ---------------------------------------------------------------- lockup words
def _lockup():
    wm_t, wm_s, wm_tr = "ChannelX", 70, 9.8
    sw_t, sw_s, sw_tr = "Introducing", 70, 5.6
    w1 = text_sprite(wm_t, wm_s, 800, INK, wm_tr)[0].shape[1]
    w2 = text_sprite(sw_t, sw_s, 700, INK, sw_tr)[0].shape[1]
    G = w1 + 34 + w2
    if G > 820:
        k = 820.0 / G
        wm_s *= k; sw_s *= k
        w1 = text_sprite(wm_t, wm_s, 800, INK, wm_tr)[0].shape[1]
        w2 = text_sprite(sw_t, sw_s, 700, INK, sw_tr)[0].shape[1]
        G = w1 + 34 + w2
    y = 534.0
    return dict(wm=(wm_t, wm_s, 800, wm_tr, w1), sw=(sw_t, sw_s, 700, sw_tr, w2),
                G=G, y=y,
                wm_rest=540 - G / 2 + w1 / 2, sw_rest=540 - G / 2 + w1 + 34 + w2 / 2,
                wm_contact=540 - w1 / 2, sw_contact=540 + w2 / 2)

LU = _lockup()

# ---------------------------------------------------------------- scene 1: type-on
S1 = dict(end=78, size=112, text="Introducing", track=-1.1)
_PATH_T = np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0, 1.1])
_PATH_Y = np.array([534, 534, 534, 534, 532, 528, 518, 496, 448, 330, 130, -180])

def draw_s1(dst, f):
    t = f / FPS
    size = S1["size"]
    txt = S1["text"]
    track = S1["track"]
    letters = list(txt)
    sprs = [text_sprite(ch, size, 700, INK, track) for ch in letters]
    adv = [font(700, size).getlength(ch) / S for ch in letters]
    total = sum(adv) + track * (len(letters) - 1)
    # ink centre of the full word
    full = text_sprite(txt, size, 700, INK, track)
    fa = full[1]
    ys, xs = np.nonzero(fa > 0.15)
    ink_cy = (ys.min() + ys.max()) / 2.0
    canvas_h = fa.shape[0]
    dy = canvas_h / 2.0 - ink_cy
    path_y = float(np.interp(cl(t, 0, 1.1), _PATH_T, _PATH_Y))
    y0 = path_y + dy - canvas_h / 2.0
    sc = 1.04 - 0.04 * power2_out((t - 0.30) / 0.5) if t > 0.30 else 1.04
    fade = 1.0 - power1_out((t - 0.70) / 0.22) if t > 0.70 else 1.0
    if fade <= 0.01:
        return
    x = 540 - total / 2.0
    clip = np.zeros((W, W), np.float32)
    baseline = y0 + (font(700, size).getmetrics()[0] / S)
    clip[:max(0, int(baseline)), :] = 1.0
    for k, (ch, sp) in enumerate(zip(letters, sprs)):
        tk = 0.02 + k * 0.037
        p = (t - tk) / 0.13
        if p <= 0:
            x += adv[k] + track
            continue
        e = power2_out(p)
        off = (1 - e) * 0.36 * size
        g = cl(p, 0, 1)
        col = np.array([150, 155, 165], np.float32) * (1 - g) + INK * g
        al = 0.55 + 0.45 * g
        spc = text_sprite(ch, size, 700, col, track)
        cx = 540 + (x + adv[k] / 2.0 - 540) * sc
        cy = path_y + dy - canvas_h / 2.0 + canvas_h / 2.0 + off
        rgb, aa = resize_spr(spc[0], spc[1], sc)
        blit(dst, rgb, aa, cx, cy, al * fade, clip)
        x += adv[k] + track

# ---------------------------------------------------------------- scene 2: card ring
RING = dict(start=42, R=379, orbit=105.0, orbit_f=126, cam0=90, cam_f=78,
            wm_in=68, lock=126, lock_f=39, sw_in=126, burst=168)
ORDER = [3, 0, 4, 1, 5, 2, 6, 7]

def ring_geom(f):
    """returns cam scale, orbit degrees, burst cam2"""
    t = f / FPS
    ro = RING["orbit"] * sine_inout((f - RING["start"]) / RING["orbit_f"])
    cam = power3_inout(cl((f - RING["cam0"]) / RING["cam_f"]))
    cam2 = power3_in(cl((f - RING["burst"]) / 8.4))
    pull = 1 + 0.32 * smoothstep((f - 126) / 34.0)
    return (1 + 0.05 * cam) * pull + 4.0 * cam2, ro, cam2

def card_pos(i, cam, ro):
    ang = math.radians(-90 + i * 45 + ro)
    return 540 + cam * RING["R"] * math.cos(ang), 540 + cam * RING["R"] * math.sin(ang)

def card_dim(f):
    if f < 126:
        return 1.0
    a = smoothstep((f - 126) / 16.0) * (1 - smoothstep((f - 150) / 18.0))
    return 1.0 - 0.50 * a

def draw_s2(dst, f):
    if f < RING["start"]:
        return
    dim = card_dim(f)
    cam, ro, cam2 = ring_geom(f)
    for rank, idx in enumerate(ORDER):
        t0 = RING["start"] + rank * 2
        p = cl((f - t0) / 63.0)
        if p <= 0:
            continue
        e = power4_out(p)
        fx, fy = card_pos(idx, cam, ro)
        sx = 540 + (fx - 540) * 2.6
        sy = 540 + (fy - 540) * 2.6
        cx = sx + (fx - sx) * e
        cy = sy + (fy - sy) * e
        sc = (0.92 + 0.08 * e) * cam
        rgb, a = module_card(idx)
        rgb2, a2 = resize_spr(rgb, a, sc)
        al = cl(p * 3.0, 0, 1) * dim
        blit(dst, rgb2, a2, cx, cy, al)

def draw_lockup(dst, f):
    if f < RING["wm_in"]:
        return
    t = f / FPS
    wm = LU["wm"]; sw = LU["sw"]
    # wordmark: centred at 540, then shifts to its lockup slot
    pa = expo_out((f - RING["wm_in"]) / 36.0)
    sc = 0.90 + 0.10 * pa
    sh = power2_inout((f - RING["lock"]) / RING["lock_f"])
    cx = 540 + (LU["wm_rest"] - 540) * sh
    rgb, a = text_sprite_x(wm[0], wm[1], wm[2], INK, BRANDRED, wm[3])[:2]
    rgb2, a2 = resize_spr(rgb, a, sc)
    blit(dst, rgb2, a2, cx, LU["y"], pa)
    # second word wipes in with a soft 110 px leading edge
    wp = expo_out((f - RING["sw_in"]) / 36.0)
    if wp > 0:
        rgb3, a3 = text_sprite(sw[0], sw[1], sw[2], INK, sw[3])[:2]
        h, w = a3.shape
        x0 = int(round(LU["sw_rest"] - w / 2.0))
        edge = wp * (w + 110)
        xx = np.arange(w, dtype=np.float32)
        m = np.clip((edge - xx) / 110.0, 0, 1)[None, :] * np.ones((h, 1), np.float32)
        blit(dst, rgb3, a3 * m, LU["sw_rest"], LU["y"], 1.0)

# ---------------------------------------------------------------- scene 3-4: travel, merge, dot
TRAVEL0, TRAVEL1, CONTACT = 174, 185, 185
MELT0, DOT_FULL = 186, 198

def _word_sprites():
    wm = LU["wm"]; sw = LU["sw"]
    return (text_sprite_x(wm[0], wm[1], wm[2], INK, BRANDRED, wm[3])[:2],
            text_sprite(sw[0], sw[1], sw[2], INK, sw[3])[:2])

WM_SPR, SW_SPR = _word_sprites()

def travel_e(f):
    return cl((f - (TRAVEL0 - 1)) / 12.0) ** 2.6

def word_positions(f):
    e = travel_e(f)
    wm_x = LU["wm_rest"] + (LU["wm_contact"] - LU["wm_rest"]) * e
    sw_x = LU["sw_rest"] + (LU["sw_contact"] - LU["sw_rest"]) * e
    return wm_x, sw_x

def draw_words(dst, f):
    wm_x, sw_x = word_positions(f)
    blit(dst, WM_SPR[0], WM_SPR[1], wm_x, LU["y"], 1.0)
    blit(dst, SW_SPR[0], SW_SPR[1], sw_x, LU["y"], 1.0)

# geometry of the merge, measured from the words at contact
def _merge_geom():
    w1 = WM_SPR[0].shape[1]; w2 = SW_SPR[0].shape[1]
    h = WM_SPR[0].shape[0]
    ya = WM_SPR[1]
    ys, _ = np.nonzero(ya > 0.15)
    ink_cy = (ys.min() + ys.max()) / 2.0 + (LU["y"] - h / 2.0)
    union = np.zeros((W, W, 3), np.float32)
    blit(union, np.ones_like(WM_SPR[0]), WM_SPR[1], LU["wm_contact"], LU["y"])
    blit(union, np.ones_like(SW_SPR[0]), SW_SPR[1], LU["sw_contact"], LU["y"])
    b = union[..., 0] > 0.5
    b = binary_fill_holes(b)
    sdf = (distance_transform_edt(~b) - distance_transform_edt(b)).astype(np.float32)
    xs = np.nonzero(b.any(axis=0))[0]; yy = np.nonzero(b.any(axis=1))[0]
    cx = (xs.min() + xs.max()) / 2.0
    half_w = (xs.max() - xs.min() + 1) / 2.0
    half_h = (yy.max() - yy.min() + 1) / 2.0
    req2 = math.sqrt(4 * half_w * half_h * 0.93 / math.pi)
    return dict(sdf=sdf, cx=cx, cy=ink_cy, a=half_w, b=half_h, req2=req2, union=union)

MG = None

def sup_mask(cx, cy, a, b, n, box):
    x0, x1, y0, y1 = box
    ys = np.arange(y0, y1, dtype=np.float32)[:, None]
    xs = np.arange(x0, x1, dtype=np.float32)[None, :]
    X = np.abs(xs - cx) + 1e-6; Y = np.abs(ys - cy) + 1e-6
    r = ((X / a) ** n + (Y / b) ** n) ** (1.0 / n)
    dX = r ** (1 - n) * X ** (n - 1) / a ** n
    dY = r ** (1 - n) * Y ** (n - 1) / b ** n
    sd = (r - 1) / (np.hypot(dX, dY) + 1e-9)
    return np.clip(0.5 - sd, 0, 1)

BOX = (60, 1030, 420, 700)

def merge_state(f):
    """returns (mask array over BOX or None, colour mix k, centre, radius)"""
    global MG
    if MG is None:
        MG = _merge_geom()
    x0, x1, y0, y1 = BOX
    p = (f - 185) / 13.0
    if f <= 189:
        u = cl((f - 185) / 4.0)
        d = 3.0 + 17.0 * u ** 1.6
        sg = 1.5 + 19.0 * u ** 1.5
        F = gaussian_filter(MG["sdf"], sg)
        m = np.clip(0.5 - (F - d), 0, 1)[y0:y1, x0:x1]
        q = smoothstep((f - 187) / 5.0)
        a = math.exp(math.log(MG["a"]) * (1 - q) + math.log(MG["req2"]) * q)
        b = math.exp(math.log(MG["b"]) * (1 - q) + math.log(MG["req2"]) * q)
        n = 2.0 + 2.5 * (1 - q) ** 2
        cx = MG["cx"] * (1 - q) + 540.0 * q
        cy = MG["cy"] * (1 - q) + 540.0 * q
        cap = sup_mask(cx, cy, a, b, n, BOX)
        wgt = {186: 0.12, 187: 0.40, 188: 0.70, 189: 0.92}.get(f, 1.0)
        return (1 - wgt) * m + wgt * cap, cl((p - 0.88) / 0.12), (cx, cy), None
    q = smoothstep((f - 187) / 5.0)
    a = math.exp(math.log(MG["a"]) * (1 - q) + math.log(MG["req2"]) * q)
    b = math.exp(math.log(MG["b"]) * (1 - q) + math.log(MG["req2"]) * q)
    n = 2.0 + 2.5 * (1 - q) ** 2
    cx = MG["cx"] * (1 - q) + 540.0 * q
    cy = MG["cy"] * (1 - q) + 540.0 * q
    if f <= 192:
        return sup_mask(cx, cy, a, b, n, BOX), cl((p - 0.88) / 0.12), (cx, cy), None
    ss = smoothstep((f - 192) / 6.0)
    R = math.exp(math.log(MG["req2"]) * (1 - ss) + math.log(22.0) * ss)
    return sup_mask(540, 540, R, R, 2.0, BOX), cl((p - 0.88) / 0.12), (540.0, 540.0), R

def draw_merge(dst, f):
    mask, k, (cx, cy), R = merge_state(f)
    x0, x1, y0, y1 = BOX
    base = INK * (1 - k) + ACCENT * k
    # glow under the forming dot
    pg = smoothstep((((f - 185) / 13.0) - 0.78) / 0.22)
    if pg > 0:
        r = 150 + 40 * pg
        ys = np.arange(y0, y1, dtype=np.float32)[:, None]
        xs = np.arange(x0, x1, dtype=np.float32)[None, :]
        d = np.hypot(xs - cx, ys - cy) / r
        gl = np.exp(-(d ** 2) * 2.4) * 0.55 * pg * (1 + 0.14 * math.sin(2 * math.pi * (f - 196) / 19.0))
        dst[y0:y1, x0:x1] += ACCENT * gl[..., None] * 0.7
    rgb = np.empty((y1 - y0, x1 - x0, 3), np.float32)
    rgb[:] = base
    blit(dst[y0:y1, x0:x1] if False else dst, rgb, mask, 540, 540, 1.0) if False else None
    # place the region sprite
    h, w = mask.shape
    dx0, dy0 = x0, y0
    aa = mask * 1.0
    reg = dst[dy0:dy0 + h, dx0:dx0 + w]
    dst[dy0:dy0 + h, dx0:dx0 + w] = reg * (1 - aa[..., None]) + rgb * aa[..., None]

def dot_r(f):
    if f < 192:
        return None
    if f <= 197:
        ss = smoothstep((f - 192) / 6.0)
        return math.exp(math.log(MG["req2"]) * (1 - ss) + math.log(22.0) * ss)
    return 22.0

# ---------------------------------------------------------------- scene 5: the card
CARD_R = 173.0
def card_base(w, h, r):
    key = ("base", round(w), round(h), round(r))
    if key not in _cardcache:
        _cardcache[key] = make_card(w, h, r)
    return _cardcache[key]

COUNTERS = [("SERVICES", 12), ("PARTNERS", 4), ("MODULES", 8)]

def counter_vals(f):
    p = counter_curve((f - 213) / 69.0)
    return [(lab, int(round(v * p))) for lab, v in COUNTERS]

def draw_small_card(dst, f, w=346, h=346, cx=540, cy=540, content_a=1.0):
    rgb, a = card_base(w, h, 22 if w < 400 else 40)
    blit(dst, rgb, a, cx, cy, 1.0)
    if content_a <= 0.01:
        return
    left = cx - w / 2 + 24
    top = cy - h / 2
    lab = text_sprite("SNAPSHOT", 16, 700, INK, 2.4)
    blit_tl(dst, lab[0], lab[1], left, top + 26, content_a)
    for i, (name, v) in enumerate(counter_vals(f)):
        y = top + 92 + i * 68
        ns = text_sprite(name, 18, 500, SECOND, 0.8)
        blit_tl(dst, ns[0], ns[1], left, y, content_a)
        vs = text_sprite(str(v), 46, 700, INK, -0.5)
        blit_tl(dst, vs[0], vs[1], left, y + 22, content_a)
    chip = text_sprite("sample data", 12, 500, SECOND, 0.4)
    blit_tl(dst, chip[0], chip[1], cx + w / 2 - 24 - chip[0].shape[1], top + h - 34, content_a * 0.9)

# ---------------------------------------------------------------- card scenes
WIDEN0, RISE0, CLEAR0, RESH0, CONT0 = 303, 366, 382, 395, 404
SHOT0, ROWS_OUT = 486, 474
TILT0, TILT1, COL0, DIS0 = 507, 541, 543, 567

def _h00(u): return 2 * u ** 3 - 3 * u ** 2 + 1
def _h10(u): return u ** 3 - 2 * u ** 2 + u
def _h01(u): return -2 * u ** 3 + 3 * u ** 2
def _h11(u): return u ** 3 - u ** 2

def dot_to_card_size(f):
    u = cl((f - 202) / 10.0)
    return _h00(u) * 44 + _h10(u) * 0 + _h01(u) * 346 + _h11(u) * (36.0 * 10)

_rng = np.random.RandomState(3)
PART = [(float(_rng.uniform(0, 2 * math.pi)), float(_rng.uniform(70, 520)),
         float(_rng.uniform(1.6, 5.2)), float(_rng.uniform(0.30, 0.85)),
         float(_rng.uniform(3.50, 3.58))) for _ in range(130)]

def draw_particles(dst, f):
    t = f / FPS
    for ang, sp, sz, life, t0 in PART:
        s = t - t0
        if s < 0 or s > life:
            continue
        d = sp * (1 - math.exp(-5 * s)) / 5.0
        x = 540 + math.cos(ang) * d
        y = 540 + math.sin(ang) * d
        al = (1 - s / life) ** 1.4 * 0.9
        r = sz
        x0 = int(max(0, x - r - 1)); x1 = int(min(W, x + r + 2))
        y0 = int(max(0, y - r - 1)); y1 = int(min(W, y + r + 2))
        if x1 <= x0 or y1 <= y0:
            continue
        ys, xs = np.mgrid[y0:y1, x0:x1]
        m = np.clip(r - np.hypot(xs - x, ys - y), 0, 1) * al
        dst[y0:y1, x0:x1] += ACCENT * m[..., None] * 1.1

def bar_heights(f, i):
    grow = expo_out((f - 306 - i * 2) / 30.0)
    out = []
    for k in range(22):
        b = 0.22 + 0.78 * abs(math.sin(k * 0.63 + i * 2.1)) * (0.6 + 0.4 * math.sin(k * 0.21 + i))
        b = cl(b, 0.10, 1.0)
        dance = 0.07 * math.sin(f * 0.085 + k * 0.55 + i)
        out.append(cl((b + dance) * grow, 0, 1))
    return out

def draw_bars(dst, f, w, h, cx, cy, alpha):
    if alpha <= 0.01:
        return
    top = cy - h / 2
    for i, name in enumerate(["SERVICES", "PARTNERS", "MODULES"]):
        bx = cx - w / 2 + 70 + i * 250
        heights = bar_heights(f, i)
        for k, hv in enumerate(heights):
            x = bx + k * 11.0
            bh = max(1.0, hv * 190)
            y0 = int(top + 296 - bh); y1 = int(top + 296)
            x0 = int(x); x1 = int(x + 7)
            if y1 <= y0 or x1 <= x0:
                continue
            dst[y0:y1, x0:x1] = dst[y0:y1, x0:x1] * (1 - alpha) + ACCENT * alpha * (0.42 + 0.58 * hv)
        ls = text_sprite(name, 17, 600, SECOND, 2.2)
        blit_tl(dst, ls[0], ls[1], bx, top + 314, alpha)
    lab = text_sprite("sample data", 13, 500, SECOND, 0.4)
    blit_tl(dst, lab[0], lab[1], cx + w / 2 - 30 - lab[0].shape[1], top + 28, alpha * 0.9)

FEED = ["Fee check passed", "Rollup rebuilt", "Report ready"]

def tall_content(dst, f, w, h, cx, cy, a_head, a_rows, a_foot):
    left = cx - w / 2 + 48
    top = cy - h / 2
    if a_head > 0.01:
        d = 7.0
        yy0 = int(top + 54 - d); yy1 = int(top + 54 + d); xx0 = int(left); xx1 = int(left + 2 * d)
        if yy0 >= 0 and yy1 <= dst.shape[0] and xx1 <= dst.shape[1]:
            dst[yy0:yy1, xx0:xx1] = ACCENT2
        hd = text_sprite("ACTIVITY", 18, 700, INK, 3.0)
        blit_tl(dst, hd[0], hd[1], left + 26, top + 40, a_head)
        ly = int(top + 108)
        if 0 <= ly < dst.shape[0]:
            dst[ly:ly + 1, int(left):int(left + w - 96)] = BORDER * 0.5
    for i, tt in enumerate(FEED):
        st = CONT0 + 8 + i * 7
        p = power3_out((f - st) / 30.0)
        if p <= 0.01:
            continue
        y = top + 210 + i * 200
        dy = (1 - p) * 18
        col = [ACCENT, CYAN, ACCENT2][i % 3]
        H0, W0 = dst.shape[:2]
        yy0 = int(y + dy); xx0 = int(left)
        y0i = max(0, yy0 - 11); y1i = min(H0, yy0 + 12)
        x0i = max(0, xx0 - 1); x1i = min(W0, xx0 + 22)
        if y1i > y0i and x1i > x0i:
            ys, xs = np.mgrid[y0i:y1i, x0i:x1i]
            m = np.clip(9.0 - np.hypot(xs - (xx0 + 10), ys - (yy0 + 10)), 0, 1) * p * a_rows
            dst[y0i:y1i, x0i:x1i] = (dst[y0i:y1i, x0i:x1i] * (1 - m[..., None])
                                     + np.array(col, np.float32) * m[..., None])
        t1 = text_sprite(tt, 40, 600, INK, -0.4)
        blit_tl(dst, t1[0], t1[1], left + 44, y + dy - 24, p * a_rows)
        ly = int(y + 96)
        if 0 <= ly < H0:
            dst[ly:ly + 1, int(left):int(left + w - 96)] = BORDER * 0.35
    if a_foot > 0.01:
        wm = text_sprite("ChannelX", 19, 800, SECOND, 1.6)
        blit_tl(dst, wm[0], wm[1], left, top + h - 58, a_foot)
        chip = text_sprite("sample data", 13, 500, SECOND, 0.4)
        blit_tl(dst, chip[0], chip[1], cx + w / 2 - 48 - chip[0].shape[1], top + h - 56, a_foot * 0.9)

def solve_homog(src, dst):
    A = []; B = []
    for (x, y), (u, v) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); B.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); B.append(v)
    r = np.linalg.solve(np.array(A, np.float64), np.array(B, np.float64))
    return r.tolist()

def warp_card(rgb, a, rotZ=0.0, rotY=0.0, rotX=0.0, persp=3200.0):
    if abs(rotZ) < 0.01 and abs(rotY) < 0.01 and abs(rotX) < 0.01:
        return rgb, a
    h, w = a.shape
    rz, ry, rx = map(math.radians, (rotZ, rotY, rotX))
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
    R = Rz @ Ry @ Rx
    pts = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
    out = []
    for x, y in pts:
        v = R @ np.array([x, y, 0.0])
        k = persp / (persp - v[2])
        out.append((v[0] * k + w / 2, v[1] * k + h / 2))
    P = 170
    nw, nh = int(w + 2 * P), int(h + 2 * P)
    out = [(p[0] - w / 2 + w / 2 + P, p[1] - h / 2 + h / 2 + P) for p in out]
    coef = solve_homog([(0, 0), (w, 0), (w, h), (0, h)], out)
    arr = np.dstack([np.clip(rgb, 0, 1) * 255, np.clip(a, 0, 1) * 255]).astype(np.uint8)
    im = Image.fromarray(arr, "RGBA").transform((nw, nh), Image.PERSPECTIVE, coef, Image.BICUBIC)
    o = np.asarray(im, np.float32) / 255.0
    return o[..., :3], o[..., 3]

def pts_shift(pts, dx, dy):
    return [(x + dx, y + dy) for x, y in pts]

# ---------------------------------------------------------------- sprite builders
def small_sprite(f, w=346, h=346):
    vals = tuple(v for _, v in counter_vals(f))
    key = ("sm", round(w), round(h), vals)
    if key in _cardcache:
        return _cardcache[key]
    brgb, ba = card_base(w, h, 22)
    img = brgb.copy()
    lab = text_sprite("SNAPSHOT", 16, 700, INK, 2.4)
    blit_tl(img, lab[0], lab[1], 26, 24)
    for i, (name, v) in enumerate(counter_vals(f)):
        y = 96 + i * 66
        ns = text_sprite(name, 18, 500, SECOND, 1.4)
        blit_tl(img, ns[0], ns[1], 26, y + 14)
        vs = text_sprite(str(v), 40, 700, INK, -0.5)
        blit_tl(img, vs[0], vs[1], w - 26 - vs[0].shape[1], y)
        ly = int(y - 10)
        if 0 <= ly < img.shape[0]:
            img[ly:ly + 1, 26:w - 26] = BORDER * 0.45
    chip = text_sprite("sample data", 13, 500, SECOND, 0.4)
    blit_tl(img, chip[0], chip[1], w - 26 - chip[0].shape[1], h - 36, 0.9)
    _cardcache[key] = (img, ba)
    return img, ba

def panel_sprite(f, w, h, bars_a):
    key = ("pn", round(w), round(h), round(bars_a, 2), f if bars_a > 0 else 0)
    if key in _cardcache:
        return _cardcache[key]
    brgb, ba = card_base(w, h, 40)
    img = brgb.copy()
    hd = text_sprite("SNAPSHOT", 18, 700, INK, 2.8)
    blit_tl(img, hd[0], hd[1], 40, 32, 1.0)
    draw_bars(img, f, w, h, w / 2, h / 2, bars_a)
    _cardcache[key] = (img, ba)
    return img, ba

def tall_sprite(f, w, h, a_head, a_rows, a_foot):
    key = ("tl", round(w), round(h), round(a_head, 2), round(a_rows, 2), round(a_foot, 2), f if a_rows > 0.02 else 0)
    if key in _cardcache:
        return _cardcache[key]
    brgb, ba = card_base(w, h, 74 if h > 500 else 40)
    img = brgb.copy()
    tall_content(img, f, w, h, w / 2, h / 2, a_head, a_rows, a_foot)
    _cardcache[key] = (img, ba)
    return img, ba

# ---------------------------------------------------------------- card scene
def card_float(f):
    return 4.5 * math.sin(2 * math.pi * f / 92.0)

def draw_card_scene(dst, f):
    if f < 212:
        return
    if f < WIDEN0:
        img, ba = small_sprite(f)
        blit(dst, img, ba, 540, 540 + card_float(f), 1.0)
        return
    if f < 328:
        ex = expo_out((f - WIDEN0) / 24.0)
        w = 346 + (842 - 346) * ex
        h = 346 + (367 - 346) * ex
        a_small = 1 - expo_out((f - 297) / 18.0)
        a_bars = expo_out((f - 306) / 20.0)
        if a_small > 0.02:
            img, ba = small_sprite(f)
            blit(dst, img, ba, 540, 540, a_small)
        img, ba = panel_sprite(f, w, h, a_bars)
        blit(dst, img, ba, 540, 540 + card_float(f), 1.0)
        return
    if f < RESH0:
        cy = 540 - 130 * power2_inout((f - RISE0) / 27.0)
        a_small = 1 - expo_out((f - 297) / 18.0)
        a_bars = expo_out((f - 306) / 20.0)
        if f < 315 and a_small > 0.02:
            img, ba = small_sprite(f)
            blit(dst, img, ba, 540, 540, a_small)
        img, ba = panel_sprite(f, 842, 367, a_bars)
        blit(dst, img, ba, 540, cy + card_float(f), 1.0)
        return
    # tall card
    clr = expo_out((f - CLEAR0) / 14.0)
    if f < RESH0 + 24:
        p = power2_out((f - RESH0) / 24.0)
        w = 842 + (820 - 842) * p
        h = 367 + (883 - 367) * p
        cy = 410 + (540 - 410) * p
        a_bars = 1 - clr
        img, ba = panel_sprite(f, w, h, a_bars) if a_bars > 0.02 else card_base(w, h, 40 + 34 * p)
        blit(dst, img, ba, 540, cy, 1.0)
        return
    a_head = power3_out((f - CONT0) / 26.0)
    a_rows = 1.0 - expo_out((f - ROWS_OUT) / 12.0)
    a_foot = power3_out((f - (CONT0 + 34)) / 26.0)
    if f < SHOT0:
        img, ba = tall_sprite(f, 820, 883, a_head, a_rows, a_foot)
        blit(dst, img, ba, 540, 540 + card_float(f), 1.0)
        return
    p = power3_inout((f - COL0) / 23.0) if f >= COL0 else 0.0
    w = 820 + (378 - 820) * p
    h = 883 + (378 - 883) * p
    r = 74 + (40 - 74) * p
    brgb, ba = card_base(w, h, r)
    ins = 14.0 * (1 - p)
    tw = w - 2 * ins; th = h - 2 * ins
    # device frame sitting on the card stage, same slot and timing as before
    ph = th - 46.0 * (1 - p) - 40.0 * p
    pw = ph * PHONE_AR
    if pw > tw - 66.0:
        pw = tw - 66.0; ph = pw / PHONE_AR
    e = expo_out((f - SHOT0) / 20.0)
    img = brgb * (1 - 0.34 * e)
    if e > 0.01:
        grgb, ga = _glow()
        gs = min(ph * 0.86, tw * 0.94) / 256.0
        g2, ga2 = resize_spr(grgb, ga, gs)
        add_rgb(img, g2, ga2, w / 2, h / 2, 0.20 * e)
    prgb, pa = _phone()
    r2, a2 = resize_spr(prgb, pa, (pw / PHONE_W0) * (0.94 + 0.06 * e))
    blit(img, r2, a2, w / 2, h / 2, e)
    img2, ba2 = warp_card(img, ba, rotZ=tilt_z(f), rotY=tilt_y(f), rotX=tilt_x(f))
    dis = power2_inout((f - DIS0) / 22.0)
    blit(dst, img2, ba2, 540, 540, 1.0 - dis)

def _tilt(f):
    if f < TILT0:
        return (0, 0, 0)
    u = cl((f - TILT0) / 34.0)
    k = smoothstep(u / 0.45) * (1 - smoothstep((u - 0.55) / 0.45))
    return (5 * k, -10 * k, 6 * k)

def tilt_z(f): return _tilt(f)[0]
def tilt_y(f): return _tilt(f)[1]
def tilt_x(f): return _tilt(f)[2]


# ---------------------------------------------------------------- product screen slot
_shot = None
_shotcache = {}
_rmask = {}

def rounded_mask(w, h, r):
    k = (w, h, round(r, 1))
    if k in _rmask:
        return _rmask[k]
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).rounded_rectangle([0, 0, w - 1, h - 1], radius=r, fill=255)
    a = np.asarray(im, np.float32) / 255.0
    _rmask[k] = a
    return a

def _synthetic_screen(w=362, h=810):
    """The device screen: a synthetic, publish-safe product screen drawn from scratch.

    Every figure is fabricated and round, the partner names are generic, and no
    screenshot, crop or export of the real product is used anywhere. The panel
    carries a "sample data" pill, so nothing here can be read as a real day's
    trading. Drawn at 3x and downscaled for clean type.
    """
    u = 3
    W, H = w * u, h * u
    BG_ = (16, 20, 27); PANEL = (26, 32, 42); PANEL2 = (36, 44, 57)
    STROKE = (48, 58, 74); TXT = (240, 243, 248); MUT = (138, 150, 168)
    DIM = (96, 108, 126); ACC = (47, 125, 246); GRN = (0, 186, 124)
    AMB = (238, 178, 62); RED = (255, 42, 36)
    base = Image.new("RGB", (W, H), BG_)
    d = ImageDraw.Draw(base)

    def F(weight, size):
        return ImageFont.truetype(f"{FONTDIR}/Inter-{weight}.ttf", int(round(size * u)))

    def rr(x0, y0, x1, y1, r, fill=None, outline=None, width=1.0):
        d.rounded_rectangle([x0 * u, y0 * u, x1 * u, y1 * u], radius=r * u, fill=fill,
                            outline=outline, width=max(1, int(round(width * u))) if outline else 0)

    def tx(x, y, s, size, weight, color, anchor="la"):
        d.text((x * u, y * u), s, font=F(weight, size), fill=color, anchor=anchor)

    # status bar
    tx(20, 9, "9:41", 11.5, 600, TXT)
    for i in range(4):
        bx = 296 + i * 4.6
        bh = 2.6 + i * 1.5
        d.rounded_rectangle([bx * u, (20 - bh) * u, (bx + 2.8) * u, 20 * u], radius=0.9 * u, fill=TXT)
    wx, wy = 322.0, 20.4
    for rw in (6.6, 4.3, 2.0):
        d.arc([(wx - rw) * u, (wy - rw) * u, (wx + rw) * u, (wy + rw) * u],
              start=228, end=312, fill=TXT, width=int(1.35 * u))
    d.ellipse([(wx - 1.0) * u, (wy - 1.0) * u, (wx + 1.0) * u, (wy + 1.0) * u], fill=TXT)
    d.rounded_rectangle([335 * u, 11.5 * u, 350 * u, 20.5 * u], radius=2.2 * u,
                        outline=DIM, width=max(1, int(1.1 * u)))
    d.rounded_rectangle([336.4 * u, 12.9 * u, 346.4 * u, 19.1 * u], radius=1.2 * u, fill=TXT)
    d.rounded_rectangle([350.6 * u, 14.4 * u, 351.8 * u, 17.6 * u], radius=0.7 * u, fill=DIM)

    # header: wordmark, brand red X, filter avatar
    tx(20, 44, "Channel", 19, 800, TXT)
    cxx = 20 + d.textlength("Channel", font=F(800, 19)) / u
    tx(cxx, 44, "X", 19, 800, RED)
    rr(316, 42, 346, 72, 15, fill=PANEL2, outline=STROKE, width=0.8)
    for i, lw in enumerate((10, 7, 4)):
        yy = 53 + i * 4.6
        d.line([(331 - lw / 2) * u, yy * u, (331 + lw / 2) * u, yy * u], fill=MUT, width=int(1.5 * u))

    # segmented control
    rr(20, 86, 342, 114, 9, fill=PANEL, outline=STROKE, width=0.8)
    rr(23, 89, 131, 111, 7, fill=PANEL2)
    tx(77, 100, "Today", 9.5, 600, TXT, anchor="mm")
    tx(177, 100, "7 days", 9.5, 500, MUT, anchor="mm")
    tx(277, 100, "30 days", 9.5, 500, MUT, anchor="mm")

    # KPI tiles
    for i, (lab, val, sub) in enumerate([("VOLUME", "1,200,000", "EGP \u00b7 today"),
                                         ("SUCCESS RATE", "99.0%", "24,000 txns")]):
        x0 = 20 + i * 166
        rr(x0, 126, x0 + 156, 198, 13, fill=PANEL, outline=STROKE, width=0.8)
        tx(x0 + 13, 137, lab, 7.6, 600, DIM)
        tx(x0 + 13, 152, val, 15.5, 700, TXT)
        tx(x0 + 13, 178, sub, 8.4, 500, MUT)

    # chart panel
    rr(20, 210, 342, 404, 14, fill=PANEL, outline=STROKE, width=0.8)
    tx(34, 224, "Volume by hour", 10, 600, TXT)
    pw = d.textlength("sample data", font=F(500, 7.8)) / u
    rr(342 - 13 - pw - 14, 221, 342 - 13, 239, 9, fill=PANEL2, outline=STROKE, width=0.7)
    tx(342 - 13 - pw - 7, 230, "sample data", 7.8, 500, MUT, anchor="lm")

    vals = [10, 8, 7, 9, 13, 21, 34, 48, 57, 55, 61, 68, 64, 60, 56, 53, 58, 66, 72, 64, 50, 36, 24, 15]
    xs0, xs1, ybase, ytop = 34, 328, 372, 262
    vmax = max(vals) * 1.12
    n = len(vals)
    px = [xs0 + (xs1 - xs0) * i / (n - 1) for i in range(n)]
    py = [ybase - (ybase - ytop) * (v / vmax) for v in vals]
    fx, fy = [], []
    for i in range(n - 1):
        for s in range(8):
            t = s / 8.0
            fx.append(px[i] + (px[i + 1] - px[i]) * t)
            fy.append(py[i] + (py[i + 1] - py[i]) * t)
    fx.append(px[-1]); fy.append(py[-1])
    area = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ad = ImageDraw.Draw(area)
    ad.polygon([(x * u, y * u) for x, y in zip(fx, fy)] + [(xs1 * u, ybase * u), (xs0 * u, ybase * u)],
               fill=ACC + (150,))
    arr = np.asarray(area, np.float32)
    yy = np.arange(H, dtype=np.float32)[:, None, None]
    fade = np.clip(1.0 - (yy - ytop * u) / ((ybase - ytop) * u), 0.0, 1.0) ** 1.5
    arr[..., 3] *= fade[..., 0] * 0.55
    base = Image.alpha_composite(base.convert("RGBA"),
                                 Image.fromarray(arr.astype(np.uint8), "RGBA")).convert("RGB")
    d = ImageDraw.Draw(base)
    for gy in (ybase, (ybase + ytop) / 2.0):
        d.line([xs0 * u, gy * u, xs1 * u, gy * u], fill=(38, 46, 60), width=max(1, int(0.7 * u)))
    d.line([(x * u, y * u) for x, y in zip(fx, fy)], fill=ACC, width=int(1.9 * u), joint="curve")
    lx, ly = fx[-1], fy[-1]
    d.ellipse([(lx - 3.2) * u, (ly - 3.2) * u, (lx + 3.2) * u, (ly + 3.2) * u], fill=BG_)
    d.ellipse([(lx - 2.3) * u, (ly - 2.3) * u, (lx + 2.3) * u, (ly + 2.3) * u], fill=ACC)
    for i, lab in enumerate(("00", "06", "12", "18", "24")):
        x = xs0 + (xs1 - xs0) * i / 4.0
        tx(x, 384, lab, 7.4, 500, DIM, anchor="ma")

    # recent settlements
    tx(22, 418, "Recent settlements", 9.4, 600, MUT)
    rows = [("Partner A", "Service 1 \u00b7 09:12", "480,000", "Settled", GRN),
            ("Partner B", "Service 2 \u00b7 08:47", "320,000", "Settled", GRN),
            ("Partner C", "Service 1 \u00b7 08:05", "240,000", "Pending", AMB)]
    for i, (name, sub, amt, state, col) in enumerate(rows):
        y0 = 436 + i * 84
        rr(20, y0, 342, y0 + 74, 13, fill=PANEL, outline=STROKE, width=0.8)
        rr(33, y0 + 18, 71, y0 + 56, 10, fill=PANEL2, outline=STROKE, width=0.7)
        tx(52, y0 + 37, name[-1], 13, 700, MUT, anchor="mm")
        tx(84, y0 + 19, name, 10.4, 600, TXT)
        tx(84, y0 + 37, sub, 8.4, 500, MUT)
        tx(328, y0 + 19, "EGP", 8.2, 500, MUT, anchor="ra")
        tx(328 - d.textlength("EGP", font=F(500, 8.2)) / u - 4, y0 + 19, amt, 10.4, 600, TXT, anchor="ra")
        sw = d.textlength(state, font=F(500, 7.8)) / u
        rr(328 - sw - 14, y0 + 40, 328, y0 + 58, 9,
           fill=tuple(int(c * 0.22 + p * 0.78) for c, p in zip(col, PANEL)))
        tx(328 - 7, y0 + 49, state, 7.8, 600, col, anchor="rm")

    # bottom nav
    rr(20, 706, 342, 774, 16, fill=PANEL, outline=STROKE, width=0.8)
    hx, hy = 63, 732
    d.polygon([(hx - 8) * u, (hy + 1) * u, hx * u, (hy - 7) * u, (hx + 8) * u, (hy + 1) * u],
              outline=ACC, width=int(1.5 * u))
    d.rounded_rectangle([(hx - 5.6) * u, (hy + 0.5) * u, (hx + 5.6) * u, (hy + 9) * u],
                        radius=1.4 * u, outline=ACC, width=int(1.5 * u))
    for i, bh in enumerate((6, 11, 8)):
        bx = 137 + i * 6
        d.rounded_rectangle([bx * u, (hy + 6 - bh) * u, (bx + 3.2) * u, (hy + 6) * u],
                            radius=1.2 * u, fill=MUT)
    d.rounded_rectangle([209 * u, (hy - 7) * u, 221 * u, (hy + 7) * u], radius=2 * u,
                        outline=MUT, width=int(1.4 * u))
    d.line([213 * u, (hy - 2) * u, 217 * u, (hy - 2) * u], fill=MUT, width=int(1.2 * u))
    d.line([213 * u, (hy + 2) * u, 217 * u, (hy + 2) * u], fill=MUT, width=int(1.2 * u))
    for i in range(3):
        dx = 288 + i * 7
        d.ellipse([(dx - 1.7) * u, (hy - 1.7) * u, (dx + 1.7) * u, (hy + 1.7) * u], fill=MUT)

    return base.resize((w, h), Image.LANCZOS)

def shot_img():
    """The device screen: always the synthetic screen drawn above, never a file.
    Nothing from the real product can reach the promo through this path."""
    global _shot
    if _shot is not None:
        return _shot
    _shot = _synthetic_screen()
    return _shot

def shot_sprite(tw, th, rad):
    tw, th = max(4, int(round(tw))), max(4, int(round(th)))
    k = (tw, th, round(rad, 1))
    if k in _shotcache:
        return _shotcache[k]
    im = shot_img()
    iw, ih = im.size
    sc = max(tw / iw, th / ih)
    nw, nh = max(tw, int(iw * sc)), max(th, int(ih * sc))
    im2 = im.resize((nw, nh), Image.LANCZOS)
    x0 = (nw - tw) // 2; y0 = (nh - th) // 2
    im2 = im2.crop((x0, y0, x0 + tw, y0 + th))
    rgb = np.asarray(im2, np.float32) / 255.0
    a = rounded_mask(tw, th, rad)
    _shotcache[k] = (rgb, a)
    return rgb, a

# ---------------------------------------------------------------- phone body
PHONE_AR = 0.4615          # 9 : 19.5
PHONE_W0, PHONE_H0 = 384.0, 832.0
PHONE_BEZ = 11.0
PHONE_PAD = 30.0
_phonecache = None
_glowcache = None

def _glow(r=256):
    global _glowcache
    if _glowcache is not None:
        return _glowcache
    yy, xx = np.mgrid[-r:r, -r:r].astype(np.float32)
    d = np.hypot(xx, yy) / float(r)
    a = np.exp(-(d ** 2) * 3.2).astype(np.float32)
    rgb = np.empty(a.shape + (3,), np.float32)
    rgb[:] = ACCENT
    _glowcache = (rgb, a)
    return _glowcache

def _phone():
    """Canonical device sprite: graphite body, punch-hole, rim light, soft shadow.
    The screen shows the product image at contain fit (never cropped) over a
    blurred, dimmed ambient fill of the same image."""
    global _phonecache
    if _phonecache is not None:
        return _phonecache
    k = 2
    bw, bh = PHONE_W0, PHONE_H0
    bz = PHONE_BEZ
    sw, sh = int(bw - 2 * bz), int(bh - 2 * bz)
    im = shot_img()
    iw, ih = im.size
    # ambient fill (cover-cropped copy, blurred and dimmed) - nothing is hidden,
    # the full image is laid on top of it
    sc = max(sw / iw, sh / ih)
    amb = im.resize((max(sw, int(round(iw * sc))), max(sh, int(round(ih * sc)))), Image.LANCZOS)
    ax = (amb.size[0] - sw) // 2; ay = (amb.size[1] - sh) // 2
    amb = amb.crop((ax, ay, ax + sw, ay + sh)).filter(ImageFilter.GaussianBlur(18))
    a_arr = np.asarray(amb, np.float32) / 255.0 * 0.26 + np.array([0.020, 0.025, 0.036], np.float32)
    yy2, xx2 = np.mgrid[0:sh, 0:sw].astype(np.float32)
    rad = np.hypot((xx2 - sw / 2.0) / (sw / 2.0), (yy2 - sh / 2.0) / (sh / 2.0))
    a_arr *= (1.0 - 0.42 * np.clip(rad - 0.25, 0, 1.4) ** 1.6)[..., None]
    screen = Image.fromarray(np.clip(a_arr * 255, 0, 255).astype(np.uint8))
    # product image, whole, centred
    padv = 4.0
    fsc = min((sw - 2 * padv) / iw, (sh - 2 * padv) / ih)
    fw, fh = max(2, int(round(iw * fsc))), max(2, int(round(ih * fsc)))
    fg = im.resize((fw, fh), Image.LANCZOS)
    screen.paste(fg, ((sw - fw) // 2, (sh - fh) // 2))

    cw, ch = int(bw + 2 * PHONE_PAD), int(bh + 2 * PHONE_PAD + 12)
    canvas = Image.new("RGBA", (cw * k, ch * k), (0, 0, 0, 0))
    # shadow
    shm = Image.new("L", (cw * k, ch * k), 0)
    ImageDraw.Draw(shm).rounded_rectangle([PHONE_PAD * k, (PHONE_PAD + 10) * k,
                                           (PHONE_PAD + bw) * k, (PHONE_PAD + 10 + bh) * k],
                                          radius=58 * k, fill=255)
    shm = shm.filter(ImageFilter.GaussianBlur(13 * k))
    sl = Image.new("RGBA", (cw * k, ch * k), (0, 0, 0, 0))
    sl.putalpha(shm.point(lambda v: int(v * 0.50)))
    canvas = Image.alpha_composite(canvas, sl)
    # body
    body = Image.new("RGBA", (int(bw * k), int(bh * k)), (0, 0, 0, 0))
    bm = Image.new("L", body.size, 0)
    ImageDraw.Draw(bm).rounded_rectangle([0, 0, body.size[0] - 1, body.size[1] - 1], radius=58 * k, fill=255)
    yy = np.linspace(0, 1, body.size[1], dtype=np.float32)[:, None, None]
    gtop = np.array([0.062, 0.071, 0.090], np.float32)
    gbot = np.array([0.016, 0.020, 0.027], np.float32)
    grad = np.clip(np.repeat(gtop * (1 - yy) + gbot * yy, body.size[0], axis=1), 0, 1)
    body.paste(Image.fromarray((grad * 255).astype(np.uint8), "RGB").convert("RGBA"), (0, 0), bm)
    # screen
    sc2 = screen.resize((sw * k, sh * k), Image.LANCZOS)
    sm2 = Image.new("L", (sw * k, sh * k), 0)
    ImageDraw.Draw(sm2).rounded_rectangle([0, 0, sw * k - 1, sh * k - 1], radius=38 * k, fill=255)
    body.paste(sc2, (int(bz * k), int(bz * k)), sm2)
    d = ImageDraw.Draw(body)
    d.rounded_rectangle([bz * k - k, bz * k - k, (bw - bz) * k + k - 1, (bh - bz) * k + k - 1],
                        radius=38 * k, outline=(0, 0, 0, 150), width=k)
    d.rounded_rectangle([0, 0, body.size[0] - 1, body.size[1] - 1],
                        radius=58 * k, outline=(255, 255, 255, 58), width=max(1, int(1.5 * k)))
    # punch-hole camera
    d.ellipse([(bw / 2 - 5.5) * k, 19 * k, (bw / 2 + 5.5) * k, 30 * k], fill=(5, 7, 10, 255))
    d.ellipse([(bw / 2 - 5.5) * k, 19 * k, (bw / 2 + 5.5) * k, 30 * k], outline=(255, 255, 255, 30), width=max(1, k))
    # side button
    d.rounded_rectangle([(bw - 2.4) * k, 196 * k, (bw - 0.4) * k, 268 * k], radius=k, fill=(74, 82, 96, 255))
    canvas.alpha_composite(body, (int(PHONE_PAD * k), int(PHONE_PAD * k)))
    out = canvas.resize((cw, ch), Image.LANCZOS)
    o = np.asarray(out, np.float32) / 255.0
    _phonecache = (o[..., :3], o[..., 3])
    return _phonecache

# ---------------------------------------------------------------- dot to card
def draw_dot_to_card(dst, f):
    s = dot_to_card_size(f)
    prog = (s - 44) / 302.0
    q = smoothstep(prog / 0.55)
    r = min(s / 2 * (1 - q) + 0.185 * s * q, s / 2)
    half = s / 2
    x0 = int(max(0, 540 - half - 3)); x1 = int(min(W, 540 + half + 3))
    y0 = int(max(0, 540 - half - 3)); y1 = int(min(W, 540 + half + 3))
    ys = np.arange(y0, y1, dtype=np.float32)[:, None]
    xs = np.arange(x0, x1, dtype=np.float32)[None, :]
    dx = np.abs(xs - 540) - (half - r)
    dy = np.abs(ys - 540) - (half - r)
    sd = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0) - r
    mask = np.clip(0.5 - sd, 0, 1)
    k2 = smoothstep((prog - 0.40) / 0.40)
    base = ACCENT * (1 - k2) + CARD_TOP * k2
    a_art = smoothstep((prog - 0.65) / (0.874 - 0.65))
    reg = dst[y0:y1, x0:x1]
    if a_art > 0.01:
        art_rgb, art_a = small_sprite(f)
        full = np.empty((W, W, 3), np.float32)
        full[:] = base
        blit(full, art_rgb, art_a, 540, 540, a_art)
        rgb = full[y0:y1, x0:x1]
    else:
        rgb = base
    dst[y0:y1, x0:x1] = reg * (1 - mask[..., None]) + rgb * mask[..., None]

# ---------------------------------------------------------------- blue line
LINE_T = "Every number, one place."
LINE0, GATHER0 = 590, 648

def _fitted(text, weight, tracking, target=820.0):
    lo, hi = 8.0, 220.0
    for _ in range(24):
        mid = (lo + hi) / 2
        w = text_sprite(text, mid, weight, INK, tracking)[3]
        if w < target:
            lo = mid
        else:
            hi = mid
    return lo

LINE_SIZE = _fitted(LINE_T, 700, -0.5)

def draw_line(dst, f):
    tp = expo_out((f - LINE0) / 23.0)
    ts = power3_out((f - 600) / 36.0)
    sc = 1.22 + (1.0 - 1.22) * ts
    y = 655 + (531 - 655) * ts
    gain = 1.0
    if f >= GATHER0:
        g = cubic_inout((f - GATHER0) / 24.0)
        sc = sc * (1 - 0.97 * g)
        y = y + (540 - y) * g
        tp = 1.0
        gain = 1 + 1.3 * (math.sin(math.pi * g) ** 1.2)
    letters = list(LINE_T)
    adv = [font(700, LINE_SIZE).getlength(ch) / S for ch in letters]
    tr = -0.5
    total = sum(adv) + tr * (len(letters) - 1)
    x = 540 - total / 2.0
    glow = np.zeros((W, W), np.float32)
    draws = []
    for k, ch in enumerate(letters):
        p = cl((f - 600 - k * 1.2) / 16.0)
        if ch == " ":
            x += adv[k] + tr
            continue
        e = smoothstep(p)
        if e <= 0.01:
            x += adv[k] + tr
            continue
        sp = text_sprite(ch, LINE_SIZE, 700, _c(214, 228, 255), tr)
        cx = 540 + (x + adv[k] / 2.0 - 540) * sc
        cy = y + (1 - e) * 0.16 * LINE_SIZE
        rgb, aa = resize_spr(sp[0], sp[1], sc)
        draws.append((rgb, aa, cx, cy, tp * e))
        h, w = aa.shape
        gx0 = int(round(cx - w / 2)); gy0 = int(round(cy - h / 2))
        gx1 = min(W, gx0 + w); gy1 = min(W, gy0 + h)
        if gx1 > 0 and gy1 > 0 and gx0 < W and gy0 < W:
            glow[max(0, gy0):gy1, max(0, gx0):gx1] += aa[max(0, -gy0):gy1 - gy0, max(0, -gx0):gx1 - gx0] * tp * e
        x += adv[k] + tr
    gb = gaussian_filter(glow, 22.0)
    dst += ACCENT * (gb * 0.55 * gain)[..., None]
    for rgb, aa, cx, cy, al in draws:
        blit(dst, rgb, aa, cx, cy, al)

# ---------------------------------------------------------------- mosaic logo
MOS0, MOS1 = 672, 748
BLK = 9

def _mosaic_data():
    txt = "ChannelX"
    size = 195
    sp = text_sprite(txt, size, 800, INK, 2.0)
    a = sp[1]
    h, w = a.shape
    nb = W // BLK
    vis = np.zeros((nb, nb), bool)
    isx = np.zeros((nb, nb), bool)
    thr = np.zeros((nb, nb), np.float32)
    _f = font(800, size)
    _adv = [_f.getlength(c) for c in txt]
    xs = (3.0 + sum(_adv[:-1]) + 2.0 * S * (len(txt) - 1)) / float(S)
    rng = np.random.RandomState(11)
    y_off = int(540 - h / 2); x_off = int(540 - w / 2)
    for by in range(nb):
        for bx in range(nb):
            yy0 = by * BLK - y_off; xx0 = bx * BLK - x_off
            yy1 = yy0 + BLK; xx1 = xx0 + BLK
            if yy1 <= 0 or xx1 <= 0 or yy0 >= h or xx0 >= w:
                continue
            patch = a[max(0, yy0):min(h, yy1), max(0, xx0):min(w, xx1)]
            vis[by, bx] = patch.mean() > 0.35
            isx[by, bx] = vis[by, bx] and (xx0 + BLK * 0.5) >= xs
            thr[by, bx] = 0.65 * rng.uniform(0, 1) + 0.35 * (bx / float(nb - 1))
    return vis, thr, isx

MOSAIC = None
PAL = [ACCENT, CYAN, VIOLET, np.array([0, 170, 255], np.float32)]

def draw_mosaic(dst, f):
    global MOSAIC
    if MOSAIC is None:
        MOSAIC = _mosaic_data()
    vis, thr, isx = MOSAIC
    nb = vis.shape[0]
    u = cl((f - MOS0) / 76.0)
    val = cl(u * 2.3 - 0.1)
    on = vis.copy() if u >= 0.75 else (vis & (thr < val))
    mix = smoothstep((u - 0.4) / 0.5)
    rng = np.random.RandomState(5)
    pcol = PAL
    img = np.zeros((nb, nb, 3), np.float32)
    al = on.astype(np.float32)
    for by in range(nb):
        for bx in range(nb):
            if on[by, bx]:
                c = pcol[(by * 7 + bx * 3) % len(pcol)]
                tgt = BRANDRED if isx[by, bx] else LOGOCOL
                img[by, bx] = c * (1 - mix) + tgt * mix
    big = np.repeat(np.repeat(img, BLK, axis=0), BLK, axis=1)
    biga = np.repeat(np.repeat(al, BLK, axis=0), BLK, axis=1)
    full_rgb = np.zeros((W, W, 3), np.float32)
    full_a = np.zeros((W, W), np.float32)
    ox = (W - big.shape[1]) // 2; oy = (W - big.shape[0]) // 2
    full_rgb[oy:oy + big.shape[0], ox:ox + big.shape[1]] = big
    full_a[oy:oy + big.shape[0], ox:ox + big.shape[1]] = biga
    # one light sweep, clipped to the mark
    if 756 <= f <= 772:
        p = quad_inout((f - 756) / 16.0)
        ys = np.arange(W, dtype=np.float32)[:, None]
        xs = np.arange(W, dtype=np.float32)[None, :]
        ang = math.radians(25)
        d = xs * math.cos(ang) + ys * math.sin(ang)
        pos = -200 + (d.max() + 400) * p
        band = np.exp(-((d - pos) / 46.0) ** 2)
        full_rgb = full_rgb * (1 - 0.16 * band[..., None]) + band[..., None] * full_a[..., None] * 0.9
    # breathe
    br = 1 + 0.012 * math.sin(2 * math.pi * f / 60.0)
    if abs(br - 1) > 0.0005:
        arr = np.dstack([np.clip(full_rgb, 0, 1) * 255, np.clip(full_a, 0, 1) * 255]).astype(np.uint8)
        im = Image.fromarray(arr, "RGBA").resize((int(W * br), int(W * br)), Image.LANCZOS)
        c = (im.size[0] - W) // 2
        im = im.crop((c, c, c + W, c + W))
        o = np.asarray(im, np.float32) / 255.0
        full_rgb, full_a = o[..., :3], o[..., 3]
    dst[:] = dst * (1 - full_a[..., None]) + full_rgb * full_a[..., None]

def draw_ripple(dst, f):
    if f < 700 or f > 758:
        return
    p = quad_out((f - 700) / 56.0)
    ring = 30 + 820 * p
    ys, xs = np.mgrid[0:W, 0:W].astype(np.float32)
    d = np.hypot(xs - 540, ys - 540)
    band = np.exp(-(((d - ring) / 85.0) ** 2)) * (1 - p) * 0.55
    grid = (np.abs((xs - 27) % 54 - 27) < 1) & (np.abs((ys - 27) % 54 - 27) < 1)
    dst += ACCENT * (band * grid)[..., None] * 0.9

# ---------------------------------------------------------------- dispatch
def render(f):
    dst = bg_frame(f)
    if f < 78:
        draw_s1(dst, f)
    if RING["start"] <= f <= 176:
        draw_s2(dst, f)
    if f < 168:
        draw_lockup(dst, f)
    if 168 <= f <= 185:
        draw_words(dst, f)
    if 186 <= f <= 201:
        draw_merge(dst, f)
    if 202 <= f <= 211:
        draw_dot_to_card(dst, f)
    if 212 <= f <= 586:
        draw_card_scene(dst, f)
        if f <= 226:
            draw_particles(dst, f)
    if LINE0 <= f <= 672:
        draw_line(dst, f)
    if f >= 700:
        draw_ripple(dst, f)
    if f >= MOS0:
        draw_mosaic(dst, f)
    return (np.clip(dst, 0, 1) * 255).astype(np.uint8)

def main():
    mode = sys.argv[1]
    if mode == "stills":
        for a in sys.argv[2:]:
            f = int(a)
            d = os.path.join(HERE, "stills"); os.makedirs(d, exist_ok=True)
            Image.fromarray(render(f)).save(os.path.join(d, f"f{f:04d}.png"))
            print("still", f, flush=True)
    elif mode == "render":
        s, e = int(sys.argv[2]), int(sys.argv[3])
        for f in range(s, e):
            d = os.path.join(HERE, "frames"); os.makedirs(d, exist_ok=True)
            p = os.path.join(d, f"{f:04d}.png")
            if os.path.exists(p):
                continue
            Image.fromarray(render(f)).save(p)
            if f % 30 == 0:
                print("frame", f, flush=True)
        print("done", s, e, flush=True)

if __name__ == "__main__":
    main()
