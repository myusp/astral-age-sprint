"""The Ninth Pilgrim: an original hooded traveller for the Astral Age.

Design:
* a bell-shaped cowl of deep teal velvet that drapes over the chest;
* inside the cowl, a window onto a pocket nebula marked with a nine-pointed
  gold sigil -- the pilgrim's face is a small galaxy;
* a short shoulder mantle, a sash with a star clasp, and a robe that splits
  at the hem so the starfield shows through;
* a pilgrim's staff, taller than the figure, crowned by a chrome ring that
  holds a floating magenta crystal;
* a thin chrome halo ring with nine star points.

Everything is procedural: masks, noise folds, directional rim lights and
glow sprites.  The sprite is rendered at 2x and downsampled.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import noise
from .util import clamp01, hex_rgb, mix, rgba_to_pil, smoothstep, star4, to_pil

GOLD = "#ffca72"
MAGENTA = "#ff4fa8"
CYAN = "#63e9ff"
CHROME = "#dfeaee"
VOID = "#0a0518"


# --------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------

def _catmull(points, samples: int = 12, closed: bool = True):
    pts = [(float(x), float(y)) for x, y in points]
    if closed:
        pts = [pts[-1]] + pts + [pts[0], pts[1]]
    else:
        pts = [pts[0]] + pts + [pts[-1]]
    out = []
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        for j in range(samples):
            t = j / samples
            t2, t3 = t * t, t * t * t
            x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
            y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
            out.append((x, y))
    return out


def _mask_poly(size, pts, blur_radius: float = 0.0) -> Image.Image:
    im = Image.new("L", size, 0)
    ImageDraw.Draw(im).polygon(pts, fill=255)
    if blur_radius:
        im = im.filter(ImageFilter.GaussianBlur(blur_radius))
    return im


def _soft_ellipse(size, box, blur_radius: float = 0.0) -> Image.Image:
    im = Image.new("L", size, 0)
    ImageDraw.Draw(im).ellipse(box, fill=255)
    if blur_radius:
        im = im.filter(ImageFilter.GaussianBlur(blur_radius))
    return im


# --------------------------------------------------------------------------
# painting helpers
# --------------------------------------------------------------------------

def _cloth(W: int, H: int, rng: np.random.Generator, warm, cool) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    yn = yy / H
    top = hex_rgb("#2a6a6d")
    mid = hex_rgb("#081f2c")
    bot = hex_rgb("#01050c")
    base = mix(top, mid, smoothstep(0.05, 0.40, yn))
    base = mix(base, bot, smoothstep(0.40, 1.0, yn))

    n1 = noise.fbm_fast(W, H, 2.0, 4, rng, gain=0.55)
    n2 = noise.fbm_fast(W, H, 4.4, 3, rng, gain=0.5)
    folds = np.sin(xx / W * 20.0 + n1 * 10.0 + yn * 2.0) * 0.5 + 0.5
    folds = 0.70 + 0.46 * folds * (0.5 + 0.5 * n2)
    base = base * folds[..., None]

    wx, wy = warm
    d = np.sqrt(((xx - wx) / (W * 0.42)) ** 2 + ((yy - wy) / (H * 0.34)) ** 2)
    base = clamp01(base + hex_rgb(MAGENTA) * (clamp01(1.0 - d) ** 2.6 * 0.40)[..., None])

    cx, cy = cool
    d2 = np.sqrt(((xx - cx) / (W * 0.30)) ** 2 + ((yy - cy) / (H * 0.16)) ** 2)
    base = clamp01(base + hex_rgb("#7b5bff") * (clamp01(1.0 - d2) ** 3.0 * 0.25)[..., None])

    g = noise.fbm_fast(W, H, 26.0, 3, rng, gain=0.5)
    base = base * (0.94 + 0.11 * g[..., None])
    return clamp01(base)


def _dir_rim(mask: Image.Image, light, dist: float, soft: float,
             color, gain: float = 1.0) -> Image.Image:
    """RGBA layer of the silhouette edge facing `light`."""
    m = np.asarray(mask, np.float32) / 255.0
    dx = -light[0] * dist
    dy = -light[1] * dist
    shifted = Image.new("L", mask.size, 0)
    # PIL rounds; use affine for sub-pixel
    shifted = mask.transform(mask.size, Image.AFFINE, (1, 0, -dx, 0, 1, -dy), resample=Image.BILINEAR)
    s = np.asarray(shifted, np.float32) / 255.0
    e = clamp01((m - s) * 2.2)
    e = np.asarray(Image.fromarray((e * 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(soft)), np.float32) / 255.0
    rgb = hex_rgb(color) * (e * gain)[..., None]
    return rgba_to_pil(np.concatenate([clamp01(rgb), e[..., None]], axis=2))


def _fill_light(mask: Image.Image, light, color, gain: float, power: float = 2.0) -> Image.Image:
    W, H = mask.size
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = (xx / W - 0.5) * light[0] + (yy / H - 0.5) * light[1]
    g = clamp01(g * 2.2 + 0.5) ** power
    a = np.asarray(mask, np.float32) / 255.0
    rgb = hex_rgb(color) * (a * g * gain)[..., None]
    return rgba_to_pil(np.concatenate([clamp01(rgb), (a * g * gain)[..., None]], axis=2))


# --------------------------------------------------------------------------
# props
# --------------------------------------------------------------------------

def _sigil(size: int, color: str = GOLD, points: int = 9) -> Image.Image:
    s = max(8, int(size))
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c = s / 2
    r_out = s * 0.46
    r_in = s * 0.26
    pts = []
    for i in range(points * 2):
        ang = -np.pi / 2 + i * np.pi / points
        r = r_out if i % 2 == 0 else r_in
        pts.append((c + r * np.cos(ang), c + r * np.sin(ang)))
    d.polygon(pts, outline=color, width=max(1, s // 22))
    d.ellipse([c - r_out * 0.52, c - r_out * 0.52, c + r_out * 0.52, c + r_out * 0.52],
              outline=color, width=max(1, s // 28))
    d.ellipse([c - s * 0.055, c - s * 0.055, c + s * 0.055, c + s * 0.055], fill=color)
    return Image.alpha_composite(im.filter(ImageFilter.GaussianBlur(s * 0.06)), im)



def _void(size, rng) -> Image.Image:
    """A pocket nebula -- the pilgrim's face is a small galaxy."""
    w, h = max(8, int(size[0])), max(8, int(size[1]))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * 0.5, h * 0.48
    nx = (xx - cx) / (w * 0.5)
    ny = (yy - cy) / (h * 0.5)
    r = np.sqrt(nx * nx + ny * ny)
    ang = np.arctan2(ny, nx)
    n1 = noise.fbm(w, h, 3.2, 4, rng, gain=0.55)
    n2 = noise.fbm(w, h, 6.5, 3, rng, gain=0.5)
    swirl = 0.5 + 0.5 * np.sin(ang * 3.0 + n1 * 7.0 + r * 5.0)
    core = clamp01(1.0 - r) ** 1.25

    col = mix(hex_rgb("#100320"), hex_rgb("#3a0b5e"), smoothstep(0.2, 1.05, 1.0 - r)[..., None])
    col = clamp01(col + hex_rgb("#c02a9e") * (core * (0.35 + 0.65 * swirl) * 0.95)[..., None])
    col = clamp01(col + hex_rgb("#6b3bff") * (core * 0.55 * (0.4 + 0.6 * n2))[..., None])
    col = clamp01(col + hex_rgb("#ff8fd4") * (core ** 1.8 * (0.5 + 0.5 * n1) * 0.85)[..., None])
    col = clamp01(col + hex_rgb("#ffe7c4") * (core ** 4.0 * 1.1)[..., None])
    # dark dust lanes
    dust = smoothstep(0.48, 0.78, n2) * clamp01(1.0 - r)
    col = col * (1.0 - 0.55 * dust[..., None])
    col = clamp01(col)

    out = to_pil(col).convert("RGBA")
    out.putalpha(Image.fromarray((clamp01((1.0 - r) * 4.0) * 255).astype(np.uint8), "L"))
    for _ in range(34):
        sx = rng.uniform(0.06, 0.94) * w
        sy = rng.uniform(0.06, 0.94) * h
        if ((sx - cx) / (w * 0.5)) ** 2 + ((sy - cy) / (h * 0.5)) ** 2 > 0.9:
            continue
        ss = int(rng.choice([5, 7, 9, 11]))
        c = rng.choice(["#ffffff", "#ffe6c0", "#d7f6ff", "#ffd2ea"])
        out.alpha_composite(star4(ss, hex_rgb(c), sharp=float(rng.uniform(6, 12))),
                            (int(sx), int(sy)))
    return out


def _chrome_ring(size: int, width_frac: float = 0.018) -> Image.Image:
    s = max(12, int(size))
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    pad = s * 0.05
    box = [pad, pad, s - pad, s - pad]
    w = max(2, int(s * width_frac))
    d.arc(box, start=0, end=360, fill="#6d5f4a", width=w)
    d.arc(box, start=0, end=360, fill="#c9b795", width=max(1, int(w * 0.45)))
    d.arc(box, start=185, end=320, fill="#fff6e2", width=max(1, int(w * 0.55)))
    d.arc(box, start=20, end=110, fill="#ffb44f", width=max(1, int(w * 0.42)))
    d.arc(box, start=120, end=175, fill=CYAN, width=max(1, int(w * 0.38)))
    return Image.alpha_composite(im.filter(ImageFilter.GaussianBlur(s * 0.012)), im)


def _halo(size: int) -> Image.Image:
    s = max(24, int(size))
    out = _chrome_ring(s, width_frac=0.016)
    c = s / 2
    r = s * 0.455
    for i in range(9):
        ang = -np.pi / 2 + i * 2 * np.pi / 9
        x = c + r * np.cos(ang)
        y = c + r * np.sin(ang)
        ss = max(9, int(s * 0.075))
        spr = star4(ss, hex_rgb(GOLD if i % 3 else "#fff3d0"), sharp=9.0)
        out.alpha_composite(spr, (int(x - ss / 2), int(y - ss / 2)))
    bloom = out.filter(ImageFilter.GaussianBlur(s * 0.02))
    return Image.alpha_composite(bloom, out)


def _crystal(size: int) -> Image.Image:
    s = max(8, int(size))
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c = s / 2
    top = (c, s * 0.03)
    right = (c + s * 0.24, s * 0.40)
    bottom = (c, s * 0.97)
    left = (c - s * 0.24, s * 0.40)
    d.polygon([top, right, bottom, left], fill="#ff2f92", outline="#ffd6ec")
    d.polygon([top, right, (c, s * 0.55), left], fill="#ff74bd")
    d.polygon([top, (c, s * 0.28), left], fill="#ffb6dc")
    d.polygon([bottom, right, (c, s * 0.55)], fill="#c81e6f")
    d.line([(c, s * 0.03), (c, s * 0.97)], fill="#fff0f8", width=max(1, s // 22))
    return Image.alpha_composite(im.filter(ImageFilter.GaussianBlur(s * 0.10)), im)


def _staff(height: int, width: int) -> Image.Image:
    """A tall pilgrim's staff: dark shaft, gold bands, chrome ring, crystal."""
    w, h = max(10, int(width)), max(20, int(height))
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    cx = w * 0.5
    ring_r = w * 0.30
    ring_cy = w * 0.32
    shaft = max(3, int(w * 0.110))

    d.line([(cx, ring_cy), (cx, h)], fill="#020a12", width=shaft * 2)
    d.line([(cx, ring_cy), (cx, h)], fill="#173f4a", width=shaft)
    d.line([(cx - shaft * 0.45, ring_cy), (cx - shaft * 0.45, h)], fill="#8fd8d6", width=max(1, shaft // 3))
    for t in (0.20, 0.315, 0.43, 0.545, 0.66, 0.775, 0.89, 0.975):
        y = h * t
        d.line([(cx - w * 0.095, y), (cx + w * 0.095, y)], fill="#e3c98c", width=max(1, int(w * 0.026)))
        d.line([(cx - w * 0.075, y + w * 0.016), (cx + w * 0.075, y + w * 0.016)], fill="#7a5f30", width=max(1, int(w * 0.012)))

    box = [cx - ring_r, ring_cy - ring_r, cx + ring_r, ring_cy + ring_r]
    d.arc(box, start=0, end=360, fill="#5f4f39", width=max(2, int(w * 0.085)))
    d.arc(box, start=0, end=360, fill="#cbb894", width=max(1, int(w * 0.050)))
    d.arc(box, start=190, end=325, fill="#fff8e8", width=max(1, int(w * 0.030)))
    d.arc(box, start=25, end=140, fill=MAGENTA, width=max(1, int(w * 0.024)))

    cr = _crystal(int(w * 0.42))
    im.alpha_composite(cr, (int(cx - cr.width / 2), int(ring_cy - cr.height / 2)))
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gr = w * 0.26
    gd.ellipse([cx - gr, ring_cy - gr, cx + gr, ring_cy + gr], fill=(255, 60, 150, 150))
    im = Image.alpha_composite(glow.filter(ImageFilter.GaussianBlur(w * 0.10)), im)
    return im


# --------------------------------------------------------------------------
# the figure
# --------------------------------------------------------------------------


def _bell_edge(sign: int, W: int, H: int, sh_y: float, sh_half: float,
               waist_y: float, waist_half: float, hem_y: float, hem_half: float) -> list:
    pts = []
    span = hem_y - sh_y
    for i in range(33):
        t = i / 32
        y = sh_y + span * t
        if y < waist_y:
            u = (y - sh_y) / max(1.0, waist_y - sh_y)
            half = sh_half + (waist_half - sh_half) * smoothstep(0.0, 1.0, u)
        else:
            u = (y - waist_y) / max(1.0, hem_y - waist_y)
            half = waist_half + (hem_half - waist_half) * (u ** 1.45)
        half += W * 0.0035 * np.sin(t * 10.0 + (0.0 if sign > 0 else 1.9))
        pts.append((W * 0.40 + sign * half, y))
    return pts


def pilgrim(
    height: int,
    pose: str = "back",
    cloak_lift: float = 0.0,
    rng: np.random.Generator | None = None,
    halo: bool = True,
    light: tuple[float, float] = (0.78, -0.62),
    ss: int = 2,
) -> Image.Image:
    """Render the pilgrim. pose: back | front."""
    rng = rng or np.random.default_rng(4)
    h = int(height)
    w = int(h * 0.60)
    ss = max(1, int(ss))
    W, H = w * ss, h * ss

    cx = W * 0.400
    hood_peak = H * 0.030
    open_cy = H * 0.145
    sh_y = H * 0.252
    waist_y = H * 0.470
    hem_y = H * 0.968
    sh_half = W * 0.183
    waist_half = W * 0.113
    hem_half = W * (0.250 + 0.055 * float(np.clip(cloak_lift, 0, 1)))
    front = pose == "front"
    open_rx, open_ry = W * 0.043, H * 0.053
    staff_x = W * 0.868
    staff_w = int(W * 0.175)
    staff_h = int(H * 0.985)

    cloth = _cloth(W, H, rng, warm=(staff_x, H * 0.10), cool=(cx, H * 0.12))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))

    # ---- robe -------------------------------------------------------------
    right = _bell_edge(1, W, H, sh_y, sh_half, waist_y, waist_half, hem_y, hem_half)
    left = _bell_edge(-1, W, H, sh_y, sh_half, waist_y, waist_half, hem_y, hem_half)
    hem = [(cx + hem_half, hem_y),
           (cx + hem_half * 0.84, hem_y - H * 0.012),
           (cx + hem_half * 0.66, hem_y - H * 0.002),
           (cx + hem_half * 0.48, hem_y - H * 0.016),
           (cx + hem_half * 0.30, hem_y - H * 0.004),
           (cx + hem_half * 0.14, hem_y - H * 0.010),
           (cx + W * 0.028, hem_y - H * 0.004),
           (cx, hem_y - H * 0.072),
           (cx - W * 0.028, hem_y - H * 0.004),
           (cx - hem_half * 0.14, hem_y - H * 0.010),
           (cx - hem_half * 0.30, hem_y - H * 0.004),
           (cx - hem_half * 0.48, hem_y - H * 0.016),
           (cx - hem_half * 0.66, hem_y - H * 0.002),
           (cx - hem_half * 0.84, hem_y - H * 0.012),
           (cx - hem_half, hem_y)]
    robe_poly = right + hem + list(reversed(left))
    robe_mask = _mask_poly((W, H), robe_poly, blur_radius=0.5 * ss)
    robe = to_pil(cloth).convert("RGBA")
    robe.putalpha(robe_mask)
    robe = Image.alpha_composite(robe, _dir_rim(robe_mask, light, 2.8 * ss, 2.2 * ss, CYAN, 1.10))
    robe = Image.alpha_composite(robe, _dir_rim(robe_mask, light, 7.0 * ss, 6.0 * ss, "#2b90a8", 0.30))
    robe = Image.alpha_composite(robe, _dir_rim(robe_mask, (-1, 0.15), 2.0 * ss, 2.0 * ss, MAGENTA, 0.55))
    layer = Image.alpha_composite(layer, robe)

    # split shows the void: a dark wedge with a faint glow at its apex
    split = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(split).polygon(
        [(cx - W * 0.030, hem_y - H * 0.078), (cx + W * 0.030, hem_y - H * 0.078),
         (cx + W * 0.008, hem_y + H * 0.01), (cx - W * 0.008, hem_y + H * 0.01)],
        fill=(2, 1, 8, 235))
    layer = Image.alpha_composite(layer, split.filter(ImageFilter.GaussianBlur(2.0 * ss)))

    # ---- sleeves ----------------------------------------------------------
    sleeves = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sleeves)
    r_sh = (cx + W * 0.150, sh_y + H * 0.004)
    r_el = (cx + W * 0.196, H * 0.335)
    r_wr = (staff_x - W * 0.016, H * 0.437)
    l_sh = (cx - W * 0.150, sh_y + H * 0.004)
    l_el = (cx - W * 0.188, H * 0.355)
    l_wr = (cx - W * 0.176, H * 0.472)
    sd.line([r_sh, r_el], fill="#020c15", width=int(W * 0.072))
    sd.line([r_el, r_wr], fill="#020a12", width=int(W * 0.062))
    sd.line([l_sh, l_el], fill="#020c15", width=int(W * 0.076))
    sd.line([l_el, l_wr], fill="#01080f", width=int(W * 0.066))
    for pt, wd in ((r_el, 0.070), (l_el, 0.074)):
        sd.ellipse([pt[0] - W * wd / 2, pt[1] - W * wd / 2,
                    pt[0] + W * wd / 2, pt[1] + W * wd / 2], fill="#020a13")
    # cloth highlight down the outer edge
    sd.line([r_sh, r_el, r_wr], fill="#1c4f56", width=max(1, int(W * 0.009)), joint="curve")
    sd.line([l_sh, l_el, l_wr], fill="#173f47", width=max(1, int(W * 0.008)), joint="curve")
    sleeves = sleeves.filter(ImageFilter.GaussianBlur(0.4 * ss))
    sm = sleeves.getchannel("A")
    sleeves = Image.alpha_composite(sleeves, _dir_rim(sm, light, 1.8 * ss, 1.5 * ss, "#b9f8f0", 1.0))
    layer = Image.alpha_composite(layer, sleeves)

    # hands: small dark claws of shadow
    hd = ImageDraw.Draw(layer)
    for hx, hy in ((staff_x, H * 0.437), (cx - W * 0.146, H * 0.478)):
        hd.ellipse([hx - W * 0.022, hy - H * 0.014, hx + W * 0.022, hy + H * 0.014],
                   fill="#04141a", outline="#2c6b70", width=max(1, int(0.7 * ss)))

    # ---- hood -------------------------------------------------------------
    hood_half = W * 0.096
    hood_pts = [(cx, hood_peak),
                (cx + W * 0.014, hood_peak + H * 0.026),
                (cx + W * 0.045, hood_peak + H * 0.060),
                (cx + W * 0.078, H * 0.108),
                (cx + hood_half, H * 0.155),
                (cx + hood_half * 0.99, H * 0.205),
                (cx + W * 0.098, H * 0.242),
                (cx + W * 0.128, H * 0.270),
                (cx + W * 0.118, H * 0.292),
                (cx + W * 0.070, H * 0.312),
                (cx, H * 0.318),
                (cx - W * 0.070, H * 0.312),
                (cx - W * 0.118, H * 0.292),
                (cx - W * 0.128, H * 0.270),
                (cx - W * 0.098, H * 0.242),
                (cx - hood_half * 0.99, H * 0.205),
                (cx - hood_half, H * 0.155),
                (cx - W * 0.074, H * 0.108),
                (cx - W * 0.045, hood_peak + H * 0.060),
                (cx - W * 0.014, hood_peak + H * 0.026)]
    hood_smooth = _catmull(hood_pts, samples=10)
    hood_mask = _mask_poly((W, H), hood_smooth, blur_radius=0.5 * ss)

    tt = (yy / H)
    top_c = hex_rgb("#174c52")
    mid_c = hex_rgb("#06131f")
    bot_c = hex_rgb("#020910")
    hood_col = mix(top_c[None, None, :], mid_c[None, None, :], smoothstep(0.02, 0.18, tt)[..., None])
    hood_col = mix(hood_col, bot_c[None, None, :], smoothstep(0.18, 0.34, tt)[..., None])
    ang = np.arctan2(yy - open_cy, xx - cx)
    fn = noise.fbm_fast(W, H, 7.0, 3, rng)
    folds = 0.70 + 0.55 * (0.5 + 0.5 * np.sin(ang * 7.0 + fn * 5.0))
    near_face = smoothstep(H * 0.075, H * 0.02, np.abs(yy - open_cy) + np.abs(xx - cx) * 0.5)
    hood_col = clamp01(hood_col * (folds * 0.55 + 0.45)[..., None])
    # deep shadow where the cowl rolls in around the face
    if front:
        e = ((xx - cx) / (open_rx * 1.30)) ** 2 + ((yy - open_cy) / (open_ry * 1.24)) ** 2
        cav = clamp01(1.0 - e) ** 0.7
        hood_col = clamp01(hood_col * (1.0 - 0.88 * cav[..., None]))
        rr = np.sqrt(e)
        rimr = np.exp(-(((rr - 1.0) / 0.055) ** 2)) * smoothstep(1.0, 1.06, rr)
        hood_col = clamp01(hood_col + hex_rgb("#9ff4ee") * (rimr * 0.55)[..., None])
    hood = to_pil(hood_col).convert("RGBA")
    hood.putalpha(hood_mask)
    hood = Image.alpha_composite(hood, _fill_light(hood_mask, (-0.85, -0.25), "#2fbfd0", 0.38, power=2.2))
    hood = Image.alpha_composite(hood, _dir_rim(hood_mask, light, 2.2 * ss, 1.6 * ss, "#c8fff8", 2.0))
    hood = Image.alpha_composite(hood, _dir_rim(hood_mask, light, 6.0 * ss, 4.5 * ss, "#2fbfd0", 0.42))
    hood = Image.alpha_composite(hood, _dir_rim(hood_mask, (-1, 0.30), 1.8 * ss, 1.8 * ss, MAGENTA, 0.55))
    layer = Image.alpha_composite(layer, hood)

    # shadow the hood casts on the chest
    cast = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(cast).ellipse([cx - W * 0.110, H * 0.262, cx + W * 0.110, H * 0.340],
                                 fill=(1, 3, 9, 180))
    layer = Image.alpha_composite(layer, cast.filter(ImageFilter.GaussianBlur(8 * ss)))

    # ---- face -------------------------------------------------------------
    if front:
        vw, vh = int(open_rx * 2.12), int(open_ry * 2.12)
        void = _void((max(16, vw), max(16, vh)), rng)
        emask = Image.new("L", void.size, 0)
        ImageDraw.Draw(emask).ellipse([0, 0, void.width - 1, void.height - 1], fill=255)
        emask = emask.filter(ImageFilter.GaussianBlur(1.0 * ss))
        void.putalpha(Image.composite(void.getchannel("A"), Image.new("L", void.size, 0), emask))
        layer.alpha_composite(void, (int(cx - vw / 2), int(open_cy - vh / 2)))

        sg = _sigil(int(open_rx * 1.55))
        layer.alpha_composite(sg, (int(cx - sg.width / 2), int(open_cy - sg.height / 2)))

        # thin gold setting around the opening
        rim_im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        rd = ImageDraw.Draw(rim_im)
        rd.ellipse([cx - open_rx * 1.06, open_cy - open_ry * 1.06,
                    cx + open_rx * 1.06, open_cy + open_ry * 1.06],
                   outline="#6d4a16", width=max(2, int(2.2 * ss)))
        rd.arc([cx - open_rx * 1.06, open_cy - open_ry * 1.06,
                cx + open_rx * 1.06, open_cy + open_ry * 1.06],
               start=185, end=350, fill="#ffd88f", width=max(1, int(1.7 * ss)))
        # a small gold tear under the left eye
        rd.line([(cx - open_rx * 0.44, open_cy + open_ry * 0.55),
                 (cx - open_rx * 0.40, open_cy + open_ry * 0.92)], fill=GOLD, width=max(1, int(1.2 * ss)))
        # nine studs around the setting
        for i in range(9):
            aa = -np.pi / 2 + i * 2 * np.pi / 9
            px_ = cx + open_rx * 1.28 * np.cos(aa)
            py_ = open_cy + open_ry * 1.22 * np.sin(aa)
            r_ = max(1.0, open_rx * 0.10)
            rd.ellipse([px_ - r_, py_ - r_, px_ + r_, py_ + r_], fill=GOLD)
        # a gold brow band under the peak
        rd.arc([cx - hood_half * 0.72, hood_peak + H * 0.012,
                cx + hood_half * 0.72, hood_peak + H * 0.098],
               start=200, end=340, fill="#c9974a", width=max(1, int(1.3 * ss)))
        layer = Image.alpha_composite(layer, rim_im.filter(ImageFilter.GaussianBlur(0.4 * ss)))
    else:
        # back of the cowl: a seam and a small embroidered sigil
        back = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        bd = ImageDraw.Draw(back)
        bd.line([(cx, hood_peak + H * 0.02), (cx, H * 0.290)], fill="#01121c", width=max(2, int(1.6 * ss)))
        sg = _sigil(int(W * 0.085))
        back.alpha_composite(sg, (int(cx - sg.width / 2), int(H * 0.135 - sg.height / 2)))
        for side in (-1, 1):
            pts_b = [(cx + side * W * (0.030 + 0.012 * i), H * (0.055 + 0.026 * i))
                     for i in range(5)]
            for a, b in zip(pts_b, pts_b[1:]):
                bd.line([a, b], fill="#e4b866cc", width=max(1, int(0.9 * ss)))
            for x_, y_ in pts_b:
                r_ = max(1.0, 1.8 * ss)
                bd.ellipse([x_ - r_, y_ - r_, x_ + r_, y_ + r_], fill="#ffe2a4")
        layer = Image.alpha_composite(layer, back)

    # ---- halo -------------------------------------------------------------
    if halo:
        hs = int(H * 0.205)
        ring = _halo(hs)
        hl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        hl.alpha_composite(ring, (int(cx - hs / 2), int(open_cy - hs / 2)))
        layer = Image.alpha_composite(layer, hl)

    # ---- embroidery -------------------------------------------------------
    trim = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    td = ImageDraw.Draw(trim)
    # sash
    sash_y = H * 0.468
    td.polygon([(cx - W * 0.094, sash_y - H * 0.009), (cx + W * 0.094, sash_y - H * 0.009),
                (cx + W * 0.090, sash_y + H * 0.010), (cx - W * 0.090, sash_y + H * 0.010)],
               fill=(4, 8, 16, 255))
    td.line([(cx - W * 0.094, sash_y - H * 0.009), (cx + W * 0.094, sash_y - H * 0.009)],
            fill=GOLD, width=max(1, int(0.9 * ss)))
    clasp = _sigil(int(W * 0.052))
    trim.alpha_composite(clasp, (int(cx - clasp.width / 2), int(sash_y - clasp.height / 2)))
    # hem trim
    for sign in (-1, 1):
        pts = [(cx + sign * hem_half, hem_y),
               (cx + sign * hem_half * 0.84, hem_y - H * 0.012),
               (cx + sign * hem_half * 0.66, hem_y - H * 0.002),
               (cx + sign * hem_half * 0.48, hem_y - H * 0.016),
               (cx + sign * hem_half * 0.30, hem_y - H * 0.004),
               (cx + sign * hem_half * 0.14, hem_y - H * 0.010),
               (cx + sign * W * 0.028, hem_y - H * 0.004)]
        td.line(pts, fill=GOLD + "cc", width=max(1, int(1.1 * ss)), joint="curve")
    # constellations scattered on the robe
    for box, n in (((cx - W * 0.070, H * 0.56, cx + W * 0.080, H * 0.90), 8),
                   ((cx - W * 0.155, H * 0.50, cx - W * 0.035, H * 0.70), 5)):
        pts2 = [(rng.uniform(box[0], box[2]), rng.uniform(box[1], box[3])) for _ in range(n)]
        pts2.sort(key=lambda p: p[1])
        for a, b in zip(pts2, pts2[1:]):
            if rng.random() < 0.65:
                td.line([a, b], fill=GOLD + "66", width=max(1, int(0.7 * ss)))
        for x, y in pts2:
            r = rng.uniform(1.1, 2.3) * ss
            td.ellipse([x - r, y - r, x + r, y + r], fill=GOLD + "ee")
    trim = trim.filter(ImageFilter.GaussianBlur(0.5 * ss))
    layer = Image.alpha_composite(layer, trim.filter(ImageFilter.GaussianBlur(3.0 * ss)))
    layer = Image.alpha_composite(layer, trim)

    # ---- staff ------------------------------------------------------------
    staff = _staff(staff_h, staff_w)
    sx0 = int(staff_x - staff_w / 2)
    # glow behind the crystal
    gy = H * 0.012 + staff_w * 0.32
    layer = world_glow(layer, staff_x, gy, W * 0.075, "#ff4fa8", 0.55)
    layer.alpha_composite(staff, (sx0, 0))

    out = layer.resize((w, h), Image.LANCZOS)
    return out


def world_glow(im: Image.Image, x: float, y: float, r: float, color: str, strength: float) -> Image.Image:
    g = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(g)
    d.ellipse([x - r, y - r, x + r, y + r], fill=tuple(int(c * 255) for c in hex_rgb(color)) + (int(180 * strength),))
    g = g.filter(ImageFilter.GaussianBlur(r * 0.55))
    return Image.alpha_composite(im, g)


_PORTRAIT_CACHE: dict = {}


def portrait(width: int, rng: np.random.Generator | None = None,
             box: tuple[float, float, float, float] = (0.272, 0.528, 0.006, 0.312)) -> Image.Image:
    """A bust crop of the front pilgrim for the mask shot."""
    out_w, out_h = int(width), int(width * 16 / 9)
    fh = 3400 if out_w >= 480 else 2200
    full = _PORTRAIT_CACHE.get(fh)
    if full is None:
        full = pilgrim(fh, pose="front", rng=np.random.default_rng(7), ss=1)
        _PORTRAIT_CACHE[fh] = full
    fw, fhh = full.size
    x0, x1, y0, y1 = box
    crop = full.crop((int(fw * x0), int(fhh * y0), int(fw * x1), int(fhh * y1)))
    cw, ch = crop.size
    sc = max(out_w / cw, out_h / ch)
    crop = crop.resize((int(cw * sc), int(ch * sc)), Image.LANCZOS)
    left = (crop.width - out_w) // 2
    top = (crop.height - out_h) // 2
    return crop.crop((left, top, left + out_w, top + out_h))
