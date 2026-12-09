"""The eight shots of ASTRAL AGE.

Each scene builds a finished vertical plate.  The film renderer treats the
plate as a camera-ready background: it can push in, drift, and composite
animated glows on top, but the composition is designed here as a poster.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import noise, world
from .figure import pilgrim, portrait
from .sky import SkyCfg, make_sky
from .util import add_light, clamp01, hex_rgb, mix, rgba_to_pil, smoothstep, star4, to_pil

FIG_CACHE: dict = {}


# --------------------------------------------------------------------------
# common helpers
# --------------------------------------------------------------------------

def _bg(w: int, h: int, palette: str = "violet", band: float = 58.0, seed: int = 3,
        brightness: float = 0.95, planets=None, moons=None, horizon=None,
        stars: float = 1.0) -> Image.Image:
    cfg = SkyCfg(
        palette=palette, band_angle=band, stars=int(5200 * stars * w / 720),
        bright_stars=int(95 * stars * w / 720), seed=seed, brightness=brightness,
        planets=planets or [], moons=moons or [], horizon=horizon,
    )
    return make_sky(w, h, cfg).convert("RGBA")


def fig(height: int, pose: str = "back", lift: float = 0.0, seed: int = 4,
        halo: bool = True) -> Image.Image:
    h = int(height)
    key = (h, pose, round(float(lift), 2), seed, halo)
    if key not in FIG_CACHE:
        FIG_CACHE[key] = pilgrim(h, pose=pose, cloak_lift=lift, halo=halo,
                                  rng=np.random.default_rng(seed))
    return FIG_CACHE[key]


def place(base: Image.Image, sprite: Image.Image, cx: float, cy: float) -> Image.Image:
    """Composite a sprite centred on (cx, cy)."""
    base.alpha_composite(sprite, (int(cx - sprite.width / 2), int(cy - sprite.height / 2)))
    return base


def put(base: Image.Image, sprite: Image.Image, x: float, y: float) -> Image.Image:
    base.alpha_composite(sprite, (int(x), int(y)))
    return base


def light_pool(img: Image.Image, cx: float, cy: float, rx: float, ry: float,
               color: str, strength: float = 0.5) -> Image.Image:
    w, h = img.size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))
    a = np.asarray(img.convert("RGB"), np.float32) / 255.0
    a = clamp01(a + hex_rgb(color) * (g * strength)[..., None])
    img.paste(to_pil(a).convert("RGBA"), (0, 0))
    return img


def gold_flare(img: Image.Image, x: float, y: float, size: float) -> Image.Image:
    return world.add_glow(img, x, y, size, "#ffd9a0", 0.9, 2.0)


def moon_sprite(r: float, color: str, phase: float = 0.5, seed: int = 1) -> Image.Image:
    s = max(8, int(2 * r))
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    c = (s - 1) / 2
    nx = (xx - c) / (s / 2 - 1)
    ny = (yy - c) / (s / 2 - 1)
    r2 = nx * nx + ny * ny
    inside = r2 <= 1.0
    nz = np.sqrt(np.maximum(1.0 - r2, 0.0))
    lx, ly, lz = -0.55, -0.40, 0.73
    lam = clamp01(nx * lx + ny * ly + nz * lz)
    lam = smoothstep(0.02, 0.85, lam) ** 0.85
    craters = 1.0 - 0.16 * (noise.fbm(s, s, 8.0, 3, rng, gain=0.5))
    disc = hex_rgb(color)[None, None, :] * (0.03 + 1.15 * lam[..., None]) * craters[..., None]
    disc = add_light(disc, hex_rgb(color) * (np.exp(-((np.sqrt(np.maximum(r2, 1e-6)) - 1.0) / 0.08) ** 2) * 0.25)[..., None])
    arr = np.zeros((s, s, 4), dtype=np.float32)
    arr[..., :3] = clamp01(disc)
    arr[..., 3] = inside * clamp01((1.0 - r2) * 20.0)
    im = rgba_to_pil(arr)
    glow = im.filter(ImageFilter.GaussianBlur(max(1, s * 0.05)))
    return Image.alpha_composite(glow, im)


def sea(img: Image.Image, y0: float, tint: str = "#04030e", glow: str = "#1b0c30",
        strength: float = 0.70, seed: int = 5, path_x: float | None = None) -> Image.Image:
    """Mirror the band above y0 into a dark, rippling sea with a light path."""
    w, h = img.size
    y0 = int(y0)
    rh = h - y0
    src = img.crop((0, max(0, y0 - rh), w, y0)).transpose(Image.FLIP_TOP_BOTTOM)
    src = src.resize((w, rh), Image.LANCZOS)
    # horizontal smear: water stretches reflections sideways
    src = src.resize((max(8, w // 3), rh), Image.BILINEAR).resize((w, rh), Image.BICUBIC)
    src = src.filter(ImageFilter.GaussianBlur(w * 0.003))
    a = np.asarray(src.convert("RGB"), np.float32) / 255.0

    ys = np.arange(rh, dtype=np.float32)
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 6.28, 5)
    off = (np.sin(ys * 0.012 + ph[0]) * 6.0
           + np.sin(ys * 0.031 + ph[1]) * 2.5
           + np.sin(ys * 0.005 + ph[2]) * 9.0)
    for i in range(rh):
        a[i] = np.roll(a[i], int(off[i]), axis=0)

    depth = (ys / max(1.0, rh))[:, None, None]
    base = mix(hex_rgb(tint)[None, None, :], hex_rgb(glow)[None, None, :],
               np.exp(-depth * 3.2))
    refl = 0.20 + 0.50 * np.exp(-depth * 2.2)
    out = mix(base, a, clamp01(refl * strength))

    # ripple crests break up the mirror
    n = noise.fbm_fast(w, rh, 3.5, 3, rng, gain=0.55)
    ripple = (0.5 + 0.5 * np.sin(ys[:, None] * 0.30 + n * 12.0 + ph[3])) ** 8
    crest = ripple * np.exp(-depth * 1.5)[..., 0]
    out = clamp01(out + (a * 0.55 + 0.05) * (crest * 0.55)[..., None])
    out = out * (1.0 - 0.30 * depth)

    # glitter path under the main light
    if path_x is not None:
        px = int(clamp01(path_x / w) * w)
        for i in range(int(rh * 0.9)):
            yy = int(rh * (i / max(1, rh * 0.9)) ** 1.5)
            spread = w * (0.015 + 0.09 * yy / rh)
            x = int(px + rng.normal(0, spread))
            if 0 <= x < w:
                r = max(1.0, w * 0.004 * (0.4 + yy / rh))
                out[yy, max(0, x - int(r)):min(w, x + int(r) + 1)] = clamp01(
                    out[yy, max(0, x - int(r)):min(w, x + int(r) + 1)] + 0.25)

    res = img.copy()
    res.paste(to_pil(clamp01(out)).convert("RGB"), (0, y0))
    d = ImageDraw.Draw(res)
    d.line([(0, y0), (w, y0)], fill=(150, 235, 255, 90), width=max(1, w // 1000))
    haze = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(haze).rectangle([0, y0, w, y0 + h * 0.018], fill=(90, 40, 120, 90))
    res.alpha_composite(haze.filter(ImageFilter.GaussianBlur(h * 0.012)), (0, 0))
    return res


# --------------------------------------------------------------------------
# 1. the summoning
# --------------------------------------------------------------------------

def scene_summoning(w: int, h: int) -> Image.Image:
    img = _bg(w, h, "violet", 60, seed=21, brightness=1.0,
              planets=[dict(cx=w * 0.14, cy=h * 0.17, radius=w * 0.12, seed=5,
                            light=(-0.5, -0.5, 0.7), ring_color="#ffca72", rings=True,
                            band_color="#8a3fbd", base_color="#2a1046")])

    ss = int(w * 0.90)
    sig = world.sigil(ss, color="#ffd88f", core="#ff4fa8", seed=6)
    sx, sy = int(w * 0.61), int(h * 0.295)
    img = world.add_glow(img, sx, sy, ss * 1.15, "#ff3fa4", 0.55, 3.0)
    img = world.add_glow(img, sx, sy, ss * 0.60, "#ffd9a0", 0.35, 2.0)
    img.alpha_composite(sig, (sx - ss // 2, sy - ss // 2))
    img.alpha_composite(world.god_rays(w, h, sx, sy, w * 1.0, seed=7,
                                       color="#ffd9b0", count=34, strength=0.42), (0, 0))

    far = world.mountain_layer(w, h, 0.745, 0.048, seed=31,
                               color_top="#2c1150", color_bottom="#0d0420",
                               rim="#7be9ff", rim_strength=0.18, roughness=0.5)
    img.alpha_composite(far, (0, 0))
    img.alpha_composite(world.horizon_glow(w, h, h * 0.748, "#8f6bff", 0.30), (0, 0))
    near = world.mountain_layer(w, h, 0.858, 0.045, seed=44,
                                color_top="#120724", color_bottom="#020107",
                                rim="#ff5fb4", rim_strength=0.16, roughness=0.62)
    img.alpha_composite(near, (0, 0))

    fh = int(h * 0.470)
    sprite = fig(fh, "back", lift=0.85, seed=9)
    sprite = world.tint_sprite(sprite, "#ffb36a", sprite.width * 0.82, fh * 0.30, fh * 0.44, 0.60)
    sprite = world.tint_sprite(sprite, "#63e9ff", sprite.width * 0.10, fh * 0.45, fh * 0.38, 0.20)
    sprite = world.halo_behind(sprite, "#ff6aa8", dx=-int(w * 0.004), dy=-int(h * 0.002),
                               blur=max(3, int(w * 0.011)), strength=0.55)
    fcx, feet = w * 0.265, h * 0.892
    sh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(sh).ellipse([fcx - sprite.width * 0.30, feet - h * 0.014,
                                fcx + sprite.width * 0.30, feet + h * 0.012],
                               fill=(0, 0, 0, 200))
    img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(w * 0.012)), (0, 0))
    place(img, sprite, fcx, feet - sprite.height / 2)

    # staff crystal and its kicker on the cowl
    img = world.add_glow(img, fcx + sprite.width * 0.39, feet - fh * 0.955, w * 0.11, "#ff9ad2", 0.75, 2.2)

    rng = np.random.default_rng(12)
    dust = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dd = ImageDraw.Draw(dust)
    for i in range(90):
        x = rng.uniform(0, w)
        y = rng.uniform(h * 0.50, h)
        r = rng.uniform(0.6, 2.3) * w / 720
        a = int(rng.uniform(30, 150))
        dd.ellipse([x - r, y - r, x + r, y + r],
                   fill=(255, int(rng.uniform(120, 220)), int(rng.uniform(160, 240)), a))
    img.alpha_composite(dust.filter(ImageFilter.GaussianBlur(0.8)), (0, 0))

    return world.grade(img.convert("RGB"), exposure=1.02, contrast_amt=1.07,
                       saturation_amt=1.16, vignette=0.30, grain=0.012, seed=1)


# --------------------------------------------------------------------------
# 2. the chrome oracle
# --------------------------------------------------------------------------

def scene_oracle(w: int, h: int) -> Image.Image:
    img = _bg(w, h, "cyan", 70, seed=31, brightness=0.95,
              planets=[dict(cx=w * 0.84, cy=h * 0.15, radius=w * 0.085, seed=8,
                            light=(-0.6, -0.3, 0.7), ring_color="#ffca72", rings=True,
                            band_color="#1f6f8f", base_color="#0a1a30")])

    # polished black floor
    floor = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fd = ImageDraw.Draw(floor)
    fd.rectangle([0, h * 0.792, w, h], fill=(2, 3, 10, 255))
    img.alpha_composite(floor.filter(ImageFilter.GaussianBlur(1.5)), (0, 0))

    # stepped dais
    dais = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dd = ImageDraw.Draw(dais)
    levels = ((0.400, 0.070, 0.842, (10, 9, 22)), (0.365, 0.062, 0.818, (14, 13, 30)),
              (0.330, 0.054, 0.796, (18, 17, 38)))
    for rx, ry, cyf, col in levels:
        y = h * cyf
        dd.ellipse([w * 0.5 - w * rx, y - h * ry, w * 0.5 + w * rx, y + h * ry],
                   fill=col + (255,), outline=(70, 180, 200, 160), width=max(1, int(w * 0.0022)))
    # glowing runes on the top step
    for i in range(16):
        ang = i * 2 * math.pi / 16
        x = w * 0.5 + w * 0.315 * math.cos(ang)
        y = h * 0.796 + h * 0.050 * math.sin(ang)
        dd.line([(x - w * 0.006, y), (x + w * 0.006, y)],
                fill=(120, 240, 255, 170), width=max(1, int(w * 0.0026)))
    img.alpha_composite(dais.filter(ImageFilter.GaussianBlur(0.8)), (0, 0))
    img = light_pool(img, w * 0.5, h * 0.835, w * 0.52, h * 0.075, "#2a8faa", 0.40)

    # the oracle: a floating amethyst octahedron in a gold orbit
    oct_s = int(w * 0.56)
    octa = world.gem_octahedron(oct_s, yaw=0.55, pitch=0.40)
    ocx, ocy = w * 0.50, h * 0.405
    img = world.add_glow(img, ocx, ocy, oct_s * 1.05, "#ff3fa4", 0.42, 3.2)
    img = world.add_glow(img, ocx, ocy, oct_s * 0.55, "#8a5cff", 0.40, 2.4)
    place(img, octa, ocx, ocy)
    img = world.add_glow(img, ocx, ocy, w * 0.075, "#ffe6c0", 0.55, 2.2)

    # orbit ring
    orbit = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(orbit)
    orx, ory = w * 0.395, w * 0.115
    for k in range(3):
        od.arc([ocx - orx, ocy - ory, ocx + orx, ocy + ory],
               start=0, end=360, fill=(255, 217, 160, 120 - k * 24),
               width=max(1, int(w * (0.0030 - k * 0.0006))))
    for i in range(9):
        ang = i * 2 * math.pi / 9 + 0.2
        x = ocx + orx * math.cos(ang)
        y = ocy + ory * math.sin(ang)
        r = max(1.2, w * 0.0045)
        od.ellipse([x - r, y - r, x + r, y + r], fill=(255, 230, 176, 230))
    orbit = orbit.filter(ImageFilter.GaussianBlur(w * 0.0015))
    img.alpha_composite(orbit, (0, 0))
    img.alpha_composite(world.god_rays(w, h, ocx, ocy, w * 0.9, seed=17,
                                       color="#9ff6ff", count=22, strength=0.20), (0, 0))

    # a few large shards, not confetti
    rng = np.random.default_rng(19)
    for i in range(5):
        ang = rng.uniform(0, 2 * math.pi)
        rad = rng.uniform(0.34, 0.52) * w
        x = ocx + math.cos(ang) * rad
        y = ocy + math.sin(ang) * rad * 0.55
        s = int(rng.uniform(0.045, 0.070) * w)
        shard = world.gem_octahedron(s, yaw=ang, pitch=0.9, seed=200 + i)
        img = world.add_glow(img, x, y, s * 1.7, "#ff8fc8", 0.22, 2.2)
        place(img, shard, x, y)

    # the pilgrim, small, looking up
    fh = int(h * 0.270)
    sprite = fig(fh, "back", lift=0.25, seed=3)
    sprite = world.tint_sprite(sprite, "#63e9ff", sprite.width * 0.55, fh * 0.25, fh * 0.55, 0.40)
    sprite = world.edge_light(sprite, "#ffd9a0", dx=-max(2, int(w * 0.005)), dy=0, strength=0.7)
    sprite = world.halo_behind(sprite, "#41e6ff", dx=0, dy=0, blur=max(3, int(w * 0.010)), strength=0.75)
    feet = h * 0.845
    fcx = w * 0.225
    sh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(sh).ellipse([fcx - sprite.width * 0.36, feet - h * 0.010,
                                fcx + sprite.width * 0.36, feet + h * 0.010],
                               fill=(0, 0, 0, 210))
    img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(w * 0.008)), (0, 0))
    place(img, sprite, fcx, feet - sprite.height / 2)
    img = world.add_glow(img, fcx + sprite.width * 0.40, feet - fh * 0.95, w * 0.06, "#ff9ad2", 0.5, 2.4)

    # reflection on the polished floor
    strip = img.crop((0, int(h * 0.60), w, int(h * 0.86))).transpose(Image.FLIP_TOP_BOTTOM)
    strip = strip.filter(ImageFilter.GaussianBlur(w * 0.006))
    strip.putalpha(Image.new("L", strip.size, 64))
    img.alpha_composite(strip, (0, int(h * 0.845)))

    return world.grade(img.convert("RGB"), exposure=1.0, contrast_amt=1.09,
                       saturation_amt=1.12, vignette=0.32, grain=0.012, seed=2)


# --------------------------------------------------------------------------
# 3. the mask
# --------------------------------------------------------------------------

def scene_mask(w: int, h: int) -> Image.Image:
    img = _bg(w, h, "rose", 84, seed=47, brightness=0.80, stars=0.7,
              planets=[dict(cx=w * 1.04, cy=h * 0.78, radius=w * 0.42, seed=13,
                            light=(-0.7, -0.4, 0.6), ring_color="#ffca72", rings=True,
                            band_color="#6b2a8f", base_color="#180828")])
    img = light_pool(img, w * 0.5, h * 0.42, w * 0.60, h * 0.42, "#ff3fa4", 0.16)

    # a huge, soft rose sun behind the head with concentric rings
    disc = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dd = ImageDraw.Draw(disc)
    dcx, dcy = w * 0.5, h * 0.40
    for k, rr in enumerate((0.58, 0.45, 0.34)):
        a = 26 + k * 14
        dd.ellipse([dcx - w * rr, dcy - w * rr, dcx + w * rr, dcy + w * rr],
                   fill=(255, int(70 + k * 28), int(150 + k * 20), a))
    img.alpha_composite(disc.filter(ImageFilter.GaussianBlur(w * 0.10)), (0, 0))
    for k in range(3):
        rr = w * (0.50 - k * 0.055)
        img.alpha_composite(_thin_ring(w, h, dcx, dcy, rr, "#ffd9a0", 60 - k * 14), (0, 0))

    img.alpha_composite(world.god_rays(w, h, dcx, dcy, w * 1.1, seed=49,
                                       color="#ffc8e0", count=30, strength=0.26), (0, 0))

    bust = portrait(max(640, int(w * 1.35)))
    bust = bust.resize((w, h), Image.LANCZOS)
    place(img, bust, w * 0.5, h * 0.52)

    # rim kickers on the cowl and a lens flare on the brow
    img = world.add_glow(img, w * 0.36, h * 0.34, w * 0.26, "#41e6ff", 0.22, 3.2)
    img = world.add_glow(img, w * 0.70, h * 0.56, w * 0.24, "#ff3fa4", 0.26, 3.0)
    img = world.add_glow(img, w * 0.50, h * 0.315, w * 0.075, "#ffe6b0", 0.55, 2.0)

    rng = np.random.default_rng(23)
    sparks = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sparks)
    for i in range(30):
        ang = rng.uniform(0, 2 * math.pi)
        rad = rng.uniform(0.30, 0.54) * w
        x = w * 0.5 + math.cos(ang) * rad
        y = h * 0.42 + math.sin(ang) * rad * 0.9
        r = rng.uniform(0.004, 0.013) * w
        c = rng.choice([(255, 217, 160), (255, 143, 212), (191, 248, 255)])
        sd.ellipse([x - r, y - r, x + r, y + r], fill=tuple(int(v) for v in c) + (int(rng.uniform(80, 200)),))
    img.alpha_composite(sparks.filter(ImageFilter.GaussianBlur(1.2)), (0, 0))

    return world.grade(img.convert("RGB"), exposure=1.02, contrast_amt=1.05,
                       saturation_amt=1.10, vignette=0.30, grain=0.014, seed=3)


def _thin_ring(w: int, h: int, cx: float, cy: float, r: float, color: str, alpha: int) -> Image.Image:
    lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    d.ellipse([cx - r, cy - r, cx + r, cy + r],
              outline=tuple(int(v * 255) for v in hex_rgb(color)) + (alpha,),
              width=max(1, int(w * 0.0022)))
    return lay.filter(ImageFilter.GaussianBlur(w * 0.0015))


# --------------------------------------------------------------------------
# 4. the causeway
# --------------------------------------------------------------------------

def scene_causeway(w: int, h: int) -> Image.Image:
    img = _bg(w, h, "violet", 40, seed=51, brightness=0.92,
              planets=[dict(cx=w * 0.18, cy=h * 0.13, radius=w * 0.075, seed=5,
                            light=(-0.5, -0.5, 0.7), ring_color="#ffca72", rings=True,
                            band_color="#8a3fbd", base_color="#2a1046")])

    gate_s = int(h * 0.46)
    gate_cx, gate_cy = w * 0.50, h * 0.430
    ring, portal = world.ring_gate(gate_s, color="#c9a6ff", inner_glow="#ff5fb4", seed=9)
    img = world.add_glow(img, gate_cx, gate_cy, gate_s * 0.95, "#ff3fa4", 0.55, 3.0)
    place(img, portal, gate_cx, gate_cy)
    place(img, ring, gate_cx, gate_cy)
    img.alpha_composite(world.god_rays(w, h, gate_cx, gate_cy, w * 0.9, seed=61,
                                       color="#ffd9b0", count=26, strength=0.30), (0, 0))

    # cloud sea under the bridge
    rng = np.random.default_rng(63)
    cloud = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    cd = ImageDraw.Draw(cloud)
    for i in range(26):
        x = rng.uniform(-0.1, 1.1) * w
        y = rng.uniform(0.68, 0.86) * h
        rx = rng.uniform(0.10, 0.26) * w
        ry = rng.uniform(0.012, 0.035) * h
        col = rng.choice([(90, 40, 120), (40, 80, 130), (120, 40, 100)])
        cd.ellipse([x - rx, y - ry, x + rx, y + ry], fill=tuple(int(v) for v in col) + (int(rng.uniform(50, 120)),))
    img.alpha_composite(cloud.filter(ImageFilter.GaussianBlur(w * 0.02)), (0, 0))

    # bridge geometry
    near_y, vp_y = h * 1.04, h * 0.665
    near_half, far_half = w * 0.62, w * 0.045
    cx = w * 0.5

    def P(side: float, t: float):
        y = near_y + (vp_y - near_y) * t
        half = near_half + (far_half - near_half) * t
        return (cx + side * half, y)

    deck = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dd = ImageDraw.Draw(deck)
    rngd = np.random.default_rng(64)

    # side walls give the bridge thickness
    for side in (-1, 1):
        for i in range(16):
            t0 = (i / 16) ** 1.55
            t1 = ((i + 1) / 16) ** 1.55
            a0, b0 = P(side, t0)
            a1, b1 = P(side, t1)
            hh0 = h * 0.055 * (1.0 - t0) ** 1.3
            hh1 = h * 0.055 * (1.0 - t1) ** 1.3
            shade = 0.55 + 0.45 * rngd.random()
            dd.polygon([(a0, b0), (a1, b1), (a1, b1 + hh1), (a0, b0 + hh0)],
                       fill=(int(10 + 10 * shade), int(8 + 8 * shade), int(20 + 16 * shade), 255))
        # wall top edge
        pts = [P(side, i / 40) for i in range(41)]
        dd.line(pts, fill=(120, 220, 240, 140), width=max(1, int(w * 0.0022)))

    # paving stones
    cols = 4
    rows = 15
    for i in range(rows):
        t0 = (i / rows) ** 1.55
        t1 = ((i + 1) / rows) ** 1.55
        for j in range(cols):
            u0 = -1 + 2 * j / cols
            u1 = -1 + 2 * (j + 1) / cols
            p0 = P(u0, t0)
            p1 = P(u1, t0)
            p2 = P(u1, t1)
            p3 = P(u0, t1)
            sh = 0.45 + 0.55 * rngd.random()
            col = (int(14 + 18 * sh), int(11 + 13 * sh), int(28 + 30 * sh), 255)
            dd.polygon([p0, p1, p2, p3], fill=col)
            dd.line([p0, p1], fill=(90, 76, 120, 70), width=1)
    # centre runner reflecting the gate
    runner = [P(-0.16, 0), P(0.16, 0), P(0.10, 1), P(-0.10, 1)]
    dd.polygon(runner, fill=(60, 30, 70, 150))

    # rails and lantern posts
    for side in (-1, 1):
        for i in range(1, 8):
            t = (i / 8) ** 1.45
            x, y = P(side * 0.98, t)
            ph = h * (0.070 * (1 - t) ** 1.25) + h * 0.012
            post_w = max(1, int(w * 0.008 * (1 - t) + w * 0.0015))
            dd.line([(x, y), (x, y - ph)], fill=(40, 30, 58, 255), width=post_w * 2)
            dd.line([(x - post_w * 0.4, y), (x - post_w * 0.4, y - ph)],
                    fill=(150, 120, 170, 220), width=max(1, post_w // 2))
            pr = max(2, int(w * 0.011 * (1 - t) + 2))
            dd.ellipse([x - pr, y - ph - pr * 1.6, x + pr, y - ph + pr * 0.2],
                       fill=(255, 150, 200, 255))
        # top rail
        pts = [P(side * 0.98, (i / 30) ** 1.45) for i in range(31)]
        rails = [(x, y - h * (0.070 * (1 - t) ** 1.25) - h * 0.012)
                 for (x, y), t in zip(pts, [(i / 30) ** 1.45 for i in range(31)])]
        dd.line(rails, fill=(90, 70, 110, 150), width=max(1, int(w * 0.004)))

    img.alpha_composite(deck, (0, 0))

    # lantern bloom
    for side in (-1, 1):
        for i in range(1, 8):
            t = (i / 8) ** 1.45
            x, y = P(side * 0.98, t)
            ph = h * (0.070 * (1 - t) ** 1.25) + h * 0.012
            img = world.add_glow(img, x, y - ph, w * (0.075 * (1 - t) + 0.022),
                                 "#ff5fa8", 0.60, 2.2)

    # spill from the gate
    spill = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sd2 = ImageDraw.Draw(spill)
    sd2.polygon([(cx - w * 0.03, vp_y), (cx + w * 0.03, vp_y),
                 (cx + w * 0.26, near_y), (cx - w * 0.26, near_y)],
                fill=(255, 130, 200, 46))
    img.alpha_composite(spill.filter(ImageFilter.GaussianBlur(w * 0.03)), (0, 0))

    # the pilgrim, walking away
    fh = int(h * 0.205)
    sprite = fig(fh, "back", lift=0.35, seed=7)
    t_feet = 0.33
    fx, fy = P(0, t_feet)
    sprite = world.halo_behind(sprite, "#ff6aa8", dx=0, dy=-int(h * 0.002), blur=max(2, int(w * 0.006)), strength=0.5)
    place(img, sprite, fx, fy - sprite.height * 0.5 + h * 0.004)

    # foreground mist
    mist = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    md = ImageDraw.Draw(mist)
    for i in range(7):
        y = h * (0.93 + i * 0.012)
        md.ellipse([-w * 0.2, y - h * 0.03, w * 1.2, y + h * 0.03],
                   fill=(70, 30, 90, 26))
    img.alpha_composite(mist.filter(ImageFilter.GaussianBlur(w * 0.03)), (0, 0))

    return world.grade(img.convert("RGB"), exposure=1.0, contrast_amt=1.08,
                       saturation_amt=1.15, vignette=0.36, grain=0.014, seed=4)


# --------------------------------------------------------------------------
# 5. the nine moons
# --------------------------------------------------------------------------

def scene_moons(w: int, h: int) -> Image.Image:
    img = _bg(w, h, "violet", 24, seed=71, brightness=0.95,
              planets=[dict(cx=w * 0.80, cy=h * 0.16, radius=w * 0.16, seed=9,
                            light=(-0.6, -0.4, 0.65), ring_color="#ffca72", rings=True,
                            band_color="#7d47bd", base_color="#2a1046")])

    ccx, ccy = w * 0.5, h * 0.430
    # mandala rings
    man = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    md = ImageDraw.Draw(man)
    for k, rr in enumerate((0.155, 0.230, 0.310, 0.390)):
        rx = w * rr
        ry = rx * 0.94
        md.ellipse([ccx - rx, ccy - ry, ccx + rx, ccy + ry],
                   outline=(255, 205, 120, 150 if k else 210), width=max(2, int(w * 0.0035)))
        npts = 20 + k * 6
        for i in range(npts):
            ang = i * 2 * math.pi / npts + k * 0.12
            x = ccx + rx * math.cos(ang)
            y = ccy + ry * math.sin(ang)
            r = max(1.5, w * 0.0028)
            md.ellipse([x - r, y - r, x + r, y + r], fill=(255, 226, 164, 220))
    # radial spokes between the rings
    for i in range(18):
        ang = i * 2 * math.pi / 18
        p0 = (ccx + w * 0.155 * math.cos(ang), ccy + w * 0.155 * 0.94 * math.sin(ang))
        p1 = (ccx + w * 0.390 * math.cos(ang), ccy + w * 0.390 * 0.94 * math.sin(ang))
        md.line([p0, p1], fill=(255, 205, 120, 60), width=max(1, int(w * 0.0016)))
    img.alpha_composite(man.filter(ImageFilter.GaussianBlur(0.8)), (0, 0))

    # nine moons on the outer ring
    colors = ["#ffd6a0", "#ff9ecb", "#bff8ff", "#e0c8ff", "#ffd6a0",
              "#9ff0ff", "#ffb0d8", "#d8c0ff", "#ffe6b0"]
    for i in range(9):
        ang = -math.pi / 2 + i * 2 * math.pi / 9
        rr = w * (0.392 + 0.010 * (i % 2))
        x = ccx + rr * math.cos(ang)
        y = ccy + rr * 0.94 * math.sin(ang)
        rad = w * (0.048 + 0.012 * (i % 3 == 0))
        spr = moon_sprite(rad, colors[i], seed=100 + i)
        img = world.add_glow(img, x, y, rad * 5.2, colors[i], 0.30, 2.6)
        place(img, spr, x, y)

    # the pilgrim, levitating
    fh = int(h * 0.330)
    sprite = fig(fh, "back", lift=1.0, seed=3)
    sprite = world.tint_sprite(sprite, "#ff9ecb", sprite.width * 0.32, fh * 0.2, fh * 0.5, 0.35)
    sprite = world.halo_behind(sprite, "#ff4fa8", dx=0, dy=-int(h * 0.002),
                               blur=max(3, int(w * 0.012)), strength=0.65)
    sprite = world.edge_light(sprite, "#bff8ff", dx=-max(1, int(w * 0.0035)),
                              dy=0, strength=0.75)
    sprite = world.edge_light(sprite, "#ffb0d8", dx=max(1, int(w * 0.0030)),
                              dy=0, strength=0.55)
    fy = ccy + fh * 0.10
    place(img, sprite, ccx, fy)
    img = world.add_glow(img, ccx, fy + fh * 0.44, w * 0.24, "#63e9ff", 0.28, 2.4)

    # sea
    img = sea(img, h * 0.705, tint="#04020c", glow="#2a0f46", strength=0.78,
              seed=8, path_x=ccx)
    img = world.add_glow(img, ccx, h * 0.725, w * 0.34, "#ff9ecb", 0.30, 2.6)

    return world.grade(img.convert("RGB"), exposure=1.0, contrast_amt=1.07,
                       saturation_amt=1.16, vignette=0.34, grain=0.014, seed=5)


# --------------------------------------------------------------------------
# 6. the leviathan
# --------------------------------------------------------------------------

def scene_leviathan(w: int, h: int) -> Image.Image:
    img = _bg(w, h, "teal", 18, seed=81, brightness=0.92,
              planets=[dict(cx=w * 0.86, cy=h * 0.13, radius=w * 0.13, seed=6,
                            light=(-0.6, -0.4, 0.65), ring_color="#ffca72", rings=True,
                            band_color="#2f8f9f", base_color="#08202a")])

    mw = int(w * 1.30)
    mh = int(w * 0.86)
    ray = world.manta(mw, mh, seed=4)
    ray = ray.rotate(-9, resample=Image.BICUBIC, expand=True)
    rcx, rcy = w * 0.48, h * 0.515
    img = world.add_glow(img, rcx, rcy, w * 0.80, "#41e6ff", 0.30, 3.2)
    img = world.add_glow(img, rcx, rcy + h * 0.04, w * 0.55, "#ff3fa4", 0.26, 3.0)
    img = world.add_glow(img, rcx, rcy - h * 0.16, w * 0.22, "#ff9ad2", 0.30, 2.6)
    place(img, ray, rcx, rcy)
    img.alpha_composite(world.god_rays(w, h, w * 0.48, h * 0.47, w * 0.8, seed=83,
                                       color="#9ff6ff", count=16, strength=0.18), (0, 0))

    # rider
    fh = int(h * 0.195)
    sprite = fig(fh, "back", lift=0.95, seed=5)
    sprite = world.halo_behind(sprite, "#ff6aa8", dx=0, dy=0, blur=max(2, int(w * 0.006)), strength=0.8)
    sprite = world.edge_light(sprite, "#bff8ff", dx=-max(1, int(w * 0.003)), dy=0, strength=0.7)
    rx, ry = w * 0.455, h * 0.350
    place(img, sprite, rx, ry)
    img = world.add_glow(img, rx + sprite.width * 0.36, ry - fh * 0.42, w * 0.05, "#ff9ad2", 0.55, 2.2)

    # trailing stardust
    rng = np.random.default_rng(87)
    trail = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    td = ImageDraw.Draw(trail)
    for i in range(90):
        t = rng.random() ** 1.8
        x = w * (0.10 - 0.16 * t) + rng.normal(0, w * 0.02)
        y = h * (0.56 + 0.30 * t) + rng.normal(0, h * 0.02)
        r = rng.uniform(0.6, 2.4) * w / 720
        col = rng.choice([(120, 240, 255), (255, 140, 200), (255, 220, 160)])
        td.ellipse([x - r, y - r, x + r, y + r], fill=tuple(int(v) for v in col) + (int(rng.uniform(40, 150)),))
    img.alpha_composite(trail.filter(ImageFilter.GaussianBlur(1.0)), (0, 0))

    return world.grade(img.convert("RGB"), exposure=1.02, contrast_amt=1.10,
                       saturation_amt=1.14, vignette=0.32, grain=0.014, seed=6)


# --------------------------------------------------------------------------
# 7. the crystal pyramid
# --------------------------------------------------------------------------

def scene_pyramid(w: int, h: int) -> Image.Image:
    img = _bg(w, h, "gold", 74, seed=91, brightness=0.9,
              planets=[dict(cx=w * 0.30, cy=h * 0.20, radius=w * 0.11, seed=7,
                            light=(-0.6, -0.4, 0.65), ring_color="#ffca72", rings=True,
                            band_color="#a05a2a", base_color="#2a1020")])

    # ground
    floor = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fd = ImageDraw.Draw(floor)
    fd.rectangle([0, h * 0.845, w, h], fill=(4, 3, 10, 255))
    img.alpha_composite(floor, (0, 0))
    img = light_pool(img, w * 0.5, h * 0.90, w * 0.55, h * 0.07, "#ff8f4d", 0.22)

    ps = int(h * 0.56)
    pyr = world.crystal_pyramid(ps, yaw=0.32)
    pcx, pcy = w * 0.50, h * 0.610
    img = world.add_glow(img, pcx, pcy, ps * 0.80, "#ff7ac8", 0.45, 2.8)
    place(img, pyr, pcx, pcy)

    # beam from the apex
    apex_y = pcy - ps * 0.47 * 0.98
    beam = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    bd = ImageDraw.Draw(beam)
    for k in range(4):
        spread = 0.038 + k * 0.045
        bd.polygon([(pcx - w * spread * 0.14, apex_y),
                    (pcx + w * spread * 0.14, apex_y),
                    (pcx + w * spread * 1.6, -h * 0.05),
                    (pcx - w * spread * 1.6, -h * 0.05)],
                   fill=(255, 225, 180, 54 - k * 10))
    beam = beam.filter(ImageFilter.GaussianBlur(w * 0.012))
    img.alpha_composite(beam, (0, 0))
    core = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    cd = ImageDraw.Draw(core)
    cd.polygon([(pcx - w * 0.012, apex_y), (pcx + w * 0.012, apex_y),
                (pcx + w * 0.055, 0), (pcx - w * 0.055, 0)],
               fill=(255, 245, 220, 120))
    img.alpha_composite(core.filter(ImageFilter.GaussianBlur(w * 0.012)), (0, 0))
    img.alpha_composite(world.god_rays(w, h, pcx, apex_y, w * 0.8, seed=95,
                                       color="#ffe6b0", count=20, strength=0.30), (0, 0))
    img = world.add_glow(img, pcx, apex_y, w * 0.16, "#ffe6b0", 0.75, 2.0)

    # floating crystals
    rng = np.random.default_rng(93)
    for i in range(11):
        ang = rng.uniform(0, 2 * math.pi)
        rad = rng.uniform(0.20, 0.42) * w
        x = pcx + math.cos(ang) * rad
        y = h * 0.72 + math.sin(ang) * rad * 0.30
        s = int(rng.uniform(0.014, 0.055) * w)
        cr = world.octahedron(s, yaw=ang, pitch=0.8)
        place(img, cr, x, y)
        img = world.add_glow(img, x, y, s * 1.7, "#ff8fc8", 0.20, 2.2)

    # the pilgrim at the base
    fh = int(h * 0.285)
    sprite = fig(fh, "back", lift=0.75, seed=6)
    sprite = world.tint_sprite(sprite, "#ffb36a", sprite.width * 0.85, fh * 0.25, fh * 0.5, 0.45)
    sprite = world.halo_behind(sprite, "#ff6aa8", dx=0, dy=0, blur=max(3, int(w * 0.009)), strength=0.55)
    fcx = w * 0.235
    feet = h * 0.862
    sh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(sh).ellipse([fcx - sprite.width * 0.32, feet - h * 0.012,
                                fcx + sprite.width * 0.32, feet + h * 0.010],
                               fill=(0, 0, 0, 200))
    img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(w * 0.01)), (0, 0))
    place(img, sprite, fcx, feet - sprite.height / 2)

    # reflection on the glass floor
    strip = img.crop((0, int(h * 0.66), w, int(h * 0.848))).transpose(Image.FLIP_TOP_BOTTOM)
    strip = strip.filter(ImageFilter.GaussianBlur(w * 0.006))
    strip.putalpha(Image.new("L", strip.size, 90))
    img.alpha_composite(strip, (0, int(h * 0.850)))

    return world.grade(img.convert("RGB"), exposure=1.0, contrast_amt=1.07,
                       saturation_amt=1.12, vignette=0.33, grain=0.014, seed=7)


# --------------------------------------------------------------------------
# 8. the final gate
# --------------------------------------------------------------------------

def scene_final(w: int, h: int) -> Image.Image:
    img = _bg(w, h, "violet", 58, seed=101, brightness=0.85,
              planets=[dict(cx=w * 0.10, cy=h * 0.10, radius=w * 0.07, seed=3,
                            light=(-0.5, -0.5, 0.7), ring_color="#ffca72", rings=True,
                            band_color="#8a3fbd", base_color="#2a1046")])

    gate_s = int(w * 1.42)
    gcx, gcy = w * 0.50, h * 0.455
    ring, portal = world.ring_gate(gate_s, color="#ffd9a0", inner_glow="#ff69b8", seed=17)
    img = world.add_glow(img, gcx, gcy, gate_s * 0.95, "#ff3fa4", 0.35, 3.4)
    place(img, portal, gcx, gcy)
    place(img, ring, gcx, gcy)
    img = world.add_glow(img, gcx, gcy - h * 0.005, w * 0.30, "#ffe6c0", 0.30, 3.0)
    rings = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    rd = ImageDraw.Draw(rings)
    for k in range(3):
        rr = gate_s * (0.16 + 0.10 * k)
        rd.ellipse([gcx - rr, gcy - rr, gcx + rr, gcy + rr],
                   outline=(255, 226, 170, 70 - k * 16), width=max(1, int(w * 0.0035)))
    img.alpha_composite(rings.filter(ImageFilter.GaussianBlur(w * 0.002)), (0, 0))
    img.alpha_composite(world.god_rays(w, h, gcx, gcy, w * 1.2, seed=107,
                                       color="#fff0d0", count=40, strength=0.16), (0, 0))

    # sigil burning above the pilgrim's head
    ss = int(w * 0.36)
    sig = world.sigil(ss, color="#ffd88f", core="#fff3d0", seed=19)
    img = world.add_glow(img, gcx, h * 0.235, ss * 1.2, "#ff9ad2", 0.55, 2.6)
    place(img, sig, gcx, h * 0.235)

    # the pilgrim, facing us, silhouetted
    fh = int(h * 0.630)
    sprite = fig(fh, "front", lift=0.55, seed=2)
    sprite = world.tint_sprite(sprite, "#ffb36a", sprite.width * 0.80, fh * 0.22, fh * 0.40, 0.60)
    sprite = world.tint_sprite(sprite, "#ff5fa8", sprite.width * 0.10, fh * 0.45, fh * 0.55, 0.50)
    sprite = world.tint_sprite(sprite, "#ffb36a", sprite.width * 0.55, fh * 0.52, fh * 0.62, 0.28)
    sprite = world.halo_behind(sprite, "#ff4fa8", dx=0, dy=0, blur=max(4, int(w * 0.012)), strength=0.85)
    sprite = world.edge_light(sprite, "#ffd9a0", dx=-max(2, int(w * 0.006)), dy=0,
                              strength=0.9, blur=max(1, w * 0.0015))
    sprite = world.edge_light(sprite, "#63e9ff", dx=max(2, int(w * 0.004)), dy=0,
                              strength=0.55, blur=max(1, w * 0.0012))
    feet = h * 0.985
    place(img, sprite, w * 0.5, feet - sprite.height / 2)

    # wet floor
    fy = int(h * 0.945)
    strip = img.crop((0, fy - int(h * 0.16), w, fy)).transpose(Image.FLIP_TOP_BOTTOM)
    strip = strip.filter(ImageFilter.GaussianBlur(w * 0.008))
    strip.putalpha(Image.new("L", strip.size, 80))
    img.alpha_composite(strip, (0, fy))
    floor = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fd = ImageDraw.Draw(floor)
    fd.rectangle([0, fy, w, h], fill=(2, 1, 6, 60))
    fd.line([(0, fy), (w, fy)], fill=(255, 225, 180, 100), width=max(1, w // 800))
    img.alpha_composite(floor, (0, 0))
    rng2 = np.random.default_rng(111)
    for i in range(26):
        xx = rng2.uniform(0, w)
        yy = rng2.uniform(fy, h)
        ln = rng2.uniform(0.01, 0.05) * w
        img = world.add_glow(img, xx, yy, ln * 0.4, "#ffb0d8", 0.10, 3.0)

    # sparks and light streaks
    rng = np.random.default_rng(109)
    sparks = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sparks)
    for i in range(120):
        x = rng.uniform(0, w)
        y = rng.uniform(0, h)
        r = rng.uniform(0.5, 2.6) * w / 720
        col = rng.choice([(255, 230, 180), (255, 150, 210), (150, 240, 255)])
        sd.ellipse([x - r, y - r, x + r, y + r], fill=tuple(int(v) for v in col) + (int(rng.uniform(40, 180)),))
    img.alpha_composite(sparks.filter(ImageFilter.GaussianBlur(0.9)), (0, 0))
    img = world.add_glow(img, gcx, h * 0.455, w * 0.55, "#ffd9a0", 0.30, 3.4)

    return world.grade(img.convert("RGB"), exposure=1.03, contrast_amt=1.07,
                       saturation_amt=1.12, vignette=0.36, grain=0.014, seed=8)


SCENES = {
    "summoning": scene_summoning,
    "oracle": scene_oracle,
    "mask": scene_mask,
    "causeway": scene_causeway,
    "moons": scene_moons,
    "leviathan": scene_leviathan,
    "pyramid": scene_pyramid,
    "final": scene_final,
}


def still(name: str, w: int, h: int) -> Image.Image:
    return SCENES[name](w, h)
