"""Render ASTRAL AGE: eight camera moves over the painted plates, with
animated light, motes and a title, piped straight into ffmpeg.

Usage:
    python src/film.py                 # full film -> out/film.mp4
    python src/film.py --stills        # the eight judge-time frames -> out/look/f*
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from astro.shots import SCENES, still

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out")
PLATE_DIR = os.path.join(OUT, "plates")
PLATE_W, PLATE_H = 864, 1536
W, H = 720, 1280
FPS = 24
SHOT = 8.0
DUR = 64.0
FADE = 0.55

_LOCAL_FFMPEG = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "tools", "node_modules", "ffmpeg-static", "ffmpeg")
FFMPEG = os.environ.get("FFMPEG") or (
    _LOCAL_FFMPEG if os.path.exists(_LOCAL_FFMPEG) else "ffmpeg")
FONT_SERIF = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"
FONT_SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

NAMES = list(SCENES)

# camera: (zoom start, zoom end, centre start, centre end) in plate fractions
CAMS = {
    "summoning": (1.00, 1.11, (0.50, 0.52), (0.55, 0.46)),
    "oracle":    (1.08, 1.01, (0.49, 0.46), (0.52, 0.49)),
    "mask":      (1.00, 1.07, (0.50, 0.48), (0.50, 0.45)),
    "causeway":  (1.00, 1.16, (0.50, 0.55), (0.50, 0.49)),
    "moons":     (1.10, 1.00, (0.50, 0.51), (0.50, 0.47)),
    "leviathan": (1.02, 1.07, (0.55, 0.50), (0.45, 0.47)),
    "pyramid":   (1.00, 1.09, (0.50, 0.55), (0.50, 0.48)),
    "final":     (1.13, 1.00, (0.50, 0.47), (0.50, 0.50)),
}

# light points (plate fractions) for the animated bloom
LIGHTS = {
    "summoning": [(0.605, 0.300, "#ff4fa8", 0.16, 0.9), (0.265, 0.700, "#ffb36a", 0.10, 0.5)],
    "oracle":    [(0.500, 0.405, "#ff4fa8", 0.15, 1.1), (0.500, 0.405, "#9ff6ff", 0.07, 1.7)],
    "mask":      [(0.500, 0.470, "#ffd9a0", 0.10, 0.8)],
    "causeway":  [(0.500, 0.430, "#ff69b8", 0.20, 0.6), (0.500, 0.430, "#ffd9a0", 0.09, 1.0)],
    "moons":     [(0.500, 0.430, "#ffd6a0", 0.14, 0.7)],
    "leviathan": [(0.470, 0.320, "#63e9ff", 0.13, 0.9), (0.470, 0.360, "#ff4fa8", 0.09, 1.3)],
    "pyramid":   [(0.500, 0.360, "#ffe6b0", 0.16, 1.4), (0.500, 0.610, "#ff8fc8", 0.10, 0.8)],
    "final":     [(0.500, 0.455, "#ffd9a0", 0.20, 0.7), (0.500, 0.235, "#ff8fd4", 0.12, 1.1)],
}

MOTE_COLORS = ["#ffe2b0", "#ff9ad2", "#bff8ff", "#d8c0ff"]

_SPRITES: dict = {}
_PARTICLES: dict = {}


def ease(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3 - 2 * u)


def glow_sprite(radius: int, color: str) -> Image.Image:
    key = (radius, color)
    if key in _SPRITES:
        return _SPRITES[key]
    s = radius * 2
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    c = (s - 1) / 2
    d = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / max(1.0, radius)
    g = np.clip(1.0 - d, 0, 1) ** 2.6
    from astro.util import hex_rgb
    rgb = (hex_rgb(color)[None, None, :] * (g * 255)[..., None]).astype(np.uint8)
    im = Image.fromarray(rgb, "RGB")
    _SPRITES[key] = im
    return im


def mote_sprite(radius: int, color: str) -> Image.Image:
    key = ("mote", radius, color)
    if key in _SPRITES:
        return _SPRITES[key]
    s = radius * 2
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    c = (s - 1) / 2
    d = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / max(1.0, radius)
    g = np.clip(1.0 - d, 0, 1) ** 2.0
    from astro.util import hex_rgb
    rgb = (hex_rgb(color)[None, None, :] * (g * 255)[..., None]).astype(np.uint8)
    a = (g * 255).astype(np.uint8)
    im = Image.fromarray(np.dstack([rgb, a]), "RGBA")
    _SPRITES[key] = im
    return im


def load_plate(name: str) -> Image.Image:
    path = os.path.join(PLATE_DIR, name + ".png")
    if not os.path.exists(path):
        os.makedirs(PLATE_DIR, exist_ok=True)
        t = time.time()
        im = still(name, PLATE_W, PLATE_H).convert("RGB")
        im.save(path)
        print(f"plate {name} {time.time()-t:.1f}s", flush=True)
    return Image.open(path).convert("RGB")


def camera_frame(plate: Image.Image, cam, u: float) -> Image.Image:
    z0, z1, c0, c1 = cam
    e = ease(u)
    z = z0 + (z1 - z0) * e
    cw = plate.width / z
    ch = plate.height / z
    cx = (c0[0] + (c1[0] - c0[0]) * e) * plate.width
    cy = (c0[1] + (c1[1] - c0[1]) * e) * plate.height
    # gentle breathing
    cx += math.sin(u * 9.0) * plate.width * 0.0018
    cy += math.sin(u * 7.0 + 1.3) * plate.height * 0.0016
    cx = min(max(cx, cw / 2), plate.width - cw / 2)
    cy = min(max(cy, ch / 2), plate.height - ch / 2)
    box = (cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2)
    return plate.crop(box).resize((W, H), Image.LANCZOS)


def particles_for(name: str):
    if name in _PARTICLES:
        return _PARTICLES[name]
    rng = np.random.default_rng(abs(hash(name)) % (2 ** 31))
    n = 46
    ps = []
    for i in range(n):
        ps.append(dict(
            x=rng.uniform(0.02, 0.98), y=rng.uniform(0.05, 0.98),
            spd=rng.uniform(0.01, 0.045), drift=rng.uniform(-0.012, 0.012),
            phase=rng.uniform(0, 6.28), size=int(rng.choice([5, 7, 9, 13])),
            col=MOTE_COLORS[int(rng.integers(0, len(MOTE_COLORS)))],
            tw=rng.uniform(0.4, 1.4),
        ))
    _PARTICLES[name] = ps
    return ps


def overlay(name: str, u: float, t: float) -> Image.Image:
    """Screen-blended light layer for one shot."""
    layer = Image.new("RGB", (W, H), (0, 0, 0))
    # moving bloom
    for ix, iy, col, rad, rate in LIGHTS[name]:
        r = int(rad * W * (1.0 + 0.10 * math.sin(t * rate * 2.0 + 0.7)))
        pulse = 0.55 + 0.45 * math.sin(t * rate * 2.0 + 1.1) ** 2
        spr = glow_sprite(max(8, r), col)
        # scale brightness by drawing the sprite then multiplying
        spr2 = spr.point(lambda v: int(v * pulse))
        layer.paste(spr2, (int(ix * W - r), int(iy * H - r)), spr2.convert("L"))

    # slow rays on the big light sources
    if name in ("summoning", "causeway", "final"):
        lx = int(LIGHTS[name][0][0] * W)
        ly = int(LIGHTS[name][0][1] * H)
        rays = Image.new("RGB", (W // 2, H // 2), (0, 0, 0))
        d = ImageDraw.Draw(rays)
        base = (0.0 if name != "causeway" else 0.4) + t * 0.035
        for i in range(18):
            a = base + i * math.pi / 9
            r0 = 0.05 * W
            r1 = 0.85 * W
            wdt = 2 + (i % 3)
            col = (60, 20, 44) if i % 3 else (70, 50, 30)
            d.polygon([(lx / 2, ly / 2),
                       (lx / 2 + math.cos(a - 0.012) * r1 / 2, ly / 2 + math.sin(a - 0.012) * r1 / 2),
                       (lx / 2 + math.cos(a + 0.012) * r1 / 2, ly / 2 + math.sin(a + 0.012) * r1 / 2)],
                      fill=col)
        rays = rays.filter(ImageFilter.GaussianBlur(4)).resize((W, H), Image.BILINEAR)
        layer = ImageChops.add(layer, rays)

    # water shimmer
    if name == "moons":
        sh = Image.new("RGB", (W, H), (0, 0, 0))
        sd = ImageDraw.Draw(sh)
        rng = np.random.default_rng(5)
        for i in range(44):
            x = rng.uniform(0.08, 0.92) * W
            yy = rng.uniform(0.72, 0.98) * H
            ln = rng.uniform(0.01, 0.05) * W
            a = int(28 + 60 * (0.5 + 0.5 * math.sin(t * 2.1 + i)))
            sd.line([(x - ln, yy), (x + ln, yy)], fill=(a, int(a * 0.75), int(a * 0.9)), width=1)
        layer = ImageChops.add(layer, sh)

    # beam flicker
    if name == "pyramid":
        beam = Image.new("RGB", (W, H), (0, 0, 0))
        bd = ImageDraw.Draw(beam)
        a = int(24 + 18 * math.sin(t * 6.0) ** 2)
        bd.polygon([(W * 0.49, H * 0.35), (W * 0.51, H * 0.35),
                    (W * 0.57, 0), (W * 0.43, 0)], fill=(a, int(a * 0.8), int(a * 0.45)))
        layer = ImageChops.add(layer, beam.filter(ImageFilter.GaussianBlur(12)))

    return layer


def motes(name: str, t: float) -> Image.Image:
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for p in particles_for(name):
        x = (p["x"] + p["drift"] * t) % 1.0
        y = (p["y"] - p["spd"] * t) % 1.0
        tw = 0.25 + 0.75 * (0.5 + 0.5 * math.sin(t * p["tw"] * 2.0 + p["phase"])) ** 2
        spr = mote_sprite(p["size"], p["col"])
        a = int(200 * tw)
        if a <= 4:
            continue
        spr2 = spr.point(lambda v: v)
        spr2.putalpha(spr.getchannel("A").point(lambda v: int(v * a / 255)))
        lay.alpha_composite(spr2, (int(x * W) - spr.width // 2, int(y * H) - spr.height // 2))
    return lay


def title_layer() -> Image.Image:
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    f1 = ImageFont.truetype(FONT_SERIF, 92)
    f2 = ImageFont.truetype(FONT_SANS, 17)
    title = "ASTRAL AGE"
    # letter-spaced title
    gaps = 16
    widths = [d.textlength(ch, font=f1) for ch in title]
    total = sum(widths) + gaps * (len(title) - 1)
    x = (W - total) / 2
    y = H * 0.105
    for ch, wd in zip(title, widths):
        d.text((x, y), ch, font=f1, fill=(255, 230, 180, 255))
        x += wd + gaps
    sub = "ONE MINUTE OF STAR MAGIC"
    f2s = ImageFont.truetype(FONT_SANS, 16)
    gaps2 = 7
    widths2 = [d.textlength(ch, font=f2s) for ch in sub]
    total2 = sum(widths2) + gaps2 * (len(sub) - 1)
    x = (W - total2) / 2
    for ch, wd in zip(sub, widths2):
        d.text((x, H * 0.105 + 108), ch, font=f2s, fill=(255, 190, 220, 220))
        x += wd + gaps2
    # glow behind the title
    glow = lay.filter(ImageFilter.GaussianBlur(9))
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    out.alpha_composite(glow)
    out.alpha_composite(glow)
    out.alpha_composite(lay)
    return out


_TITLE = None


def title(u_global: float) -> Image.Image | None:
    global _TITLE
    if u_global > 3.8:
        return None
    if u_global < 0.0:
        return None
    a = 1.0
    if u_global < 0.8:
        a = u_global / 0.8
    elif u_global > 3.0:
        a = max(0.0, 1.0 - (u_global - 3.0) / 0.8)
    if a <= 0.01:
        return None
    if _TITLE is None:
        _TITLE = title_layer()
    lay = _TITLE.copy()
    lay.putalpha(lay.getchannel("A").point(lambda v: int(v * a)))
    return lay


def grain(t: float) -> Image.Image:
    # a small tile of monochrome noise, scrolled and tiled
    idx = int(t * FPS) % 6
    rng = np.random.default_rng(900 + idx)
    small = rng.normal(0, 4.0, (H // 8, W // 8)).astype(np.float32) + 128
    tile = Image.fromarray(np.clip(small, 0, 255).astype(np.uint8), "L").resize((W, H), Image.BILINEAR)
    out = Image.new("RGB", (W, H), (0, 0, 0))
    out.paste(Image.merge("RGB", (tile, tile, tile)), (0, 0))
    return Image.blend(Image.new("RGB", (W, H), (128, 128, 128)), out, 0.045)


def frame_at(shot_i: int, u: float, t_global: float) -> Image.Image:
    name = NAMES[shot_i]
    plate = load_plate(name)
    base = camera_frame(plate, CAMS[name], u)
    base = ImageChops.screen(base, overlay(name, u, t_global))
    base = base.convert("RGBA")
    base.alpha_composite(motes(name, t_global))
    base = base.convert("RGB")
    base = Image.blend(base, grain(t_global), 0.10)
    # crossfade into the next shot
    if u > 1.0 - FADE / SHOT and shot_i < len(NAMES) - 1:
        k = (u - (1.0 - FADE / SHOT)) / (FADE / SHOT)
        k = ease(k)
        nxt = NAMES[shot_i + 1]
        nplate = load_plate(nxt)
        nb = camera_frame(nplate, CAMS[nxt], 0.0)
        nb = ImageChops.screen(nb, overlay(nxt, 0.0, t_global + (1 - u) * SHOT))
        nb = nb.convert("RGBA")
        nb.alpha_composite(motes(nxt, t_global))
        nb = nb.convert("RGB")
        nb = Image.blend(nb, grain(t_global), 0.10)
        base = Image.blend(base, nb, k)
    # flash at each cut
    if u > 1.0 - FADE / SHOT:
        k = (u - (1.0 - FADE / SHOT)) / (FADE / SHOT)
        flash = math.sin(k * math.pi) ** 2 * 0.22
        if flash > 0.002:
            base = Image.blend(base, Image.new("RGB", (W, H), (255, 235, 210)), flash)
    return base


def full_frame(t: float) -> Image.Image:
    shot_i = min(len(NAMES) - 1, int(t // SHOT))
    u = (t - shot_i * SHOT) / SHOT
    im = frame_at(shot_i, u, t)
    tl = title(t)
    if tl is not None:
        im = im.convert("RGBA")
        im.alpha_composite(tl)
        im = im.convert("RGB")
    return im


def render_stills() -> None:
    os.makedirs(os.path.join(OUT, "look"), exist_ok=True)
    for i in range(8):
        t = (i + 0.5) * SHOT
        im = full_frame(t)
        p = os.path.join(OUT, "look", f"f{i}.png")
        im.save(p)
        print(p, flush=True)


def main() -> None:
    if "--stills" in sys.argv:
        render_stills()
        return
    out = os.path.join(OUT, "film.mp4")
    cmd = [FFMPEG, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-i", os.path.join(OUT, "score.wav"),
           "-c:v", "libx264", "-preset", "medium", "-crf", "18",
           "-pix_fmt", "yuv420p",
           "-vf", "scale=1080:1920:flags=lanczos",
           "-c:a", "aac", "-b:a", "192k", "-shortest",
           "-movflags", "+faststart", out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = int(DUR * FPS)
    t0 = time.time()
    for i in range(n):
        im = full_frame(i / FPS)
        p.stdin.write(im.tobytes())
        if i % 120 == 0:
            print(f"{i}/{n} {time.time()-t0:.1f}s", flush=True)
    p.stdin.close()
    p.wait()
    print("wrote", out, os.path.getsize(out) / 1e6, "MB")


if __name__ == "__main__":
    main()
