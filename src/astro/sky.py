"""Nebula skies, stars, planets and aurora ribbons.

The look targets the airbrushed paperback covers of the late seventies and
early eighties: deep indigo space, clouds of magenta and cyan light, a hot
galactic core, dust lanes and a scatter of bright four-point stars.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

from . import noise
from .util import (
    add_light,
    blur_pil,
    clamp01,
    glow,
    hex_rgb,
    linear,
    mix,
    paste_glow,
    radial,
    saturate,
    screen,
    smoothstep,
    star4,
    to_pil,
    vertical,
)


PALETTES = {
    "violet": {
        "top": "#070311",
        "mid": "#1a0b3a",
        "bottom": "#2a0f46",
        "band": "#7b3fd4",
        "cloud_a": "#ff3fa4",
        "cloud_b": "#41e6ff",
        "hot": "#ffd9a0",
        "dust": "#05020c",
    },
    "cyan": {
        "top": "#03060f",
        "mid": "#071a33",
        "bottom": "#0a2438",
        "band": "#2f8fd0",
        "cloud_a": "#41e6ff",
        "cloud_b": "#ff3fa4",
        "hot": "#ffe6b0",
        "dust": "#02040a",
    },
    "gold": {
        "top": "#0a0510",
        "mid": "#221030",
        "bottom": "#341433",
        "band": "#c46a2a",
        "cloud_a": "#ffc65c",
        "cloud_b": "#ff4f8b",
        "hot": "#fff0c8",
        "dust": "#0a0308",
    },
    "teal": {
        "top": "#02080c",
        "mid": "#062028",
        "bottom": "#0a2f36",
        "band": "#1f8f8c",
        "cloud_a": "#5cf2d0",
        "cloud_b": "#7e6bff",
        "hot": "#ffe2a8",
        "dust": "#010507",
    },
    "rose": {
        "top": "#0b0310",
        "mid": "#240a2e",
        "bottom": "#3a0f38",
        "band": "#b03a8e",
        "cloud_a": "#ff5fb0",
        "cloud_b": "#8f7bff",
        "hot": "#ffd2a8",
        "dust": "#08020c",
    },
}


@dataclass
class SkyCfg:
    palette: str = "violet"
    band_angle: float = 62.0          # degrees, direction of the galactic band
    band_width: float = 0.30          # 0..1 of the diagonal
    band_strength: float = 0.9
    clouds: int = 3
    cloud_scale: float = 3.2          # base frequency
    warp: float = 46.0                # domain warp in pixels
    brightness: float = 1.0
    stars: int = 5200
    bright_stars: int = 90
    seed: int = 7
    vignette: bool = False
    planets: list = field(default_factory=list)
    moons: list = field(default_factory=list)
    aurora: float = 0.0
    aurora_colors: tuple = ("#41e6ff", "#7e6bff")
    horizon: float | None = None      # y (0..1) of a dark sea silhouette
    horizon_color: str = "#03020a"
    ground_haze: str | None = None


def _ramp(d: np.ndarray, stops: list[tuple[float, np.ndarray]]) -> np.ndarray:
    """Vectorised colour ramp: stops sorted by position."""
    d = clamp01(d)
    out = np.zeros(d.shape + (3,), dtype=np.float32)
    prev_p, prev_c = stops[0]
    out[:] = prev_c
    for p, c in stops[1:]:
        t = smoothstep(prev_p, p, d)
        out = out * (1.0 - t[..., None]) + c * t[..., None]
        prev_p, prev_c = p, c
    return out


def make_sky(w: int, h: int, cfg: SkyCfg | None = None) -> Image.Image:
    cfg = cfg or SkyCfg()
    rng = np.random.default_rng(cfg.seed)
    pal = {k: hex_rgb(v) for k, v in PALETTES[cfg.palette].items()}

    # --- base vertical gradient -------------------------------------------
    v = vertical(w, h)
    base = mix(pal["top"], pal["mid"], smoothstep(0.0, 0.55, v))
    base = mix(base, pal["bottom"], smoothstep(0.45, 1.0, v))

    # --- galactic band -----------------------------------------------------
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    th = np.deg2rad(cfg.band_angle)
    d = np.abs((xx / w - 0.5) * np.sin(th) - (yy / h - 0.5) * np.cos(th))
    band = np.exp(-(d / cfg.band_width) ** 2)
    band_tex = 0.55 + 0.9 * noise.fbm(w, h, 5.0, 5, rng, gain=0.55)
    band = band * band_tex * cfg.band_strength
    base = screen(base, pal["band"] * band[..., None] * 0.55)

    # --- nebula clouds -----------------------------------------------------
    for i in range(cfg.clouds):
        f = cfg.cloud_scale * (1.0 + 0.55 * i)
        n = noise.fbm(w, h, f, 5, rng, gain=0.52)
        wx = noise.fbm(w, h, 1.7 + i * 0.4, 3, rng) - 0.5
        wy = noise.fbm(w, h, 1.7 + i * 0.4, 3, rng) - 0.5
        n = noise.warp(n, wx * cfg.warp, wy * cfg.warp)
        # a soft, airbrushed density curve
        dens = smoothstep(0.46, 0.78, n) ** (1.25 + 0.2 * i)
        c = pal["cloud_a"] if i % 2 == 0 else pal["cloud_b"]
        if i == 2:
            c = mix(pal["cloud_a"], pal["cloud_b"], 0.5)
        base = screen(base, c * (dens * (0.75 - 0.14 * i))[..., None])
        # hot core only on the first layer
        if i == 0:
            hot = smoothstep(0.66, 0.9, n) * band
            base = add_light(base, pal["hot"] * (hot * 0.55)[..., None])

    # --- dust lanes --------------------------------------------------------
    dn = noise.fbm(w, h, 7.5, 4, rng, gain=0.5)
    dn = noise.warp(dn, (noise.fbm(w, h, 2.2, 3, rng) - 0.5) * 55, (noise.fbm(w, h, 2.2, 3, rng) - 0.5) * 55)
    lanes = smoothstep(0.58, 0.86, dn) * band
    base = base * (1.0 - 0.55 * lanes[..., None])

    # --- stars -------------------------------------------------------------
    base = _stars(base, rng, cfg.stars, cfg.bright_stars)

    im = to_pil(clamp01(base * cfg.brightness))

    # --- aurora ------------------------------------------------------------
    if cfg.aurora > 0:
        im = _aurora(im, cfg, rng)

    # --- planets and moons -------------------------------------------------
    for p in cfg.planets:
        im = planet(im, **p)
    for m in cfg.moons:
        im = moon(im, **m)

    # --- horizon sea -------------------------------------------------------
    if cfg.horizon is not None:
        im = _horizon(im, cfg)

    return im


def _stars(arr: np.ndarray, rng: np.random.Generator, count: int, bright: int) -> np.ndarray:
    h, w = arr.shape[:2]
    out = arr.copy()

    # faint field
    n = int(count)
    xs = rng.integers(0, w, n)
    ys = rng.integers(0, h, n)
    mag = rng.random(n, dtype=np.float32) ** 3.2
    warm = rng.random(n, dtype=np.float32)
    col = np.stack(
        [
            0.75 + 0.25 * warm,
            0.82 + 0.14 * warm,
            1.0 - 0.12 * warm,
        ],
        axis=1,
    ) * (0.25 + 0.75 * mag)[:, None]
    out[ys, xs] = clamp01(out[ys, xs] + col * 0.9)

    im = to_pil(out).convert("RGBA")
    for _ in range(int(bright)):
        s = int(rng.choice([7, 9, 11, 13, 17, 21, 27]))
        tint = rng.choice(["#ffffff", "#dfe9ff", "#ffe7c4", "#c9f6ff", "#ffd2ea"])
        sprite = star4(s, hex_rgb(tint), sharp=float(rng.uniform(6.0, 12.0)))
        x = float(rng.uniform(0, w))
        y = float(rng.uniform(0, h))
        x0 = int(x - s / 2)
        y0 = int(y - s / 2)
        im.alpha_composite(sprite, (x0, y0))
    return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def planet(
    im: Image.Image,
    cx: float,
    cy: float,
    radius: float,
    light=(-0.62, -0.42, 0.66),
    rim_color: str = "#ff6fc0",
    band_color: str = "#7d47bd",
    base_color: str = "#2a1046",
    atmo: float = 1.0,
    rings: bool = False,
    ring_color: str = "#d9b48a",
    seed: int = 11,
) -> Image.Image:
    """A gas giant with a bright limb, banding and an optional ring."""
    w, h = im.size
    rng = np.random.default_rng(seed)
    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = (xx - cx) / radius
    dy = (yy - cy) / radius
    r2 = dx * dx + dy * dy
    inside = r2 <= 1.0
    r = np.sqrt(np.maximum(r2, 1e-6))

    # sphere normal
    nz = np.sqrt(np.maximum(1.0 - r2, 0.0))
    L = np.array(light, dtype=np.float32)
    L = L / np.linalg.norm(L)
    lam = clamp01(dx * L[0] + dy * L[1] + nz * L[2])

    # banding
    band_noise = noise.fbm(w, h, 2.2, 4, rng, gain=0.55)
    bands = 0.5 + 0.5 * np.sin((dy * 13.0) + band_noise * 4.0 + 1.3)
    cb = hex_rgb(band_color)
    c0 = hex_rgb(base_color)
    surf = mix(c0, cb, bands * 0.62)
    surf = surf * (0.30 + 1.25 * lam[..., None])
    # limb darkening
    surf *= (0.25 + 0.75 * nz[..., None] ** 0.3)

    # rim light, strongest where the light grazes the limb
    graze = clamp01(1.0 - lam) * smoothstep(0.86, 1.0, r)
    rim = smoothstep(0.93, 1.0, r) * clamp01(0.25 + 0.9 * clamp01((dx * L[0] + dy * L[1]) + 0.4))
    cr = hex_rgb(rim_color)
    surf = add_light(surf, cr * ((rim * 1.25 + graze * 0.35))[..., None])

    # atmosphere halo outside
    halo = np.exp(-((r - 1.0) / 0.045) ** 2) * (0.45 + 0.55 * clamp01(dx * L[0] + dy * L[1] + 0.4))
    arr = add_light(arr, cr * (halo * 0.55 * atmo)[..., None])

    # composite the disc
    disc = clamp01(surf)
    arr = arr * (1.0 - inside[..., None]) + disc * inside[..., None]

    im = to_pil(arr)

    if rings:
        im = planet_rings(im, cx, cy, radius, ring_color)
    return im


def planet_rings(im: Image.Image, cx: float, cy: float, radius: float, color: str) -> Image.Image:
    w, h = im.size
    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = (xx - cx) / radius
    dy = (yy - cy) / radius * 3.4
    r = np.sqrt(dx * dx + dy * dy)
    band = (
        smoothstep(1.25, 1.32, r) * (1.0 - smoothstep(1.9, 2.1, r))
        * (0.55 + 0.45 * np.sin(r * 40.0))
    )
    c = hex_rgb(color)
    return to_pil(add_light(arr, c * (band * 0.35)[..., None]))


def moon(im: Image.Image, cx: float, cy: float, radius: float, color: str = "#ffe8c9", phase: float = 0.6) -> Image.Image:
    w, h = im.size
    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = (xx - cx) / radius
    dy = (yy - cy) / radius
    r2 = dx * dx + dy * dy
    inside = r2 <= 1.0
    nz = np.sqrt(np.maximum(1.0 - r2, 0.0))
    light = np.array([-0.55, -0.3, 0.78], dtype=np.float32)
    lam = clamp01(dx * light[0] + dy * light[1] + nz * light[2])
    lam = smoothstep(0.05, 0.75, lam) ** 0.8
    c = hex_rgb(color)
    disc = c * (0.04 + 1.05 * lam[..., None]) * (0.7 + 0.3 * nz[..., None])
    halo = np.exp(-((np.sqrt(np.maximum(r2, 1e-6)) - 1.0) / 0.12) ** 2) * 0.35
    arr = add_light(arr, c * (halo * lam)[..., None] * 0.5)
    arr = arr * (1.0 - inside[..., None]) + clamp01(disc) * inside[..., None]
    return to_pil(arr)


def _aurora(im: Image.Image, cfg: SkyCfg, rng: np.random.Generator) -> Image.Image:
    w, h = im.size
    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cols = [hex_rgb(c) for c in cfg.aurora_colors]
    for i, c in enumerate(cols):
        phase = rng.uniform(0, 6.28)
        freq = rng.uniform(1.6, 2.8)
        amp = w * rng.uniform(0.10, 0.17)
        base_x = w * rng.uniform(0.32, 0.68)
        cx = base_x + amp * np.sin(yy / h * freq * 6.28 + phase) + amp * 0.35 * np.sin(yy / h * 11.0 + phase * 2)
        width = w * rng.uniform(0.035, 0.07) * (0.5 + 0.5 * np.sin(yy / h * 9.0 + phase))
        prof = np.exp(-((xx - cx) / np.maximum(width, 1.0)) ** 2)
        fade = smoothstep(0.05, 0.35, yy / h) * (1.0 - smoothstep(0.55, 0.95, yy / h))
        arr = screen(arr, c * (prof * fade * cfg.aurora * 0.55)[..., None])
    return blur_pil(to_pil(arr), 0.6)


def _horizon(im: Image.Image, cfg: SkyCfg) -> Image.Image:
    w, h = im.size
    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    y0 = int(cfg.horizon * h)
    c = hex_rgb(cfg.horizon_color)
    arr[y0:] = arr[y0:] * 0.15 + c * 0.5
    # a soft glow line along the horizon
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    line = np.exp(-((yy - y0) / 2.2) ** 2) * 0.6
    arr = add_light(arr, hex_rgb(cfg.ground_haze or "#41e6ff") * line[..., None])
    return to_pil(arr)


def sky_glow(w: int, h: int, cx: float, cy: float, radius: float, color: str, strength: float = 0.5) -> np.ndarray:
    """Additive single-colour glow field, useful behind sigils."""
    g = radial(w, h, cx, cy, radius, power=2.0)
    return hex_rgb(color) * (g * strength)[..., None]
