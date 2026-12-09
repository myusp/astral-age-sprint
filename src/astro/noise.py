"""Procedural noise fields used to paint the nebula skies.

All fields are plain float32 arrays.  Value noise is built at a low
resolution and interpolated with Pillow's bicubic resampler, which keeps
the expensive part in C while staying smooth enough for airbrush work.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from .util import clamp01


def _grid(w: int, h: int, freq: int, rng: np.random.Generator) -> np.ndarray:
    gw = max(2, int(freq) + 1)
    gh = max(2, int(round(freq * h / max(w, 1))) + 1)
    return rng.random((gh, gw), dtype=np.float32)


def value_noise(w: int, h: int, freq: float, rng: np.random.Generator) -> np.ndarray:
    g = _grid(w, h, freq, rng)
    im = Image.fromarray((clamp01(g) * 255).astype(np.uint8), "L")
    im = im.resize((w, h), Image.BICUBIC)
    return np.asarray(im, dtype=np.float32) / 255.0


def fbm(
    w: int,
    h: int,
    freq: float,
    octaves: int,
    rng: np.random.Generator,
    gain: float = 0.5,
    lacunarity: float = 2.03,
) -> np.ndarray:
    total = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    norm = 0.0
    f = float(freq)
    for _ in range(octaves):
        total += value_noise(w, h, f, rng) * amp
        norm += amp
        amp *= gain
        f *= lacunarity
    return total / max(norm, 1e-6)


def _bilinear(field: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    h, w = field.shape
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    fx = xs - x0
    fy = ys - y0
    x0 = np.clip(x0, 0, w - 2)
    y0 = np.clip(y0, 0, h - 2)
    x1 = x0 + 1
    y1 = y0 + 1
    a = field[y0, x0]
    b = field[y0, x1]
    c = field[y1, x0]
    d = field[y1, x1]
    top = a + (b - a) * fx
    bottom = c + (d - c) * fx
    return top + (bottom - top) * fy


def warp(field: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    h, w = field.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return _bilinear(field, xx + dx, yy + dy)


def ridged(field: np.ndarray, sharp: float = 1.0) -> np.ndarray:
    return (1.0 - np.abs(field * 2.0 - 1.0)) ** sharp


def dome(w: int, h: int, cx: float, cy: float, radius: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(radius, 1e-3)
    return clamp01(1.0 - d) ** 2


def fbm_fast(w: int, h: int, freq: float, octaves: int, rng: np.random.Generator,
             gain: float = 0.5, lacunarity: float = 2.03, scale: int = 2) -> np.ndarray:
    """fbm computed at reduced resolution then upsampled (4x cheaper)."""
    ww = max(2, int(w) // scale)
    hh = max(2, int(h) // scale)
    f = fbm(ww, hh, max(1.0, freq / scale), octaves, rng, gain=gain, lacunarity=lacunarity)
    im = Image.fromarray((clamp01(f) * 255).astype(np.uint8), "L")
    im = im.resize((w, h), Image.BICUBIC)
    return np.asarray(im, dtype=np.float32) / 255.0
