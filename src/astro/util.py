"""Small image/colour helpers shared by the Astral Age renderer.

Everything here is plain numpy + Pillow so the renderer runs on a stock
Python install with two well-known packages.  Arrays are float32 RGB in
0..1 unless a function says otherwise.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


# --------------------------------------------------------------------------
# colour
# --------------------------------------------------------------------------

def hex_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def mix(a, b, t):
    """Linear blend between two colours/arrays."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    t = np.asarray(t, dtype=np.float32)
    if t.ndim == 1:
        t = t[:, None]
    if t.ndim == 2:
        t = t[..., None]
    return a * (1.0 - t) + b * t


def clamp01(a):
    return np.clip(a, 0.0, 1.0)


def smoothstep(edge0, edge1, x):
    t = clamp01((np.asarray(x, dtype=np.float32) - edge0) / (edge1 - edge0))
    return t * t * (3.0 - 2.0 * t)


def screen(a, b, strength=1.0):
    """Screen blend, the additive-but-soft look airbrush work loves."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    out = 1.0 - (1.0 - clamp01(a)) * (1.0 - clamp01(b) * strength)
    return clamp01(out)


def add_light(a, b, strength=1.0):
    return clamp01(np.asarray(a, dtype=np.float32) + np.asarray(b, dtype=np.float32) * strength)


def saturate(a, amount=1.15):
    a = np.asarray(a, dtype=np.float32)
    grey = a @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    g = grey[..., None]
    return clamp01(g + (a - g) * amount)


def contrast(a, amount=1.06, pivot=0.5):
    a = np.asarray(a, dtype=np.float32)
    return clamp01((a - pivot) * amount + pivot)


# --------------------------------------------------------------------------
# gradients
# --------------------------------------------------------------------------

def radial(w: int, h: int, cx: float, cy: float, radius: float, power: float = 2.0) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx - cx) / max(radius, 1e-3)) ** 2 + ((yy - cy) / max(radius, 1e-3)) ** 2)
    return clamp01(1.0 - d) ** power


def linear(w: int, h: int, angle_deg: float = 90.0) -> np.ndarray:
    """0 at the start edge, 1 at the end edge, along an angle."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    th = np.deg2rad(angle_deg)
    dx, dy = np.cos(th), np.sin(th)
    v = xx / w * dx + yy / h * dy
    v = v - v.min()
    return v / max(v.max(), 1e-6)


def vertical(w: int, h: int) -> np.ndarray:
    return np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None].repeat(w, axis=1)


# --------------------------------------------------------------------------
# array <-> PIL
# --------------------------------------------------------------------------

def to_pil(arr) -> Image.Image:
    a = (clamp01(arr) * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(a, "RGB")


def rgba_to_pil(arr) -> Image.Image:
    a = (clamp01(arr) * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(a, "RGBA")


def from_pil(im: Image.Image) -> np.ndarray:
    return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def from_pil_rgba(im: Image.Image) -> np.ndarray:
    return np.asarray(im.convert("RGBA"), dtype=np.float32) / 255.0


def blur(arr, radius: float):
    """Gaussian blur a float RGB/RGBA array, returns float array."""
    if radius <= 0:
        return arr
    if arr.ndim == 3 and arr.shape[2] == 4:
        im = rgba_to_pil(arr)
    else:
        im = to_pil(arr)
    return from_pil_rgba(im.filter(ImageFilter.GaussianBlur(radius))) if arr.ndim == 3 and arr.shape[2] == 4 else from_pil(
        im.filter(ImageFilter.GaussianBlur(radius))
    )


def blur_pil(im: Image.Image, radius: float) -> Image.Image:
    if radius <= 0:
        return im
    return im.filter(ImageFilter.GaussianBlur(radius))


# --------------------------------------------------------------------------
# compositing
# --------------------------------------------------------------------------

def over(base, layer, alpha=None):
    """Alpha-over a float RGBA layer on a float RGB base."""
    base = np.asarray(base, dtype=np.float32)
    layer = np.asarray(layer, dtype=np.float32)
    rgb = layer[..., :3]
    a = layer[..., 3] if alpha is None else alpha
    a = a[..., None]
    return clamp01(rgb * a + base * (1.0 - a))


def over_pil(base: Image.Image, layer: Image.Image) -> Image.Image:
    return Image.alpha_composite(base.convert("RGBA"), layer.convert("RGBA")).convert("RGB")


def place(layer: Image.Image, x: float, y: float, scale: float = 1.0, angle: float = 0.0) -> Image.Image:
    """Return a transparent canvas with the sprite transformed into it.

    x, y is the centre of the sprite on the canvas.
    """
    if scale != 1.0:
        layer = layer.resize(
            (max(1, int(round(layer.width * scale))), max(1, int(round(layer.height * scale)))),
            Image.LANCZOS,
        )
    if angle:
        layer = layer.rotate(angle, resample=Image.BICUBIC, expand=True)
    return layer


# --------------------------------------------------------------------------
# glow sprites
# --------------------------------------------------------------------------

def glow(size: int, color, power: float = 2.6, core: float = 0.16) -> Image.Image:
    """A soft round light with a hot centre, as RGBA."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = (size - 1) / 2.0
    r = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / max(c, 1.0)
    a = clamp01(1.0 - r) ** power
    a = a + core * clamp01(1.0 - r / 0.22) ** 2
    a = clamp01(a)
    rgb = np.ones((size, size, 3), dtype=np.float32) * np.asarray(color, dtype=np.float32)
    out = np.concatenate([rgb, a[..., None]], axis=2)
    return rgba_to_pil(out)


def soft_dot(size: int, color, power: float = 3.0) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = (size - 1) / 2.0
    r = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / max(c, 1.0)
    a = clamp01(1.0 - r) ** power
    rgb = np.ones((size, size, 3), dtype=np.float32) * np.asarray(color, dtype=np.float32)
    return rgba_to_pil(np.concatenate([rgb, a[..., None]], axis=2))


def star4(size: int, color, sharp: float = 9.0) -> Image.Image:
    """A star with four diffraction spikes."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = (size - 1) / 2.0
    x = (xx - c) / c
    y = (yy - c) / c
    r = np.sqrt(x * x + y * y)
    core = np.exp(-(r * r) * (size * 0.22) ** 2 * 0.05)
    core = clamp01(1.0 - np.sqrt(x * x + y * y)) ** 4
    spike = (np.exp(-np.abs(x) * sharp) + np.exp(-np.abs(y) * sharp)) * np.exp(-r * 2.2)
    a = clamp01(core + spike * 0.7)
    rgb = np.ones((size, size, 3), dtype=np.float32) * np.asarray(color, dtype=np.float32)
    return rgba_to_pil(np.concatenate([rgb, a[..., None]], axis=2))


def paste_glow(canvas: Image.Image, sprite: Image.Image, x: float, y: float, scale: float = 1.0) -> Image.Image:
    if scale != 1.0:
        sprite = sprite.resize((max(1, int(sprite.width * scale)), max(1, int(sprite.height * scale))), Image.LANCZOS)
    x0 = int(round(x - sprite.width / 2))
    y0 = int(round(y - sprite.height / 2))
    canvas.alpha_composite(sprite, (x0, y0))
    return canvas
