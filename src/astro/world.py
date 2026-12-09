"""World-building primitives for the Astral Age film.

Everything is drawn with numpy + Pillow from parameters; no external art.
Coordinates are pixel coordinates on the target image.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import noise
from .util import (
    add_light,
    blur_pil,
    clamp01,
    from_pil,
    glow,
    hex_rgb,
    mix,
    paste_glow,
    radial,
    rgba_to_pil,
    saturate,
    screen,
    smoothstep,
    star4,
    to_pil,
)


# --------------------------------------------------------------------------
# compositing
# --------------------------------------------------------------------------

def over(base: Image.Image, layer: Image.Image, x: int = 0, y: int = 0) -> Image.Image:
    base.alpha_composite(layer, (int(x), int(y)))
    return base


def add_layer(base: Image.Image, rgb: np.ndarray, alpha: np.ndarray | None = None) -> Image.Image:
    """Additive float RGB (0..1) with optional alpha mask, in place."""
    a = np.asarray(base.convert("RGB"), np.float32) / 255.0
    if alpha is not None:
        rgb = rgb * alpha[..., None]
    out = clamp01(a + rgb)
    base.paste(to_pil(out).convert("RGBA"), (0, 0))
    return base


def glow_sprite(size: int, color: str, power: float = 2.4) -> Image.Image:
    return glow(max(4, int(size)), hex_rgb(color), power=power, core=0.05)


def add_glow(base: Image.Image, x: float, y: float, size: float, color: str,
             strength: float = 1.0, power: float = 2.4) -> Image.Image:
    spr = glow_sprite(int(size), color, power)
    arr = np.asarray(spr, np.float32) / 255.0
    b = np.asarray(base.convert("RGB"), np.float32) / 255.0
    h, w = b.shape[:2]
    x0 = int(round(x - spr.width / 2))
    y0 = int(round(y - spr.height / 2))
    xa, ya = max(0, x0), max(0, y0)
    xb, yb = min(w, x0 + spr.width), min(h, y0 + spr.height)
    if xb <= xa or yb <= ya:
        return base
    sub = arr[ya - y0:yb - y0, xa - x0:xb - x0]
    bb = b[ya:yb, xa:xb]
    b[ya:yb, xa:xb] = clamp01(bb + sub[..., :3] * (sub[..., 3:4] * strength))
    base.paste(to_pil(b).convert("RGBA"), (0, 0))
    return base


# --------------------------------------------------------------------------
# terrain
# --------------------------------------------------------------------------

def ridge_line(w: int, seed: int, roughness: float = 0.55, octaves: int = 7,
               base: float = 0.5, amp: float = 0.2) -> np.ndarray:
    """1D fractal ridge, returned as y in pixels (length w)."""
    rng = np.random.default_rng(seed)
    n = 2 ** octaves + 1
    vals = np.zeros(n, dtype=np.float32)
    vals[0] = rng.uniform(-1, 1)
    vals[-1] = rng.uniform(-1, 1)
    step = n - 1
    scale = 1.0
    while step > 1:
        half = step // 2
        for i in range(half, n, step):
            vals[i] = (vals[i - half] + vals[i + half]) * 0.5 + rng.normal(0, scale)
        step = half
        scale *= roughness
    vals = vals - vals.min()
    vals = vals / max(vals.max(), 1e-6)
    xs = np.linspace(0, n - 1, w)
    line = np.interp(xs, np.arange(n), vals).astype(np.float32)
    return (base - amp * (line - 0.5)) * 1.0


def mountain_layer(w: int, h: int, base_frac: float, amp_frac: float, seed: int,
                   color_top: str, color_bottom: str, rim: str | None = None,
                   rim_strength: float = 0.5, roughness: float = 0.55) -> Image.Image:
    """An RGBA layer of a mountain silhouette with a vertical fill."""
    ys = ridge_line(w, seed, roughness, octaves=7, base=base_frac, amp=amp_frac) * h
    yy = np.arange(h, dtype=np.float32)[:, None]
    mask = (yy >= ys[None, :]).astype(np.float32)
    tt = clamp01((yy - ys[None, :]) / max(1.0, h * 0.35))
    col = mix(hex_rgb(color_top)[None, None, :], hex_rgb(color_bottom)[None, None, :], tt)
    arr = np.concatenate([col, mask[..., None]], axis=2)
    layer = rgba_to_pil(arr)
    if rim:
        edge = np.zeros((h, w), dtype=np.float32)
        yi = np.clip(ys.astype(np.int32), 0, h - 1)
        for dx in (-1, 0, 1):
            x = np.clip(np.arange(w) + dx, 0, w - 1)
            edge[yi, x] = 1.0
        edge = np.asarray(Image.fromarray((edge * 255).astype(np.uint8), "L")
                          .filter(ImageFilter.GaussianBlur(1.2)), np.float32) / 255.0
        rim_col = hex_rgb(rim) * (edge * rim_strength)[..., None]
        ra = np.asarray(layer, np.float32) / 255.0
        ra[..., :3] = add_light(ra[..., :3], rim_col)
        layer = rgba_to_pil(ra)
    return layer


# --------------------------------------------------------------------------
# sky objects
# --------------------------------------------------------------------------

def black_hole(size: int, disk_tilt: float = 0.20, disk_color: str = "#ff9a4d",
               halo_color: str = "#c86bff", seed: int = 3) -> Image.Image:
    """A black disc with a hot accretion ring and an elliptical disk."""
    s = int(size)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    c = (s - 1) / 2
    x = (xx - c) / (s * 0.5)
    y = (yy - c) / (s * 0.5)
    r = np.sqrt(x * x + y * y)
    out = np.zeros((s, s, 4), dtype=np.float32)

    # event horizon: a true black disc with a soft edge
    hole = smoothstep(0.335, 0.30, r)
    out[..., 3] = hole
    # photon ring
    ring = np.exp(-((r - 0.352) / 0.010) ** 2)
    ring2 = np.exp(-((r - 0.372) / 0.020) ** 2) * 0.35
    hot = hex_rgb("#fff1dc")
    out[..., :3] += hot * ((ring * 1.3 + ring2)[..., None])
    # outer halo
    halo = np.exp(-((r - 0.40) / 0.13) ** 2) * 0.55
    out[..., :3] += hex_rgb(halo_color) * halo[..., None]

    # accretion disk: a squashed ellipse in front and behind
    ca, sa = math.cos(disk_tilt), math.sin(disk_tilt)
    dx = x * ca + y * sa
    dy = (-x * sa + y * ca) / 0.30
    rd = np.sqrt(dx * dx + dy * dy)
    disk = np.exp(-((rd - 0.62) / 0.16) ** 2) * 0.85
    disk *= 0.7 + 0.5 * noise.fbm_fast(s, s, 3.0, 4, rng, gain=0.55)
    streak = 0.6 + 0.4 * np.sin(rd * 90.0 + np.arctan2(dy, dx) * 6.0)
    disk = disk * (0.6 + 0.7 * streak)
    front = (dy > -0.02).astype(np.float32)
    disk_col = hex_rgb(disk_color) * 0.9 + hex_rgb("#ffe9c0") * 0.4
    out[..., :3] += disk_col * (disk * (0.55 + 0.45 * front))[..., None]
    out[..., 3] = clamp01(out[..., 3] + disk * 0.6)

    # bloom
    bloom = np.exp(-((r - 0.42) / 0.30) ** 2) * 0.30
    out[..., :3] += hex_rgb(halo_color) * bloom[..., None]
    out[..., :3] = clamp01(out[..., :3])
    out[..., 3] = clamp01(out[..., 3])
    return rgba_to_pil(out)


def sigil(size: int, color: str = "#ffd27a", core: str = "#ff4fa8",
          points: int = 9, rings: int = 3, thick: float = 0.012,
          runes: bool = True, seed: int = 5) -> Image.Image:
    """A colossal nine-pointed star sigil, like a diagram of an order."""
    s = int(size)
    rng = np.random.default_rng(seed)
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c = s / 2
    r = s * 0.46
    lw = max(2, int(s * thick))

    # concentric rings
    for k in range(rings):
        rr = r * (1.0 - k * 0.085)
        d.ellipse([c - rr, c - rr, c + rr, c + rr], outline=color, width=max(1, int(lw * (1.0 - 0.2 * k))))

    # nine-point star
    pts = []
    for i in range(points * 2):
        ang = -math.pi / 2 + i * math.pi / points
        rr = r * (0.88 if i % 2 == 0 else 0.40)
        pts.append((c + rr * math.cos(ang), c + rr * math.sin(ang)))
    d.polygon(pts, outline=color, width=lw)
    # inner triangle / eye
    tri = []
    for i in range(3):
        ang = -math.pi / 2 + i * 2 * math.pi / 3
        tri.append((c + r * 0.30 * math.cos(ang), c + r * 0.30 * math.sin(ang)))
    d.polygon(tri, outline=color, width=max(1, int(lw * 0.7)))
    d.ellipse([c - r * 0.08, c - r * 0.08, c + r * 0.08, c + r * 0.08], fill=core)

    # star nodes at the nine points
    for i in range(points):
        ang = -math.pi / 2 + i * 2 * math.pi / points
        x = c + r * 0.88 * math.cos(ang)
        y = c + r * 0.88 * math.sin(ang)
        rr = s * (0.016 + 0.006 * (i % 3 == 0))
        d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=color)
        d.ellipse([x - rr * 2.1, y - rr * 2.1, x + rr * 2.1, y + rr * 2.1],
                  outline=color + "88", width=max(1, int(lw * 0.5)))

    # runes between rings
    if runes:
        for i in range(36):
            ang = i * 2 * math.pi / 36
            rr = r * 0.965
            x, y = c + rr * math.cos(ang), c + rr * math.sin(ang)
            w_, h_ = s * 0.008, s * 0.016 * (0.5 + rng.random())
            d.line([(x, y - h_), (x, y + h_)], fill=color + "aa", width=max(1, int(lw * 0.45)))

    out = Image.alpha_composite(im.filter(ImageFilter.GaussianBlur(s * 0.007)), im)
    # bloom pass
    bloom = out.filter(ImageFilter.GaussianBlur(s * 0.035))
    bloom.putalpha(bloom.getchannel("A").point(lambda v: int(v * 0.7)))
    return Image.alpha_composite(bloom, out)


def ring_gate(size: int, color: str = "#c9a6ff", inner_glow: str = "#ff5fb4",
              segments: int = 40, seed: int = 9,
              inner: float = 0.760, outer: float = 0.868) -> tuple[Image.Image, Image.Image]:
    """A standing ring gate. Returns (ring, portal) both RGBA, same size."""
    s = int(size)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    c = (s - 1) / 2
    x = (xx - c) / (s * 0.5)
    y = (yy - c) / (s * 0.5)
    r = np.sqrt(x * x + y * y)

    # portal interior: a deep star vortex
    inside = smoothstep(inner - 0.004, inner - 0.028, r)
    ang = np.arctan2(y, x)
    swirl = noise.fbm_fast(s, s, 2.4, 4, rng, gain=0.55)
    neb = noise.fbm_fast(s, s, 5.5, 4, rng, gain=0.52)
    arms = 0.5 + 0.5 * np.sin(ang * 2.0 - np.log(np.maximum(r, 1e-3)) * 7.0
                             + swirl * 8.0)
    arms = arms ** 2.6
    pcol = mix(hex_rgb("#050110"), hex_rgb("#2a0b52"),
               smoothstep(0.0, 0.85, r)[..., None])
    pcol = clamp01(pcol + hex_rgb("#6a28c8") * (0.30 * neb)[..., None])
    pcol = clamp01(pcol + hex_rgb(inner_glow) * (0.38 * arms)[..., None])
    pcol = clamp01(pcol + hex_rgb("#9b6bff") * (0.22 * arms * neb)[..., None])
    pcol = pcol * (0.55 + 0.62 * np.exp(-((r - 0.04) / 0.55) ** 2))[..., None]
    # stars suspended in the portal
    spek = (rng.random((s, s)) > 0.9982).astype(np.float32)
    spek = np.asarray(Image.fromarray((spek * 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(0.7)), np.float32) / 255.0
    pcol = add_light(pcol, hex_rgb("#ffffff") * (spek * 1.6)[..., None])
    # bright event horizon with a cyan halo
    pcol = mix(pcol, hex_rgb("#fff6e2"), smoothstep(0.26, 0.0, r) ** 1.5 * 0.95)
    pcol = clamp01(pcol + hex_rgb("#9ff6ff") * (
        0.30 * np.exp(-((r - 0.13) / 0.05) ** 2))[..., None])
    parr = np.concatenate([pcol, inside[..., None]], axis=2)
    portal = rgba_to_pil(parr)

    # ring body: chrome-gold, bright top-left, dark lower-right
    ring_band = smoothstep(inner, inner + 0.014, r) * smoothstep(outer + 0.010, outer - 0.006, r)
    t = (r - inner) / max(1e-6, outer - inner)
    grad = clamp01(0.50 + 0.50 * (-x * 0.72 - y * 0.60))
    ccol = mix(hex_rgb("#1c1226"), hex_rgb(color) * 0.82, grad[..., None])
    # brushed metal streaks along the band
    streak = 0.5 + 0.5 * np.sin(ang * 90.0 + swirl * 3.0)
    ccol = ccol * (0.72 + 0.42 * streak[..., None])
    # segments with dark gaps
    seg = (0.5 + 0.5 * np.sin(ang * segments)) ** 0.35
    gap = smoothstep(0.05, 0.25, seg)
    ccol = ccol * (0.78 + 0.22 * gap[..., None])
    # bright inner lip and top highlight
    lip = np.exp(-((r - inner - 0.006) / 0.009) ** 2)
    ccol = add_light(ccol, hex_rgb("#ffe6b0") * lip[..., None] * 0.55)
    top = clamp01(-y) ** 3
    ccol = add_light(ccol, hex_rgb("#fff8ea") * (top * 0.22)[..., None])
    dark = clamp01(y) ** 2
    ccol = ccol * (1.0 - 0.35 * dark[..., None])
    # rivets
    rivet = np.exp(-(((r - (inner + outer) * 0.5) / 0.010) ** 2)) * (
        0.5 + 0.5 * np.sin(ang * segments * 0.5)) ** 12
    ccol = add_light(ccol, hex_rgb("#ffe9b0") * (rivet * 0.35)[..., None])
    rarr = np.concatenate([clamp01(ccol), ring_band[..., None]], axis=2)
    ring = rgba_to_pil(rarr)
    bloom = ring.filter(ImageFilter.GaussianBlur(s * 0.012))
    ring = Image.alpha_composite(bloom, ring)
    return ring, portal


def octahedron(size: int, yaw: float = 0.5, pitch: float = 0.32, style: str = "gem") -> Image.Image:
    """A faceted octahedron oracle: amethyst gem or chrome mirror."""
    s = int(size)
    ss = 2
    S = s * ss
    rng = np.random.default_rng(s + 7)
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))

    verts = np.array([[0, 1, 0], [0, -1, 0], [1, 0, 0], [0, 0, 1],
                      [-1, 0, 0], [0, 0, -1]], dtype=np.float32)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
    v = verts @ Ry.T @ Rx.T
    fov = 2.4
    z = v[:, 2] + fov
    px = v[:, 0] / z
    py = v[:, 1] / z
    span = max(px.max() - px.min(), py.max() - py.min())
    k = 0.94 / span
    px = S * 0.5 + (px - (px.max() + px.min()) / 2) * k * S
    py = S * 0.5 - (py - (py.max() + py.min()) / 2) * k * S

    eq = [2, 3, 4, 5]
    faces = []
    for i in range(4):
        faces.append((0, eq[i], eq[(i + 1) % 4]))
        faces.append((1, eq[(i + 1) % 4], eq[i]))

    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    for f in faces:
        p = [(px[i], py[i]) for i in f]
        n = np.cross(v[f[1]] - v[f[0]], v[f[2]] - v[f[0]])
        n = n / (np.linalg.norm(n) + 1e-6)
        if n[2] >= 0:
            continue
        cen = v[list(f)].mean(axis=0)
        cen = cen / (np.linalg.norm(cen) + 1e-6)
        view = np.array([0, 0, -1], np.float32)
        fres = clamp01(1.0 - abs(float(n @ view)))

        mask = Image.new("L", (S, S), 0)
        ImageDraw.Draw(mask).polygon(p, fill=255)
        ys = [q[1] for q in p]
        y0, y1 = min(ys), max(ys)
        g = clamp01((yy - y0) / max(1.0, y1 - y0))
        if style == "gem":
            lam = clamp01(0.18 + 0.90 * float(n @ np.array([-0.35, 0.55, 0.76], np.float32)))
            face_col = mix(hex_rgb("#1b0636"), hex_rgb("#ff5fb4"), lam)
            face_col = mix(face_col, hex_rgb("#8a5cff"), fres * 0.55)
            face_col = mix(face_col, hex_rgb("#63e9ff"), clamp01(-n[0]) * 0.45)
            face_col = mix(face_col, hex_rgb("#ffd9a0"), clamp01(n[1]) * 0.35)
            core = np.exp(-(((g - 0.52) / 0.30) ** 2))
            face_col = clamp01(face_col + hex_rgb("#ffb0e0") * (core * 0.35)[..., None])
            vein = noise.fbm_fast(S, S, 7.0, 3, rng)
            face_col = clamp01(face_col * (0.86 + 0.26 * vein)[..., None])
            edge_col = "#ffe9b8"
        else:
            sky = mix(hex_rgb("#9fb6c6"), hex_rgb("#ff6fb8"), clamp01(n[0] * 0.9 + 0.35) * 0.55)
            sky = mix(sky, hex_rgb("#63e9ff"), clamp01(-n[0] * 1.2) * 0.45)
            sky = mix(sky, hex_rgb("#fff6ea"), clamp01(n[1] * 1.3) ** 2 * 0.85)
            gnd = mix(hex_rgb("#0a0714"), hex_rgb("#241436"), clamp01(-n[1]) * 0.8)
            face_col = mix(sky[None, None, :], gnd[None, None, :],
                           smoothstep(0.10, 0.78, g)[..., None])
            band = np.exp(-(((g - 0.47) / 0.055) ** 2)) * 0.65
            face_col = clamp01(face_col + hex_rgb("#fff0dc") * band[..., None] * (0.25 + 0.45 * fres))
            refl = noise.fbm_fast(S, S, 4.0, 4, rng, gain=0.55)
            streak = 0.5 + 0.5 * np.sin((xx * 0.30 + yy * 0.95) / S * 22.0 + refl * 7.0)
            face_col = clamp01(face_col * (0.80 + 0.34 * streak)[..., None])
            spec = np.exp(-(((g - 0.18) / 0.05) ** 2)) * (0.35 + 0.65 * clamp01(n[1] + 0.4))
            face_col = clamp01(face_col + hex_rgb("#ffffff") * spec[..., None] * 0.35)
            edge_col = "#dff6ff"
        col = to_pil(face_col).convert("RGBA")
        col.putalpha(mask)
        im.alpha_composite(col)
        ImageDraw.Draw(im).line(p + [p[0]], fill=edge_col, width=max(1, int(S * 0.0022)))
        ImageDraw.Draw(im).line(p + [p[0]], fill="#ffffff", width=max(1, int(S * 0.0007)))

    if style == "gem":
        front = int(np.argmax(v[:, 2]))
        fx, fy = px[front], py[front]
        star = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        sd = ImageDraw.Draw(star)
        rr = S * 0.055
        sd.ellipse([fx - rr, fy - rr, fx + rr, fy + rr], fill=(255, 246, 220, 220))
        im = Image.alpha_composite(im, star.filter(ImageFilter.GaussianBlur(S * 0.02)))

    # rim bloom
    rim = im.filter(ImageFilter.GaussianBlur(S * 0.008))
    rim.putalpha(rim.getchannel("A").point(lambda v: int(v * 0.8)))
    im = Image.alpha_composite(rim, im)

    im = im.resize((s, s), Image.LANCZOS)
    bloom = im.filter(ImageFilter.GaussianBlur(s * 0.035))
    return Image.alpha_composite(bloom, im)


def gem_octahedron(size: int, yaw: float = 0.55, pitch: float = 0.40,
                   seed: int = 3) -> Image.Image:
    """A faceted amethyst octahedron with a hot core and gold silhouette."""
    S = int(size) * 2
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    verts = np.array([[0, 1, 0], [0, -1, 0], [1, 0, 0], [0, 0, 1],
                      [-1, 0, 0], [0, 0, -1]], dtype=np.float32)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
    v = verts @ Ry.T @ Rx.T
    z = v[:, 2] + 2.4
    qx, qy = v[:, 0] / z, v[:, 1] / z
    span = max(qx.max() - qx.min(), qy.max() - qy.min())
    k = 0.92 / span
    cxq, cyq = (qx.max() + qx.min()) / 2, (qy.max() + qy.min()) / 2

    def proj(p):
        zz = p[2] + 2.4
        return (S * 0.5 + (p[0] / zz - cxq) * k * S,
                S * 0.5 - (p[1] / zz - cyq) * k * S)

    eq = [2, 3, 4, 5]
    faces = []
    for i in range(4):
        faces.append((0, eq[i], eq[(i + 1) % 4]))
        faces.append((1, eq[(i + 1) % 4], eq[i]))
    L = np.array([-0.55, 0.55, -0.62], np.float32)
    L = L / np.linalg.norm(L)
    deep = hex_rgb("#0d031d")
    mid = hex_rgb("#6d18b8")
    hot = hex_rgb("#ff4fa8")
    gold = hex_rgb("#ffd9a0")

    subfaces = []
    for f in faces:
        n = np.cross(v[f[1]] - v[f[0]], v[f[2]] - v[f[0]])
        n = n / (np.linalg.norm(n) + 1e-9)
        if n[2] >= 0:
            continue
        a, b, c = v[f[0]], v[f[1]], v[f[2]]
        for i in range(4):
            for j in range(4 - i):
                p0 = a + (b - a) * (i / 4) + (c - a) * (j / 4)
                p1 = a + (b - a) * ((i + 1) / 4) + (c - a) * (j / 4)
                p2 = a + (b - a) * (i / 4) + (c - a) * ((j + 1) / 4)
                subfaces.append((p0, p1, p2, n))
                if i + j < 3:
                    p3 = a + (b - a) * ((i + 1) / 4) + (c - a) * ((j + 1) / 4)
                    subfaces.append((p1, p3, p2, n))
    subfaces.sort(key=lambda sf: sf[0][2] + sf[1][2] + sf[2][2])

    for p0, p1, p2, n in subfaces:
        cen = (p0 + p1 + p2) / 3
        lam = max(0.0, float(n @ L))
        h = math.sin(cen[0] * 9.3 + cen[1] * 6.1 + cen[2] * 4.7) * 0.5 + 0.5
        h2 = math.sin(cen[0] * 21.0 - cen[2] * 13.0) * 0.5 + 0.5
        lam2 = min(1.6, lam * 1.55 + 0.18 * h + 0.06 * h2)
        col = mix(deep, mid, min(1.0, lam2 * 0.95))
        col = mix(col, hot, max(0.0, lam2 - 0.45) * 1.3)
        r = math.sqrt(cen[0] ** 2 + (cen[1] - 0.05) ** 2 + cen[2] ** 2)
        col = col * (0.72 + 0.55 * (1.0 - min(1.0, r)))
        pts = [proj(p0), proj(p1), proj(p2)]
        mask = Image.new("L", (S, S), 0)
        ImageDraw.Draw(mask).polygon(pts, fill=255)
        lay = Image.new("RGBA", (S, S), tuple(int(c * 255) for c in clamp01(col)) + (255,))
        lay.putalpha(mask)
        im.alpha_composite(lay)

    # silhouette outline
    for f in faces:
        n = np.cross(v[f[1]] - v[f[0]], v[f[2]] - v[f[0]])
        n = n / (np.linalg.norm(n) + 1e-9)
        if n[2] >= 0:
            continue
        pp = [proj(v[i]) for i in f]
        ImageDraw.Draw(im).line(pp + [pp[0]], fill=(255, 226, 170, 160),
                                width=max(1, int(S * 0.0022)))
        ImageDraw.Draw(im).line(pp + [pp[0]], fill=(255, 255, 255, 110), width=1)

    # hot core and cross flare
    star = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    sd = ImageDraw.Draw(star)
    ccx, ccy = S * 0.5, S * 0.47
    rr = S * 0.040
    sd.ellipse([ccx - rr, ccy - rr, ccx + rr, ccy + rr], fill=(255, 248, 228, 235))
    sd.ellipse([ccx - rr * 2.6, ccy - rr * 0.28, ccx + rr * 2.6, ccy + rr * 0.28],
               fill=(255, 225, 245, 100))
    sd.ellipse([ccx - rr * 0.28, ccy - rr * 2.6, ccx + rr * 0.28, ccy + rr * 2.6],
               fill=(255, 225, 245, 100))
    im = Image.alpha_composite(im, star.filter(ImageFilter.GaussianBlur(S * 0.014)))

    bloom = im.filter(ImageFilter.GaussianBlur(S * 0.02))
    return Image.alpha_composite(bloom, im).resize((int(size), int(size)), Image.LANCZOS)


def rng_grad(S: int, poly) -> np.ndarray:
    ys = [p[1] for p in poly]
    y0, y1 = min(ys), max(ys)
    g = np.zeros((S, S), dtype=np.float32)
    lo, hi = max(0, int(y0)), min(S, int(y1) + 1)
    if hi > lo:
        g[lo:hi] = np.linspace(0, 1, hi - lo, dtype=np.float32)[:, None]
    return g


def _smooth_closed(pts, samples: int = 14):
    """Catmull-Rom through a closed point list."""
    p = [pts[-1]] + list(pts) + [pts[0], pts[1]]
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        for j in range(samples):
            t = j / samples
            t2, t3 = t * t, t * t * t
            out.append((
                0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t
                       + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                       + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3),
                0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t
                       + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                       + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3),
            ))
    return out


def manta(w: int, h: int, seed: int = 4, star_field: np.ndarray | None = None) -> Image.Image:
    """A cosmic manta ray: a nebula-bodied silhouette with a glowing edge."""
    rng = np.random.default_rng(seed)
    ss = 2
    W, H = w * ss, h * ss
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))

    pts = [(0.50, 0.055), (0.565, 0.115), (0.64, 0.105), (0.76, 0.125),
           (0.90, 0.185), (1.00, 0.305), (0.965, 0.420), (0.855, 0.495),
           (0.715, 0.520), (0.630, 0.575), (0.565, 0.715), (0.515, 0.880),
           (0.500, 0.995), (0.485, 0.880), (0.435, 0.715), (0.370, 0.575),
           (0.285, 0.520), (0.145, 0.495), (0.035, 0.420), (0.000, 0.305),
           (0.100, 0.185), (0.240, 0.125), (0.360, 0.105), (0.435, 0.115)]
    poly = _smooth_closed([(x * W, y * H) for x, y in pts], samples=10)
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).polygon(poly, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(1.2 * ss))

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    xn, yn = xx / W, yy / H
    # body gradient: deep indigo edges, violet-violet centre, magenta crown
    body = mix(hex_rgb("#060a24"), hex_rgb("#241052"), smoothstep(0.05, 0.75, yn)[..., None])
    body = clamp01(body + hex_rgb("#5a2cc0") * (0.40 * np.exp(
        -(((xn - 0.50) / 0.34) ** 2 + ((yn - 0.45) / 0.28) ** 2)))[..., None])
    body = clamp01(body + hex_rgb("#ff4fa8") * (0.45 * np.exp(
        -(((xn - 0.50) / 0.16) ** 2 + ((yn - 0.30) / 0.16) ** 2)))[..., None])
    body = clamp01(body + hex_rgb("#8a5cff") * (0.25 * np.exp(
        -(((xn - 0.50) / 0.50) ** 2 + ((yn - 0.55) / 0.20) ** 2)))[..., None])
    # star field and dust
    if star_field is None:
        star_field = make_star_field(W, H, 4200, seed + 1)
    body = mix(body, star_field * 2.0, 0.55)
    veins = noise.fbm_fast(W, H, 4.0, 4, rng, gain=0.55)
    filaments = smoothstep(0.55, 0.85, veins) * np.exp(
        -(((xn - 0.5) / 0.42) ** 2 + ((yn - 0.42) / 0.30) ** 2))
    body = clamp01(body + hex_rgb("#63e9ff") * (filaments * 0.18)[..., None])
    body = clamp01(body + hex_rgb("#ff8fd4") * (filaments * 0.12)[..., None])

    layer = to_pil(clamp01(body)).convert("RGBA")

    layer.putalpha(mask)

    # glowing rim
    edge = np.asarray(mask, np.float32) / 255.0
    inner = np.asarray(mask.filter(ImageFilter.GaussianBlur(3.0 * ss)), np.float32) / 255.0
    rim = clamp01((edge - inner) * 4.0)
    arr = np.asarray(layer, np.float32) / 255.0
    arr[..., :3] = add_light(arr[..., :3], hex_rgb("#63e9ff") * (rim * 1.8)[..., None])
    arr[..., :3] = add_light(arr[..., :3], hex_rgb("#ff4fa8") * (rim * 0.45)[..., None])
    layer = rgba_to_pil(arr)
    # wing constellation dots and links
    d = ImageDraw.Draw(layer)
    for side in (-1, 1):
        star_pts = [(W * (0.5 + side * t), H * (0.24 + 0.05 * i))
                    for i, t in enumerate((0.20, 0.27, 0.33, 0.38))]
        for a, b in zip(star_pts, star_pts[1:]):
            d.line([a, b], fill=(255, 226, 170, 90), width=max(1, int(0.7 * ss)))
        for x_, y_ in star_pts:
            r_ = 1.6 * ss
            d.ellipse([x_ - r_, y_ - r_, x_ + r_, y_ + r_], fill=(255, 236, 186, 230))
    bloom = layer.filter(ImageFilter.GaussianBlur(5 * ss))
    layer = Image.alpha_composite(bloom, layer)
    return layer.resize((w, h), Image.LANCZOS)


def make_star_field(w: int, h: int, count: int, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = np.zeros((h, w, 3), dtype=np.float32)
    n = count
    xs = rng.integers(0, w, n)
    ys = rng.integers(0, h, n)
    mag = rng.random(n, dtype=np.float32) ** 2.6
    col = np.stack([0.7 + 0.3 * rng.random(n), 0.8 + 0.2 * rng.random(n),
                    0.9 + 0.1 * rng.random(n)], axis=1) * (0.25 + 0.75 * mag)[:, None]
    out[ys, xs] = col
    return np.clip(out, 0, 1)


def crystal_pyramid(size: int, yaw: float = 0.3) -> Image.Image:
    """A faceted crystal pyramid, lit from within."""
    s = int(size)
    ss = 2
    S = s * ss
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))

    base = np.array([[-0.55, -0.55, -0.55], [0.55, -0.55, -0.55],
                     [0.55, -0.55, 0.55], [-0.55, -0.55, 0.55]], dtype=np.float32)
    apex = np.array([[0.0, 1.05, 0.0]], dtype=np.float32)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    pitch = 0.30
    cp, sp = math.cos(pitch), math.sin(pitch)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
    v = np.vstack([apex, base]) @ Ry.T @ Rx.T
    z = v[:, 2] + 2.6
    px = v[:, 0] / z
    py = v[:, 1] / z
    span = max(px.max() - px.min(), py.max() - py.min())
    k = 0.92 / span
    px = S * 0.5 + (px - (px.max() + px.min()) / 2) * k * S
    py = S * 0.5 - (py - (py.max() + py.min()) / 2) * k * S

    faces = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 1)]
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    for f in faces:
        p = [(px[i], py[i]) for i in f]
        n = np.cross(v[f[1]] - v[f[0]], v[f[2]] - v[f[0]])
        n = n / (np.linalg.norm(n) + 1e-6)
        if n[2] >= 0:
            continue
        lam = abs(float(n @ np.array([-0.4, 0.7, 0.6], np.float32)))
        mask = Image.new("L", (S, S), 0)
        ImageDraw.Draw(mask).polygon(p, fill=255)
        ys = [q[1] for q in p]
        y0, y1 = min(ys), max(ys)
        g = clamp01((yy - y0) / max(1.0, y1 - y0))
        top_c = mix(hex_rgb("#b06bff"), hex_rgb("#ffe0f4"), clamp01(0.25 + lam * 0.9))
        bot_c = mix(hex_rgb("#1b0838"), hex_rgb("#7a2bb0"), clamp01(0.10 + lam * 0.8))
        face_col = mix(top_c[None, None, :], bot_c[None, None, :], smoothstep(0.0, 1.0, g)[..., None])
        inner = np.exp(-(((g - 0.42) / 0.26) ** 2)) * (0.55 + 0.45 * lam)
        face_col = clamp01(face_col + hex_rgb("#ff8fd4") * inner[..., None] * 0.45)
        face_col = clamp01(face_col + hex_rgb("#fff2ff") * np.exp(-(((g - 0.03) / 0.05) ** 2))[..., None] * 0.7)
        side = 0.68 + 0.42 * clamp01(0.5 + 0.5 * float(n[0]))
        face_col = clamp01(face_col * side)
        # a faint internal caustic band
        caustic = np.exp(-(((g - 0.62) / 0.10) ** 2)) * (0.25 + 0.35 * lam)
        face_col = clamp01(face_col + hex_rgb("#ffd0f0") * caustic[..., None] * 0.35)
        col = to_pil(face_col).convert("RGBA")
        col.putalpha(mask)
        im.alpha_composite(col)
        ImageDraw.Draw(im).line(p + [p[0]], fill="#ffe6b0", width=max(1, int(S * 0.0032)))
        ImageDraw.Draw(im).line(p + [p[0]], fill="#fff8ea", width=max(1, int(S * 0.0010)))

    # inner core
    core = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    cd = ImageDraw.Draw(core)
    cr = S * 0.10
    cd.ellipse([S * 0.5 - cr, S * 0.60 - cr * 1.6, S * 0.5 + cr, S * 0.60 + cr * 1.6],
               fill=(255, 170, 240, 200))
    im = Image.alpha_composite(core.filter(ImageFilter.GaussianBlur(S * 0.06)), im)

    bloom = im.filter(ImageFilter.GaussianBlur(S * 0.035))
    return Image.alpha_composite(bloom, im).resize((s, s), Image.LANCZOS)


def god_rays(w: int, h: int, cx: float, cy: float, radius: float, seed: int = 3,
             color: str = "#ffd9a0", count: int = 18, strength: float = 0.5) -> Image.Image:
    rng = np.random.default_rng(seed)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for i in range(count):
        ang = rng.uniform(0, 2 * math.pi)
        spread = rng.uniform(0.02, 0.09)
        a0, a1 = ang - spread, ang + spread
        L = radius * rng.uniform(0.7, 1.5)
        p1 = (cx, cy)
        p2 = (cx + L * math.cos(a0), cy + L * math.sin(a0))
        p3 = (cx + L * math.cos(a1), cy + L * math.sin(a1))
        alpha = int(255 * 0.05 * rng.uniform(0.5, 1.0) * strength)
        d.polygon([p1, p2, p3], fill=tuple(int(c * 255) for c in hex_rgb(color)) + (alpha,))
    im = im.filter(ImageFilter.GaussianBlur(max(2, w // 200)))
    return im


def horizon_glow(w: int, h: int, y: float, color: str = "#63e9ff", strength: float = 0.6) -> Image.Image:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    band = np.exp(-((yy - y) / (h * 0.05)) ** 2) * strength
    arr = np.concatenate([hex_rgb(color)[None, None, :] * band[..., None],
                          clamp01(band * 2.5)[..., None]], axis=2)
    return rgba_to_pil(arr)


# --------------------------------------------------------------------------
# finishing
# --------------------------------------------------------------------------

def grade(im: Image.Image, exposure: float = 1.0, contrast_amt: float = 1.06,
          saturation_amt: float = 1.12, vignette: float = 0.30,
          grain: float = 0.035, seed: int = 1) -> Image.Image:
    """Film grade: exposure, contrast, saturation, vignette, grain."""
    a = np.asarray(im.convert("RGB"), np.float32) / 255.0
    a = clamp01(a * exposure)
    a = clamp01((a - 0.5) * contrast_amt + 0.5)
    grey = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    a = clamp01(grey[..., None] + (a - grey[..., None]) * saturation_amt)
    if vignette > 0:
        w, h = im.size
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xn = (xx / w - 0.5) * 2
        yn = (yy / h - 0.5) * 2
        r = np.sqrt(xn * xn * 0.85 + yn * yn)
        v = 1.0 - vignette * smoothstep(0.45, 1.45, r)
        a = a * v[..., None]
    if grain > 0:
        rng = np.random.default_rng(seed)
        g = rng.normal(0, grain, (im.height, im.width, 1)).astype(np.float32)
        a = clamp01(a + g)
    return to_pil(a)


# --------------------------------------------------------------------------
# sprite lighting
# --------------------------------------------------------------------------

def tint_sprite(sprite: Image.Image, color: str, cx: float, cy: float,
                radius: float, strength: float = 0.6, power: float = 2.0) -> Image.Image:
    """Light-wrap a sprite with a soft radial light (in sprite coordinates)."""
    w, h = sprite.size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(radius, 1.0)
    g = clamp01(1.0 - d) ** power
    a = np.asarray(sprite.getchannel("A"), np.float32) / 255.0
    tint = hex_rgb(color)[None, None, :] * (g * strength)[..., None]
    layer = rgba_to_pil(np.concatenate([tint, (a * g * strength)[..., None]], axis=2))
    return Image.alpha_composite(sprite, layer)


def edge_light(sprite: Image.Image, color: str, dx: int = -4, dy: int = -3,
               strength: float = 0.85, blur: float = 1.2) -> Image.Image:
    """A coloured silhouette offset behind the sprite: a cheap rim light."""
    sil = Image.new("RGBA", sprite.size, (0, 0, 0, 0))
    sil.paste(Image.new("RGB", sprite.size, tuple(int(c * 255) for c in hex_rgb(color))),
              (0, 0), sprite.getchannel("A").point(lambda v: int(v * strength)))
    if blur:
        sil = sil.filter(ImageFilter.GaussianBlur(blur))
    out = Image.new("RGBA", sprite.size, (0, 0, 0, 0))
    out.alpha_composite(sil, (dx, dy))
    out.alpha_composite(sprite, (0, 0))
    return out


def halo_behind(sprite: Image.Image, color: str, dx: int = 4, dy: int = -4,
                blur: int = 6, strength: float = 0.9) -> Image.Image:
    """A coloured bloom of the sprite's silhouette, offset behind it."""
    a = sprite.getchannel("A").point(lambda v: int(v * strength))
    glow_im = Image.new("RGBA", sprite.size, (0, 0, 0, 0))
    glow_im.paste(Image.new("RGB", sprite.size, tuple(int(c * 255) for c in hex_rgb(color))), (0, 0), a)
    glow_im = glow_im.filter(ImageFilter.GaussianBlur(blur))
    out = Image.new("RGBA", sprite.size, (0, 0, 0, 0))
    out.alpha_composite(glow_im, (dx, dy))
    out.alpha_composite(sprite, (0, 0))
    return out
