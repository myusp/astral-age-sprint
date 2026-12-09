"""Look-dev: render test frames to out/look for review.

Usage:  .venv/bin/python src/lookdev.py figure|sky
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from astro.figure import pilgrim, portrait  # noqa: E402
from astro.sky import SkyCfg, make_sky  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "look")


def _bg(w: int, h: int, seed: int = 5) -> Image.Image:
    return make_sky(
        w, h,
        SkyCfg(palette="violet", band_angle=58, stars=3600, bright_stars=45,
               seed=seed, brightness=0.62),
    ).convert("RGBA")


def figure() -> None:
    os.makedirs(OUT, exist_ok=True)
    w, h = 1600, 2100
    im = _bg(w, h)

    back = pilgrim(int(h * 0.78), pose="back", rng=np.random.default_rng(3), cloak_lift=0.5)
    front = pilgrim(int(h * 0.78), pose="front", rng=np.random.default_rng(8))
    im.alpha_composite(back, (int(w * -0.02), int(h * 0.15)))
    im.alpha_composite(front, (int(w * 0.44), int(h * 0.15)))
    im.convert("RGB").save(os.path.join(OUT, "figures.png"))
    print(os.path.join(OUT, "figures.png"))

    # readability check at thumbnail scale, on a plate like the judge's sheet
    w2, h2 = 1004, 886
    sheet = Image.new("RGB", (w2, h2), (8, 6, 18))
    x = 4
    for pose, lift in (("back", 0.15), ("front", 0.0), ("walk", 0.8), ("lotus", 0.0)):
        thumb = _bg(int(w2 / 4) - 8, h2 - 8, seed=11)
        ch = pilgrim(int((h2 - 8) * 0.95), pose=pose, rng=np.random.default_rng(21), cloak_lift=lift)
        thumb.alpha_composite(ch, (int(thumb.width / 2 - ch.width / 2), int(thumb.height * 0.03)))
        sheet.paste(thumb.convert("RGB"), (x, 4))
        x += int(w2 / 4)
    sheet.save(os.path.join(OUT, "thumbs.png"))
    print(os.path.join(OUT, "thumbs.png"))

    bg2 = _bg(1200, 1500, seed=19)
    b = portrait(1100, rng=np.random.default_rng(71))
    bg2.alpha_composite(b, (int(1200 / 2 - b.width / 2), 30))
    bg2.convert("RGB").save(os.path.join(OUT, "bust.png"))
    print(os.path.join(OUT, "bust.png"))


def sky() -> None:
    os.makedirs(OUT, exist_ok=True)
    w, h = 1188, 2112
    cfg = SkyCfg(
        palette="cyan",
        band_angle=68,
        stars=6200,
        bright_stars=110,
        seed=33,
        planets=[dict(cx=w * 0.34, cy=h * 0.27, radius=w * 0.36, seed=5, ring_color="#ffca72")],
        moons=[dict(cx=w * 0.82, cy=h * 0.16, radius=w * 0.06), dict(cx=w * 0.22, cy=h * 0.62, radius=w * 0.03)],
    )
    im = make_sky(w, h, cfg)
    im.save(os.path.join(OUT, "sky2.png"))
    print(os.path.join(OUT, "sky2.png"))



def scene1() -> None:
    from astro.shots import scene_summoning
    os.makedirs(OUT, exist_ok=True)
    im = scene_summoning(720, 1280)
    im.save(os.path.join(OUT, "scene1.png"))
    print(os.path.join(OUT, "scene1.png"))


def main() -> None:
    what = sys.argv[1] if len(sys.argv) > 1 else "figure"
    if what == "sky":
        sky()
    elif what == "scene1":
        scene1()
    else:
        figure()


if __name__ == "__main__":
    main()
