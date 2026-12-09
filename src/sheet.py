"""Render a 4x2 contact sheet of the eight scenes for composition review."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PIL import Image, ImageDraw

from astro.shots import SCENES, still

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "look")


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "big":
        w, h = 720, 1280
    else:
        w, h = 405, 720
    names = list(SCENES)
    cells = []
    for n in names:
        im = still(n, w, h).convert("RGB")
        cells.append((n, im))
        print(n, flush=True)
    pad = 4
    cols, rows = 4, 2
    sheet = Image.new("RGB", (cols * w + (cols + 1) * pad, rows * h + (rows + 1) * pad), (0, 0, 0))
    for i, (n, im) in enumerate(cells):
        x = pad + (i % cols) * (w + pad)
        y = pad + (i // cols) * (h + pad)
        sheet.paste(im, (x, y))
        d = ImageDraw.Draw(sheet)
        d.text((x + 6, y + 6), f"{i+1} {n}", fill=(255, 255, 255))
    path = os.path.join(OUT, "sheet.png")
    sheet.save(path)
    print(path)


if __name__ == "__main__":
    main()
