"""Render a single scene: python src/one.py <name> [w] [h] [out]."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from astro.shots import still

name = sys.argv[1]
w = int(sys.argv[2]) if len(sys.argv) > 2 else 540
h = int(sys.argv[3]) if len(sys.argv) > 3 else 960
out = sys.argv[4] if len(sys.argv) > 4 else f"out/look/{name}.png"
im = still(name, w, h).convert("RGB")
im.save(out)
print(out, im.size)
