"""Hand the judge's still sheet to make.fun's sandbox.

The sandbox runs this file with Python 3.13, stdlib only, and reads
/output/entry.png.  Everything the entry needs is the committed keyframes.jpg.
"""
import os
import shutil

out = os.path.join(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"), "entry.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
shutil.copyfile(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "keyframes.jpg"), out)
print(out)
