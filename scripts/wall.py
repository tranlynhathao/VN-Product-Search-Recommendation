"""One picture of the whole shop: every product in a 32 px square, 110 in a row, in the order of the catalogue.

Usage: wall.py [WEB]      reads WEB/data/img/<i>.webp, writes WEB/data/wall.webp
"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageChops

SIDE, ROW = 32, 110
web = Path(sys.argv[1] if len(sys.argv) > 1 else "web")
count = len(json.loads((web / "data" / "catalog.json").read_text())["items"])


def small(i):
    with Image.open(web / "data" / "img" / f"{i}.webp") as im:
        im = im.convert("RGB")
        box = ImageChops.difference(im, Image.new("RGB", im.size, "white")).point(lambda v: 255 if v > 10 else 0).getbbox()
        im = im.crop(box) if box else im
        im.thumbnail((SIDE - 2, SIDE - 2), Image.LANCZOS)
        return i, im


wall = Image.new("RGB", (SIDE * ROW, SIDE * -(-count // ROW)), "white")
with ThreadPoolExecutor(4) as pool:
    for i, im in pool.map(small, range(count)):
        wall.paste(im, (i % ROW * SIDE + (SIDE - im.width) // 2, i // ROW * SIDE + (SIDE - im.height) // 2))
wall.save(web / "data" / "wall.webp", quality=62, method=4)
print(wall.size, (web / "data" / "wall.webp").stat().st_size)
