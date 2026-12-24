"""Write what the static page loads: product list, int8 vectors, thumbnails."""
import concurrent.futures as cf, json
from pathlib import Path

import numpy as np
from PIL import Image

from embed import doc
from models import D

OUT = Path(__file__).parent.parent / "web/data"


def main():
    cat = json.loads((D / "catalog.json").read_text())
    (OUT / "img").mkdir(parents=True, exist_ok=True)

    def thumb(k):
        dst = OUT / f"img/{k}.webp"
        if not dst.exists():
            im = Image.open(D / "img" / cat[k]["img"]).convert("RGB")
            im.thumbnail((200, 200))
            im.save(dst, "WEBP", quality=70)

    with cf.ThreadPoolExecutor(4) as ex:
        list(ex.map(thumb, range(len(cat))))
    # the image index is full precision before rounding: the quantized image encoders lose too much
    for name, out in (("e5", "e5"), ("siglip_vision", "siglip")):
        v = np.load(D / f"emb/{name}.npy")
        np.round(v * (127 / np.abs(v).max(1, keepdims=True))).astype(np.int8).tofile(OUT / f"{out}.bin")
    rel = json.loads((Path(__file__).parent.parent / "eval/relevance.json").read_text())
    weights = {"typed": rel["weights_best"], "plain": rel["weights_no_diacritics"]}
    items = [[it["id"], it["name"], it["type"], doc(it)] for it in cat]
    (OUT / "catalog.json").write_text(json.dumps({"weights": weights, "items": items}, ensure_ascii=False, separators=(",", ":")))
    print(sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) // 10**6, "MB")


if __name__ == "__main__":
    main()
