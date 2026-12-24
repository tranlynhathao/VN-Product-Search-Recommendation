"""Encode the catalogue and the photo queries. Run one model at a time under the shared lock."""
import json, sys, time

import numpy as np

from models import D, Text, images


def doc(it):
    return ". ".join(x for x in (it["name"], it["type"].replace("_", " ").lower(), it["color"], it["material"], it["brand"], it["bullets"]) if x)


def main(which):
    cat = json.loads((D / "catalog.json").read_text())
    out = D / "emb"
    out.mkdir(exist_ok=True)
    for name in which:
        t0 = time.time()
        if name == "e5":
            np.save(out / "e5.npy", Text("e5")(["passage: " + doc(it) for it in cat]))
        else:
            np.save(out / f"{name}.npy", images([D / "img" / it["img"] for it in cat], name))
            photo = f"{name.removesuffix('_fp32')}_photo" + ("_fp32" if name.endswith("_fp32") else "")
            np.save(out / f"{photo}.npy", images([D / "img" / it["photo"] for it in cat if "photo" in it], name))
        print(name, len(cat), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
