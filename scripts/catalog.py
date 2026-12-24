"""Pick the shop catalogue from Amazon Berkeley Objects (CC BY 4.0) and fetch its images."""
import os, collections, csv, glob, gzip, json, random, time, concurrent.futures as cf, urllib.request
from pathlib import Path

D = Path(os.environ.get("DATA_DIR", Path(__file__).resolve().parents[1] / "work"))
IMG = "https://amazon-berkeley-objects.s3.amazonaws.com/images/small/"
N, PER_TYPE, N_PHOTO = 12000, 700, 1000


def text(item, key):
    """English value of a multilingual field, falling back to any language."""
    vals = item.get(key) or []
    en = [v for v in vals if str(v.get("language_tag", "en")).startswith("en")]
    return [str(v.get("value", "")) for v in (en or vals)]


def main():
    paths = {r["image_id"]: r["path"] for r in csv.DictReader(gzip.open(D / "abo/images.csv.gz", "rt"))}
    items, seen_img, seen_name = [], set(), set()
    for f in sorted(glob.glob(str(D / "abo/listings/metadata/*.json.gz"))):
        for line in gzip.open(f, "rt"):
            x = json.loads(line)
            name = text(x, "item_name")
            main_id = x.get("main_image_id")
            en = any(str(v.get("language_tag", "")).startswith("en") for v in x.get("item_name", []))
            if not (en and main_id in paths and x.get("product_type")):
                continue
            key = name[0].lower()
            if main_id in seen_img or key in seen_name:  # exact duplicate listings
                continue
            seen_img.add(main_id), seen_name.add(key)
            items.append({
                "id": x["item_id"], "name": name[0], "type": x["product_type"][0]["value"],
                "color": ", ".join(text(x, "color")[:2]), "material": ", ".join(text(x, "material")[:2]),
                "bullets": " ".join(text(x, "bullet_point")[:3])[:400], "brand": (text(x, "brand") or [""])[0],
                "img": paths[main_id],
                "other": [paths[i] for i in x.get("other_image_id", []) if i in paths and i != main_id],
            })
    rng = random.Random(0)
    rng.shuffle(items)
    # phone cases are about half of ABO: cap every product type so the shop stays varied
    taken, cat = collections.Counter(), []
    for it in items:
        if taken[it["type"]] < PER_TYPE and len(cat) < N:
            taken[it["type"]] += 1
            cat.append(it)
    photo = rng.sample([it for it in cat if it["other"]], N_PHOTO)
    for it in photo:
        it["photo"] = rng.choice(it["other"])
    for it in cat:
        it.pop("other")
    wanted = [it["img"] for it in cat] + [it["photo"] for it in photo]

    def get(p):
        dst = D / "img" / p
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".part")
            for attempt in range(6):
                try:
                    urllib.request.urlretrieve(IMG + p, tmp)
                    break
                except OSError:
                    if attempt == 5:
                        raise
                    time.sleep(2 ** attempt)
            tmp.rename(dst)

    with cf.ThreadPoolExecutor(16) as ex:
        list(ex.map(get, wanted))
    (D / "catalog.json").write_text(json.dumps(cat))
    print(len(items), "unique listings;", len(cat), "kept;", len(taken), "types;", len(photo), "photo queries")


if __name__ == "__main__":
    main()
