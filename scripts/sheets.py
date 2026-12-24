"""Contact sheets of random products, used to write queries without seeing any product name."""
import json, random

from PIL import Image, ImageDraw

from models import D

cat = json.loads((D / "catalog.json").read_text())
pick = random.Random(1).sample([i for i, it in enumerate(cat) if "photo" not in it], 100)
(D / "sheets").mkdir(exist_ok=True)
(D / "sheets/pick.json").write_text(json.dumps(pick))
for s in range(4):
    sheet = Image.new("RGB", (1000, 1000), "white")
    draw = ImageDraw.Draw(sheet)
    for n, i in enumerate(pick[s * 25:(s + 1) * 25]):
        im = Image.open(D / "img" / cat[i]["img"]).convert("RGB")
        im.thumbnail((196, 184))
        x, y = n % 5 * 200, n // 5 * 200
        sheet.paste(im, (x + 2, y + 14))
        draw.text((x + 3, y + 2), str(s * 25 + n), fill="red")
    sheet.save(D / f"sheets/{s}.jpg", quality=80)
