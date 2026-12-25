"""Write architecture.drawio. Export: drawio -x -f svg --svg-theme light -b 10 -o architecture.svg architecture.drawio"""
from pathlib import Path
from xml.sax.saxutils import quoteattr

# html=0 and no wrapping: the export then holds plain SVG text, which every viewer can show
BASE = "html=0;fontFamily=Helvetica;fontSize=15;fontColor=#17211c;strokeColor=#14624a;strokeWidth=1.5;fillColor=#ffffff;"
KIND = {"person": "shape=umlActor;verticalLabelPosition=bottom;verticalAlign=top;", "file": "shape=document;boundedLbl=1;size=0.18;",
        "store": "shape=cylinder3;boundedLbl=1;size=10;", "model": "shape=hexagon;perimeter=hexagonPerimeter2;fixedSize=1;size=18;fillColor=#e7f2ed;",
        "step": "rounded=1;arcSize=12;", "screen": "rounded=1;arcSize=8;fillColor=#fff4c2;", "label": "text;strokeColor=none;fillColor=none;fontSize=14;fontColor=#4b574f;align=left;",
        "zone": "rounded=1;arcSize=4;dashed=1;fillColor=none;strokeColor=#8a958f;verticalAlign=top;align=left;spacingLeft=10;fontStyle=1;"}
NODES = [
    ("z1", "zone", "Once, on the development machine", 10, 10, 970, 120),
    ("z2", "zone", "In the visitor's browser (samples use stored vectors instead of the encoders)", 10, 172, 970, 392),
    ("abo", "file", "11,917 products\nphotos, names", 150, 46, 150, 66), ("enc", "model", "Encode: e5-small (text)\nSigLIP 2 (images)", 455, 46, 210, 66),
    ("idx", "store", "int8 index\n+ thumbnails", 770, 42, 150, 74), ("l0", "label", "loaded with the page", 856, 141, 130, 20),
    ("user", "person", "Visitor", 45, 322, 34, 62),
    ("text", "step", "A sentence", 130, 240, 120, 46), ("photo", "step", "A photo", 130, 420, 120, 46), ("click", "step", "Clicked\nproducts", 130, 494, 120, 46),
    ("sig", "model", "SigLIP 2 (text)", 290, 208, 165, 44), ("e5", "model", "e5-small", 290, 274, 165, 44),
    ("rank", "step", "Rank: picture\n+ half of name", 495, 238, 135, 50), ("fit", "step", "Describes it better\nthan 5,595 other\nproduct names?", 668, 230, 150, 66),
    ("vis", "model", "SigLIP 2 (image)", 290, 421, 165, 44), ("near", "step", "Nearest\nphotos", 495, 420, 135, 46), ("rec", "step", "Similar content\nto these", 290, 494, 165, 46),
    ("sign", "screen", "“Not in\nthis shop”", 860, 236, 108, 54), ("shelf", "screen", "What fits\nin colour,\nthe rest pale", 860, 350, 108, 72),
    ("l1", "label", "none", 821, 230, 40, 20), ("l2", "label", "yes", 750, 304, 40, 20),
]
RIGHT, LEFT = "exitX=1;exitY=0.5;", "entryX=0;entryY=0.5;"
EDGES = [  # source, target or a point, where it leaves and enters, the corners in between
    ("abo", "enc", RIGHT + LEFT, []), ("enc", "idx", RIGHT + LEFT, []), ("idx", (845, 172), "exitX=0.5;exitY=1;", []),
    ("user", "text", RIGHT + LEFT, [(108, 353), (108, 263)]), ("user", "photo", RIGHT + LEFT, [(108, 353), (108, 443)]), ("user", "click", RIGHT + LEFT, [(108, 353), (108, 517)]),
    ("text", "sig", RIGHT + LEFT, [(270, 263), (270, 230)]), ("text", "e5", RIGHT + LEFT, [(270, 263), (270, 296)]),
    ("sig", "rank", RIGHT + LEFT, [(475, 230), (475, 263)]), ("e5", "rank", RIGHT + LEFT, [(475, 296), (475, 263)]), ("rank", "fit", RIGHT + LEFT, []),
    ("fit", "sign", RIGHT + LEFT, []), ("fit", "shelf", "exitX=0.5;exitY=1;" + LEFT, [(743, 386)]),
    ("photo", "vis", RIGHT + LEFT, []), ("vis", "near", RIGHT + LEFT, []), ("click", "rec", RIGHT + LEFT, []),
    ("near", "shelf", RIGHT + "entryX=0.3;entryY=1;", [(892, 443)]), ("rec", "shelf", RIGHT + "entryX=0.7;entryY=1;", [(936, 517)]),
]
cells = [f'<mxCell id="{i}" value={quoteattr(v).replace(chr(10), "&#10;")} style={quoteattr(BASE + KIND[k])} vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>'
         for i, k, v, x, y, w, h in NODES]
EDGE = "rounded=1;html=0;strokeColor=#55625b;strokeWidth=1.3;endArrow=block;endSize=5;"
for n, (a, b, ends, corners) in enumerate(EDGES):
    to, end = (f' target="{b}"', "") if isinstance(b, str) else ("", f'<mxPoint x="{b[0]}" y="{b[1]}" as="targetPoint"/>')
    points = '<Array as="points">' + "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in corners) + "</Array>" if corners else ""
    cells.append(f'<mxCell id="w{n}" style="{EDGE}{ends}" edge="1" parent="1" source="{a}"{to}><mxGeometry relative="1" as="geometry">{end}{points}</mxGeometry></mxCell>')
(Path(__file__).parent / "architecture.drawio").write_text(
    '<mxfile><diagram name="architecture"><mxGraphModel page="0" background="#ffffff"><root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>\n")
