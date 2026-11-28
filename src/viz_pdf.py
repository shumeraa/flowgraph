"""Bundle the out/viz images into out/flowgraph_tests.pdf (run viz.py first)."""
import matplotlib
from PIL import Image, ImageDraw, ImageFont
from common import FRAMES, OUT

V = OUT / "viz"
font = ImageFont.truetype(str(matplotlib.get_data_path()) + "/fonts/ttf/DejaVuSans.ttf", 26)
small = ImageFont.truetype(str(matplotlib.get_data_path()) + "/fonts/ttf/DejaVuSans.ttf", 18)
PW, PH, PER = 1600, 1250, 4
sections = [
    ("Segmentation: DINO base + SAM (left) vs ground truth (right)", "seg", FRAMES),
    ("Scene flow: green = true object, red = predicted-flow warp, blue = pose warp; right = flow error",
     "flow", [f"{a}_{b}" for a, b in zip(FRAMES[:-1], FRAMES[1:])]),
    ("VLM relations (Qwen3.8-27B)", "vlm", [i for i in FRAMES if (V / f"vlm/{i}.jpg").exists()]),
]
pages = []
for title, d, names in sections:
    for s in range(0, len(names), PER):
        pg = Image.new("RGB", (PW, PH), "white")
        dr = ImageDraw.Draw(pg)
        dr.text((20, 12), title, fill="black", font=font)
        y = 60
        for n in names[s:s + PER]:
            im = Image.open(V / d / f"{n}.jpg")
            im = im.resize((PW - 40, int(im.height * (PW - 40) / im.width)))
            dr.text((20, y), n, fill="gray", font=small)
            pg.paste(im, (20, y + 24))
            y += im.height + 40
        pages.append(pg)
pages[0].save(OUT / "flowgraph_tests.pdf", save_all=True, append_images=pages[1:], resolution=100)
print(len(pages), "pages")
