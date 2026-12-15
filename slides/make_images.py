"""Pictures for the pipeline slides, redrawn from the saved base-pipeline run of scene0482_00 (walkthroughs/old). CPU only.
Every box, mask, flow vector, ID and overlap is read from that run; nothing is made up. Usage: .venv/bin/python slides/make_images.py"""
import json, sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from sn_flowlib import iou, splat
cv2.setNumThreads(1)
R = Path("/work/11808/shumera/ls6/flowgraph_shared_resources/walkthroughs/old/scene0482_00"); O = ROOT / "slides/img"; S = 2
COL = {7: (232, 119, 34), 11: (200, 40, 140), 24: (0, 140, 130), 21: (110, 150, 30), 19: (120, 80, 210), 20: (30, 130, 210), 26: (215, 50, 50), 30: (20, 100, 60),
       6: (70, 90, 170), 28: (150, 110, 80)}                                       # one colour per object ID, also used for the graph nodes
F = lambda s: ImageFont.truetype("/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf", s)
rgb = lambda f: Image.open(R / f"00_scannet_input/rgb/{f:03d}.jpg").convert("RGB").resize((640 * S, 480 * S), Image.LANCZOS)


def load(f):
    """[(track, mask, box_px, name)] of the kept detections, and the dropped boxes"""
    P = json.load(open(R / f"01_detect/frame_{f:03d}/parsed.json")); A = {a["det"]: a for a in json.load(open(R / f"02_track/frame_{f:03d}/assignment.json"))["assignments"]}
    m = lambda d: np.array(Image.open(R / f"01_detect/frame_{f:03d}/masks/det_{d}.png").convert("L")) > 127
    return [(A[p["det"]]["track"], m(p["det"]), p["box_px"], p["name"]) for p in P if p["status"] == "kept"], [(p["box_px"], p["name"]) for p in P if p["status"] != "kept"]


def tag(im, xy, t, c, size=54):
    d = ImageDraw.Draw(im); l, u, r, b = d.textbbox((0, 0), t, font=F(size)); w, h = r - l + 16, b - u + 14
    x = min(max(2, xy[0] - w / 2), im.width - w - 2); y = min(max(2, xy[1] - h / 2), im.height - h - 2)
    d.rounded_rectangle((x, y, x + w, y + h), 7, fill=c, outline=(255, 255, 255), width=2); d.text((x + 8 - l, y + 7 - u), t, font=F(size), fill=(255, 255, 255))


def big(m): return cv2.resize(m.astype(np.uint8), None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST).astype(bool)
def fill(im, m, c, a=0.5): x = np.array(im).astype(float); m = big(m); x[m] = x[m] * (1 - a) + np.array(c) * a; return Image.fromarray(x.astype(np.uint8))
def edge(im, m, c, t=4):
    x = np.array(im); cs, _ = cv2.findContours(big(m).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(x, [k for k in cs if cv2.contourArea(k) > 400], -1, c, t); return Image.fromarray(x)
def centre(m):
    d = cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]; y, x = np.unravel_index(d.argmax(), d.shape); return x * S, y * S
def masks(im, dets, text):
    for t, m, _, n in dets: im = edge(fill(im, m, COL[t]), m, COL[t])
    for t, m, _, n in dets: tag(im, centre(m), text(t, n), COL[t])
    return im
save = lambda im, n: im.save(O / n, quality=92)

K12, _ = load(12); K13, D13 = load(13)
for f in (3, 5, 9, 13, 25, 45): save(rgb(f), f"rgb_{f:03d}.jpg")
# detect: boxes (grey = dropped for being too small), then masks
im = rgb(13); d = ImageDraw.Draw(im)
for b, n in D13: d.rectangle([v * S for v in b], outline=(255, 255, 255), width=4)
for t, _, b, n in K13: d.rectangle([min(max(v * S, 3), L - 4) for v, L in zip(b, (1280, 960) * 2)], outline=COL[t], width=7)
for t, _, b, n in K13:
    below = t in (7, 21, 24, 11); tag(im, ((b[0] + b[2]) / 2 * S, b[3] * S - 50 if t == 21 else (b[1] + b[3]) / 2 * S if below or t in (6, 28) else b[1] * S - 4), n, COL[t])
save(im, "boxes_013.jpg"); save(masks(rgb(13), K13, lambda t, n: n), "masks_013.jpg")
# track: frame 12 with IDs, WAFT flow as arrows, warped masks (filled) against the new masks (white outline), frame 13 with IDs
save(masks(rgb(12), K12, lambda t, n: str(t)), "ids_012.jpg"); save(masks(rgb(13), K13, lambda t, n: str(t)), "ids_013.jpg")
fl = np.load(R / "02_track/frame_013/flow.npz")["flow"].astype(np.float32); x = (np.array(rgb(12)) * .75).astype(np.uint8)
for y in range(30, 480, 60):
    for q in range(30, 640, 60):
        v = fl[:, y, q]; p, e = (q * S, y * S), (int((q + v[0]) * S), int((y + v[1]) * S)); L = max(1, np.hypot(*v) * S)
        for c, w in (((0, 0, 0), 9), ((255, 190, 60), 5)): cv2.arrowedLine(x, p, e, c, w, cv2.LINE_AA, tipLength=min(.5, 20 / L))
save(Image.fromarray(x), "flow_012.jpg")
im = rgb(13); new = {t: m for t, m, _, _ in K13}; ious = {}; W = {t: splat(m, fl) for t, m, _, _ in K12}
for t, m in W.items(): im = fill(im, m, COL[t], .6); ious[t] = round(iou(m, new[t]), 3)
for t, m in new.items(): im = edge(im, m, (0, 0, 0), 9)
for t, m in new.items(): im = edge(im, m, (255, 255, 255), 5)
for t, m in W.items(): tag(im, centre(m), str(t), COL[t])
save(im, "warp_013.jpg")
print("IoU, recomputed:", ious); print("median flow px:", np.median(np.hypot(*fl))); print("kept", len(K13), "dropped", [n for _, n in D13])
Image.open(R / "03_relate/frame_013/tagged.jpg").convert("RGB").save(O / "tagged_013.jpg", quality=95)
# the raw WAFT output (a motion vector for every pixel) with the colour code of WAFT's own repo: colour = direction, strength = distance
sys.path.insert(0, str(ROOT / "third_party/WAFT/utils")); from flow_viz import flow_to_image, flow_uv_to_colors
im = Image.fromarray(flow_to_image(fl.transpose(1, 2, 0))).resize((640 * S, 480 * S), Image.BICUBIC)
n = 260; g = np.linspace(-1, 1, n); u, v = np.meshgrid(g, g); w = Image.fromarray(flow_uv_to_colors(u, v)); m = Image.fromarray(((u ** 2 + v ** 2 <= 1) * 255).astype(np.uint8))
d = ImageDraw.Draw(im); d.ellipse((24, 960 - n - 36, 24 + n + 12, 960 - 24), fill=(255, 255, 255)); im.paste(w, (30, 960 - n - 30), m); save(im, "flow_dense_012.jpg")
