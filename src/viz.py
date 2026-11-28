"""Make images + out/viz/index.html to look at the three tests (CPU)."""
import json
import numpy as np
from PIL import Image, ImageDraw
from matplotlib import colormaps
from scipy.ndimage import binary_closing, binary_erosion
from common import FRAMES, OUT, H, W, depth, gt_instances, intrinsics, rgb

V = OUT / "viz"
for d in ("seg", "flow", "vlm"):
    (V / d).mkdir(parents=True, exist_ok=True)
K = intrinsics()
uu, vv = np.meshgrid(np.arange(W), np.arange(H))
rng = np.random.default_rng(1)
COL = rng.integers(60, 255, (4000, 3))


def blend(img, mask, color, a=0.55):
    img = img.copy()
    img[mask] = (1 - a) * img[mask] + a * np.array(color)
    return img


def outline(img, mask, color):
    img = img.copy()
    img[mask & ~binary_erosion(mask, iterations=2)] = color
    return img


def warp(mask, d1, flow):
    p = np.stack([(uu - K[0, 2]) * d1 / K[0, 0], (vv - K[1, 2]) * d1 / K[1, 1], d1], -1) + flow
    sel = mask & (d1 > 0) & (p[..., 2] > 0)
    u = np.round(p[..., 0] * K[0, 0] / p[..., 2] + K[0, 2])[sel].astype(int)
    v = np.round(p[..., 1] * K[1, 1] / p[..., 2] + K[1, 2])[sel].astype(int)
    k = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    o = np.zeros((H, W), bool)
    o[v[k], u[k]] = True
    return binary_closing(o, iterations=2)


def small(i):
    return np.array(rgb(i).resize((W, H))).astype(float)


def rs(m):
    return np.array(Image.fromarray(m).resize((W, H), Image.NEAREST))


def label(img, text):
    im = Image.fromarray(img.astype(np.uint8))
    ImageDraw.Draw(im).text((6, 4), text, fill=(255, 255, 0))
    return np.array(im)


def save(arr, path):
    Image.fromarray(np.concatenate(arr, 1).astype(np.uint8)).save(path, quality=85)


def gt_masks(i):
    g = gt_instances(i)
    return {k: rs(g == k) for k in np.unique(g) if k and 1500 <= (g == k).sum() <= 0.3 * g.size}


for i in FRAMES:
    # --- seg: [predicted masks | ground-truth instances]
    m = np.load(OUT / f"seg/{i}.npz")["masks"]
    det = json.load(open(OUT / f"seg/{i}.json"))
    a = small(i)
    for n, (mk, d) in enumerate(zip(m, det)):
        a = blend(a, rs(mk), COL[n])
    a = Image.fromarray(a.astype(np.uint8))
    dr = ImageDraw.Draw(a)
    for d in det:
        b = [x * 0.8 for x in d["box"]]
        dr.rectangle(b, outline=(255, 0, 0)); dr.text((b[0] + 2, b[1] + 2), f'{d["label"]} {d["score"]:.2f}', fill=(255, 255, 0))
    g = small(i)
    for k, mk in gt_masks(i).items():
        g = blend(g, mk, COL[k % 4000])
    save([label(np.array(a), "predicted (DINO+SAM)"), label(g, "ground-truth instances")], V / f"seg/{i}.jpg")

    # --- vlm: image with relations text
    p = OUT / f"vlm/{i}.json"
    if p.exists():
        r = json.load(open(p))
        canvas = Image.new("RGB", (W, H), (20, 20, 20))
        dr = ImageDraw.Draw(canvas)
        dr.text((8, 8), "objects: " + ", ".join(r["objects"]), fill=(180, 180, 180))
        for n, (s, pr, o) in enumerate(r["relations"]):
            dr.text((8, 40 + 18 * n), f"{s}  --{pr}-->  {o}", fill=(255, 255, 0))
        save([small(i), np.array(canvas)], V / f"vlm/{i}.jpg")

# --- flow: [frame a | frame b: GT outline (green), pred-flow warp (red), GT-pose warp (blue) | EPE heatmap]
for a_, b_ in zip(FRAMES[:-1], FRAMES[1:]):
    f = np.load(OUT / f"flow/{a_}_{b_}.npz")
    d1 = depth(a_)
    ga, gb = gt_masks(a_), gt_masks(b_)
    A, B = small(a_), small(b_)
    for k, mk in ga.items():
        if k not in gb:
            continue
        A = blend(A, mk, (0, 255, 0), 0.4)
        B = outline(B, gb[k], (0, 255, 0))
        B = outline(B, warp(mk, d1, f["sf"]), (255, 0, 0))
        B = outline(B, warp(mk, d1, f["gt"]), (0, 120, 255))
    e = np.linalg.norm(f["sf"] - f["gt"], axis=-1)
    heat = colormaps["magma"]((e / 0.3).clip(0, 1))[..., :3] * 255
    heat[~f["valid"]] = 40
    save([label(A, f"frame {a_}: GT objects"), label(B, f"frame {b_}: green=GT red=pred flow blue=pose"),
          label(heat, "flow error (0-0.3 m), grey=no GT")], V / f"flow/{a_}_{b_}.jpg")

sec = lambda t, d, names, note: f"<h2>{t}</h2><p>{note}</p>" + "".join(f'<div><b>{n}</b><br><img src="{d}/{n}.jpg" style="max-width:100%"></div>' for n in names)
vl = [i for i in FRAMES if (V / f"vlm/{i}.jpg").exists()]
fl = [f"{a}_{b}" for a, b in zip(FRAMES[:-1], FRAMES[1:])]
html = ("<html><body style='background:#111;color:#ddd;font-family:sans-serif'><h1>flowgraph tests</h1>"
        + sec("Segmentation", "seg", FRAMES, "Left: DINO base + SAM (score >= 0.3). Right: ground-truth instances.")
        + sec("Scene flow / object identity", "flow", fl, "Middle: does the warped mask (red = predicted flow, blue = pose) land on the true object (green)?")
        + sec("VLM relations", "vlm", vl, "Qwen relations between the detected objects.") + "</body></html>")
open(V / "index.html", "w").write(html)
print("wrote", V / "index.html")
