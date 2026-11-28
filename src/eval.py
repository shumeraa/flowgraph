"""CPU metrics on the outputs of seg.py, flow.py and vlm.py (run after the jobs finish)."""
import json
from itertools import combinations
import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing
from common import FRAMES, OUT, H, W, depth, gt_instances, intrinsics

K = intrinsics()
uu, vv = np.meshgrid(np.arange(W), np.arange(H))




def load_masks_full(i):
    """Predicted masks at 480x640 and their labels."""
    m = np.load(OUT / f"seg/{i}.npz")["masks"]
    return list(m), [d["label"] for d in json.load(open(OUT / f"seg/{i}.json"))]


def warp(mask, d1, flow):
    """Move the mask's pixels by their 3D flow (cam-b axes) and re-project into frame b."""
    p = np.stack([(uu - K[0, 2]) * d1 / K[0, 0], (vv - K[1, 2]) * d1 / K[1, 1], d1], -1) + flow
    sel = mask & (d1 > 0) & (p[..., 2] > 0)
    u = np.round(p[..., 0] * K[0, 0] / p[..., 2] + K[0, 2])[sel].astype(int)
    v = np.round(p[..., 1] * K[1, 1] / p[..., 2] + K[1, 2])[sel].astype(int)
    k = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    out = np.zeros((H, W), bool)
    out[v[k], u[k]] = True
    return binary_closing(out, iterations=2)


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def gt_masks(i, min_area=1500):
    g = gt_instances(i)
    return {k: g == k for k in np.unique(g) if k != 0 and (g == k).sum() >= min_area}


print("== Segmentation (Grounding DINO + SAM) vs GT mesh instances (area >= 1500 px)")
rec, prec = [], []
for i in FRAMES:
    pm, _ = load_masks_full(i)
    gm = list(gt_masks(i).values())
    best = [max([iou(g, p) for p in pm], default=0) for g in gm]
    rec += [x > 0.5 for x in best]
    prec += [max([iou(p, g) for g in gm], default=0) > 0.5 for p in pm]
print(f"  GT objects found (IoU>0.5): {np.mean(rec):.0%} of {len(rec)}   predicted masks matching a GT object: {np.mean(prec):.0%} of {len(prec)}")

print("\n== Scene flow (ZeroMSF vs pose+depth ground truth, static scene), metres")
epe, base = [], []
ident = {"pred flow": [], "GT-pose flow": [], "no motion": []}
for a, b in zip(FRAMES[:-1], FRAMES[1:]):
    f = np.load(OUT / f"flow/{a}_{b}.npz")
    v = f["valid"]
    epe.append(np.linalg.norm(f["sf"] - f["gt"], axis=-1)[v].mean()); base.append(np.linalg.norm(f["gt"], axis=-1)[v].mean())
    # identity: warp each GT instance of frame a and compare with the SAME instance id in frame b
    ga, gb = gt_masks(a), gt_masks(b)
    d1 = depth(a)
    for k, m in ga.items():
        if k not in gb:
            continue
        m = np.array(Image.fromarray(m).resize((W, H), Image.NEAREST))
        t = np.array(Image.fromarray(gb[k]).resize((W, H), Image.NEAREST))
        for name, fl in [("pred flow", f["sf"]), ("GT-pose flow", f["gt"]), ("no motion", 0 * f["gt"])]:
            ident[name].append(iou(warp(m, d1, fl), t))
print(f"  EPE {np.mean(epe):.3f} m   zero-flow baseline {np.mean(base):.3f} m   ({len(epe)} consecutive pairs)")
print("\n== Object identity: IoU of warped GT instance (frame t) vs the same instance (frame t+1)")
for k, x in ident.items():
    print(f"  {k:12s} mean IoU {np.mean(x):.2f}   kept (IoU>0.3) {np.mean(np.array(x) > 0.3):.0%}   n={len(x)}")

print("\n== VLM relations: cross-frame consistency (same object pair, same predicate)")
rel = {}
for i in FRAMES:
    p = OUT / f"vlm/{i}.json"
    if p.exists():
        rel[i] = {(s, o): pr for s, pr, o in json.load(open(p))["relations"]}
        print(f"  frame {i}: {len(rel[i])} relations")
agree = tot = 0
for a, b in zip(FRAMES[:-1], FRAMES[1:]):
    for k in set(rel.get(a, {})) & set(rel.get(b, {})):
        tot += 1; agree += rel[a][k] == rel[b][k]
print(f"  pairs seen in two consecutive frames: {tot}; same predicate: {agree}" + (f" ({agree / tot:.0%})" if tot else ""))
