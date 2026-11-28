"""Score each vocabulary at several DINO score cuts vs GT instances (CPU)."""
import json
import numpy as np
from common import FRAMES, OUT, gt_instances

CUTS = [0.2, 0.25, 0.3, 0.35, 0.4, 0.5]


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


gt = {i: [g for k in np.unique(gt_instances(i)) if k and (g := gt_instances(i) == k).sum() >= 1500] for i in FRAMES}
print(f"{'vocab':6s} {'cut':>4s} {'recall':>7s} {'precision':>9s} {'F1':>5s} {'masks/frame':>11s}")
for name in ["fixed", "wide", "vlm"]:
    d = OUT / f"seg_{name}"
    if not d.exists():
        continue
    data = {i: (np.load(d / f"{i}.npz")["masks"], [x["score"] for x in json.load(open(d / f"{i}.json"))]) for i in FRAMES}
    for c in CUTS:
        hit, found, good, n = 0, 0, 0, 0
        for i in FRAMES:
            m, sc = data[i]
            pm = [x for x, s in zip(m, sc) if s >= c]
            found += len(gt[i]); n += len(pm)
            hit += sum(max([iou(g, p) for p in pm], default=0) > 0.5 for g in gt[i])
            good += sum(max([iou(p, g) for g in gt[i]], default=0) > 0.5 for p in pm)
        r, p = hit / found, good / max(n, 1)
        print(f"{name:6s} {c:4.2f} {r:7.0%} {p:9.0%} {2 * r * p / max(r + p, 1e-9):5.2f} {n / len(FRAMES):11.1f}")
