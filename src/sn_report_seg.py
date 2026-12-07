"""Charts for the segmentation comparison (SAM 3 versions of A, B, D) -> out/report/seg_metrics.png, seg_examples.png"""
import json
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sn_common import *
R = json.load(open(CMP / "results_sam3.json")); O = OUT / "report"
K = {"sam_vlm3": ("A", "SAM first,\nVLM names\neach mask", "#e8a33d"), "vlm_sam3": ("B", "VLM first,\nSAM per box", "#1f77b4"), "vocab_sam3": ("C", "VLM names,\nSAM per name", "#d6336c")}
fig, ax = plt.subplots(1, 3, figsize=(12, 3.9))
for a, (m, t) in zip(ax, [("recall_obj", "Recall: objects found"), ("precision", "Precision: masks that are real"), ("sc20_acc", "Label accuracy")]):
    v = [R[k][m] for k in K]; a.bar(range(3), v, color=[c for _, _, c in K.values()], width=0.6)
    a.set_xticks(range(3)); a.set_xticklabels([f"{o}\n{d}" for o, d, _ in K.values()], fontsize=9); a.set_ylim(0, 1); a.set_title(t, fontsize=11)
    for i, x in enumerate(v): a.text(i, x + 0.02, f"{x:.2f}", ha="center", fontsize=10)
    for s in ("top", "right"): a.spines[s].set_visible(False)
plt.tight_layout(w_pad=2.5); plt.savefig(O / "seg_metrics.png", dpi=130); plt.close()

# examples: RGB | ground truth | A | B (with the labels each option gave)
import cv2
rng = np.random.default_rng(3); fr = subset(); pick = [fr[i] for i in (45, 210, 330)]
def ov(img, masks, labels=None):
    o = np.array(img).astype(float); cols = []
    for m in masks: c = rng.integers(40, 255, 3); cols.append(c); o[m] = 0.45 * o[m] + 0.55 * c
    o = o.astype(np.uint8)
    for m, l in zip(masks, labels or []):
        ys, xs = np.nonzero(m)
        if len(ys) and l:
            cx, cy = int(xs.mean()), int(ys.mean()); (tw, th), _ = cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(o, (cx - tw // 2 - 2, cy - th - 2), (cx + tw // 2 + 2, cy + 3), (0, 0, 0), -1); cv2.putText(o, l, (cx - tw // 2, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return o
rows = []
for s, f in pick:
    img = rgb(s, f); ins, info = gt(s, f)
    g = [ins == i for i, (n, a) in info.items() if a >= MIN_AREA]
    ma, la, _, _ = load_pred("sam_vlm3", s, f); mb, lb, _, _ = load_pred("vlm_sam3", s, f)
    rows.append(np.concatenate([np.array(img), ov(img, g), ov(img, ma, la), ov(img, mb, lb)], 1))
fig = plt.figure(figsize=(14, 3.6 * 3))
for r, im in enumerate(rows):
    ax_ = fig.add_subplot(3, 1, r + 1); ax_.imshow(im); ax_.axis("off")
    if r == 0:
        for j, t in enumerate(["RGB frame", "Ground truth", "A: SAM first, VLM names each mask", "B: VLM first, SAM per box"]): ax_.text(320 + 640 * j, -12, t, ha="center", fontsize=11)
plt.tight_layout(); plt.savefig(O / "seg_examples.png", dpi=110); plt.close()
print("ok")
