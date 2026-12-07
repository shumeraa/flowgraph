"""Chart for the SAM 3 comparison -> out/report/sam3_pr.png (recall vs precision; SAM 1 hollow, SAM 3 filled) and copies the graph figure."""
import json, shutil
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sn_common import *
A = json.load(open(CMP / "results.json")); B = json.load(open(CMP / "results_sam3.json")); O = OUT / "report"
pairs = {"DINO fixed vocab": ("dino_fixed", "dino_fixed3", "#9aa0a6"), "A: SAM + VLM per mask": ("sam_vlm", "sam_vlm3", "#e8a33d"),
         "B: VLM boxes": ("vlm_sam", "vlm_sam3", "#1f77b4"), "C: VLM vocab + DINO": ("vocab_dino", "vocab_dino3", "#5aa469")}
fig, a = plt.subplots(figsize=(7.4, 4.8))
for n, (k1, k3, c) in pairs.items():
    x1, y1, x3, y3 = A[k1]["precision"], A[k1]["recall_obj"], B[k3]["precision"], B[k3]["recall_obj"]
    a.annotate("", (x3, y3), (x1, y1), arrowprops=dict(arrowstyle="->", color=c, lw=1, alpha=.6))
    a.scatter(x1, y1, s=70, facecolors="none", edgecolors=c, linewidths=1.8); a.scatter(x3, y3, s=70, color=c)
    a.annotate(n, (x3, y3), textcoords="offset points", xytext=(7, -3 if k3 != "vlm_sam3" else 6), fontsize=8.5)
new = {"Text prompts, fixed vocab (no VLM)": ("sam3_fixed", "#7b4ea3"), "D: VLM vocab + text prompts": ("vocab_sam3", "#d6336c"), "B+D (2 calls)": ("B+D", "#222222")}
for n, (k, c) in new.items():
    a.scatter(B[k]["precision"], B[k]["recall_obj"], s=70, marker="D", color=c); a.annotate(n, (B[k]["precision"], B[k]["recall_obj"]), textcoords="offset points", xytext=(7, -3), fontsize=8.5)
a.set_xlabel("Precision"); a.set_ylabel("Recall (labelled objects, IoU>0.5)"); a.set_xlim(0.25, 0.7); a.set_ylim(0.3, 0.68)
for s in ("top", "right"): a.spines[s].set_visible(False)
a.set_title("Hollow = SAM 1, filled = SAM 3 (same VLM outputs); diamonds = SAM 3 text prompts", fontsize=9.5)
plt.tight_layout(); plt.savefig(O / "sam3_pr.png", dpi=130); plt.close()
shutil.copy(OUT / "graph/scene0318_00/tracks.jpg", O / "graph_tracks.jpg")
