"""Charts for the follow-up report -> out/report2/{bsweep.png, tracker.png}"""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sn_common import *
O = OUT / "report2"; O.mkdir(exist_ok=True)
R = json.load(open(CMP / "results_bimprove.json")); T = json.load(open(CMP / "results_temporal.json"))
V = json.load(open(CMP / "results_trackvar.json"))
try: V.update(json.load(open(CMP / "results_trackvar2.json")))
except FileNotFoundError: pass
BLUE, GREY, ORG = "#1f77b4", "#8a8f98", "#e8a33d"

# 1. recall vs precision of every B variant (two frame sets, so two panels)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
P1 = [("vlm_sam3", "B (baseline)"), ("b_pass2", "2nd VLM call\\n(missed objects)"), ("b_tiles", "zoom tiles\\n(5 calls)"), ("filt_sam85", "drop SAM\\nscore < .85"),
      ("filt_sam92", "drop SAM\\nscore < .92"), ("b_multi", "best of 3\\nSAM masks"), ("b_pt", "box + point")]
P2 = [("base", "B (baseline)"), ("fill_any", "fill from\\neither neighbour"), ("fill_both", "fill, both\\nneighbours"), ("filter", "keep only if a\\nneighbour agrees"), ("filter+fill_both", "filter + fill\\n(both)")]
off = {"vlm_sam3": (8, 6), "b_pass2": (8, 4), "b_tiles": (-62, -26), "filt_sam85": (6, 6), "filt_sam92": (6, 4), "b_multi": (8, -14), "b_pt": (-10, -30),
       "base": (8, 6), "fill_any": (8, 2), "fill_both": (8, -22), "filter": (-8, 8), "filter+fill_both": (9, -14)}
for a, src, pts, ttl in ((ax[0], R, P1, "B variants, 400 frames of 20 scenes"), (ax[1], T, P2, "Using neighbouring frames, 200 frames of 10 scenes")):
    for k, lab in pts:
        r = src[k]; base = k in ("vlm_sam3", "base")
        a.scatter(r["recall"], r["precision"], s=90 if base else 55, color=BLUE if base else GREY, zorder=3, edgecolor="white")
        a.annotate(lab.replace("\\n", "\n"), (r["recall"], r["precision"]), textcoords="offset points", xytext=off.get(k, (6, 4)), fontsize=8.5, color="#1d2125")
    a.set_xlabel("Recall (objects found)"); a.set_ylabel("Precision (masks that are real)"); a.set_title(ttl, fontsize=11)
    a.grid(alpha=.25)
    for s in ("top", "right"): a.spines[s].set_visible(False)
ax[0].set_xlim(0.44, 0.58); ax[0].set_ylim(0.48, 0.65); ax[1].set_xlim(0.52, 0.65); ax[1].set_ylim(0.47, 0.62)
plt.tight_layout(); plt.savefig(O / "bsweep.png", dpi=130); plt.close()

# 2. tracker variants (horizontal bars, so the long names do not collide): IDs per real object (lower is better) and purity
names = {"none": "no flow", "base": "base rule (as before)", "iomin": "overlap-aware matching", "bestref": "keep best reference mask", "gap8": "re-link up to 8 frames back",
         "safe": "overlap-aware + 8 frames", "relink": "colour + label relink (0.6)", "relink_hi": "colour + label relink (0.8)", "safe_relink_hi": "overlap-aware + 8 frames + relink (0.8)",
         "safe_relink_vhi": "overlap-aware + 8 frames + relink (0.9)", "combo": "all four, relink at 0.6"}
ks = [k for k in names if k in V]; y = list(range(len(ks)))[::-1]
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
for a, m, ttl, fmt, lim in ((ax[0], "tracks_per_gt", "IDs per real object (1.0 is ideal, lower is better)", "{:.2f}", (0, 4.2)), (ax[1], "purity", "Purity: share of detections on the right object", "{:.3f}", (0.7, 1.03))):
    v = [V[k][m] for k in ks]; cols = [BLUE if k == "base" else (GREY if k == "none" else ORG) for k in ks]
    a.barh(y, v, color=cols, height=.65); a.set_title(ttl, fontsize=11); a.set_xlim(*lim)
    for yy, x in zip(y, v): a.text(x + (0.04 if m == "tracks_per_gt" else 0.003), yy, fmt.format(x), va="center", fontsize=8.5)
    for s_ in ("top", "right"): a.spines[s_].set_visible(False)
ax[0].set_yticks(y); ax[0].set_yticklabels([names[k] for k in ks], fontsize=9)
plt.tight_layout(); plt.savefig(O / "tracker.png", dpi=130); plt.close(); print("ok", ks)
