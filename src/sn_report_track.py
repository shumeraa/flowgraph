"""Summarise out/track/rows.json -> out/track/summary.json + out/report/track_*.png"""
import json
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sn_common import OUT
from sn_track_stats import auc
rows = json.load(open(OUT / "track/rows.json")); O = OUT / "report"
g = lambda e, **kw: [r for r in rows if r["exp"] == e and all(r.get(k) == v for k, v in kw.items())]
m = lambda xs: float(np.mean(xs)) if len(xs) else float("nan")
S = {}
# exp1: gap-1 warp IoU
e1 = [r for r in g("1") if "iou_w" in r]
for nm, sel in (("objects", [r for r in e1 if not r["struct"]]), ("structure", [r for r in e1 if r["struct"]])):
    S[f"gap1_{nm}"] = dict(n=len(sel), waft=m([r["iou_w"] for r in sel]), none=m([r["iou_0"] for r in sel]),
                           waft_gt50=m([r["iou_w"] > .5 for r in sel]), none_gt50=m([r["iou_0"] > .5 for r in sel]))
# by visible-area ratio (objects)
bins = [(0, .5, "<50% visible"), (.5, .8, "50-80%"), (.8, 1.25, "stable"), (1.25, 99, "growing")]
S["by_ratio"] = {lab: dict(n=len([r for r in e1 if not r["struct"] and lo <= r["ratio"] < hi]),
                           waft=m([r["iou_w"] for r in e1 if not r["struct"] and lo <= r["ratio"] < hi]),
                           none=m([r["iou_0"] for r in e1 if not r["struct"] and lo <= r["ratio"] < hi])) for lo, hi, lab in bins}
# exp2 / 3a: assignment accuracy
S["assign_gap1"] = {k: m([r["ok"] for r in g("2", method=k, struct=False)]) for k in ("none", "waft", "hist", "waft+hist")}
S["assign_gap1_n"] = len(g("2", method="none", struct=False))
S["gap_k"] = {}
for k in (2, 3, 4):
    e3 = g("3", k=k); a = g("3a", k=k)
    S["gap_k"][k] = dict(n=len(e3), iou={n: m([r[f"iou_{n}"] for r in e3 if not r["struct"]]) for n in ("0", "chain", "direct")},
                         acc={n: m([r["ok"] for r in a if r["method"] == n]) for n in ("none", "chain", "direct", "hist")})
# exp4: occlusion detection (objects): does predicted visibility identify objects that mostly vanish?
e4 = [r for r in g("1") if not r["struct"]]
lost = [r["ratio"] < .5 for r in e4]
S["occlusion"] = dict(n=len(e4), frac_lost=m(lost), auc_fb=auc([-r["vis_fb"] for r in e4], lost), auc_inframe=auc([-r["vis_in"] for r in e4], lost))
# exp5: re-entry
S["reentry"] = {}
for k in (2, 3, 4, "all"):
    sel = lambda n: [r for r in g("5", method=n) if k == "all" or r["k"] == k]
    S["reentry"][str(k)] = dict(n=len(sel("none")), chance=m([1 / r["nc"] for r in sel("none")]), **{n: m([r["ok"] for r in sel(n)]) for n in ("none", "chain", "direct", "hist", "direct+hist")})
json.dump(S, open(OUT / "track/summary.json", "w"), indent=1)
C = {"none": "#9aa0a6", "waft": "#1f77b4", "hist": "#e8a33d", "waft+hist": "#5aa469", "chain": "#1f77b4", "direct": "#6bb3e8", "direct+hist": "#5aa469"}
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
a = ax[0]; labs = list(S["by_ratio"]); x = np.arange(len(labs))
a.bar(x - .2, [S["by_ratio"][l]["none"] for l in labs], .4, color=C["none"], label="no motion"); a.bar(x + .2, [S["by_ratio"][l]["waft"] for l in labs], .4, color=C["waft"], label="WAFT warp")
a.set_xticks(x); a.set_xticklabels([f"{l}\n(n={S['by_ratio'][l]['n']})" for l in labs], fontsize=8); a.set_title("Same-instance IoU, 0.5 s step\nby how much of the object stays visible", fontsize=10); a.legend(fontsize=8)
a = ax[1]; ks = [2, 3, 4]; x = np.arange(4)
a.plot([1] + ks, [S["gap1_objects"]["none"]] + [S["gap_k"][k]["iou"]["0"] for k in ks], "o-", color=C["none"], label="no motion")
a.plot([1] + ks, [S["gap1_objects"]["waft"]] + [S["gap_k"][k]["iou"]["chain"] for k in ks], "o-", color=C["chain"], label="WAFT chained")
a.plot([1] + ks, [S["gap1_objects"]["waft"]] + [S["gap_k"][k]["iou"]["direct"] for k in ks], "o--", color=C["direct"], label="WAFT direct")
a.set_xticks([1, 2, 3, 4]); a.set_xlabel("gap (frames of 0.5 s)"); a.set_ylabel("mean IoU"); a.set_title("Warp quality vs gap (objects)", fontsize=10); a.legend(fontsize=8); a.set_ylim(0, 1)
a = ax[2]; r = S["reentry"]["all"]; ms = ["none", "chain", "direct", "hist", "direct+hist"]
a.bar(range(5), [r[n] for n in ms], color=[C[n] for n in ms]); a.axhline(r["chance"], color="k", ls=":", lw=1); a.text(4.4, r["chance"] + .01, "chance", ha="right", fontsize=8)
a.set_xticks(range(5)); a.set_xticklabels(["no motion", "WAFT\nchained", "WAFT\ndirect", "colour\nhist", "direct\n+hist"], fontsize=8); a.set_ylim(0, 1)
a.set_title(f"Re-entry: top-1 re-identification\n(n={r['n']} events, gaps 2-4 frames)", fontsize=10)
for a in ax:
    for s in ("top", "right"): a.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(O / "track_metrics.png", dpi=130)
print(json.dumps(S, indent=1))
