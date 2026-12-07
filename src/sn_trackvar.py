"""Tracker variants on Option B detections (consecutive 0.5 s frames of the DENSE scenes). Does a change in the linking rule reduce ID fragmentation?
  base    : sn_graph.py rule (warp the last mask with a direct flow, IoU >= .3, Hungarian, re-link up to 3 frames back)
  none    : same without flow (mask stays where it was)
  iomin   : link score = max(IoU, .75 * intersection / smaller mask)  -> a small partial mask inside the old mask still links
  bestref : warp the track's reference mask (the last mask unless the new one is < half its area, then the older bigger mask is kept; max 8 frames old)
  gap8    : re-link up to 8 frames back
  relink  : a track lost for 4-40 frames is matched to an unmatched new detection by colour histogram + same label (>= .6)
  combo   : iomin + bestref + gap8 + relink
Metrics per variant (tracks seen >= 2 frames): tracks per covered GT object (1.0 = no fragmentation), purity, total tracks.
Usage: python sn_trackvar.py [LIMIT_SCENES]"""
import json, os, sys, time
from collections import Counter, defaultdict
import numpy as np, cv2
from scipy.optimize import linear_sum_assignment
from sn_common import *
from sn_flowlib import iou, splat

DENSE = DEV[::2]
VARS = {"base": {}, "none": dict(flow=False), "iomin": dict(iomin=True), "bestref": dict(bestref=True), "gap8": dict(maxgap=8), "relink": dict(relink=True),
        "combo": dict(iomin=True, bestref=True, maxgap=8, relink=True),
        "safe": dict(iomin=True, maxgap=8), "relink_hi": dict(relink=True, hthr=0.8), "safe_relink_hi": dict(iomin=True, maxgap=8, relink=True, hthr=0.8),
        "safe_relink_vhi": dict(iomin=True, maxgap=8, relink=True, hthr=0.9)}
if os.environ.get("TV_VARS"): VARS = {k: VARS[k] for k in os.environ["TV_VARS"].split(",")}       # run only some variants (results go to TV_OUT)
DEF = dict(flow=True, maxgap=3, thr=0.3, iomin=False, bestref=False, refmax=8, relink=False, relink_max=40, hthr=0.6)


def hist(img, m):
    h = cv2.calcHist([cv2.cvtColor(img, cv2.COLOR_RGB2HSV)], [0, 1], m.astype(np.uint8), [16, 8], [0, 180, 0, 256]).flatten(); return h / (h.sum() + 1e-9)


def run(dets, imgs, fl, cfg):
    """dets[i] = [(label, mask)] -> assign[i][b] = track id"""
    tracks, assign = [], []
    for i in range(len(dets)):
        D = dets[i]; a_i = [None] * len(D); used = set()
        cand = [t for t in tracks if 1 <= i - t["last_i"] <= cfg["maxgap"]]
        if cand and D:
            S = np.zeros((len(cand), len(D)))
            for a, t in enumerate(cand):
                si, sm = (t["ref_i"], t["ref_m"]) if cfg["bestref"] and i - t["ref_i"] <= cfg["refmax"] else (t["last_i"], t["last_m"])
                pm = splat(sm, fl(si, i)) if cfg["flow"] else sm; ap = pm.sum()
                for b, (_, m) in enumerate(D):
                    v = iou(pm, m)
                    if cfg["iomin"]: v = max(v, 0.75 * float((pm & m).sum() / max(min(ap, m.sum()), 1)))
                    S[a, b] = v
            for a, b in zip(*linear_sum_assignment(-S)):
                if S[a, b] >= cfg["thr"]: used.add(b); upd(cand[a], i, D[b], b, cfg, imgs); a_i[b] = cand[a]["id"]
        if cfg["relink"] and D:
            free = [b for b in range(len(D)) if b not in used]
            lost = [t for t in tracks if cfg["maxgap"] < i - t["last_i"] <= cfg["relink_max"] and t["nyu"] > 0]
            if free and lost:
                S = np.zeros((len(lost), len(free)))
                for a, t in enumerate(lost):
                    for c, b in enumerate(free):
                        if word_to_nyu(D[b][0]) == t["nyu"]: S[a, c] = np.minimum(t["hist"] / t["n"], hist(imgs[i], D[b][1])).sum()
                for a, c in zip(*linear_sum_assignment(-S)):
                    if S[a, c] >= cfg["hthr"]: used.add(free[c]); upd(lost[a], i, D[free[c]], free[c], cfg, imgs); a_i[free[c]] = lost[a]["id"]
        for b, (l, m) in enumerate(D):
            if b not in used:
                tracks.append(dict(id=len(tracks) + 1, last_i=i, last_m=m, ref_i=i, ref_m=m, ref_a=int(m.sum()), labels=[l], seen=[], hist=np.zeros(128), n=0, nyu=0)); upd(tracks[-1], i, (l, m), b, cfg, imgs, new=True); a_i[b] = tracks[-1]["id"]
        assign.append(a_i)
    return tracks, assign


def upd(t, i, det, b, cfg, imgs, new=False):
    l, m = det
    if not new: t["labels"].append(l)
    t["last_i"], t["last_m"] = i, m; a = int(m.sum())
    if new or a >= 0.5 * t["ref_a"] or i - t["ref_i"] > cfg["refmax"]: t["ref_i"], t["ref_m"], t["ref_a"] = i, m, a
    if cfg["relink"]: t["hist"] = t["hist"] + hist(imgs[i], m); t["n"] += 1
    t["nyu"] = word_to_nyu(Counter(t["labels"]).most_common(1)[0][0])
    t["seen"].append((i, b))


def main():
    import torch
    sys.path.insert(0, str(ROOT / "src")); from waft_flow import load_waft, flow
    wm = load_waft("cuda"); scenes = DENSE[:int(sys.argv[1])] if len(sys.argv) > 1 else DENSE
    TAG = os.environ.get("TV_OUT", "trackvar"); P = CMP.parent / TAG; P.mkdir(exist_ok=True); t0 = time.time()
    for s in scenes:
        if (P / f"{s}.json").exists(): continue
        fr = frames_of(s); n = len(fr); imgs = [np.array(rgb(s, f)) for f in fr]; dets, gtb = [], []
        gts = [gt(s, f) for f in fr]
        for i, f in enumerate(fr):
            ms, labs, sc, _ = load_pred("vlm_sam3", s, f); keep = []
            for j in range(len(ms)):
                if ms[j].sum() >= MIN_AREA and all(iou(ms[j], k[1]) < 0.7 for k in keep): keep.append((str(labs[j]).lower().strip(), ms[j]))
            dets.append(keep)
            ins, info = gts[i]; objs = [g for g, (nn, a) in info.items() if a >= MIN_AREA and nn > 0 and nn not in STRUCT]; row = []
            for l, m in keep:
                best, bi = 0, None
                for g in objs:
                    v = iou(m, ins == g)
                    if v > best: best, bi = v, g
                row.append(bi if best > 0.5 else None)
            gtb.append(row)
        ngt = len({g for ins, info in gts for g, (nn, a) in info.items() if a >= MIN_AREA and nn > 0 and nn not in STRUCT})
        fc = {}
        def fl(a, b):
            if (a, b) not in fc: fc[(a, b)] = flow(wm, imgs[a], imgs[b]).cpu().numpy()
            return fc[(a, b)]
        out = {"frames": n, "gt_objects": ngt, "variants": {}}
        for name, over in VARS.items():
            cfg = {**DEF, **over}; tracks, assign = run(dets, imgs, fl, cfg)
            keep_t = {t["id"] for t in tracks if len(t["seen"]) >= 2}; votes = defaultdict(Counter)
            for i in range(n):
                for b, tid in enumerate(assign[i]):
                    if tid in keep_t and gtb[i][b] is not None: votes[tid][gtb[i][b]] += 1
            frag = defaultdict(set); pure = tot = 0
            for tid, v in votes.items(): g = v.most_common(1)[0][0]; frag[g].add(tid); pure += v[g]; tot += sum(v.values())
            out["variants"][name] = dict(tracks=len(keep_t), covered=len(frag), tracks_per_gt=float(np.mean([len(x) for x in frag.values()])) if frag else None, pure=pure, tot=tot,
                                         fragments=sum(len(x) for x in frag.values()))
        json.dump(out, open(P / f"{s}.json", "w")); print(s, n, "frames", round(time.time() - t0), "s", {k: (v["tracks"], round(v["tracks_per_gt"] or 0, 2)) for k, v in out["variants"].items()}, flush=True)
        fc.clear()
    agg = {}
    for p in sorted(P.glob("scene*.json")):
        d = json.load(open(p))
        for k, v in d["variants"].items():
            a = agg.setdefault(k, dict(tracks=0, covered=0, fragments=0, pure=0, tot=0)); [a.__setitem__(x, a[x] + v[x]) for x in a]
    res = {k: dict(tracks=a["tracks"], gt_covered=a["covered"], tracks_per_gt=a["fragments"] / max(a["covered"], 1), purity=a["pure"] / max(a["tot"], 1)) for k, a in agg.items()}
    json.dump(res, open(CMP / f"results_{TAG}.json", "w"), indent=1)
    for k, r in res.items(): print(f"{k:8s} tracks {r['tracks']:4d}  GT covered {r['gt_covered']:3d}  tracks per GT {r['tracks_per_gt']:.2f}  purity {r['purity']:.3f}")


if __name__ == "__main__":
    main()
