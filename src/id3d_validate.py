"""Validate the 3D identity check on annotated objects (dev). 1) registration: with vs without colour-depth extrinsics, using GT masks
0.5 s apart. 2) pairs of pipeline detections that match a GT object: same GT object vs a different GT object of the same predicted type
(M2's real choice) and a different object nearby. Writes out/id3d/validate.json."""
import json, sys
from multiprocessing import Pool
import numpy as np
from sn_common import DEV, OUT, gt, W, H
from id3d import Scene


def load_run(s, v):
    D = OUT / "sg" / s / v; dp = json.load(open(D / "dump.json")); Z = np.load(D / "masks.npz")
    return dp["frames"], lambda i, b: np.unpackbits(Z[f"{i}_{b}"])[:W * H].reshape(H, W).astype(bool)


def reg(s):
    out = {}
    for e in (True, False):
        S = Scene(s, e); fr = sorted(S.pose); v = []
        for a, b in list(zip(fr, fr[1:]))[::max(1, len(fr) // 12)]:
            ia, na = gt(s, a); ib, nb = gt(s, b)
            for g in set(na) & set(nb):
                if na[g][1] > 1500 and nb[g][1] > 1500 and na[g][0] not in (0, 1, 2, 22):
                    r = S.same(a, ia == g, b, ib == g)
                    if r["score"] is not None: v.append(r["score"])
        out["ext" if e else "noext"] = v
    return out


def pairs(s, nmax=250):
    rng = np.random.default_rng(0); fr, mask = load_run(s, "m2"); S = Scene(s); n = len(fr)
    D = [(i, b, d) for i, f in enumerate(fr) for b, d in enumerate(f["dets"]) if d["gt_obj"] is not None]
    P, N, M = [], [], []
    for x in range(len(D)):
        for y in range(x + 1, len(D)):
            (i, _, a), (j, _, b) = D[x], D[y]
            if j == i: continue
            same = a["gt_obj"] == b["gt_obj"]
            if same: P.append((x, y))
            elif a["type"] == b["type"]: N.append((x, y))
            elif j - i <= 3: M.append((x, y))
    out = []
    for kind, L in (("same", P), ("diff_sametype", N), ("diff_other", M)):
        for k in (rng.permutation(len(L))[:nmax] if L else []):
            (i, a, da), (j, b, db) = D[L[k][0]], D[L[k][1]]
            r = S.same(int(fr[i]["frame"]), mask(i, a), int(fr[j]["frame"]), mask(j, b))
            out.append(dict(kind=kind, scene=s, gap=j - i, i=i, a=a, j=j, b=b, type=da["type"], score=r["score"], why=r["why"], fab=r.get("fab"), fba=r.get("fba")))
    return out


if __name__ == "__main__":
    sc = [s for s in (sys.argv[1:] or DEV)]
    with Pool(min(10, len(sc))) as p: R = p.map(reg, sc); Q = sum(p.map(pairs, sc), [])
    for e in ("ext", "noext"):
        v = np.array(sum((r[e] for r in R), [])); print(f"registration {e}: n={len(v)} mean {v.mean():.3f} median {np.median(v):.3f} share>0.5 {(v > .5).mean():.3f}")
    json.dump(Q, open(OUT / "id3d/validate.json", "w"))
    for lo, hi in ((1, 3), (4, 10), (11, 10**6)):
        print(f"-- gap {lo}-{hi} frames")
        for k in ("same", "diff_sametype", "diff_other"):
            q = [x for x in Q if x["kind"] == k and lo <= x["gap"] <= hi]
            if not q: continue
            v = np.array([x["score"] for x in q if x["score"] is not None]); why = {w: sum(x["why"] == w for x in q) for w in ("no depth", "not co-visible", "pose")}
            print(f"  {k:14s} n={len(q)} decided={len(v)} {why} " + " ".join(f">{t}:{(v > t).mean():.3f}" for t in (.1, .2, .3, .4, .5, .6)) if len(v) else f"  {k} n={len(q)} decided=0 {why}")
