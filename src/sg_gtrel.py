"""GT relations for a ScanNet scene, from the 3D annotations (used only for scoring; the pipeline never sees them).
Instances = aggregation groups (objectId). 2D instance image value = objectId + 1 (checked: 97% label agreement on 5 dev scenes).
Points are mesh vertices in the gravity-aligned frame (scene.txt axisAlignment, z up). Structural (wall/floor/ceiling) are excluded.
View-independent relations only: on, under, inside, next to (front/behind depend on the camera and are not scored).

v2 (default) uses the points, not only boxes, because v1's boxes got support wrong: a pillow on a sofa seat is below the top of the
sofa's box (the backrest), so v1 called it 'inside'; a computer tower under a desk was 'inside' too, and v1 had no real 'under'.
Footprint = the 5 cm xy cells holding an object's points (grown by one cell).
  on(A,B)     : A does not stand on the floor (bottom >= FLOOR_GAP above it) and B has points in [A bottom - ON_BELOW, A bottom + ON_ABOVE]
                under >= COVER of A's footprint (B holds A up).
  under(A,B)  : B has points above A's top (up to UNDER_MAX higher) over >= COVER of A's footprint, A's top is below B's top, and A is not
                on B. Also true when B is on A (mirror of on).
  inside(A,B) : >= IN_FRAC of A's points in B's box, and B covers A from above (>= COVER) or B is an open container (trash can, box, ...).
  next to     : as v1: footprint boxes closer than NEAR, vertical ranges overlap, and no on/under/inside between the two.
A pair can hold several relations (books on and inside a bookshelf); a prediction is right if it is any of them.
v3 (--v3, writes out/sg_gt3/; added 2026-12-26 after looking at Replica results, v2 stays the default) = v2 plus:
  on(A,rug or mat) does not need A above FLOOR_GAP; an indoor plant on a vase / pot / plant stand is also inside it.
v1 (--v1) is kept for comparison: out/sg_gt/. v2 writes out/sg_gt2/.
Usage: python sg_gtrel.py scene0318_00 [--v1]   |   python sg_gtrel.py scene0318_00 check"""
import json, sys
import numpy as np
from plyfile import PlyData
from sn_common import SN, SPP, REPLICA, OUT

ON_GAP, ON_OVL, IN_FRAC, NEAR = 0.12, 0.3, 0.8, 0.5           # v1
CELL, COVER, FLOOR_GAP, ON_BELOW, ON_ABOVE, UNDER_MAX = 0.05, 0.3, 0.08, 0.10, 0.06, 1.0
OPEN = {"trash can", "recycling bin", "box", "basket", "bin", "sink", "bathtub", "bucket", "laundry basket", "storage bin", "bowl", "tray"}
STRUCTURAL = {"wall", "floor", "ceiling"}
FLAT, PLANT, HOLDER = {"rug", "mat"}, {"indoor plant", "flower"}, {"vase", "pot", "plant stand"}     # v3


def load(scene):
    if REPLICA:                                                    # Replica: habitat mesh_semantic.ply, per-face object_id, z up; one "segment" per object
        raw = SN / "raw/data" / scene / "habitat"; ply = PlyData.read(str(raw / "mesh_semantic.ply"))
        v = ply["vertex"]; P = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
        up = -np.array(json.load(open(raw / "info_semantic.json"))["gravity_dir"], float); up /= np.linalg.norm(up)
        ax = np.cross(up, [0, 0, 1.0]); sn, cs = np.linalg.norm(ax), up[2]                       # rotate so gravity is -z (room_2 is tilted ~9 deg)
        if sn > 1e-6:
            k = ax / sn; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); Rg = np.eye(3) + sn * K + (1 - cs) * K @ K
            P = P @ Rg.T
        F = ply["face"]; fid = np.asarray(F["object_id"]); seg = np.full(len(P), -1, np.int64)
        for k in range(len(fid)): seg[F["vertex_indices"][k]] = fid[k]
        info = json.load(open(raw / "info_semantic.json")); cls = {c["id"]: c["name"] for c in info["classes"]}
        agg = [dict(objectId=int(o["id"]), label=cls.get(o["class_id"], "undefined").replace("-", " ").lower(), segments=[int(o["id"])])
               for o in info["objects"] if o and cls.get(o["class_id"], "undefined") not in ("undefined", "")]
        return P, seg, agg
    if SPP:                                                        # ScanNet++: laser-scan mesh, already gravity-aligned (z up); same segment format
        raw = SN / "raw/data" / scene / "scans"; ply = PlyData.read(str(raw / "mesh_aligned_0.05.ply"))["vertex"]
        P = np.stack([ply["x"], ply["y"], ply["z"]], 1).astype(np.float64)
        anno = json.load(open(raw / "segments_anno.json")); agg = anno["segGroups"] if isinstance(anno, dict) else anno
        agg = [dict(g, objectId=int(g.get("objectId", g.get("id"))), label=str(g["label"]).strip().lower()) for g in agg
               if str(g["label"]).strip().lower() not in {"remove", "split", "unknown", "ignore"}]     # same placeholders as spp_data.IGNORE_LABELS
        return P, np.array(json.load(open(raw / "segments.json"))["segIndices"]), agg
    raw = SN / "raw/scans" / scene
    ply = PlyData.read(str(raw / f"{scene}_vh_clean_2.ply"))["vertex"]
    P = np.stack([ply["x"], ply["y"], ply["z"]], 1).astype(np.float64)
    A = np.array([float(x) for x in next(l for l in open(raw / f"{scene}.txt") if l.startswith("axisAlignment")).split("=")[1].split()]).reshape(4, 4)
    P = P @ A[:3, :3].T + A[:3, 3]
    seg = np.array(json.load(open(raw / f"{scene}_vh_clean_2.0.010000.segs.json"))["segIndices"])
    agg = json.load(open(raw / f"{scene}_vh_clean.aggregation.json"))["segGroups"]
    return P, seg, agg


def objects(scene, with_points=False):
    P, seg, agg = load(scene); out = {}
    for g in agg:
        m = np.isin(seg, g["segments"])
        if m.sum() < 30: continue
        q = P[m]; lo, hi = np.percentile(q, 2, 0), np.percentile(q, 98, 0)   # robust to stray vertices
        out[g["objectId"] + 1] = dict(label=g["label"], lo=lo.tolist(), hi=hi.tolist(), n=int(m.sum()), **({"pts": q} if with_points else {}))
    return out


# ---- v1: boxes only (kept for comparison) ----
def relations(obs, structural):
    ids = [i for i, o in obs.items() if o["label"] not in structural]; rels = set()
    for a in ids:
        la, ha = np.array(obs[a]["lo"]), np.array(obs[a]["hi"]); fa = max((ha[0] - la[0]) * (ha[1] - la[1]), 1e-6)
        for b in ids:
            if a == b: continue
            lb, hb = np.array(obs[b]["lo"]), np.array(obs[b]["hi"])
            ox, oy = min(ha[0], hb[0]) - max(la[0], lb[0]), min(ha[1], hb[1]) - max(la[1], lb[1])
            ovl = max(ox, 0) * max(oy, 0) / fa
            if abs(la[2] - hb[2]) < ON_GAP and ovl >= ON_OVL: rels.add((a, "on", b)); rels.add((b, "under", a)); continue
            inter = np.clip(np.minimum(ha, hb) - np.maximum(la, lb), 0, None).prod()
            if inter / max(np.prod(ha - la), 1e-6) >= IN_FRAC: rels.add((a, "inside", b)); continue
    pairs = {(min(s, o), max(s, o)) for s, _, o in rels}
    for a in ids:
        la, ha = np.array(obs[a]["lo"]), np.array(obs[a]["hi"])
        for b in ids:
            if a >= b or (a, b) in pairs: continue
            lb, hb = np.array(obs[b]["lo"]), np.array(obs[b]["hi"])
            gx, gy = max(la[0] - hb[0], lb[0] - ha[0], 0), max(la[1] - hb[1], lb[1] - ha[1], 0)
            if np.hypot(gx, gy) < NEAR and min(ha[2], hb[2]) - max(la[2], lb[2]) > 0: rels.add((a, "next to", b))
    return sorted(rels)


# ---- v2: points ----
def cells(q, grow=True):
    c = {(int(x), int(y)) for x, y in np.floor(q[:, :2] / CELL)}
    return {(x + dx, y + dy) for x, y in c for dx in (-1, 0, 1) for dy in (-1, 0, 1)} if grow else c




def relations2(obs, floor_z, v3=False):
    ids = [i for i, o in obs.items() if o["label"] not in STRUCTURAL]
    lo = {i: np.array(obs[i]["lo"]) for i in ids}; hi = {i: np.array(obs[i]["hi"]) for i in ids}
    foot = {i: cells(obs[i]["pts"], grow=False) for i in ids}
    rels = set()
    for a in ids:
        fa = foot[a]
        for b in ids:
            if a == b: continue
            if lo[b][0] > hi[a][0] + 0.1 or hi[b][0] < lo[a][0] - 0.1 or lo[b][1] > hi[a][1] + 0.1 or hi[b][1] < lo[a][1] - 0.1: continue   # footprints apart
            q = obs[b]["pts"]
            if lo[a][2] - floor_z >= FLOOR_GAP or (v3 and obs[b]["label"] in FLAT and obs[a]["label"] not in FLAT):                                     # on: B has a surface just below A, and is not beside A there
                near = q[np.all((q[:, :2] >= lo[a][:2] - 0.15) & (q[:, :2] <= hi[a][:2] + 0.15), 1)]
                band = near[(near[:, 2] >= lo[a][2] - ON_BELOW) & (near[:, 2] <= lo[a][2] + ON_ABOVE)]
                side = near[(near[:, 2] > lo[a][2] + ON_ABOVE) & (near[:, 2] < hi[a][2] - 0.02)]   # B next to/behind A at A's height
                sup = (fa & cells(band)) - (cells(side, grow=False) if len(side) else set())
                if len(sup) / len(fa) >= COVER: rels.add((a, "on", b)); rels.add((b, "under", a))
            above = q[(q[:, 2] >= hi[a][2] - 0.02) & (q[:, 2] <= hi[a][2] + UNDER_MAX)]
            covered = len(above) and len(fa & cells(above)) / len(fa) >= COVER
            if covered and hi[a][2] < hi[b][2] and (a, "on", b) not in rels: rels.add((a, "under", b))
            pa = obs[a]["pts"]; inbox = np.all((pa >= lo[b] - 0.02) & (pa <= hi[b] + 0.02), 1).mean()
            if inbox >= IN_FRAC and (covered or obs[b]["label"] in OPEN): rels.add((a, "inside", b))
    if v3:
        for s, r, o in list(rels):
            p, h = (s, o) if r == "on" else (o, s) if r == "under" else (None, None)
            if p and obs[p]["label"] in PLANT and obs[h]["label"] in HOLDER: rels.add((p, "inside", h))
    pairs = {(min(s, o), max(s, o)) for s, _, o in rels}
    for a in ids:
        for b in ids:
            if a >= b or (a, b) in pairs: continue
            la, ha, lb, hb = lo[a], hi[a], lo[b], hi[b]
            gx, gy = max(la[0] - hb[0], lb[0] - ha[0], 0), max(la[1] - hb[1], lb[1] - ha[1], 0)
            if np.hypot(gx, gy) < NEAR and min(ha[2], hb[2]) - max(la[2], lb[2]) > 0: rels.add((a, "next to", b))
    return sorted(rels)


def build(scene, v1=False, v3=False):
    if v1:
        obs = objects(scene); rels = relations(obs, STRUCTURAL)
    else:
        obs = objects(scene, with_points=True)
        fl = [o["pts"][:, 2] for o in obs.values() if o["label"] == "floor"]
        floor_z = float(np.percentile(np.concatenate(fl), 50)) if fl else float(min(o["lo"][2] for o in obs.values()))
        rels = relations2(obs, floor_z, v3)
        for o in obs.values(): o.pop("pts")
    return dict(scene=scene, version=1 if v1 else 3 if v3 else 2, objects={str(k): v for k, v in obs.items()}, relations=[list(r) for r in rels])


def check(scene, n=3):
    """2D instance value vs aggregation objectId+1: label of the 2D majority vs 3D label (printed)."""
    from sn_common import frames_of, gt
    obs = objects(scene)
    for f in frames_of(scene)[:n]:
        ins, info = gt(scene, f); print(f, [(i, nyu, obs.get(i, {}).get("label")) for i, (nyu, a) in info.items() if a > 3000][:8])


if __name__ == "__main__":
    s = sys.argv[1]
    if len(sys.argv) > 2 and sys.argv[2] == "check": check(s)
    else:
        v1, v3 = "--v1" in sys.argv, "--v3" in sys.argv; g = build(s, v1, v3); d = OUT / ("sg_gt" if v1 else "sg_gt3" if v3 else "sg_gt2"); d.mkdir(parents=True, exist_ok=True)
        json.dump(g, open(d / f"{s}.json", "w"))
        from collections import Counter
        print(s, len(g["objects"]), "objects", len(g["relations"]), "relations", Counter(r[1] for r in g["relations"]))
