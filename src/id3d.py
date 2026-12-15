"""3D identity check (evaluation only): are two masks from two frames of a static scene the same physical thing?
Uses the sensor depth and camera poses, no object annotations, so it also works for objects ScanNet never annotated.

Each mask's pixels are lifted to 3D and projected into the other frame. A point counts only where the other frame really sees it
(inside the image, its depth agrees), so a partial or occluded view is not punished. fab = share of A's co-visible points that
fall in B; fba the other way. score = min(fab, fba): a pillow inside a sofa mask has fab ~ 1 but fba small, so it is not 'same'.
Too few co-visible points (seen from opposite sides, no depth on glass) -> None = cannot tell."""
import json
from functools import lru_cache
import numpy as np
from PIL import Image
from sn_common import EXT, SN, W, H

TOL_ABS, TOL_REL = 0.05, 0.03         # depth agreement: 5 cm or 3% of the distance
FAR = 0.3                             # m: no shared surface and at least this far apart = different objects
MIN_PTS, MIN_COVIS = 150, 0.15        # co-visible points needed (count, and share of the mask's valid-depth points)


@lru_cache(None)
def calib(s, use_ext=True):
    kv = dict((a.strip(), b.strip()) for a, b in (l.split("=", 1) for l in open(SN / "raw/scans" / s / f"{s}.txt") if "=" in l))
    f = lambda k: float(kv[k])
    sx, sy = W / f("colorWidth"), H / f("colorHeight")
    Kc = np.array([f("fx_color") * sx, f("fy_color") * sy, (f("mx_color") + .5) * sx - .5, (f("my_color") + .5) * sy - .5])
    Kd = np.array([f("fx_depth"), f("fy_depth"), f("mx_depth"), f("my_depth")])
    c2d = np.array([float(x) for x in kv["colorToDepthExtrinsics"].split()]).reshape(4, 4) if use_ext and "colorToDepthExtrinsics" in kv else np.eye(4)
    return Kc, Kd, c2d


def proj(P, K):
    z = np.maximum(P[..., 2], 1e-6)
    return np.round(P[..., 0] / z * K[0] + K[2]).astype(int), np.round(P[..., 1] / z * K[1] + K[3]).astype(int)


class Scene:
    """Per-frame depth registered to the colour image, and world points per pixel. frame = source frame index."""
    def __init__(self, s, use_ext=True):
        self.s = s; self.Kc, self.Kd, c2d = calib(s, use_ext); self.d2c = np.linalg.inv(c2d)
        self.pose = {f["idx"]: np.array(f["pose_c2w"], np.float64) for f in json.load(open(EXT / s / "meta.json"))["frames"]}
        self.c2d = c2d; self.cache = {}

    def ok(self, f): return np.isfinite(self.pose[f]).all()

    def frame(self, f):
        """-> (depth in the colour camera (H,W) m, 0 = none; world points (H,W,3))"""
        if f in self.cache: return self.cache[f]
        d = np.asarray(Image.open(EXT / self.s / f"depth/{f}.png")).astype(np.float64) / 1000
        v, u = np.nonzero(d > 0); z = d[v, u]
        P = np.stack([(u - self.Kd[2]) / self.Kd[0] * z, (v - self.Kd[3]) / self.Kd[1] * z, z], 1)
        C = P @ self.d2c[:3, :3].T + self.d2c[:3, 3]; x, y = proj(C, self.Kc)
        ok = (x >= 0) & (x < W) & (y >= 0) & (y < H) & (C[:, 2] > 0); x, y, z = x[ok], y[ok], C[ok, 2]
        o = np.argsort(-z); D = np.zeros((H, W)); D[y[o], x[o]] = z[o]                   # nearest surface wins
        yy, xx = np.mgrid[:H, :W]
        Q = np.stack([(xx - self.Kc[2]) / self.Kc[0] * D, (yy - self.Kc[3]) / self.Kc[1] * D, D], -1)
        T = self.pose[f] @ self.c2d                                                      # colour camera -> world
        X = Q @ T[:3, :3].T + T[:3, 3]
        self.cache[f] = (D.astype(np.float32), X.astype(np.float32)); return self.cache[f]

    def covis(self, X, f):
        """World points -> (x, y, visible in frame f)."""
        D, _ = self.frame(f); T = np.linalg.inv(self.pose[f] @ self.c2d); C = X @ T[:3, :3].T + T[:3, 3]; x, y = proj(C, self.Kc)
        ins = (x >= 0) & (x < W) & (y >= 0) & (y < H) & (C[:, 2] > .1); vis = np.zeros(len(X), bool)
        d = D[y[ins], x[ins]]; vis[ins] = (d > 0) & (np.abs(d - C[ins, 2]) < np.maximum(TOL_ABS, TOL_REL * C[ins, 2]))
        return x, y, vis, ins

    def points(self, f, m):
        D, X = self.frame(f); return X[m & (D > 0)].astype(np.float64)

    def one_way(self, fa, ma, fb, mb):
        X = self.points(fa, ma); n = len(X)
        if n == 0: return None, 0, 0.
        x, y, vis, _ = self.covis(X, fb); k = int(vis.sum())
        return (float(mb[y[vis], x[vis]].mean()) if k else None), k, k / n

    def same(self, fa, ma, fb, mb):
        if not (self.ok(fa) and self.ok(fb)): return dict(score=None, why="pose")
        a, ka, ca = self.one_way(fa, ma, fb, mb); b, kb, cb = self.one_way(fb, mb, fa, ma)
        r = dict(fab=a, fba=b, ka=ka, kb=kb, ca=ca, cb=cb)
        if min(ma.sum(), mb.sum()) == 0 or (len(self.points(fa, ma)) < .2 * ma.sum()) or (len(self.points(fb, mb)) < .2 * mb.sum()):
            return dict(r, score=None, why="no depth")
        if min(ka, kb) < MIN_PTS or max(ca, cb) < MIN_COVIS: return dict(r, score=None, why="not co-visible")
        return dict(r, score=min(a, b), why="")

    def verdict(self, fa, ma, fb, mb, th=0.4):
        """'same' | 'diff' | 'unknown'. Co-visible surface decides; without it, masks clearly apart in 3D (> FAR m at the closest) are
        'diff', masks whose points largely coincide are 'same', the rest is 'unknown'."""
        r = self.same(fa, ma, fb, mb)
        if r["score"] is not None: return ("same" if r["score"] >= th else "diff"), r
        if r["why"] != "not co-visible": return "unknown", r
        from scipy.spatial import cKDTree
        A, B = self.points(fa, ma), self.points(fb, mb); g = np.random.default_rng(0)
        A, B = (Q[g.permutation(len(Q))[:1500]] for Q in (A, B))
        da, db = cKDTree(B).query(A)[0], cKDTree(A).query(B)[0]
        r["near"] = float(min(np.percentile(da, 5), np.percentile(db, 5))); r["ovl"] = float(min((da < .07).mean(), (db < .07).mean()))
        return ("diff" if r["near"] > FAR else "same" if r["ovl"] > .5 else "unknown"), r

    def in_view(self, fa, ma, fb):
        """Share of the mask's surface (seen in fa) that is really visible in fb, and that as pixels. None without depth."""
        X = self.points(fa, ma)
        if not (self.ok(fa) and self.ok(fb)) or len(X) < .2 * ma.sum(): return None, 0
        _, _, vis, _ = self.covis(X, fb); return float(vis.mean()), float(vis.mean() * ma.sum())
