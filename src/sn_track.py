"""WAFT tracking test on dev scenes (GT masks only). Usage: python sn_track.py [n_scenes]
Dense 0.5 s frame sequence per scene. Masks of instance i at frame t are warped to t+k by forward splatting along WAFT flow.
 exp1  gap 1  : same-instance IoU, WAFT vs no motion, by object/structure, visibility ratio, flow magnitude
 exp2  gap 1  : identity assignment (Hungarian) with IoU(no motion), IoU(WAFT), colour-histogram similarity, WAFT+hist
 exp3  gap 2-4: chained flow vs direct flow vs no motion (IoU + assignment)
 exp4  gap 1  : does forward-backward flow consistency predict that an object is occluded / leaves the view (AUC)
 exp5  re-entry: object visible at t, absent for >=1 frame, visible again at t+g (g=2..4): top-1 re-identification
Rows -> out/track/rows.json, summary -> out/track/summary.json"""
import json, sys, time
import numpy as np, torch, cv2
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata
from sn_common import *
from waft_flow import load_waft, flow

NS = int(sys.argv[1]) if len(sys.argv) > 1 else len(DEV)
PRES = 200            # px: instance counts as "present" in the target frame
GONE = 100            # px: below this it counts as absent (re-entry test)
OUTD = OUT / "track"; OUTD.mkdir(exist_ok=True)
wm = load_waft("cuda")
K7 = np.ones((7, 7), np.uint8)


def iou(a, b):
    u = (a | b).sum(); return float((a & b).sum() / u) if u else 0.0

def splat(mask, fl):
    """Forward-warp a bool mask with flow fl (2,H,W) (pixels of the mask move by fl); close splat holes."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0: return np.zeros((H, W), bool)
    nx = np.round(xs + fl[0, ys, xs]).astype(int); ny = np.round(ys + fl[1, ys, xs]).astype(int)
    ok = (nx >= 0) & (nx < W) & (ny >= 0) & (ny < H)
    out = np.zeros((H, W), np.uint8); out[ny[ok], nx[ok]] = 1
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, K7).astype(bool)

def hist(img_hsv, mask):
    h = cv2.calcHist([img_hsv], [0, 1, 2], mask.astype(np.uint8), [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    return h / (h.sum() + 1e-9)

def auc(score, pos):
    score, pos = np.asarray(score, float), np.asarray(pos, bool)
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0: return float("nan")
    r = rankdata(score); return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def hung(S):
    """Maximise score matrix S (rows x cols) -> {row: col}."""
    r, c = linear_sum_assignment(-S); return dict(zip(r.tolist(), c.tolist()))


class Scene:
    def __init__(self, s):
        self.s, self.fr = s, frames_of(s)
        self.img = [np.array(rgb(s, f)) for f in self.fr]
        self.hsv = [cv2.cvtColor(i, cv2.COLOR_RGB2HSV) for i in self.img]
        self.ins, self.info = zip(*[gt(s, f) for f in self.fr])
        self.n = len(self.fr)
        self._m, self._h = {}, {}
    def ids(self, i, min_area=MIN_AREA): return [g for g, (_, a) in self.info[i].items() if a >= min_area]
    def mask(self, i, g):
        if (i, g) not in self._m: self._m[(i, g)] = self.ins[i] == g
        return self._m[(i, g)]
    def hist(self, i, g):
        if (i, g) not in self._h: self._h[(i, g)] = hist(self.hsv[i], self.mask(i, g))
        return self._h[(i, g)]
    def area(self, i, g): return self.info[i].get(g, (0, 0))[1]
    def nyu(self, i, g): return self.info[i][g][0]


def fl_np(sc, i, j):
    return flow(wm, sc.img[i], sc.img[j]).cpu().numpy()


def main():
    rows, tflow = [], [0.0, 0]
    for s in DEV[:NS]:
        t0 = time.time(); sc = Scene(s); n = sc.n
        cache = {}
        def F(i, j):                               # flow i -> j (cached)
            if (i, j) not in cache:
                torch.cuda.synchronize(); t = time.perf_counter(); cache[(i, j)] = fl_np(sc, i, j); torch.cuda.synchronize()
                tflow[0] += time.perf_counter() - t; tflow[1] += 1
            return cache[(i, j)]
        for i in range(n - 1):
            f, b = F(i, i + 1), F(i + 1, i)
            # forward-backward consistency occlusion map for frame i -> i+1
            xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
            mx, my = xx + f[0], yy + f[1]
            inb = (mx >= 0) & (mx <= W - 1) & (my >= 0) & (my <= H - 1)
            bw = np.stack([cv2.remap(b[c], mx, my, cv2.INTER_LINEAR) for c in range(2)])
            fb = ((f + bw) ** 2).sum(0); occ = (fb > 0.01 * ((f ** 2).sum(0) + (bw ** 2).sum(0)) + 0.5) | ~inb
            ids = sc.ids(i); nxt = sc.ids(i + 1)
            # exp1 / exp4
            S0, S1, SH, ci, cn = [], [], [], None, None
            for g in ids:
                m = sc.mask(i, g); a1 = sc.area(i + 1, g); mag = float(np.hypot(f[0][m], f[1][m]).mean())
                r = dict(exp="1", scene=s, i=i, id=g, nyu=sc.nyu(i, g), struct=sc.nyu(i, g) in STRUCT, ratio=a1 / sc.area(i, g), mag=mag,
                         vis_fb=float(1 - occ[m].mean()), vis_in=float(inb[m].mean()))
                if a1 >= PRES:
                    w = splat(m, f); r["iou_w"] = iou(w, sc.mask(i + 1, g)); r["iou_0"] = iou(m, sc.mask(i + 1, g))
                rows.append(r)
            # exp2: assignment among eligible ids at i and i+1
            both = [g for g in ids if g in nxt]
            if both and len(nxt) > 1:
                W_ = [splat(sc.mask(i, g), f) for g in ids]
                S = {"none": np.array([[iou(sc.mask(i, g), sc.mask(i + 1, h)) for h in nxt] for g in ids]),
                     "waft": np.array([[iou(w, sc.mask(i + 1, h)) for h in nxt] for w in W_]),
                     "hist": np.array([[np.minimum(sc.hist(i, g), sc.hist(i + 1, h)).sum() for h in nxt] for g in ids])}
                S["waft+hist"] = S["waft"] + 0.5 * S["hist"]
                for k, M in S.items():
                    asg = hung(M)
                    for g in both:
                        rows.append(dict(exp="2", scene=s, i=i, id=g, method=k, ok=bool(ids.index(g) in asg and nxt[asg[ids.index(g)]] == g), nc=len(nxt),
                                         struct=sc.nyu(i, g) in STRUCT))
            # exp3: gaps 2..4 on every 4th start frame; chained vs direct
            if i % 4 == 0:
                for k in (2, 3, 4):
                    if i + k >= n: continue
                    cands = sc.ids(i + k); both = [g for g in ids if g in cands]
                    if not both: continue
                    d = F(i, i + k); ghosts = {g: sc.mask(i, g) for g in ids}
                    for j in range(i, i + k): ghosts = {g: splat(m, F(j, j + 1)) for g, m in ghosts.items()}
                    Wd = {g: splat(sc.mask(i, g), d) for g in ids}
                    for g in both:
                        rows.append(dict(exp="3", scene=s, i=i, k=k, id=g, struct=sc.nyu(i, g) in STRUCT, iou_0=iou(sc.mask(i, g), sc.mask(i + k, g)),
                                         iou_chain=iou(ghosts[g], sc.mask(i + k, g)), iou_direct=iou(Wd[g], sc.mask(i + k, g))))
                    S = {"none": np.array([[iou(sc.mask(i, g), sc.mask(i + k, h)) for h in cands] for g in ids]),
                         "chain": np.array([[iou(ghosts[g], sc.mask(i + k, h)) for h in cands] for g in ids]),
                         "direct": np.array([[iou(Wd[g], sc.mask(i + k, h)) for h in cands] for g in ids]),
                         "hist": np.array([[np.minimum(sc.hist(i, g), sc.hist(i + k, h)).sum() for h in cands] for g in ids])}
                    for kk, M in S.items():
                        asg = hung(M)
                        for g in both:
                            rows.append(dict(exp="3a", scene=s, i=i, k=k, id=g, method=kk, ok=bool(ids.index(g) in asg and cands[asg[ids.index(g)]] == g), nc=len(cands)))
            # exp5: re-entry events starting at i
            for g in ids:
                for k in (2, 3, 4):
                    if i + k >= n: break
                    if any(sc.area(i + j, g) >= GONE for j in range(1, k)) or sc.area(i + k, g) < MIN_AREA // 2: continue
                    cands = [c for c in sc.ids(i + k, MIN_AREA // 2)]
                    if g not in cands or len(cands) < 2: continue
                    gh = sc.mask(i, g)
                    for j in range(i, i + k): gh = splat(gh, F(j, j + 1))
                    wd = splat(sc.mask(i, g), F(i, i + k))
                    sc_ = {"none": [iou(sc.mask(i, g), sc.mask(i + k, h)) for h in cands], "chain": [iou(gh, sc.mask(i + k, h)) for h in cands],
                           "direct": [iou(wd, sc.mask(i + k, h)) for h in cands], "hist": [float(np.minimum(sc.hist(i, g), sc.hist(i + k, h)).sum()) for h in cands]}
                    sc_["direct+hist"] = [a + 0.5 * b for a, b in zip(sc_["direct"], sc_["hist"])]
                    for kk, v in sc_.items():
                        rows.append(dict(exp="5", scene=s, i=i, k=k, id=g, method=kk, ok=bool(cands[int(np.argmax(v))] == g), nc=len(cands), struct=sc.nyu(i, g) in STRUCT))
            if len(cache) > 40:                                   # bound memory: drop old flows
                for key in [k_ for k_ in cache if k_[0] < i - 6 and k_[1] < i - 6]: cache.pop(key)
        print(s, n, "frames", len(rows), "rows", round(time.time() - t0), "s", flush=True)
        json.dump(rows, open(OUTD / "rows.json", "w"))
    json.dump(rows, open(OUTD / "rows.json", "w"))
    json.dump({"flow_s_per_pair": tflow[0] / max(tflow[1], 1), "flow_calls": tflow[1]}, open(OUTD / "timing.json", "w"))


if __name__ == "__main__":
    main()
