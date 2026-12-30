"""README figures, drawn from the saved Replica runs. CPU only, a few seconds. Needs the Replica eval outputs under $FLOWGRAPH_DATA. Usage: FLOWGRAPH_DATASET=replica python docs/figures/make_figures.py [--no-photos]
Writes docs/figures/*.jpg. --no-photos draws the masks on a plain background instead of the video frames. flow() reads the flow saved by save_flow.py. Prints the facts the README captions rely on."""
import re, sys
import figlib as L
from figlib import *
from sn_common import MIN_AREA, STRUCT, gt_ignore

L.PHOTOS = "--no-photos" not in sys.argv; OUT = ROOT / "docs/figures"
iou = lambda a, b: (a & b).sum() / max(1, (a | b).sum())
J = lambda p: json.load(open(p))
WALLS = ("wall", "floor", "ceiling")


def bbox(m): ys, xs = np.nonzero(m); return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float)
def biou(a, b):
    w = np.clip(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0, None).prod(); return w / ((a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - w)


def pipeline(s="frl_apartment_3", i0=47, i=53):
    D = SN / "out/graphs/base+waft" / s; fr = J(D / "dump.json")["frames"]; z = np.load(D / "masks.npz"); g = J(D / "scene_graph.json"); name = {v["id"]: v["name"] for v in g["vertices"]}
    dets = lambda k, also=(): [(d["track"], d["name"], unpack(z[f"{k}_{n}"])) for n, d in enumerate(fr[k]["dets"]) if d["track"] in also or d["kept"] and d["name"] not in WALLS]
    now = dets(i); old = dets(i0, {t for t, _, _ in now}); order = [t for t, _, _ in now] + [t for t, _, _ in old if t not in {t for t, _, _ in now}]; col = {t: PAL[k % len(PAL)] for k, t in enumerate(order)}; both = {t for t, _, _ in now} & {t for t, _, _ in old}   # c and d show only the objects tracked in both
    box = {t: bbox(m) for t, _, m in now}; best = (0, None)
    for l in open(SN / "evals/vlm_sam_eval" / s / "vlm.jsonl"):                  # the VLM answer of this frame = the one whose boxes fit the masks
        if '"detect"' not in l: continue
        B = [(a, np.array([float(v) for v in b.split(",")]) * np.array([W, H, W, H]) / 1000)
             for a, b in re.findall(r'\{"name": "([^"]+)", "bbox_2d": \[([\d., ]+)\]\}', json.loads(l)["text"])]
        if B: v = np.mean([max([biou(box[t], b) for a, b in B if (b[2:] > b[:2]).all()] or [0]) for t in box]); best = max(best, (v, B), key=lambda q: q[0])
    print("pipeline: box fit", round(best[0], 3)); assert best[0] > 0.8
    x = base(s, frames_of(s)[i]); T = []
    for t, n, m in now:
        b = max(best[1], key=lambda q: biou(box[t], q[1]))[1] * S; p, q = [tuple(int(np.clip(v, 4, l - 5)) for v, l in zip(c, (W * S, H * S))) for c in (b[:2], b[2:])]
        cv2.rectangle(x, p, q, col[t], 5); T.append((((p[0] + q[0]) / 2, p[1]), n, col[t]))
    a = tags(x, T, 32); x = base(s, frames_of(s)[i])
    for t, n, m in sorted(now, key=lambda d: -d[2].sum()): paint(x, m, col[t])
    b = tags(x, [(centre(m), n, col[t]) for t, n, m in now], 32)
    def shared(k, D):
        x = base(s, frames_of(s)[k]); D = [d for d in D if d[0] in both]
        for t, n, m in sorted(D, key=lambda d: -d[2].sum()): paint(x, m, col[t])
        return tags(x, [(centre(m), str(t), col[t]) for t, n, m in D], 40)
    ids, prev = shared(i, now), shared(i0, old)
    grid([[("(a) VLM boxes", INK, a), ("(b) SAM 3 masks", INK, b)], [("(c) Earlier frame", INK, prev), ("(d) Same frame as (a)", INK, ids)]],
         OUT / "walkthrough.jpg", bands=("Detection", "Tracking"))
    E = [e for e in g["edges"] if i in e["observed"]]; print("kept IDs shared with the frame before:", sorted({t for t, _, _ in now} & {t for t, _, _ in old}), "new:", sorted({t for t, _, _ in now} - {t for t, _, _ in old}))
    for e in E: print("  ", name[e["source"]], e["source"], e["relation"], name[e["target"]], e["target"], "frames:", len(e["observed"]))


def detection(s="frl_apartment_3", f=34):
    D = SN / "evals/vlm_sam_eval" / s; z = np.load(D / "pred.npz"); nm = J(D / "pred.json")["names"]; get = lambda a: unpack(z[f"{a}_{f}"]) if nm[a][str(f)] else np.zeros((0, H, W), bool)
    ins, info = gt(s, f); ign = gt_ignore(s, f); O = [g for g, (c, a) in info.items() if a >= MIN_AREA and c > 0 and c not in STRUCT]; obj = J(SN / "extracted" / s / "objects.json"); G = {g: ins == g for g in info}
    print("detection objects:", [(g, obj[str(g)]["label"]) for g in O]); row = []
    b, e = get("base"), get("fill")
    def panel(ms, title, prev=None):
        x = base(s, f); hit = {g for g in O if any(iou(m, G[g]) > 0.5 for m in ms)} if ms is not None else set(O)
        false = [m for m in (ms if ms is not None else []) if max(iou(m, G[g]) for g in G) <= 0.5 and ign[m].mean() < 0.5]
        for g in O:
            if g in hit: paint(x, G[g], OK if ms is not None else (150, 157, 168))
        for g in O:
            if g not in hit: dashed(x, G[g], BAD)
        for m in false: paint(x, m, (150, 60, 190), 0.35, 4)
        t = title if ms is None else f"{title} ({len(hit)} of {len(O)})"; print("  ", t, "masks matching nothing:", len(false), "| found:", [obj[str(g)]["label"] for g in hit]); return t, INK, Image.fromarray(x)
    grid([[panel(None, "Ground truth"), panel(b, "Baseline"), panel(np.concatenate([b, e]), "WAFT fill")]], OUT / "detection.jpg", size=26)


def tracking():
    def load(s):
        D = SN / "evals/permanence_eval" / s; nm = J(D / "dets.json"); M = np.load(D / "dets.npz")["masks"]; o = np.r_[0, np.cumsum([len(d) for d in nm])]
        return J(D / "gt.json")["frames"], J(D / "pred.json")["ids"], lambda i, k: unpack(M[o[i] + k])
    rows = []
    for s, g, i, j, h, what in (("frl_apartment_3", None, 53, 112, None, "television"), ("room_0", None, 27, 111, None, "sofa")):
        fr, ids, mask = load(s); obj = J(SN / "extracted" / s / "objects.json"); common = lambda q: {int(a) for a in fr[q]["best"]}
        if what == "television": g = h = next(a for a in common(i) & common(j) if "tv" in obj[str(a)]["label"] or "tele" in obj[str(a)]["label"])
        else: h, g = (next(a for a in common(q) if "sofa" in obj[str(a)]["label"]) for q in (i, j))
        a, b = fr[i]["best"][str(h)][0], fr[j]["best"][str(g)][0]; I = {k: (ids[k][i][a], ids[k][j][b]) for k in ("waft", "dino_60")}
        print("tracking", s, what, "gt", h, "->", g, "gap s", (j - i) / 2, I); fs = frames_of(s)
        def p(q, k, t, c): m = mask(q, k); return tags(paint(base(s, fs[q]), m, c), [(centre(m), f"ID {t}", c)], 44)
        gap = (j - i) / 2; same = what == "television"; w0, w1 = I["waft"]; d0, d1 = I["dino_60"]; assert w0 != w1 and d0 == d1 and same == (g == h)
        rows.append([("TV" if same else "Sofa 1", INK, p(i, a, d0, NEW)), (f"Same TV {gap:.0f} s later, baseline" if same else f"Sofa 2, baseline", BAD if same else OK, p(j, b, w1, PAL[0])),
                     (f"Same TV {gap:.0f} s later, DINOv2" if same else "Sofa 2, DINOv2", OK if same else BAD, p(j, b, d1, NEW))]); print("   baseline IDs", w0, w1)
    grid(rows, OUT / "tracking.jpg", size=24)


def relations():
    """three graded relations: the pipeline's masks and relation, and what Replica lists for that pair"""
    P = {p["n"]: p for p in J(ROOT / "out/graded_examples/picks.json")}; row = []
    for n, verdict, c in ((9, "correct", OK), (14, "marked wrong", BAD), (8, "wrong", BAD)):
        p = P[n]; s = p["scene"]; D = SN / "out/graphs/base+waft" / s; F = J(D / "dump.json")["frames"]; z = np.load(D / "masks.npz"); i = [int(q["frame"]) for q in F].index(int(p["frame"]))
        a, b = (unpack(z[f"{i}_{next(k for k, d in enumerate(F[i]['dets']) if d['kept'] and d['track'] == t)}"]) for t in p["ids"])
        x = base(s, p["frame"]); paint(x, b, PAL[3], 0.35); paint(x, a, NEW, 0.6); T = [(centre(b), p["said"][2], PAL[3]), (centre(a), p["said"][0], NEW)]
        if n == 14:                                                                   # Replica's countertop, a separate object inside the pipeline's cabinet mask
            ins, _ = gt(s, p["frame"]); obj = J(SN / "extracted" / s / "objects.json"); g = max((g for g in np.unique(ins[b]) if g and "counter" in obj[str(g)]["label"]), key=lambda g: (b & (ins == g)).sum())
            print("countertop:", g, obj[str(g)]["label"], "share inside the cabinet mask", round(float((b & (ins == g)).sum() / (ins == g).sum()), 2)); cx, cy = centre(ins == g)
            paint(x, ins == g, (255, 205, 0), 0.75, 4); T.append(((cx + 268, cy), "countertop", (150, 115, 0)))
        r = [(v, q, u) if q == "next to" and u != p["true"][0] else (u, q, v) for u, q, v in p["truth"]]; r = next((" ".join(q) for q in r if q[0] == p["true"][0]), "no relation")
        row.append((f"Pipeline: {' '.join(p['said'])}\nReplica: {r} ({verdict})", c, tags(x, T, 40))); print("relation", n, s, p["frame"], p["said"], p["ok"], p["truth"])
    grid([row], OUT / "relation_examples.jpg", size=24, head=84)


def flow(s="office_2", i=7, j=9, out="motion.jpg"):
    """how WAFT carries IDs: masks in one frame, the flow (save_flow.py), the moved masks (filled) over the later frame's masks (white outline)"""
    from sn_flowlib import splat
    D = SN / "out/graphs/base+waft" / s; fr = J(D / "dump.json")["frames"]; z = np.load(D / "masks.npz"); fl = np.load(ROOT / f"out/readme_fig/flow_{s}_{i}_{j}.npz")["flow"].astype(np.float32); fs = frames_of(s)
    get = lambda k: {d["track"]: unpack(z[f"{k}_{n}"]) for n, d in enumerate(fr[k]["dets"]) if d["kept"] and d["name"] not in WALLS + ("window", "door", "blinds", "blind")}
    A, B = get(i), get(j); ids = sorted((t for t in A if t in B and min(A[t].sum(), B[t].sum()) > 1500), key=lambda t: -A[t].sum()); col = dict(zip(ids, PAL)); M = {t: splat(A[t], fl) for t in ids}
    print("flow: IoU of moved and new mask", {t: round(float(iou(M[t], B[t])), 2) for t in ids}, "without WAFT", {t: round(float(iou(A[t], B[t])), 2) for t in ids})
    x = base(s, fs[i])
    for t in ids: paint(x, A[t], col[t])
    a = tags(x, [(centre(A[t]), str(t), col[t]) for t in ids], 44); x = base(s, fs[i])
    step = int(max(60, 1.15 * np.median(np.hypot(*fl))))                             # arrows spaced so that they do not overlap
    for k, v in enumerate(range(36, H, 58)):
        for u in range(20 + (k % 2) * step // 2, W, step):
            p = (u * S, v * S); e = tuple(int(round(q)) for q in ((u + fl[0, v, u]) * S, (v + fl[1, v, u]) * S)); n = max(1, np.hypot(*fl[:, v, u]) * S)
            for c, w in (((0, 0, 0), 9), ((255, 190, 60), 5)): cv2.arrowedLine(x, p, e, c, w, cv2.LINE_AA, tipLength=min(.5, 20 / n))
    b = Image.fromarray(x); x = base(s, fs[j])
    for t in ids: paint(x, M[t], col[t], width=1)
    for c, w in (((0, 0, 0), 9), ((255, 255, 255), 5)):
        for t in ids: paint(x, B[t], c, width=w, filled=False)
    c = tags(x, [(centre(M[t]), str(t), col[t]) for t in ids], 44)
    grid([[("Frame 1", INK, a), ("WAFT motion", INK, b), (f"Frame 2, {(j - i) / 2:g} s later", INK, c)]], OUT / out, size=26)


if __name__ == "__main__": flow(); pipeline(); detection(); tracking(); relations()
