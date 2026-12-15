"""Walkthrough of one ScanNet scene: run the scene-graph pipeline and keep EVERY intermediate output (pictures, raw VLM text, numbers).
Does not change sg_pipeline.py: it subclasses Builder and records what the models return.

  python sg_walkthrough.py capture <scene> [--frames N] [--mock] [--m1] [--m2] [--m3]   (GPU + vLLM server; --mock = CPU dev run)
  python sg_walkthrough.py summary <scene> [--n 6 | --frame-list 0,5,12]               (CPU: rebuild visual_summary/ + contact_sheet.html)

Output: walkthrough/<scene>/ (git-ignored), see its README.md:
  00_scannet_input/  01_detect/frame_NNN/  02_track/frame_NNN/  03_relate/frame_NNN/  04_graph/  05_vs_gt/  visual_summary/  logs/
Frame NNN = index in the sampled list (every 15th ScanNet frame = 0.5 s), see 00_scannet_input/sampled_frames.csv."""
import argparse, colorsys, csv, hashlib, html, json, os, shutil, subprocess, sys, textwrap
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
import sg_pipeline as SG
from sg_pipeline import Builder, VLM, json_list, box_px, canon, jpeg_b64, tag_image, crop, ranges, write_outputs, gt_metrics, write_dump
from sn_common import ROOT, W, H, OUT, NYU40, STRUCT, MIN_AREA, EXT, frames_of, rgb, gt, label_map
from sn_flowlib import iou, splat

WT = ROOT / "walkthrough"
TW, TH = 400, 300                      # tile size in the stitched pictures


# ---- small drawing helpers -------------------------------------------------------------------------------------------------------------
def color(k):
    r, g, b = colorsys.hsv_to_rgb((int(k) * 0.61803398875) % 1.0, 0.75, 0.95); return int(r * 255), int(g * 255), int(b * 255)


_FONTS = {}
def font(sz=12, mono=False):
    k = (sz, mono)
    if k not in _FONTS:
        import matplotlib
        f = Path(matplotlib.get_data_path()) / "fonts/ttf" / ("DejaVuSansMono.ttf" if mono else "DejaVuSans.ttf")
        _FONTS[k] = ImageFont.truetype(str(f), sz) if f.exists() else ImageFont.load_default()
    return _FONTS[k]


def paint(img, masks, colors, alpha=0.5, outline=True):
    """img PIL; masks list of bool (H,W); colors list of RGB -> PIL with translucent fills and outlines."""
    a = np.array(img).astype(np.float32)
    for m, c in zip(masks, colors): a[m] = a[m] * (1 - alpha) + np.array(c, np.float32) * alpha
    a = a.astype(np.uint8)
    if outline:
        for m, c in zip(masks, colors):
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(a, cs, -1, c, 2)
    return Image.fromarray(a)


def put(img, items, sz=13):
    """items: [(x, y, text, rgb)] drawn with a dark backing so they stay readable."""
    sz = int(sz * 1.45); d = ImageDraw.Draw(img); f = font(sz)
    for x, y, t, c in items:
        x, y = int(max(0, min(x, img.width - 8))), int(max(0, min(y, img.height - sz - 4)))
        l, tp, r, b = d.textbbox((x, y), t, font=f); d.rectangle((l - 2, tp - 1, r + 2, b + 1), fill=(0, 0, 0)); d.text((x, y), t, font=f, fill=c)
    return img


def centroid(m):
    ys, xs = np.nonzero(m); return (int(xs.mean()), int(ys.mean())) if len(xs) else (10, 10)


def flow_rgb(fl, vmax=None):
    """Flow (2,H,W) -> colour picture (hue = direction, brightness = length) with a small colour wheel in the corner."""
    mag = np.hypot(fl[0], fl[1]); ang = (np.arctan2(fl[1], fl[0]) + np.pi) / (2 * np.pi)
    vmax = vmax or max(float(np.percentile(mag, 99)), 4.0)
    hsv = np.stack([(ang * 179).astype(np.uint8), np.full(mag.shape, 255, np.uint8), (np.clip(mag / vmax, 0, 1) * 255).astype(np.uint8)], -1)
    out = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    yy, xx = np.mgrid[-30:31, -30:31]; r = np.hypot(xx, yy); w = np.stack([(((np.arctan2(yy, xx) + np.pi) / (2 * np.pi)) * 179).astype(np.uint8),
          np.full(r.shape, 255, np.uint8), np.full(r.shape, 255, np.uint8)], -1); wheel = cv2.cvtColor(w, cv2.COLOR_HSV2RGB); wheel[r > 30] = 0
    out[10:71, 10:71] = wheel
    return put(Image.fromarray(out), [(80, 12, f"max {vmax:.0f}px", (255, 255, 255))], 12)


def save(img, p, q=92):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); img.convert("RGB").save(p, quality=q)


def wj(obj, p):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); json.dump(obj, open(p, "w"), indent=1, default=str)


def wt(text, p):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); open(p, "w").write(text)


# ---- recording wrappers ----------------------------------------------------------------------------------------------------------------
class RecVLM(VLM):
    """VLM that also keeps every call (prompt, raw answer) for the walkthrough."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.records, self.frame = [], None

    def __call__(self, kind, images, text, max_tokens=1500):
        fr = self.frame
        out = super().__call__(kind, images, text, max_tokens)
        rec = dict(kind=kind, frame=None if kind.startswith("relate") else fr, text=text, raw=out, n_images=len(images), max_tokens=max_tokens,
                   img=hashlib.md5(jpeg_b64(images[0]).encode()).hexdigest())
        with self.lock: self.records.append(rec)
        return out


class WTBuilder(Builder):
    """Builder that records SAM calls, the flows used, and the tracking trace (warped masks, IoU matrix) of each frame."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.cur, self.sam_rec, self.flows, self.trace = 0, defaultdict(list), {}, {}
        sam0, flow0 = self.sam, self.flow
        def sam(img, bx): m = np.asarray(sam0(img, bx), bool); self.sam_rec[self.cur].append((np.array(bx), m)); return m
        self.sam = sam
        if flow0:
            def flow(a, b):
                f = flow0(a, b); self.flows[(a, b)] = np.asarray(f, np.float32); return f
            self.flow = flow

    def step(self, i):
        self.cur, self.vlm.frame = i, i; super().step(i)

    def track(self, i):
        cand = [t for t, tr in self.tracks.items() if 1 <= i - tr["last_i"] <= SG.MAXGAP]
        if self.flow and i > 0: self.flow(i - 1, i)                       # the consecutive flow is always saved for the picture (cached by make_flow)
        pms, S = [], np.zeros((len(cand), len(self.dets[i])))
        for a, t in enumerate(cand):
            tr = self.tracks[t]; pm = splat(self.last_mask(t), self.flow(tr["last_i"], i)) if self.flow else self.last_mask(t); pms.append(pm)
            for b, d in enumerate(self.dets[i]): S[a, b] = iou(pm, d["mask"])
        self.trace[i] = dict(cand=cand, pm=pms, S=S, last=[self.tracks[t]["last_i"] for t in cand])
        super().track(i)


# ---- emit: input ----------------------------------------------------------------------------------------------------------------------
def gt_names(scene, f):
    ins, info = gt(scene, f); return ins, info


def emit_input(scene, frames, imgs, V):
    D = V / "00_scannet_input"; meta = json.load(open(EXT / scene / "meta.json"))
    wj({k: meta[k] for k in meta if k != "frames"} | dict(n_sampled=len(frames), first_pose_c2w=meta["frames"][0].get("pose_c2w"),
        note="Frames are extracted from the .sens at 640x480 every 15th frame (30 fps assumed, 0.5 s). GT is used for pictures and scoring only."), D / "scene_meta.json")
    with open(D / "sampled_frames.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["index", "scannet_frame", "time_s"])
        for i, f in enumerate(frames): w.writerow([i, f, i * 0.5])
    gtobj = {}
    for i, f in enumerate(frames):
        save(imgs[i], D / "rgb" / f"{i:03d}.jpg"); ins, info = gt(scene, f); ids = [g for g, (n, a) in info.items() if a >= 400]
        lab = [color(g) for g in ids]; base = imgs[i]
        o = paint(base, [ins == g for g in ids], lab, 0.5)
        o = put(o, [(*centroid(ins == g), f"{g}:{NYU40[n - 1] if n else '?'}", (255, 255, 255)) for g in ids for n in [info[g][0]] if info[g][1] >= 1500], 12)
        save(o, D / "gt_instance_overlay" / f"{i:03d}.jpg")
        lab_img = np.array(Image.open(EXT / scene / f"label/{f}.png")).astype(np.int32); id2nyu = label_map()[0]
        nyu = np.vectorize(lambda x: id2nyu.get(int(x), 0))(lab_img); u = [int(x) for x in np.unique(nyu) if x > 0]
        o2 = paint(base, [nyu == n for n in u], [color(n * 7) for n in u], 0.55, outline=False)
        o2 = put(o2, [(*centroid(nyu == n), NYU40[n - 1], (255, 255, 255)) for n in u if (nyu == n).sum() > 2500], 12)
        save(o2, D / "gt_label_overlay" / f"{i:03d}.jpg")
        for g, (n, a) in info.items(): gtobj.setdefault(str(g), dict(nyu40=NYU40[n - 1] if n else None, frames={}))["frames"][str(i)] = a
    wj(gtobj, D / "gt_objects.json")


# ---- emit: detect ---------------------------------------------------------------------------------------------------------------------
def emit_detect(B, i, V):
    D = V / "01_detect" / f"frame_{i:03d}"; rec = next((r for r in B.vlm.records if r["kind"] == "detect" and r["frame"] == i), None)
    wt(rec["text"] if rec else "(no call)", D / "prompt.txt"); wt(rec["raw"] if rec else "", D / "vlm_raw.txt")
    objs, entries = [], []
    for o in json_list(rec["raw"] if rec else ""):
        if not isinstance(o, dict): entries.append(dict(status="dropped: not an object", raw=o)); continue
        bx = box_px(o.get("bbox_2d")); nm = SG.word(o.get("name")) or SG.word(o.get("label")); ty = SG.word(o.get("type")) or nm or "object"
        e = dict(name=nm or ty, type=ty, bbox_2d_norm=o.get("bbox_2d"), box_px=None if bx is None else [round(float(x), 1) for x in bx])
        if bx is None: e["status"] = "dropped: bad or tiny box"
        else: objs.append(e)
        entries.append(e)
    sams = B.sam_rec.get(i, []); masks = sams[0][1] if sams else []
    kept = []
    for e, m in zip(objs, masks):
        e["mask_area"] = int(m.sum())
        if m.sum() < SG.MIN_AREA: e["status"] = f"dropped: area {int(m.sum())} < {SG.MIN_AREA}"; continue
        dup = [(iou(m, k["m"]), k["k"]) for k in kept]
        if dup and max(dup)[0] >= SG.DUP_IOU: e["status"] = f"dropped: duplicate of det {max(dup)[1]} (IoU {max(dup)[0]:.2f})"; continue
        e["det"] = len(kept); e["status"] = "kept"; kept.append(dict(m=m, k=e["det"]))
    assert len(kept) == sum(d_['src'] == 'vlm' for d_ in B.dets[i]), (i, len(kept), len(B.dets[i]))
    wj(entries, D / "parsed.json")
    bo = B.imgs[i].copy(); items = []; d = ImageDraw.Draw(bo)
    for e in entries:
        if e.get("box_px"):
            c = (60, 255, 60) if e.get("status") == "kept" else (255, 70, 70); d.rectangle(e["box_px"], outline=c, width=3)
            items.append((e["box_px"][0] + 3, e["box_px"][1] + 3, (f"{e['det']}: " if "det" in e else "x ") + f"{e['name']} [{e['type']}]", c))
    save(put(bo, items, 13), D / "boxes.jpg")
    cols = [color(k) for k in range(len(B.dets[i]))]
    mo = paint(B.imgs[i], [d_["mask"] for d_ in B.dets[i]], cols)
    save(put(mo, [(*centroid(d_["mask"]), f"{k}: {d_['name']}", (255, 255, 255)) for k, d_ in enumerate(B.dets[i])], 13), D / "masks.jpg")
    for k, d_ in enumerate(B.dets[i]): save(Image.fromarray(d_["mask"].astype(np.uint8) * 255), D / "masks" / f"det_{k}.png")
    return entries


# ---- emit: tracking -------------------------------------------------------------------------------------------------------------------
def emit_track(B, keep, i, V):
    D = V / "02_track" / f"frame_{i:03d}"; tr = B.trace[i]; img = B.imgs[i]
    D.mkdir(parents=True, exist_ok=True)
    how = {t: h for (fi, t, h) in B.events if fi == i}
    if B.flow and i > 0:
        fl = B.flows[(i - 1, i)]; save(flow_rgb(fl), D / "flow.jpg"); np.savez_compressed(D / "flow.npz", flow=fl.astype(np.float16))
        for a in sorted({la for la in tr["last"] if la != i - 1}):
            save(flow_rgb(B.flows[(a, i)]), D / f"flow_direct_from_frame_{a:03d}.jpg")
    cand, S = tr["cand"], tr["S"]
    with open(D / "iou_matrix.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["track", "last_seen_frame"] + [f"det_{b}" for b in range(S.shape[1])])
        for a, t in enumerate(cand): w.writerow([t, tr["last"][a]] + [f"{v:.3f}" for v in S[a]])
    wo = img.copy()
    if cand:
        wo = paint(img, tr["pm"], [color(t) for t in cand], 0.45, outline=False)
        wo = paint(wo, [d_["mask"] for d_ in B.dets[i]], [(255, 255, 255)] * len(B.dets[i]), 0.0)
        its = [(*centroid(pm), f"T{t}<-f{tr['last'][a]}", color(t)) for a, (t, pm) in enumerate(zip(cand, tr["pm"]))]
        its += [(*centroid(d_["mask"]), f"det {b}", (255, 255, 255)) for b, d_ in enumerate(B.dets[i])]
        wo = put(wo, [(x, y + (14 if k >= len(cand) else 0), t, c) for k, (x, y, t, c) in enumerate(its)], 12)
    else: wo = put(wo, [(10, 10, "no earlier tracks in range: nothing to warp", (255, 255, 255))], 13)
    save(wo, D / "warped_masks.jpg")
    asg = []
    for b, t in enumerate(B.assign[i]):
        asg.append(dict(det=b, type=B.dets[i][b]["type"], name=B.dets[i][b]["name"], track=t, how=how.get(t), kept_in_graph=t in keep,
                        best_iou=None if not len(cand) else round(float(S[:, b].max()), 3) if S.shape[1] > b else None))
    wj(dict(frame=i, candidates=[dict(track=t, last_seen=tr["last"][a], gap_frames=i - tr["last"][a]) for a, t in enumerate(cand)],
            min_iou=SG.MIN_IOU, assignments=asg), D / "assignment.json")
    to = paint(img, [d_["mask"] for d_ in B.dets[i]], [color(t) for t in B.assign[i]], 0.5)
    save(put(to, [(*centroid(d_["mask"]), f"T{t} {B.dets[i][b]['type']}" + ("" if t in keep else " (dropped)") + f" [{how.get(t, '')}]", color(t))
                  for b, (d_, t) in enumerate(zip(B.dets[i], B.assign[i]))], 12), D / "tracks.jpg")


# ---- emit: relations ------------------------------------------------------------------------------------------------------------------
def emit_relate(B, keep, edges, i, V, pk):
    D = V / "03_relate" / f"frame_{i:03d}"; items = [(t, B.mask(i, b)) for b, t in enumerate(B.assign[i]) if t in keep]
    if len(items) < 2: wt("Fewer than 2 tagged objects in this frame: no relation call.\n", D / "NO_CALL.txt"); return None
    tags = ", ".join(f"{t}={B.ttype(t)}" for t, _ in items); tagged = tag_image(B.imgs[i], items); save(tagged, D / "tagged.jpg")
    h = hashlib.md5(jpeg_b64(tagged).encode()).hexdigest(); key = "relate" if pk == "v0" else f"relate_{pk}"
    rec = next((r for r in B.vlm.records if r["kind"] == key and r["img"] == h), None)
    if rec is None: wt("Call record not found.\n", D / "NO_CALL.txt"); return None
    wt(rec["text"], D / "prompt.txt"); wt(rec["raw"], D / "vlm_raw.txt")
    vis = {t for t, _ in items}; seen = set(); st = []; kept_keys = {canon(e["source"], e["relation"], e["target"]) for e in edges}
    for r in json_list(rec["raw"]):
        if not isinstance(r, dict): st.append(dict(raw=r, status="dropped: not an object")); continue
        try: s, p, o = int(r["s"]), str(r["p"]).lower().strip(), int(r["o"])
        except (KeyError, ValueError, TypeError): st.append(dict(raw=r, status="dropped: missing or non-numeric s/p/o")); continue
        e = dict(s=s, p=p, o=o)
        if p not in SG.PRED: e["status"] = "dropped: unknown predicate"
        elif s == o: e["status"] = "dropped: subject = object"
        elif s not in vis or o not in vis: e["status"] = "dropped: tag not visible/kept in this frame"
        elif canon(s, p, o) in seen: e["status"] = "dropped: duplicate of an earlier statement"
        else:
            seen.add(canon(s, p, o)); e["status"] = "counted"; e["edge_in_final_graph"] = canon(s, p, o) in kept_keys
            e["text"] = f"{B.ttype(s)}_{s} {p} {B.ttype(o)}_{o}"
        st.append(e)
    wj(dict(frame=i, tags=tags, statements=st), D / "parsed.json"); return st


PRED_COLORS = {"on": "#d95f02", "under": "#7570b3", "inside": "#1b9e77", "next to": "#555555", "in front of": "#e7298a", "behind": "#66a61e"}


def draw_graph(G4):
    """graph.png from G4/scene_graph.json + G4/crops/. Layout rule: every node (thumbnail + name) and every edge label has its own space.
    Nodes sit on a circle spaced wider than a node box and related nodes are neighbours. Each edge label goes at a spot along its edge that
    touches no node box and no other label; if there is none, the circle (and canvas) is enlarged and the placement retried.
    Edges stop at the node boxes and are drawn under the pictures."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, Rectangle
    g = json.load(open(G4 / "scene_graph.json")); Vs, Es = g["vertices"], g["edges"]; n = len(Vs)
    if n == 0: return
    DPI, NW, HH, HEAD, FS, M = 100, 120, 75, 90, 9, 150          # node box 120 x 150 px (picture + name), header band, label font, margin
    adj = defaultdict(set)
    for e in Es: adj[e["source"]].add(e["target"]); adj[e["target"]].add(e["source"])
    order, seen = [], set()
    for s0 in sorted((v["id"] for v in Vs), key=lambda x: -len(adj[x])):      # depth-first: neighbours end up next to each other on the circle
        stack = [s0]
        while stack:
            u = stack.pop()
            if u in seen: continue
            seen.add(u); order.append(u); stack += sorted(adj[u] - seen, key=lambda x: len(adj[x]))
    hit = lambda a, b, pad=0: not (a[2] + pad < b[0] or b[2] + pad < a[0] or a[3] + pad < b[1] or b[3] + pad < a[1])
    byp = defaultdict(list)
    for k, e in enumerate(Es): byp[frozenset((e["source"], e["target"]))].append(k)

    def layout(R):
        Wd, Ht = int(2 * R + 2 * M), int(2 * R + 2 * M + HEAD); cx0, cy0 = Wd / 2, (Ht - HEAD) / 2
        pos = {u: np.array([cx0 + R * np.cos(np.pi / 2 - 2 * np.pi * k / n), cy0 + R * np.sin(np.pi / 2 - 2 * np.pi * k / n)]) for k, u in enumerate(order)}
        nodeboxes = [(c[0] - NW / 2, c[1] - 82, c[0] + NW / 2, c[1] + 68) for c in pos.values()]
        arrows = []
        for ks in byp.values():
            for m, k in enumerate(ks):
                e = Es[k]; a, b = pos[e["source"]] + np.array([0, -7]), pos[e["target"]] + np.array([0, -7]); d = b - a
                cut = min((NW / 2 + 3) / max(abs(d[0]), 1e-9), (HH + 3) / max(abs(d[1]), 1e-9))
                arrows.append((e, a + d * cut, b - d * cut, (m - (len(ks) - 1) / 2) * 0.3))
        placed, out, bad_total = [], [], 0
        for e, p0, p1, rad in sorted(arrows, key=lambda x: -np.hypot(*(x[2] - x[1]))):           # long edges choose their label spot first
            d = p1 - p0; c = (p0 + p1) / 2 + rad * np.array([d[1], -d[0]]); txt = f"{e['relation']} ({len(e['observed'])})"
            w, h = 7.6 * len(txt) + 14, 24; best = None
            for t in sorted(np.arange(0.12, 0.89, 0.04), key=lambda t: abs(t - 0.5)):
                q = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * c + t ** 2 * p1; lb = (q[0] - w / 2, q[1] - h / 2, q[0] + w / 2, q[1] + h / 2)
                bad = sum(hit(lb, nb, 4) for nb in nodeboxes) + sum(hit(lb, pb, 3) for pb in placed) + (lb[0] < 0 or lb[2] > Wd or lb[1] < 0 or lb[3] > Ht - HEAD)
                if best is None or bad < best[0]: best = (bad, q, lb)
                if bad == 0: break
            placed.append(best[2]); bad_total += best[0]; out.append((e, p0, p1, rad, txt, best[1]))
        return pos, Wd, Ht, out, bad_total

    R = 0 if n == 1 else max(250, 190 / (2 * np.sin(np.pi / n)))
    for _ in range(8):
        pos, Wd, Ht, edges_out, bad = layout(R)
        if bad == 0: break
        R *= 1.2
    fig = plt.figure(figsize=(Wd / DPI, Ht / DPI), dpi=DPI); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    for e, p0, p1, rad, txt, q in edges_out:
        col = PRED_COLORS.get(e["relation"], "k")
        ax.add_patch(FancyArrowPatch(tuple(p0), tuple(p1), connectionstyle=f"arc3,rad={rad}", arrowstyle="-" if e["relation"] == "next to" else "-|>", mutation_scale=16,
                                     color=col, lw=2, zorder=1, shrinkA=0, shrinkB=0))
        ax.text(*q, txt, fontsize=FS, color=col, ha="center", va="center", zorder=4, weight="bold", bbox=dict(fc="white", ec=col, lw=0.8, boxstyle="round,pad=0.25"))
    for v in Vs:
        c = pos[v["id"]]; col = tuple(x / 255 for x in color(v["id"])); cp = G4 / v["crop"]
        ax.add_patch(Rectangle((c[0] - 56, c[1] - 42), 112, 112, fc="white", ec=col, lw=2.5, zorder=2))
        if cp.exists():
            im = Image.open(cp).convert("RGB"); im.thumbnail((108, 108)); w, h = im.size; yc = c[1] + 14
            ax.imshow(np.array(im), extent=(c[0] - w / 2, c[0] + w / 2, yc - h / 2, yc + h / 2), zorder=3, aspect="auto")
        ax.text(c[0], c[1] - 47, v["label"], fontsize=10, weight="bold", ha="center", va="top", zorder=3)
    ax.set_xlim(0, Wd); ax.set_ylim(0, Ht)
    ax.text(Wd / 2, Ht - 22, f"Scene graph of {g.get('scene', '')}: {n} objects, {len(Es)} relations", fontsize=13, weight="bold", ha="center", va="center")
    x = 30
    for r in sorted({e["relation"] for e in Es}):
        ax.plot([x, x + 34], [Ht - 50] * 2, color=PRED_COLORS.get(r, "k"), lw=3); ax.text(x + 40, Ht - 50, r, fontsize=10, va="center"); x += 40 + 8 * len(r) + 30
    ax.text(30, Ht - 74, "arrow: subject to object  |  (n) = frames in which the VLM stated the relation  |  picture = the object's last view", fontsize=9, va="center", color="#444")
    fig.savefig(G4 / "graph.png", dpi=DPI); plt.close(fig)
    if bad: print(f"draw_graph: {bad} label overlaps left after enlarging")


# ---- emit: graph ----------------------------------------------------------------------------------------------------------------------
def emit_graph(B, keep, edges, g, V, pk, SD):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    D = V / "04_graph"; D.mkdir(parents=True, exist_ok=True); n = B.n
    stated = defaultdict(list)
    for i in range(n):
        for s, p, o in B.raw_rel[pk][i]: stated[canon(s, p, o)].append(i)
    with open(D / "votes.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["subject", "relation", "object", "frames_stated", "n_stated", "kept(n>=%d)" % SG.MIN_STATED])
        for k, fr in sorted(stated.items(), key=lambda kv: -len(kv[1])):
            w.writerow([f"{B.ttype(k[0])}_{k[0]}" if k[0] in B.tracks else k[0], k[1], f"{B.ttype(k[2])}_{k[2]}" if k[2] in B.tracks else k[2], ranges(fr), len(fr), len(fr) >= SG.MIN_STATED])
    draw_graph(D)
    # timeline: tracks present per frame, then each edge's observed / filled frames
    rows = [(f"{v['label']}", [s for s in v["frames_seen"]], "#1f77b4") for v in g["vertices"]]
    rows += [(f"{B.ttype(e['source'])}_{e['source']} {e['relation']} {B.ttype(e['target'])}_{e['target']}", e["observed"], "#d95f02") for e in edges]
    fig, ax = plt.subplots(figsize=(max(8, n * 0.28 + 4), max(2.5, 0.28 * len(rows) + 1)))
    for r, (name, fr, c) in enumerate(rows):
        ax.scatter(fr, [r] * len(fr), marker="s", s=55, color=c)
        for e in edges:
            if name.startswith(f"{B.ttype(e['source'])}_{e['source']} {e['relation']}"):
                fill = sorted(set(e["timesteps"]) - set(e["observed"])); ax.scatter(fill, [r] * len(fill), marker="s", s=55, facecolors="none", edgecolors=c)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=8); ax.invert_yaxis(); ax.set_xlim(-0.7, n - 0.3); ax.set_xlabel("frame index (0.5 s each)")
    ax.set_title("blue: object tracked in frame; orange: relation stated by the VLM in frame"); ax.grid(alpha=0.25); fig.tight_layout(); fig.savefig(D / "timeline.png", dpi=110); plt.close(fig)


# ---- emit: vs ground truth ------------------------------------------------------------------------------------------------------------
def emit_vs_gt(B, keep, edges, met, scene, frames, V, variant):
    D = V / "05_vs_gt"; tg = {int(k): v for k, v in met.get("track_gt", {}).items()}
    gtf = OUT / "sg_gt2" / f"{scene}.json"; gobj = json.load(open(gtf))["objects"] if gtf.exists() else {}
    name = lambda g: gobj.get(str(g), {}).get("label", "?")
    per_gt = defaultdict(list)
    for t, g in tg.items(): per_gt[g].append(t)
    wj(dict(summary={k: met.get(k) for k in ("tracks_matched_to_gt", "gt_objects", "gt_objects_covered", "tracks_per_covered_gt", "track_purity")},
            note="A track maps to the GT instance it overlaps (IoU>0.5) in most frames. Several tracks on one GT object = identity split. purity = share of a track's matched frames on its majority GT object.",
            track_to_gt={str(t): dict(gt_id=g, gt_label=name(g)) for t, g in tg.items()},
            gt_to_tracks={str(g): dict(gt_label=name(g), tracks=ts) for g, ts in per_gt.items()}), D / "identity.json")
    for i in range(0, len(frames), max(1, len(frames) // 8)):                # side-by-side: our tracks | GT instances
        ins, info = gt(scene, frames[i]); ids = [g for g, (n, a) in info.items() if a >= 1500 and n and n not in STRUCT]
        left = paint(B.imgs[i], [d_["mask"] for d_ in B.dets[i]], [color(t) for t in B.assign[i]], 0.5)
        left = put(left, [(*centroid(d_["mask"]), f"T{t}->GT{tg.get(t, '-')}", color(t)) for d_, t in zip(B.dets[i], B.assign[i]) if t in keep], 12)
        right = put(paint(B.imgs[i], [ins == g for g in ids], [color(g) for g in ids], 0.5), [(*centroid(ins == g), f"GT{g} {name(g)}", color(g)) for g in ids], 12)
        save(Image.fromarray(np.concatenate([np.array(left), np.array(right)], 1)), D / f"track_vs_gt_{i:03d}.jpg")
    if not gtf.exists(): wt("GT relations (out/sg_gt2) missing: run `python sg_gtrel.py <scene>` then `summary`.\n", D / "NO_GT_RELATIONS.txt"); return
    shutil.copy(gtf, D / "gt_relations.json")
    import sg_relscore as RS
    G = RS.GT(scene); rows = []; pred = set()
    for e in edges:
        a, b, r = tg.get(e["source"]), tg.get(e["target"]), e["relation"]
        row = dict(edge=f"{B.ttype(e['source'])}_{e['source']} {r} {B.ttype(e['target'])}_{e['target']}", frames_stated=len(e["observed"]), gt_a=a, gt_b=b,
                   gt_labels=[name(a) if a else None, name(b) if b else None])
        if r not in RS.SC: row["verdict"] = "view-dependent (front/behind): not scored"
        elif a is None or b is None or a == b: row["verdict"] = "unscorable: a track has no GT match (or both on one GT object)"
        else:
            t = RS.nkey(a, r, b); pred.add(t); row["verdict"] = "correct" if t in G.acc else ("wrong" if (min(a, b), max(a, b)) in G.pairs else "no GT relation recorded for this pair (not scorable as right/wrong)")
            row["gt_relations_for_pair"] = sorted(G.pairs.get((min(a, b), max(a, b)), []))
        rows.append(row)
    cov = set(tg.values()); sc = RS.score_triples(G, pred, cov)
    miss = [dict(pair=[name(k[0]), name(k[1])], gt_ids=list(k), gt_relations=sorted(v)) for k, v in G.pairs.items() if k[0] in cov and k[1] in cov
            and not any((min(p[0], p[2]), max(p[0], p[2])) == k and p in G.acc for p in map(lambda x: RS.nkey(*x), pred))]
    wj(dict(counts=sc, precision=sc["tp"] / max(sc["pred"], 1), recall=sc["found"] / max(sc["gt_pairs"], 1),
            note="precision = predicted scored relations that match GT; recall = GT pairs (both objects tracked) with >=1 correct prediction. Only ~22% of edges are scorable on average (see CLAUDE.md).",
            edges=rows, gt_pairs_not_found=miss), D / "relation_score.json")


# ---- capture --------------------------------------------------------------------------------------------------------------------------
def mock_models(imgs):
    """CPU dev stand-ins: SAM = filled boxes, flow = Farneback, VLM answers from an existing cache or canned text. Pictures only; not results."""
    def sam(img, bx):
        out = np.zeros((len(bx), H, W), bool)
        for k, (x0, y0, x1, y1) in enumerate(np.round(bx).astype(int)): out[k, y0:y1, x0:x1] = True
        return out
    def fl(a, b):
        g = lambda x: cv2.cvtColor(np.array(imgs[x]), cv2.COLOR_RGB2GRAY)
        return cv2.calcOpticalFlowFarneback(g(a), g(b), None, 0.5, 3, 15, 3, 5, 1.2, 0).transpose(2, 0, 1)
    return sam, fl


class MockVLM(RecVLM):
    def __call__(self, kind, images, text, max_tokens=1500):
        try: return super().__call__(kind, images, text, max_tokens)
        except Exception:
            ids = [int(x) for x in __import__("re").findall(r"(\d+)=", text)]
            raw = json.dumps([dict(s=ids[0], p="next to", o=ids[1])] if len(ids) > 1 else [])
            with self.lock: self.records.append(dict(kind=kind, frame=None if kind.startswith("relate") else self.frame, text=text, raw=raw, n_images=len(images), max_tokens=max_tokens, img=hashlib.md5(jpeg_b64(images[0]).encode()).hexdigest()))
            return raw


def capture(a):
    scene = a.scene; V = WT / scene; V.mkdir(parents=True, exist_ok=True)
    fr = frames_of(scene); fr = fr[:a.frames] if a.frames else fr; imgs = [rgb(scene, f) for f in fr]; pk = "v1"
    print(scene, len(fr), "frames ->", V, flush=True)
    (V / "logs").mkdir(exist_ok=True)
    cache = V / "logs" / "vlm_cache.json"
    if a.mock and not cache.exists() and (OUT / "sg" / scene / "vlm_cache.json").exists(): shutil.copy(OUT / "sg" / scene / "vlm_cache.json", cache)
    url = os.environ.get("VLM_URL", "http://localhost:8000/v1/chat/completions")
    if a.mock: sam, flow = mock_models(imgs); vlm = MockVLM(url, cache)
    else: sam, flow = SG.make_sam(), SG.make_flow(imgs); vlm = RecVLM(url, cache)
    B = WTBuilder(imgs, vlm, sam, flow, m1=a.m1, m2=a.m2, m3=a.m3, human="queue", review_dir=V / "logs" / "review", rel_prompts=[pk])
    try: keep, edges, _ = B.run()
    finally: vlm.save()
    variant = "walkthrough" if not a.mock else "walkthrough_mock"; SD = OUT / "sg" / scene / variant; SD.mkdir(parents=True, exist_ok=True)
    g, txt = write_outputs(B, keep, edges, fr, SD, scene)            # standard outputs (so sg_relscore.py works on them too)
    met = dict(scene=scene, variant=variant, frames=len(fr), ids_created=len(B.tracks), ids_kept=len(keep), edges=len(edges), vlm_calls=dict(B.vlm.calls),
               vlm_calls_total=sum(B.vlm.calls.values()), vlm_calls_cached=dict(B.vlm.hits), events=dict(B.stats))
    met.update(gt_metrics(B, keep, scene, fr)); write_dump(B, keep, scene, fr, SD); wj(met, SD / "metrics.json")
    # copy into the walkthrough (04_graph) next to the figures
    for f in ("scene_graph.json", "graph.txt", "metrics.json"): (V / "04_graph").mkdir(exist_ok=True); shutil.copy(SD / f, V / "04_graph" / f)
    if (V / "04_graph" / "crops").exists(): shutil.rmtree(V / "04_graph" / "crops")
    shutil.copytree(SD / "crops", V / "04_graph" / "crops")
    emit_input(scene, fr, imgs, V)
    for i in range(B.n):
        emit_detect(B, i, V)
        if i in B.trace: emit_track(B, keep, i, V)
        emit_relate(B, keep, edges, i, V, pk)
    emit_graph(B, keep, edges, g, V, pk, SD)
    emit_vs_gt(B, keep, edges, met, scene, fr, V, variant)
    with open(V / "logs" / "vlm_calls.jsonl", "w") as fh:
        for r in B.vlm.records: fh.write(json.dumps({k: r[k] for k in ("kind", "frame", "n_images", "max_tokens", "text", "raw")}) + "\n")
    wj(dict(scene=scene, frames=len(fr), model=SG.MODEL, sam="facebook/sam3 (box prompts)" if not a.mock else "MOCK", flow="WAFT a1" if not a.mock else "MOCK Farneback",
            relation_prompt=pk, m1=a.m1, m2=a.m2, m3=a.m3, maxgap=SG.MAXGAP, min_iou=SG.MIN_IOU, min_area=SG.MIN_AREA, dup_iou=SG.DUP_IOU, min_seen=SG.MIN_SEEN,
            min_stated=SG.MIN_STATED, mock=a.mock, commit=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
            vlm_calls=met["vlm_calls"], events=met["events"]), V / "logs" / "run_config.json")
    summary(argparse.Namespace(scene=scene, n=6, frame_list=""))


# ---- summary (CPU) --------------------------------------------------------------------------------------------------------------------
def text_panel(lines, w=TW + 80, h=TH, sz=13):
    """lines: [(text, rgb)] wrapped into a dark panel."""
    im = Image.new("RGB", (w, h), (24, 24, 28)); d = ImageDraw.Draw(im); f = font(sz, mono=True); d.rectangle((0, 0, w - 1, h - 1), outline=(255, 255, 255), width=3); y = 4; cw = max(10, int((w - 8) / (sz * 0.6)))
    for t, c in lines:
        for ln in textwrap.wrap(t, cw) or [""]:
            if y > h - sz - 2: d.text((4, y), "...", font=f, fill=(200, 200, 200)); return im
            d.text((4, y), ln, font=f, fill=c); y += sz + 3
    return im


def blank(msg, w=TW, h=TH):
    im = Image.new("RGB", (w, h), (40, 40, 44)); ImageDraw.Draw(im).text((8, h // 2 - 6), msg, font=font(12), fill=(190, 190, 190)); return im


def load_tile(p, msg="n/a"):
    return Image.open(p).convert("RGB").resize((TW, TH)) if Path(p).exists() else blank(msg)


def header(im, title):
    out = Image.new("RGB", (im.width, im.height + 26), (255, 255, 255)); out.paste(im, (0, 26)); ImageDraw.Draw(out).text((4, 5), title, font=font(13), fill=(0, 0, 0)); return out


def frame_row(V, i, sec):
    """One row of tiles: every pipeline stage for frame i, left to right."""
    p = lambda *x: V.joinpath(*x)
    det = json.load(open(p("01_detect", f"frame_{i:03d}", "parsed.json"))) if p("01_detect", f"frame_{i:03d}", "parsed.json").exists() else []
    dl = [(f"VLM output ({len(det)} objects)", (255, 255, 255))] + [((f"{e['det']}: " if "det" in e else "x  ") + f"{e['name']} [{e['type']}] " + ("" if e.get("status") == "kept" else e.get("status", "")),
          (120, 255, 120) if e.get("status") == "kept" else (255, 120, 120)) for e in det]
    rp = p("03_relate", f"frame_{i:03d}", "parsed.json"); rl = [("VLM relation output", (255, 255, 255))]
    if rp.exists():
        for s in json.load(open(rp))["statements"]:
            ok = s.get("status") == "counted"
            rl.append(((s["text"] if ok else f"{s.get('s')} {s.get('p')} {s.get('o')}  {s.get('status')}") + ("  [in final graph]" if s.get("edge_in_final_graph") else ""),
                       (120, 255, 120) if s.get("edge_in_final_graph") else ((220, 220, 120) if ok else (160, 160, 160))))
    else: rl.append(("no call: fewer than 2 tagged objects", (200, 200, 200)))
    tiles = [("1 RGB frame", load_tile(p("00_scannet_input", "rgb", f"{i:03d}.jpg"))), ("2 ScanNet GT instances (reference)", load_tile(p("00_scannet_input", "gt_instance_overlay", f"{i:03d}.jpg"))),
             ("3 VLM boxes (green kept)", load_tile(p("01_detect", f"frame_{i:03d}", "boxes.jpg"))), ("4 SAM 3 masks", load_tile(p("01_detect", f"frame_{i:03d}", "masks.jpg"))),
             ("5 WAFT flow (t-1 to t)", load_tile(p("02_track", f"frame_{i:03d}", "flow.jpg"), "first frame: no flow")),
             ("6 warped old masks vs new", load_tile(p("02_track", f"frame_{i:03d}", "warped_masks.jpg"))), ("7 tracks (identity)", load_tile(p("02_track", f"frame_{i:03d}", "tracks.jpg"))),
             ("8 tagged image sent to VLM", load_tile(p("03_relate", f"frame_{i:03d}", "tagged.jpg"), "no relation call")),
             ("9 VLM detect text", text_panel(dl, 2 * TW, TH)), ("10 VLM relation text", text_panel(rl, 2 * TW, TH))]
    return tiles


def block(V, i):
    """One frame as a grid, 3 rows x 4 columns of tiles (each with its own title): row 1 = input and detection, row 2 = flow, tracking and the
    relation input, row 3 = the two VLM text outputs (each two tiles wide)."""
    tiles = [(t, header(im, t)) for t, im in frame_row(V, i, None)]; cw, ch = TW, TH + 26
    cv = Image.new("RGB", (4 * cw, 34 + 3 * ch), (255, 255, 255)); ImageDraw.Draw(cv).text((6, 6), f"frame {i}   (t = {i * 0.5:.1f} s)", font=font(18), fill=(0, 0, 0))
    spots = [(0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (1, 1), (2, 1), (3, 1), (0, 2), (2, 2)]
    for (t, im), (cx, cy) in zip(tiles, spots): cv.paste(im, (cx * cw, 34 + cy * ch))
    return cv


def stitch(V, idxs, title=None):
    blocks = [np.array(block(V, i)) for i in idxs]
    gap = np.full((14, blocks[0].shape[1], 3), 90, np.uint8)
    return Image.fromarray(np.concatenate([x for b in blocks for x in (b, gap)][:-1], 0)) if blocks else None


def summary(a):
    V = WT / a.scene; n = len(list((V / "00_scannet_input" / "rgb").glob("*.jpg")))
    idxs = [int(x) for x in a.frame_list.split(",")] if a.frame_list else sorted(set(np.linspace(0, n - 1, min(a.n, n)).round().astype(int).tolist()))
    S = V / "visual_summary"; S.mkdir(exist_ok=True)
    if (V / "04_graph" / "scene_graph.json").exists(): draw_graph(V / "04_graph")
    top = stitch(V, idxs)
    gp, tp = V / "04_graph" / "graph.png", V / "04_graph" / "graph.txt"
    gim = Image.open(gp).convert("RGB") if gp.exists() else blank("no graph", 800, 600); gim.thumbnail((top.width // 2 - 20, 760))
    met = json.load(open(V / "04_graph" / "metrics.json")) if (V / "04_graph" / "metrics.json").exists() else {}
    rs = json.load(open(V / "05_vs_gt" / "relation_score.json")) if (V / "05_vs_gt" / "relation_score.json").exists() else None
    lines = [("SCENE GRAPH (end product)", (255, 255, 255))] + [(l, (230, 230, 230)) for l in (open(tp).read().splitlines() if tp.exists() else [])]
    lines += [("", (0, 0, 0)), ("NUMBERS", (255, 255, 255)), (f"IDs created {met.get('ids_created')}, kept {met.get('ids_kept')}, VLM calls {met.get('vlm_calls_total')}", (230, 230, 230)),
              (f"GT objects covered {met.get('gt_objects_covered')}/{met.get('gt_objects')}, tracks per object {met.get('tracks_per_covered_gt')}, purity {met.get('track_purity')}", (230, 230, 230))]
    if rs: lines.append((f"relations vs GT: precision {rs['precision']:.2f} ({rs['counts']['tp']}/{rs['counts']['pred']}), recall {rs['recall']:.2f} ({rs['counts']['found']}/{rs['counts']['gt_pairs']})", (230, 230, 230)))
    bottom = Image.new("RGB", (top.width, max(gim.height, 300) + 10), (255, 255, 255)); bottom.paste(gim, (10, 5))
    bottom.paste(text_panel(lines, top.width - gim.width - 40, bottom.height - 10, 13), (gim.width + 30, 5))
    full = Image.fromarray(np.concatenate([np.array(top), np.array(bottom)], 0)); save(full, S / "overview.jpg", 90)
    (S / "frames").mkdir(exist_ok=True)
    for i in range(n): save(stitch(V, [i]), S / "frames" / f"frame_{i:03d}.jpg", 88)
    wt(f"overview.jpg: frames {idxs}; each frame is a 4 x 3 grid of tiles (input and detection, flow and tracking, VLM text), scene graph and numbers at the bottom.\nframes/frame_NNN.jpg: the same grid for every frame.\n"
       "Rebuild with: python src/sg_walkthrough.py summary <scene> --n 8   (or --frame-list 0,5,12)\n", S / "README.txt")
    contact_sheet(V, n); readme(V, a.scene, n, idxs)
    print("wrote", S / "overview.jpg")


def contact_sheet(V, n):
    rows = []
    for i in range(n):
        r = lambda *x: "/".join(x)
        imgs = "".join(f'<figure><img src="{r(*pp)}" loading="lazy"><figcaption>{c}</figcaption></figure>' for c, pp in [
            ("RGB", ("00_scannet_input", "rgb", f"{i:03d}.jpg")), ("GT", ("00_scannet_input", "gt_instance_overlay", f"{i:03d}.jpg")), ("boxes", ("01_detect", f"frame_{i:03d}", "boxes.jpg")),
            ("SAM masks", ("01_detect", f"frame_{i:03d}", "masks.jpg")), ("flow", ("02_track", f"frame_{i:03d}", "flow.jpg")), ("warped", ("02_track", f"frame_{i:03d}", "warped_masks.jpg")),
            ("tracks", ("02_track", f"frame_{i:03d}", "tracks.jpg")), ("tagged", ("03_relate", f"frame_{i:03d}", "tagged.jpg"))] if (V.joinpath(*pp)).exists())
        txt = lambda p: html.escape(open(V / p).read()) if (V / p).exists() else "(none)"
        rows.append(f'<section><h3>frame {i} (t = {i * 0.5:.1f} s)</h3><div class="row">{imgs}</div>'
                    f'<details><summary>detect: prompt and raw VLM answer</summary><pre>{txt(f"01_detect/frame_{i:03d}/prompt.txt")}\n\n--- answer ---\n{txt(f"01_detect/frame_{i:03d}/vlm_raw.txt")}</pre></details>'
                    f'<details><summary>tracking: assignment.json</summary><pre>{txt(f"02_track/frame_{i:03d}/assignment.json")}</pre></details>'
                    f'<details><summary>relations: prompt and raw VLM answer</summary><pre>{txt(f"03_relate/frame_{i:03d}/prompt.txt")}\n\n--- answer ---\n{txt(f"03_relate/frame_{i:03d}/vlm_raw.txt")}</pre></details></section>')
    wt('<!doctype html><meta charset="utf-8"><title>walkthrough</title><style>body{font:14px sans-serif;margin:16px}.row{display:flex;gap:6px;overflow-x:auto}figure{margin:0}img{width:300px}'
       'figcaption{font-size:12px;text-align:center}pre{white-space:pre-wrap;background:#f4f4f4;padding:8px;font-size:12px}section{border-bottom:1px solid #ccc;margin-bottom:12px}</style>'
       '<h2>Walkthrough contact sheet</h2><p><a href="visual_summary/overview.jpg">visual_summary/overview.jpg</a> · <a href="04_graph/graph.png">graph</a> · <a href="04_graph/timeline.png">timeline</a></p>'
       + "".join(rows), V / "contact_sheet.html")


def readme(V, scene, n, idxs):
    cfg = json.load(open(V / "logs" / "run_config.json")) if (V / "logs" / "run_config.json").exists() else {}
    wt(f"""# Walkthrough of {scene}

Every output of every pipeline step for this one ScanNet scene ({n} frames, one every 0.5 s). Git-ignored; regenerate with `scripts/run_walkthrough.sh {scene}`.
Start with `visual_summary/overview.jpg` (frames {idxs}, all stages side by side) then `contact_sheet.html` (all frames, with raw VLM text).
Run settings: `logs/run_config.json` ({'MOCK RUN, not real models' if cfg.get('mock') else 'real models'}).

| Folder | What is in it | Produced by |
|---|---|---|
| `00_scannet_input/` | `rgb/` sampled frames, `gt_instance_overlay/`, `gt_label_overlay/` (ScanNet 2D ground truth, reference only), `gt_objects.json`, `sampled_frames.csv`, `scene_meta.json` | ScanNet extraction |
| `01_detect/frame_NNN/` | `prompt.txt`, `vlm_raw.txt` (raw answer), `parsed.json` (every object with kept/dropped reason), `boxes.jpg`, `masks.jpg`, `masks/det_k.png` | VLM {cfg.get('model', '')} then SAM 3 |
| `02_track/frame_NNN/` | `flow.jpg` / `flow.npz` (WAFT t-1 to t), `flow_direct_from_frame_NNN.jpg` (re-link after a gap), `warped_masks.jpg`, `iou_matrix.csv`, `assignment.json`, `tracks.jpg` | WAFT + Hungarian matching on mask IoU |
| `03_relate/frame_NNN/` | `tagged.jpg` (image the VLM saw), `prompt.txt`, `vlm_raw.txt`, `parsed.json` (each statement: counted or dropped, and whether it is in the final graph) | VLM relation prompt v1 |
| `04_graph/` | `votes.csv` (every candidate relation and its frame count), `scene_graph.json`, `graph.txt`, `graph.png`, `timeline.png`, `crops/`, `metrics.json` | voting (stated in >= 2 frames) |
| `05_vs_gt/` | `identity.json`, `track_vs_gt_NNN.jpg`, `gt_relations.json`, `relation_score.json` (each edge: correct / wrong / unscorable) | ScanNet 3D annotations (scoring only) |
| `visual_summary/` | `overview.jpg` (the one-photo stitch), `frames/frame_NNN.jpg` (one stitched row per frame) | `summary` |
| `logs/` | `run_config.json`, `vlm_calls.jsonl` (every VLM call, prompt + raw answer), `vlm_cache.json`, Slurm and vLLM logs | |

Frame NNN is the index in `00_scannet_input/sampled_frames.csv`. Track colours are stable per track ID across all pictures.
""", V / "README.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture"); c.add_argument("scene"); c.add_argument("--frames", type=int, default=0); c.add_argument("--mock", action="store_true")
    for m in ("m1", "m2", "m3"): c.add_argument(f"--{m}", action="store_true")
    s = sub.add_parser("summary"); s.add_argument("scene"); s.add_argument("--n", type=int, default=6); s.add_argument("--frame-list", default="")
    a = ap.parse_args()
    capture(a) if a.cmd == "capture" else summary(a)


if __name__ == "__main__":
    main()
