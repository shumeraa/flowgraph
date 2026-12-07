"""Stretch goal: a textual scene graph for one small ScanNet dev scene from RGB frames only, using VLM -> SAM -> WAFT -> VLM.
  1 VLM   : labelled boxes per frame (Option B)            2 SAM : mask per box
  3 WAFT  : warp each track's last mask into the new frame, Hungarian-match to the new masks by IoU  -> object identities
  4 VLM   : per frame, the tracked objects are drawn with ID tags; the VLM lists (subject, predicate, object)
  5 vote  : an edge is kept if it is stated in >= half of the frames where both objects are visible  -> graph.txt
VLM = OpenAI-compatible vLLM server (VLM_URL). Usage: python sn_graph.py scene0318_00 [flow|noflow]   (noflow = ablation: no warping)"""
import base64, io, json, os, re, sys, urllib.request
from collections import Counter, defaultdict
import numpy as np, torch, cv2
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sn_common import *

SCENE = sys.argv[1]; FLOW = (sys.argv[2] if len(sys.argv) > 2 else "flow") == "flow"
URL = os.environ.get("VLM_URL", "http://localhost:8000/v1/chat/completions")
MAXGAP = 3            # a track may be missing this many frames and still be re-linked (one direct flow from its last-seen frame)
MIN_IOU = 0.3         # warped-mask / new-mask overlap needed to link
MIN_SEEN = 2          # tracks seen in fewer frames are dropped as detector noise
PRED = ["on", "under", "next to", "in front of", "behind", "inside"]
CFG = os.environ.get("CFG", "base")              # tracker variant of sn_trackvar.py (base = the rule of the first run); outputs get the variant as a suffix
SUF = "" if CFG == "base" else "_" + CFG
D = OUT / "graph" / SCENE; D.mkdir(parents=True, exist_ok=True)
HINT = ("chair, table, desk, sofa, bed, cabinet, shelf, bookshelf, door, window, curtain, picture, mirror, pillow, lamp, tv, box, bag, "
        "books, toilet, sink, bathtub, refrigerator, counter, trash can, whiteboard, towel, clothes, night stand, dresser, paper")
P_BOXES = ("Detect every distinct object and piece of furniture visible in this image, including small ones (not walls, floor or ceiling). "
           "Name each with a short singular lowercase noun, preferably one of: " + HINT + ". Give each its own tight bounding box in "
           "coordinates normalised to 0-1000 (x1,y1,x2,y2; origin top-left). Answer with a JSON list only: "
           '[{"label": "chair", "bbox_2d": [x1, y1, x2, y2]}, ...]. One entry per object instance.')
P_REL = ("The objects in this image are marked with numbered tags. List the clearly visible spatial relations between pairs of tagged "
         "objects. Use only these predicates: " + ", ".join(PRED) + ". 'on' = resting on top of; 'inside' = contained in. Only state relations "
         "you are confident about, and do not repeat a relation in both directions. Answer with a JSON list only: "
         '[{"s": 3, "p": "on", "o": 5}, ...] where s and o are tag numbers. Tags: ')


def vlm(img, text, max_tokens=1500):
    b = io.BytesIO(); img.save(b, "JPEG", quality=92)
    body = {"model": "Qwen/Qwen3.8-27B", "temperature": 0, "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()}},
                                                      {"type": "text", "text": text}]}]}
    r = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))["choices"][0]["message"]["content"]


def json_list(t):
    m = re.search(r"\[.*\]", t, re.S)
    try: return json.loads(m.group(0)) if m else []
    except json.JSONDecodeError: return [json.loads(o) for o in re.findall(r"\{[^{}]*\}", t)]


def cached(name, fn):
    p = D / name
    if p.exists(): return json.load(open(p))
    out = fn(); json.dump(out, open(p, "w")); return out


# ---- SAM (box -> mask). SAM 1 base by default; SAM3=1 uses SAM 3's interactive head ------------------------------------------------
def make_sam():
    if os.environ.get("SAM3"):
        from transformers import Sam3TrackerModel, Sam3TrackerProcessor
        p = Sam3TrackerProcessor.from_pretrained("facebook/sam3"); m = Sam3TrackerModel.from_pretrained("facebook/sam3").cuda().eval()
        @torch.no_grad()
        def seg(img, bx):
            e = m.get_image_embeddings(p(images=img, return_tensors="pt")["pixel_values"].cuda())
            b = torch.tensor(bx * np.array([1008 / W, 1008 / H] * 2, np.float32), device="cuda")[None]
            lg = m(image_embeddings=e, input_boxes=b, multimask_output=False).pred_masks[0, :, 0][:, None].float()
            return (torch.nn.functional.interpolate(lg, size=(H, W), mode="bilinear")[:, 0] > 0).cpu().numpy()
        return seg
    from transformers import SamModel, SamProcessor
    p = SamProcessor.from_pretrained("facebook/sam-vit-base"); m = SamModel.from_pretrained("facebook/sam-vit-base").cuda().eval()
    @torch.no_grad()
    def seg(img, bx):
        inp = p(img, input_boxes=[bx.tolist()], return_tensors="pt").to("cuda")
        o = m(**inp, multimask_output=False)
        return p.image_processor.post_process_masks(o.pred_masks.cpu(), inp["original_sizes"].cpu(), inp["reshaped_input_sizes"].cpu())[0][:, 0].numpy()
    return seg


# ---- tracking ---------------------------------------------------------------------------------------------------------------------------
K7 = np.ones((7, 7), np.uint8)
def iou(a, b): u = (a | b).sum(); return float((a & b).sum() / u) if u else 0.0

def splat(mask, fl):
    ys, xs = np.nonzero(mask); out = np.zeros((H, W), np.uint8)
    nx = np.round(xs + fl[0, ys, xs]).astype(int); ny = np.round(ys + fl[1, ys, xs]).astype(int); ok = (nx >= 0) & (nx < W) & (ny >= 0) & (ny < H)
    out[ny[ok], nx[ok]] = 1
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, K7).astype(bool)


def tag_image(img, items):
    """items: [(track_id, mask)] -> image with a box outline and an ID tag per object."""
    a = np.array(img).copy()
    for tid, m in items:
        ys, xs = np.nonzero(m); x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        cv2.rectangle(a, (int(x0), int(y0)), (int(x1), int(y1)), (255, 255, 0), 1)
        cx, cy = int(xs.mean()), int(ys.mean()); s = str(tid); (tw, th), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(a, (cx - 3, cy - th - 3), (cx + tw + 3, cy + 4), (0, 0, 0), -1); cv2.putText(a, s, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    return Image.fromarray(a)


def main():
    fr = frames_of(SCENE); imgs = [rgb(SCENE, f) for f in fr]; n = len(fr); print(SCENE, n, "frames, flow" if FLOW else "frames, NO flow", flush=True)
    # 1-2: VLM boxes -> SAM masks
    raw = cached("vlm_boxes.json", lambda: [vlm(im, P_BOXES, 3000) for im in imgs])
    sam = make_sam(); dets = []                                     # dets[i] = list of (label, mask), duplicates removed
    for i in range(n):
        o = [x for x in json_list(raw[i]) if isinstance(x, dict) and isinstance(x.get("bbox_2d"), list) and len(x["bbox_2d"]) == 4]
        bx = np.array([x["bbox_2d"] for x in o], np.float32).reshape(-1, 4) / 1000 * np.array([W, H, W, H], np.float32)
        ok = (bx[:, 2] > bx[:, 0] + 2) & (bx[:, 3] > bx[:, 1] + 2); o = [x for x, g in zip(o, ok) if g]
        ms = sam(imgs[i], bx[ok]) if len(o) else []
        keep = []
        for m, x in zip(ms, o):
            if m.sum() >= MIN_AREA and all(iou(m, k[1]) < 0.7 for k in keep): keep.append((str(x.get("label", "object")).lower().strip(), m))
        dets.append(keep)
    # 3: tracking with WAFT
    if FLOW:
        from waft_flow import load_waft, flow
        wm = load_waft("cuda"); fcache = {}
        def fl(a, b):
            if (a, b) not in fcache: fcache[(a, b)] = flow(wm, np.array(imgs[a]), np.array(imgs[b])).cpu().numpy()
            return fcache[(a, b)]
    tracks = []                                                      # {id, last_i, last_mask, labels:[], seen:[(frame, det index)]}
    assign = [[None] * len(d) for d in dets]                         # track id of every detection
    if CFG != "base":
        import sn_trackvar as TV
        tracks, assign = TV.run(dets, [np.array(x) for x in imgs], fl if FLOW else None, {**TV.DEF, **TV.VARS[CFG], "flow": FLOW})
    for i in (range(n) if CFG == "base" else []):
        cand = [t for t in tracks if 1 <= i - t["last_i"] <= MAXGAP]
        S = np.zeros((len(cand), len(dets[i])))
        for a, t in enumerate(cand):
            pm = splat(t["last_mask"], fl(t["last_i"], i)) if FLOW else t["last_mask"]       # direct flow from the last-seen frame
            for b, (_, m) in enumerate(dets[i]): S[a, b] = iou(pm, m)
        used = set()
        if S.size:
            for a, b in zip(*linear_sum_assignment(-S)):
                if S[a, b] >= MIN_IOU: t = cand[a]; t["last_i"], t["last_mask"] = i, dets[i][b][1]; t["labels"].append(dets[i][b][0]); t["seen"].append((i, b)); assign[i][b] = t["id"]; used.add(b)
        for b, (l, m) in enumerate(dets[i]):
            if b not in used: tid = len(tracks) + 1; tracks.append(dict(id=tid, last_i=i, last_mask=m, labels=[l], seen=[(i, b)])); assign[i][b] = tid
    if os.environ.get("TRACE"):                                      # debugging: per-frame detections with track id and best GT instance, then stop
        tr = []
        for i in range(n):
            ins, info = gt(SCENE, fr[i]); row = []
            for b, (l, m) in enumerate(dets[i]):
                best, bi = 0, None
                for g, (nyu, a) in info.items():
                    if a >= MIN_AREA and nyu > 0 and nyu not in STRUCT:
                        v = iou(m, ins == g)
                        if v > best: best, bi = v, g
                ys, xs = np.nonzero(m)
                row.append(dict(label=l, track=assign[i][b], gt=bi, gt_iou=round(best, 2), area=int(m.sum()), box=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]))
            tr.append(dict(frame=i, dets=row, gt_present={str(g): info[g][0] for g in info if info[g][1] >= MIN_AREA and info[g][0] > 0 and info[g][0] not in STRUCT}))
        json.dump(tr, open(D / f"trace_{'flow' if FLOW else 'noflow'}{SUF}.json", "w")); print("trace written"); return
    keep_t = {t["id"]: t for t in tracks if len(t["seen"]) >= MIN_SEEN}
    name = {tid: f"{Counter(t['labels']).most_common(1)[0][0]}_{tid}" for tid, t in keep_t.items()}
    # identity quality vs ScanNet GT: majority GT instance of each track
    gtmaj, fragments, pure, tot = {}, defaultdict(set), 0, 0
    for tid, t in keep_t.items():
        votes = Counter()
        for i, b in t["seen"]:
            ins, info = gt(SCENE, fr[i]); m = dets[i][b][1]; best, bi = 0, None
            for g, (nyu, a) in info.items():
                if a >= MIN_AREA and nyu > 0 and nyu not in STRUCT:
                    v = iou(m, ins == g)
                    if v > best: best, bi = v, g
            if best > 0.5: votes[bi] += 1
        if votes: g = votes.most_common(1)[0][0]; gtmaj[tid] = g; fragments[g].add(tid); pure += votes[g]; tot += sum(votes.values())
    # 4: relations per frame with ID tags (only tracks that survive MIN_SEEN)
    def rel_frame(i):
        items = [(assign[i][b], dets[i][b][1]) for b in range(len(dets[i])) if assign[i][b] in keep_t]
        if len(items) < 2: return []
        tags = ", ".join(f"{tid}={name[tid].rsplit('_', 1)[0]}" for tid, _ in items)
        return vlm(tag_image(imgs[i], items), P_REL + tags, 800)
    rel_raw = cached(f"vlm_rel_{'flow' if FLOW else 'noflow'}{SUF}.json", lambda: [rel_frame(i) for i in range(n)])
    # 5: vote
    vis = [set(assign[i][b] for b in range(len(dets[i])) if assign[i][b] in keep_t) for i in range(n)]
    cnt, den = Counter(), Counter()
    for i in range(n):
        seen = set()
        for r in (json_list(rel_raw[i]) if rel_raw[i] else []):
            try: s, p, o = int(r["s"]), str(r["p"]).lower().strip(), int(r["o"])
            except (KeyError, ValueError, TypeError): continue
            if p not in PRED or s == o or s not in vis[i] or o not in vis[i]: continue
            key = (min(s, o), p, max(s, o)) if p == "next to" else (s, p, o)
            if key not in seen: seen.add(key); cnt[key] += 1
    edges = []
    for (s, p, o), c in cnt.items():
        both = sum(1 for v in vis if s in v and o in v)
        if c >= 2 and c / both >= 0.5: edges.append((s, p, o, c, both))
    best = {}
    for e in sorted(edges, key=lambda e: -e[3]): best.setdefault(frozenset((e[0], e[2])), e)       # one predicate per object pair
    edges = sorted(best.values(), key=lambda e: -e[3])
    txt = [f"Scene graph of {SCENE} ({n} frames, {n * 0.5:.0f} s)", "", "Objects:"] + [f"  {name[t]}  (seen in {len(keep_t[t]['seen'])} frames)" for t in sorted(keep_t)] + ["", "Relations:"] + \
          [f"  {name[s]} {p} {name[o]}   [{c}/{both} frames]" for s, p, o, c, both in edges]
    open(D / f"graph_{'flow' if FLOW else 'noflow'}{SUF}.txt", "w").write("\n".join(txt)); print("\n".join(txt))
    ngt = len({g for f in fr for g, (nyu, a) in gt(SCENE, f)[1].items() if a >= MIN_AREA and nyu > 0 and nyu not in STRUCT})
    met = dict(scene=SCENE, flow=FLOW, frames=n, tracks=len(keep_t), tracks_matched_to_gt=len(gtmaj), gt_objects=ngt, gt_objects_covered=len(fragments),
               tracks_per_covered_gt=float(np.mean([len(v) for v in fragments.values()])) if fragments else None, track_purity=pure / max(tot, 1),
               edges=len(edges), vlm_calls=2 * n)
    json.dump(met, open(D / f"metrics_{'flow' if FLOW else 'noflow'}{SUF}.json", "w"), indent=1); print(met)
    if FLOW:                                                          # picture: tagged frames over time
        pick = np.linspace(0, n - 1, 4).astype(int); tiles = []
        for i in pick: tiles.append(np.array(tag_image(imgs[i], [(assign[i][b], dets[i][b][1]) for b in range(len(dets[i])) if assign[i][b] in keep_t])))
        Image.fromarray(np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)).save(D / f"tracks{SUF}.jpg", quality=90)


if __name__ == "__main__":
    main()
