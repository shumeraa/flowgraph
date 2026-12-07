"""Improvements to Option B (VLM boxes -> SAM 3 masks) on the dev split. Stages (python sn_bimprove.py <stage>):
  sam      GPU, no VLM : B with different SAM prompts on the cached VLM boxes -> methods b_multi (3 masks per box, keep the one whose outline best fits the box), b_pt (box + centre point)
  vlm      VLM server  : pass2 (second call: "what is not boxed yet?"), tiles (2x2 zoomed crops + whole image), dense (B on every frame of the DENSE scenes, for flow tests)
  sam2     GPU         : masks for pass2 / tiles / dense frames
  temporal GPU + WAFT  : use neighbouring frames (t-1, t+1) warped with flow to filter / fill the detections of frame t (DENSE scenes, subset frames)
  score    CPU         : score everything on the 400-frame subset (and the temporal variants on their frames) -> out/seg_cmp/results_bimprove.json
Same metrics as sn_score.py (IoU>0.5 one-to-one, area >= 1500, objects without wall/floor/ceiling)."""
import base64, io, json, os, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cv2
from PIL import Image
from sn_common import *

MODE = sys.argv[1]
URL = os.environ.get("VLM_URL", "http://localhost:8000/v1/chat/completions")
SZ = 1008
DENSE = DEV[::2]                                  # 10 of the 20 dev scenes get every frame processed (flow tests need consecutive frames)
SC20 = {c: i + 1 for i, c in enumerate(SCANNET20)}
_a = sys.argv; sys.argv = sys.argv[:1]
from sn_vlm import P_BOXES, HINT                  # sn_vlm parses argv on import
sys.argv = _a
P_PASS2 = ("The yellow rectangles mark objects that were already found. List every object or piece of furniture that is visible in this image "
           "but is NOT yet inside a yellow rectangle, including small items on tables and shelves (not walls, floor or ceiling). Name each with a "
           "short singular lowercase noun, preferably one of: " + HINT + ". Give each its own tight bounding box in coordinates normalised to "
           '0-1000 (x1,y1,x2,y2; origin top-left). Answer with a JSON list only: [{"label": "chair", "bbox_2d": [x1, y1, x2, y2]}, ...]. '
           "If nothing is missing, answer [].")
P_TILE = P_BOXES.replace("visible in this image", "visible in this image (a close-up crop of a larger scene; ignore objects that are cut off by the crop border)")


# ---------------------------------------------------------------- helpers
def json_list(t):
    m = re.search(r"\[.*\]", t, re.S)
    try: return json.loads(m.group(0)) if m else []
    except json.JSONDecodeError:
        out = []
        for o in re.findall(r"\{[^{}]*\}", t):          # malformed list: keep every object that parses on its own
            try: out.append(json.loads(o))
            except json.JSONDecodeError: pass
        return out


def clean(objs):
    """VLM objects -> (labels, boxes in pixels (N,4)) with degenerate boxes removed."""
    o = [x for x in objs if isinstance(x, dict) and isinstance(x.get("bbox_2d"), list) and len(x["bbox_2d"]) == 4 and all(isinstance(v, (int, float)) for v in x["bbox_2d"])]
    bx = np.array([x["bbox_2d"] for x in o], np.float32).reshape(-1, 4) / 1000.0 * np.array([W, H, W, H], np.float32)
    ok = (bx[:, 2] > bx[:, 0] + 2) & (bx[:, 3] > bx[:, 1] + 2)
    return [str(x.get("label", "")) for x, g in zip(o, ok) if g], bx[ok]


def ask(img, text, max_tokens=3000):
    b = io.BytesIO(); img.save(b, "JPEG", quality=92)
    body = {"model": "Qwen/Qwen3.8-27B", "temperature": 0, "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()}}, {"type": "text", "text": text}]}]}
    for _ in range(3):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900))["choices"][0]["message"]["content"]
        except Exception as e: err = e
    raise err


def iou_mat(a, b):
    A = a[:, ::2, ::2].reshape(len(a), -1).astype(np.float32); B = b[:, ::2, ::2].reshape(len(b), -1).astype(np.float32)
    inter = A @ B.T; return inter / (A.sum(1)[:, None] + B.sum(1)[None] - inter + 1e-9)


def dedupe(ms, labs, scs, thr=0.7):
    """keep a mask only if IoU <= thr with every earlier kept mask (input order = priority)"""
    keep = []
    for j in range(len(ms)):
        if keep and iou_mat(ms[j:j + 1], ms[keep]).max() > thr: continue
        keep.append(j)
    return ms[keep], [labs[j] for j in keep], [scs[j] for j in keep]


def mask_boxes(m):
    """tight boxes (N,4) of masks (N,H,W)"""
    r, c = m.any(2), m.any(1); out = np.zeros((len(m), 4), np.float32)
    for k in range(len(m)):
        if r[k].any(): ys, xs = np.nonzero(r[k])[0], np.nonzero(c[k])[0]; out[k] = [xs.min(), ys.min(), xs.max(), ys.max()]
    return out


def box_iou(a, b):
    ix = np.maximum(0, np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])); iy = np.maximum(0, np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]))
    inter = ix * iy; ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None] - inter + 1e-9)


# ---------------------------------------------------------------- SAM 3 (interactive head)
def load_sam():
    import torch
    from transformers import Sam3TrackerModel, Sam3TrackerProcessor
    p = Sam3TrackerProcessor.from_pretrained("facebook/sam3"); m = Sam3TrackerModel.from_pretrained("facebook/sam3").cuda().eval()
    F = torch.nn.functional; sc = np.array([SZ / W, SZ / H], np.float32)

    @torch.no_grad()
    def seg(img, boxes, mode="box"):
        """boxes (N,4) px -> masks (N,H,W) bool, predicted IoU (N,). mode: box | pt (box + centre point) | multi (3 masks per box, keep the one whose outline fits the box best)"""
        if len(boxes) == 0: return np.zeros((0, H, W), bool), []
        emb = m.get_image_embeddings(p(images=img, return_tensors="pt")["pixel_values"].cuda())
        b = torch.tensor(boxes * np.tile(sc, 2), device="cuda")[None]; kw = {}
        if mode == "pt":
            c = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1) * sc
            kw = dict(input_points=torch.tensor(c, dtype=torch.float32, device="cuda")[None, :, None, :], input_labels=torch.ones((1, len(boxes), 1), dtype=torch.long, device="cuda"))
        out = m(image_embeddings=emb, input_boxes=b, multimask_output=(mode == "multi"), **kw)
        lg = out.pred_masks[0].float(); io_ = out.iou_scores[0].float()          # (N,K,h,w), (N,K)
        N, K = lg.shape[:2]
        ms = (F.interpolate(lg.reshape(N * K, 1, *lg.shape[2:]), size=(H, W), mode="bilinear")[:, 0] > 0).reshape(N, K, H, W).cpu().numpy()
        if K == 1: return ms[:, 0], io_[:, 0].cpu().tolist()
        fit = np.stack([box_iou(mask_boxes(ms[:, k]), boxes).diagonal() for k in range(K)], 1)       # (N,K) outline-vs-box agreement
        k = fit.argmax(1); return ms[np.arange(N), k], io_.cpu().numpy()[np.arange(N), k].tolist()
    return seg


def cached_boxes():
    vb = json.load(open(CMP / "vlm_boxes.json")); return vb


# ---------------------------------------------------------------- stages
def stage_sam():
    seg = load_sam(); vb = cached_boxes(); t0 = time.time()
    for k, (s, f) in enumerate(subset()):
        key = f"{s}_{f}"; img = rgb(s, f)
        labs, bx = clean(vb[key]["objs"])
        for name, mode in (("b_multi", "multi"), ("b_pt", "pt")):
            if (CMP / name / f"{key}.npz").exists(): continue
            try: m, sc = seg(img, bx, mode)
            except Exception as e: print("FAILED", name, repr(e)[:300], flush=True); continue
            save_pred(name, s, f, m, labs, sc, {"boxes": bx.tolist()})
        if k % 40 == 0: print("sam", k, key, round(time.time() - t0), "s", flush=True)


def par(jobs, fn, n=32):
    with ThreadPoolExecutor(n) as ex: return list(ex.map(fn, jobs))


def stage_vlm():
    vb = cached_boxes(); frames = subset(); t0 = time.time()
    # pass2: draw the first-pass boxes, ask for what is missing
    p = CMP / "vlm_boxes_pass2.json"
    if not p.exists():
        def j2(sf):
            s, f = sf; labs, bx = clean(vb[f"{s}_{f}"]["objs"]); a = np.array(rgb(s, f)).copy()
            for x in bx.astype(int): cv2.rectangle(a, (x[0], x[1]), (x[2], x[3]), (255, 255, 0), 2)
            return {"objs": json_list(ask(Image.fromarray(a), P_PASS2))}
        res = par(frames, j2); json.dump({f"{s}_{f}": r for (s, f), r in zip(frames, res)}, open(p, "w")); print("pass2 done", round(time.time() - t0), "s", flush=True)
    # tiles: 4 overlapping crops (60% of each side), boxes mapped back to the full image, boxes cut by an inner tile border dropped
    p = CMP / "vlm_boxes_tiles.json"
    if not p.exists():
        TW, TH = int(0.6 * W), int(0.6 * H); origins = [(0, 0), (W - TW, 0), (0, H - TH), (W - TW, H - TH)]
        def jt(a):
            (s, f), (x0, y0) = a; img = rgb(s, f).crop((x0, y0, x0 + TW, y0 + TH)).resize((TW * 2, TH * 2), Image.BICUBIC)
            labs, bx = clean(json_list(ask(img, P_TILE))); keep, out = [], []
            for l, b in zip(labs, bx):                      # b in tile pixels (tile coordinates are 0-1000 of the tile -> scaled with W,H above, so rescale)
                bb = b / np.array([W, H, W, H], np.float32) * np.array([TW, TH, TW, TH], np.float32) + np.array([x0, y0, x0, y0], np.float32)
                cut = (x0 > 0 and bb[0] < x0 + 6) or (y0 > 0 and bb[1] < y0 + 6) or (x0 == 0 and TW < W and bb[2] > x0 + TW - 6) or (y0 == 0 and TH < H and bb[3] > y0 + TH - 6)
                if not cut: out.append({"label": l, "bbox_2d": (bb / np.array([W, H, W, H], np.float32) * 1000).round().astype(int).tolist()})
            return out
        jobs = [(sf, o) for sf in frames for o in origins]; res = par(jobs, jt)
        agg = {f"{s}_{f}": {"objs": []} for s, f in frames}
        for ((s, f), _), r in zip(jobs, res): agg[f"{s}_{f}"]["objs"] += r
        json.dump(agg, open(p, "w")); print("tiles done", round(time.time() - t0), "s", flush=True)
    # dense: option B (same prompt) on every frame of the DENSE scenes that is not in the subset yet
    p = CMP / "vlm_boxes_dense.json"
    if not p.exists():
        todo = [(s, f) for s in DENSE for f in frames_of(s) if f"{s}_{f}" not in vb]
        res = par(todo, lambda sf: {"objs": json_list(ask(rgb(*sf), P_BOXES))}); json.dump({f"{s}_{f}": r for (s, f), r in zip(todo, res)}, open(p, "w"))
        print("dense done", len(todo), "frames", round(time.time() - t0), "s", flush=True)


def stage_sam2():
    seg = load_sam(); vb = cached_boxes(); t0 = time.time()
    p2 = json.load(open(CMP / "vlm_boxes_pass2.json")); tl = json.load(open(CMP / "vlm_boxes_tiles.json")); dn = json.load(open(CMP / "vlm_boxes_dense.json"))
    for k, (s, f) in enumerate(subset()):
        key = f"{s}_{f}"; img = rgb(s, f); l1, b1 = clean(vb[key]["objs"])
        for name, extra in (("b_pass2", p2[key]["objs"]), ("b_tiles", tl[key]["objs"])):
            if (CMP / name / f"{key}.npz").exists(): continue
            l2, b2 = clean(extra); labs = l1 + l2; bx = np.concatenate([b1, b2]) if len(b2) else b1
            m, sc = seg(img, bx); m, labs, sc = dedupe(m, labs, sc) if len(m) else (m, labs, sc)
            save_pred(name, s, f, m, labs, sc)
        if k % 40 == 0: print("sam2", k, key, round(time.time() - t0), "s", flush=True)
    for k, (key, v) in enumerate(dn.items()):
        s, f = key.rsplit("_", 1)[0], int(key.rsplit("_", 1)[1])
        if (CMP / "vlm_sam3" / f"{key}.npz").exists(): continue
        labs, bx = clean(v["objs"]); m, sc = seg(rgb(s, f), bx); save_pred("vlm_sam3", s, f, m, labs, sc, {"boxes": bx.tolist()})
        if k % 100 == 0: print("dense", k, len(dn), round(time.time() - t0), "s", flush=True)


# ---------------------------------------------------------------- scoring
class Acc:
    def __init__(s): s.d = dict(npred=0, tp=0, ngt=0, tp_obj=0, lab=0, lab20=0, e2e=0, n=0, calls=0)

    def add(s, ms, labs, ins, info, calls):
        objs = {g for g, (n, a) in info.items() if a >= MIN_AREA and n > 0 and n not in STRUCT}
        keep = [j for j in range(len(ms)) if ms[j].sum() >= MIN_AREA]; ms = ms[keep]; labs = [labs[j] for j in keep]
        mt = match(ms, ins, info); d = s.d; d["npred"] += len(ms); d["tp"] += len(mt); d["ngt"] += len(objs); d["n"] += 1; d["calls"] += calls
        for j, g, _ in mt:
            if g not in objs: continue
            gn = info[g][0]; pn = word_to_nyu(labs[j]); d["tp_obj"] += 1; d["lab"] += 1; d["lab20"] += SC20.get(pn, 0) == SC20.get(gn, 0); d["e2e"] += pn == gn

    def row(s):
        d = s.d; return dict(recall=d["tp_obj"] / max(d["ngt"], 1), precision=d["tp"] / max(d["npred"], 1), label_acc=d["lab20"] / max(d["lab"], 1),
                             recall_correct_label=d["e2e"] / max(d["ngt"], 1), masks_per_frame=d["npred"] / max(d["n"], 1), vlm_calls_per_frame=d["calls"] / max(d["n"], 1), frames=d["n"])


def stage_score():
    frames = subset(); A = {}; calls = {"vlm_sam3": 1, "b_multi": 1, "b_pt": 1, "b_pass2": 2, "b_tiles": 5}
    cuts = {"filt_box60": ("box", .6), "filt_box75": ("box", .75), "filt_sam85": ("sam", .85), "filt_sam92": ("sam", .92)}
    for k, (s, f) in enumerate(frames):
        ins, info = gt(s, f)
        for name, c in calls.items():
            if not (CMP / name / f"{s}_{f}.npz").exists(): continue
            ms, labs, sc, ex = load_pred(name, s, f); A.setdefault(name, Acc()).add(ms, labs, ins, info, c)
        if (CMP / "vlm_sam3" / f"{s}_{f}.npz").exists():
            ms, labs, sc, ex = load_pred("vlm_sam3", s, f)
            fit = box_iou(mask_boxes(ms), np.array(ex["boxes"], np.float32).reshape(-1, 4)).diagonal() if len(ms) else np.zeros(0)
            for name, (kind, thr) in cuts.items():
                v = fit if kind == "box" else np.array(sc); kp = np.nonzero(v >= thr)[0]
                A.setdefault(name, Acc()).add(ms[kp], [labs[j] for j in kp], ins, info, 1)
        if k % 100 == 0: print("score", k, flush=True)
    res = {n: a.row() for n, a in A.items()}; json.dump(res, open(CMP / "results_bimprove.json", "w"), indent=1)
    for n, r in res.items(): print(f"{n:12s} recall {r['recall']:.3f}  precision {r['precision']:.3f}  label {r['label_acc']:.3f}  recall+label {r['recall_correct_label']:.3f}  masks {r['masks_per_frame']:.1f}  calls {r['vlm_calls_per_frame']:.0f}  n={r['frames']}")


def stage_temporal():
    """neighbours t-1 / t+1 of every subset frame of the DENSE scenes are warped into t with WAFT. filter: keep a detection only if a warped
    neighbour mask overlaps it (IoU>=.3). fill: add a warped neighbour mask that matches no detection of t (any = from either neighbour, both = the same
    object present in both neighbours, IoU>=.5 between the two warped masks)."""
    sys.path.insert(0, str(ROOT / "src")); from waft_flow import load_waft, flow
    from sn_flowlib import splat
    wm = load_waft("cuda"); A = {}; sub = [sf for sf in subset() if sf[0] in DENSE]; t0 = time.time()
    for k, (s, f) in enumerate(sub):
        fr = frames_of(s); p = fr.index(f); nb = [fr[q] for q in (p - 1, p + 1) if 0 <= q < len(fr)]
        ins, info = gt(s, f); ms, labs, sc, _ = load_pred("vlm_sam3", s, f); cur = np.array(rgb(s, f))
        warped = []                                              # per neighbour: (masks, labels) moved into frame t
        for g in nb:
            m2, l2, _, _ = load_pred("vlm_sam3", s, g); big = [j for j in range(len(m2)) if m2[j].sum() >= MIN_AREA]
            if not big: warped.append((np.zeros((0, H, W), bool), [])); continue
            fl = flow(wm, np.array(rgb(s, g)), cur).cpu().numpy()
            warped.append((np.stack([splat(m2[j], fl) for j in big]), [l2[j] for j in big]))
        big = [j for j in range(len(ms)) if ms[j].sum() >= MIN_AREA]; ms = ms[big]; labs = [labs[j] for j in big]
        supp = np.zeros(len(ms), bool)
        for wmk, _ in warped:
            if len(wmk) and len(ms): supp |= iou_mat(ms, wmk).max(1) >= 0.3
        filt = ms if len(nb) == 0 else ms[supp]; filt_l = labs if len(nb) == 0 else [l for l, u in zip(labs, supp) if u]
        def fills(base, mode):
            out_m, out_l = [], []
            cands = [(m, l, q) for q, (wmk, wl) in enumerate(warped) for m, l in zip(wmk, wl) if m.sum() >= MIN_AREA]
            for m, l, q in cands:
                if len(base) and iou_mat(m[None], base).max() >= 0.3: continue
                if out_m and iou_mat(m[None], np.stack(out_m)).max() >= 0.5: continue
                if mode == "both":
                    other = [w for q2, (w, _) in enumerate(warped) if q2 != q and len(w)]
                    if not other or iou_mat(m[None], other[0]).max() < 0.5: continue
                out_m.append(m); out_l.append(l)
            return out_m, out_l
        variants = {"base": (ms, labs)}
        variants["filter"] = (filt, filt_l)
        for mode in ("any", "both"):
            fm, fl_ = fills(ms, mode); variants[f"fill_{mode}"] = (np.concatenate([ms, np.stack(fm)]) if fm else ms, labs + fl_)
        fm, fl_ = fills(filt, "both"); variants["filter+fill_both"] = (np.concatenate([filt, np.stack(fm)]) if fm else filt, filt_l + fl_)
        for n_, (m_, l_) in variants.items(): A.setdefault(n_, Acc()).add(m_, l_, ins, info, 1)
        if k % 25 == 0: print("temporal", k, len(sub), round(time.time() - t0), "s", {n_: round(a.row()["recall"], 3) for n_, a in A.items()}, flush=True)
    res = {n: a.row() for n, a in A.items()}; json.dump(res, open(CMP / "results_temporal.json", "w"), indent=1)
    for n, r in res.items(): print(f"{n:18s} recall {r['recall']:.3f}  precision {r['precision']:.3f}  label {r['label_acc']:.3f}  masks {r['masks_per_frame']:.1f}  n={r['frames']}")


if __name__ == "__main__":
    {"sam": stage_sam, "vlm": stage_vlm, "sam2": stage_sam2, "score": stage_score, "temporal": stage_temporal}[MODE]()
