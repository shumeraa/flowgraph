"""SAM 3 versions of the segmentation comparison (GPU, .venv). One model family (facebook/sam3) for every option.
  Sam3Model          : text prompt (noun phrase) -> all instances of that concept   (Option D, and the text-only fixed-vocab baseline)
  Sam3TrackerModel   : box / point prompts, like SAM 1                              (A, B, C and the DINO baseline with SAM 3 masks)
Usage:  python sn_sam3.py stage1 [LIMIT]   -> out/seg_cmp/{samauto3,dino_fixed3,sam3_fixed}   timing_sam3_s1.json
        python sn_sam3.py stage3 [LIMIT]   -> out/seg_cmp/{vlm_sam3,vocab_dino3,vocab_sam3,sam_vlm3}   timing_sam3_s3.json
stage3 needs vlm_boxes.json, vlm_vocab.json (reused: the VLM calls do not depend on the mask model) and vlm_maskcls3.json
(`sn_vlm.py maskcls3`, VLM labels for the samauto3 masks)."""
import faulthandler, json, os, sys, time
faulthandler.dump_traceback_later(300, repeat=True, file=sys.stderr)      # shows where a slow step is stuck
import numpy as np, torch
import torch.nn.functional as F
from transformers import Sam3Model, Sam3Processor, Sam3TrackerModel, Sam3TrackerProcessor
from sn_common import *

dev = "cuda"
MODE = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
PTS = 24
TEXT_THR = 0.3                      # saved cut for text prompts; scoring can raise it (scores are saved)
SZ = 1008                           # SAM 3 input size (image is squashed to 1008x1008, no padding)

_argv = sys.argv; sys.argv = sys.argv[:1]          # sn_stage1 parses argv on import
from sn_stage1 import FIXED, dino_boxes            # same fixed vocabulary / DINO detector as the SAM 1 runs (also loads SAM 1, unused here)
sys.argv = _argv


def sync(): torch.cuda.synchronize()


trk_p = Sam3TrackerProcessor.from_pretrained("facebook/sam3"); trk = Sam3TrackerModel.from_pretrained("facebook/sam3").to(dev).eval()
txt_p = Sam3Processor.from_pretrained("facebook/sam3"); txt = Sam3Model.from_pretrained("facebook/sam3").to(dev).eval()


def mask_nms(masks, scores, thr=0.7):
    if len(masks) == 0: return []
    order = np.argsort(-np.asarray(scores)); s = torch.from_numpy(masks[:, ::4, ::4].reshape(len(masks), -1)).float().to(dev)
    inter = s @ s.T; a = s.sum(1); iou = (inter / (a[:, None] + a[None] - inter + 1e-9)).cpu().numpy()
    keep = []
    for i in order:
        if all(iou[i, j] <= thr for j in keep): keep.append(int(i))
    return keep


@torch.no_grad()
def embed(img):
    pv = trk_p(images=img, return_tensors="pt")["pixel_values"].to(dev)
    return trk.get_image_embeddings(pv)


@torch.no_grad()
def tracker_boxes(img, boxes, emb=None):
    """Box-prompted SAM 3 (interactive head) -> (N,H,W) bool, predicted IoU."""
    if len(boxes) == 0: return np.zeros((0, H, W), bool), []
    emb = emb if emb is not None else embed(img)
    b = torch.tensor(np.asarray(boxes, np.float32) * np.array([SZ / W, SZ / H, SZ / W, SZ / H], np.float32), device=dev)[None]
    out = trk(image_embeddings=emb, input_boxes=b, multimask_output=False)
    lg = out.pred_masks[0, :, 0][:, None]                                    # (N,1,h,w)
    m = (F.interpolate(lg.float(), size=(H, W), mode="bilinear")[:, 0] > 0).cpu().numpy()
    return m, out.iou_scores[0, :, 0].float().cpu().tolist()


@torch.no_grad()
def tracker_auto(img, pts=PTS, batch=64, iou_thr=0.86, stab_thr=0.9, min_area=1000, max_masks=80):
    """Same automatic mask generator as Option A with SAM 1 (point grid, stability filter, mask NMS), on SAM 3's interactive head."""
    emb = embed(img)
    xs = (np.arange(pts) + 0.5) / pts
    grid = np.stack(np.meshgrid(xs * SZ, xs * SZ), -1).reshape(-1, 2)
    cand, cs = [], []
    for b in range(0, len(grid), batch):
        p = torch.tensor(grid[b:b + batch], dtype=torch.float32, device=dev)[None, :, None, :]
        out = trk(image_embeddings=emb, input_points=p, input_labels=torch.ones(p.shape[:3], dtype=torch.long, device=dev), multimask_output=True)
        lg = out.pred_masks[0].float(); io = out.iou_scores[0].float()       # (n,3,h,w), (n,3)
        sel = io > iou_thr
        if not sel.any(): continue
        l = F.interpolate(lg[sel][:, None], size=(H, W), mode="bilinear")[:, 0]
        stab = (l > 1.0).flatten(1).sum(1).float() / ((l > -1.0).flatten(1).sum(1).float() + 1e-6)
        m = l > 0; ok = (stab > stab_thr) & (m.flatten(1).sum(1) >= min_area)
        cand.append(m[ok].cpu().numpy()); cs.append((io[sel] * stab)[ok].cpu().numpy())
    if not cand: return np.zeros((0, H, W), bool), []
    cand, cs = np.concatenate(cand), np.concatenate(cs)
    keep = mask_nms(cand, cs)[:max_masks]
    return cand[keep], cs[keep].tolist()


@torch.no_grad()
def text_masks(img, words, thr=TEXT_THR, nms=0.7):
    """Each word is a SAM 3 concept prompt; returns all instances of every word, cross-word NMS. -> masks, labels, scores"""
    pv = txt_p(images=img, return_tensors="pt")["pixel_values"].to(dev)
    ve = txt.get_vision_features(pixel_values=pv)
    M, L, S = [], [], []
    for w in words:
        tok = txt_p.tokenizer(w, return_tensors="pt", padding="max_length", max_length=32, truncation=True).to(dev)
        out = txt(vision_embeds=ve, input_ids=tok["input_ids"], attention_mask=tok["attention_mask"])
        r = txt_p.post_process_instance_segmentation(out, threshold=thr, mask_threshold=0.5, target_sizes=[(H, W)])[0]
        if len(r["scores"]) == 0: continue
        M.append(r["masks"].bool().cpu().numpy()); S += r["scores"].float().cpu().tolist(); L += [w] * len(r["scores"])
    if not M: return np.zeros((0, H, W), bool), [], []
    M = np.concatenate(M); keep = mask_nms(M, S, nms)
    return M[keep], [L[i] for i in keep], [S[i] for i in keep]


if __name__ == "__main__":
    frames = subset()[:LIMIT] if LIMIT else subset()
    if MODE == "stage1":
        T = {"samauto3": 0.0, "dino_fixed3": 0.0, "sam3_fixed": 0.0, "n": len(frames)}
        for k, (s, f) in enumerate(frames):
            img = rgb(s, f)
            sync(); t = time.perf_counter(); m, sc = tracker_auto(img); sync(); T["samauto3"] += time.perf_counter() - t
            save_pred("samauto3", s, f, m, [""] * len(m), sc)
            if LIMIT: print("  auto", round(time.perf_counter() - t, 2), len(sc), flush=True)
            t = time.perf_counter(); b, lab, ds = dino_boxes(img, FIXED); m, _ = tracker_boxes(img, b); sync(); T["dino_fixed3"] += time.perf_counter() - t
            save_pred("dino_fixed3", s, f, m, lab, ds)
            if LIMIT: print("  dino+box", round(time.perf_counter() - t, 2), len(lab), flush=True)
            t = time.perf_counter(); m, lab2, sc2 = text_masks(img, FIXED); sync(); T["sam3_fixed"] += time.perf_counter() - t
            save_pred("sam3_fixed", s, f, m, lab2, sc2)
            if LIMIT: print("  text", round(time.perf_counter() - t, 2), len(lab2), flush=True)
            if k % 20 == 0: print(k, s, f, "auto", len(sc), "dino", len(lab), "text", len(lab2), {a: round(v / (k + 1), 2) for a, v in T.items() if a != "n"}, flush=True)
        if not LIMIT: json.dump(T, open(CMP / "timing_sam3_s1.json", "w"))
    else:
        SKIP_A = bool(os.environ.get("SKIP_A"))      # SKIP_A=1: only the parts that do not need the VLM server (can run beside stage 1); a later run without it fills in A
        vb = json.load(open(CMP / "vlm_boxes.json")); vv = json.load(open(CMP / "vlm_vocab.json")); vm = {} if SKIP_A else json.load(open(CMP / "vlm_maskcls3.json"))
        T = {"vlm_sam3": 0.0, "vocab_dino3": 0.0, "vocab_sam3": 0.0}
        done = lambda m, s, f: (CMP / m / f"{s}_{f}.npz").exists()          # resumable: finished frames are skipped, timings are accumulated over runs
        for k, (s, f) in enumerate(frames):
            key, img = f"{s}_{f}", rgb(s, f)
            objs = []
            if not done("vlm_sam3", s, f):
                objs = [o for o in vb[key]["objs"] if isinstance(o, dict) and isinstance(o.get("bbox_2d"), list) and len(o["bbox_2d"]) == 4]
                bx = np.array([o["bbox_2d"] for o in objs], np.float32).reshape(-1, 4) / 1000.0 * np.array([W, H, W, H], np.float32)
                ok = (bx[:, 2] > bx[:, 0] + 2) & (bx[:, 3] > bx[:, 1] + 2); objs = [o for o, g in zip(objs, ok) if g]; bx = bx[ok]
                sync(); t = time.perf_counter(); m, sc = tracker_boxes(img, bx); sync(); T["vlm_sam3"] += time.perf_counter() - t
                save_pred("vlm_sam3", s, f, m, [str(o.get("label", "")) for o in objs], sc, {"boxes": bx.tolist()})
            words = list(dict.fromkeys(vv[key]["words"]))[:40] or ["object"]
            if not done("vocab_dino3", s, f):
                sync(); t = time.perf_counter(); b, lab, ds = dino_boxes(img, words); m, _ = tracker_boxes(img, b); sync(); T["vocab_dino3"] += time.perf_counter() - t
                save_pred("vocab_dino3", s, f, m, lab, ds)
            if not done("vocab_sam3", s, f):
                t = time.perf_counter(); m, lab, sc = text_masks(img, words); sync(); T["vocab_sam3"] += time.perf_counter() - t
                save_pred("vocab_sam3", s, f, m, lab, sc)
            if not SKIP_A:
                m, _, sc, _ = load_pred("samauto3", s, f); lab = [vm.get(key, {}).get(str(j), "none") for j in range(len(m))]
                keep = [j for j, l in enumerate(lab) if l not in ("none", "")]
                save_pred("sam_vlm3", s, f, m[keep], [lab[j] for j in keep], [sc[j] for j in keep], {"n_proposals": len(m)})
            if k % 40 == 0: print(k, key, len(objs), len(words), flush=True)
        if not LIMIT:
            p = CMP / "timing_sam3_s3.json"; old = json.load(open(p)) if p.exists() else {}
            json.dump({**{c: old.get(c, 0.0) + T[c] for c in T}, "n": len(frames)}, open(p, "w"))
