"""Stage 1 (GPU, .venv): SAM automatic masks (Option A proposals) and the Grounding DINO + SAM fixed-vocab baseline.
Writes out/seg_cmp/{samauto,dino_fixed}/ and timings to out/seg_cmp/timing_stage1.json."""
import json, sys, time
import numpy as np, torch
import torch.nn.functional as F
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, SamModel, SamProcessor
from sn_common import *

dev = "cuda" if torch.cuda.is_available() else "cpu"
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None          # smoke test: first N frames
PTS = int(sys.argv[2]) if len(sys.argv) > 2 else 24                # SAM auto grid points per side
FIXED = ["chair", "table", "desk", "cabinet", "shelf", "bookshelf", "sofa", "bed", "door", "window", "curtain", "blinds",
         "picture", "mirror", "lamp", "monitor", "tv", "pillow", "box", "bag", "toilet", "sink", "bathtub", "refrigerator",
         "counter", "trash can", "whiteboard", "towel"]

def sync():
    if dev == "cuda": torch.cuda.synchronize()

sam_p = SamProcessor.from_pretrained("facebook/sam-vit-base"); sam = SamModel.from_pretrained("facebook/sam-vit-base").to(dev).eval()
dino_p = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base")
dino = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-base").to(dev).eval()


@torch.no_grad()
def sam_boxes(img, boxes):
    """Box-prompted SAM -> (N,H,W) bool masks, SAM iou scores."""
    if len(boxes) == 0: return np.zeros((0, H, W), bool), []
    inp = sam_p(img, input_boxes=[boxes.tolist()], return_tensors="pt").to(dev)
    out = sam(**inp, multimask_output=False)
    m = sam_p.image_processor.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"].cpu(), inp["reshaped_input_sizes"].cpu())[0][:, 0].numpy()
    return m, out.iou_scores[0, :, 0].cpu().tolist()


def mask_nms(masks, scores, thr=0.7):
    """Greedy NMS on (N,H,W) bool masks by score, IoU computed at 1/4 resolution."""
    if len(masks) == 0: return []
    order = np.argsort(-np.asarray(scores)); s = torch.from_numpy(masks[:, ::4, ::4].reshape(len(masks), -1)).float().to(dev)
    inter = s @ s.T; a = s.sum(1); iou = (inter / (a[:, None] + a[None] - inter + 1e-9)).cpu().numpy()
    keep = []
    for i in order:
        if all(iou[i, j] <= thr for j in keep): keep.append(int(i))
    return keep


@torch.no_grad()
def sam_auto(img, pts=PTS, batch=64, iou_thr=0.86, stab_thr=0.9, min_area=1000, max_masks=80):
    inp = sam_p(img, return_tensors="pt").to(dev)
    emb = sam.get_image_embeddings(inp["pixel_values"])
    xs = (np.arange(pts) + 0.5) / pts
    grid = np.stack(np.meshgrid(xs * W, xs * H), -1).reshape(-1, 2) * (1024 / max(H, W))
    cand, cs = [], []
    for b in range(0, len(grid), batch):
        p = torch.tensor(grid[b:b + batch], dtype=torch.float32, device=dev)[None, :, None, :]
        out = sam(image_embeddings=emb, input_points=p, input_labels=torch.ones(p.shape[:3], dtype=torch.long, device=dev), multimask_output=True)
        lg = out.pred_masks[0]                                   # (n,3,256,256) logits
        io = out.iou_scores[0]                                   # (n,3)
        sel = io > iou_thr
        if not sel.any(): continue
        l = lg[sel][:, None]                                     # (k,1,256,256)
        l = F.interpolate(l, size=(1024, 1024), mode="bilinear")[:, 0, :round(1024 * H / max(H, W)), :round(1024 * W / max(H, W))]
        l = F.interpolate(l[:, None], size=(H, W), mode="bilinear")[:, 0]
        stab = ((l > 1.0).flatten(1).sum(1).float() / ((l > -1.0).flatten(1).sum(1).float() + 1e-6))   # stability score
        m = l > 0; area = m.flatten(1).sum(1)
        ok = (stab > stab_thr) & (area >= min_area)
        cand.append(m[ok].cpu().numpy()); cs.append((io[sel] * stab)[ok].cpu().numpy())
    if not cand: return np.zeros((0, H, W), bool), []
    cand, cs = np.concatenate(cand), np.concatenate(cs)
    keep = mask_nms(cand, cs)[:max_masks]
    return cand[keep], cs[keep].tolist()


@torch.no_grad()
def dino_boxes(img, vocab, thr=0.3):
    text = ". ".join(vocab) + "."
    inp = dino_p(images=img, text=text, return_tensors="pt").to(dev)
    res = dino(**inp)
    det = dino_p.post_process_grounded_object_detection(res, inp.input_ids, threshold=thr, text_threshold=thr, target_sizes=[img.size[::-1]])[0]
    return det["boxes"].cpu().numpy(), list(det.get("text_labels", det.get("labels"))), det["scores"].cpu().tolist()


if __name__ == "__main__":
    frames = subset()[:LIMIT] if LIMIT else subset()
    T = {"samauto": 0.0, "dino_fixed": 0.0, "n": len(frames)}
    for k, (s, f) in enumerate(frames):
        img = rgb(s, f)
        sync(); t = time.perf_counter()
        m, sc = sam_auto(img); sync(); T["samauto"] += time.perf_counter() - t
        save_pred("samauto", s, f, m, [""] * len(m), sc)
        t = time.perf_counter()
        b, lab, ds = dino_boxes(img, FIXED); m, _ = sam_boxes(img, b); sync(); T["dino_fixed"] += time.perf_counter() - t
        save_pred("dino_fixed", s, f, m, lab, ds)
        if k % 20 == 0: print(k, s, f, "samauto", len(sc), "dino", len(lab), {a: round(v / (k + 1), 2) for a, v in T.items() if a != "n"}, flush=True)
    if T["samauto"] or not (CMP / "timing_stage1.json").exists(): json.dump(T, open(CMP / "timing_stage1.json", "w"))
