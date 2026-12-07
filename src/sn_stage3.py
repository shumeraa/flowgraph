"""Stage 3 (GPU, .venv): turn the VLM outputs into masks.
  vlm_boxes  : SAM per VLM box                                  -> out/seg_cmp/vlm_sam      (Option B)
  vlm_vocab  : Grounding DINO with the VLM vocab + SAM          -> out/seg_cmp/vocab_dino   (Option C)
  samauto + vlm_maskcls: keep masks the VLM named               -> out/seg_cmp/sam_vlm      (Option A)"""
import json, sys, time
import numpy as np, torch
from sn_stage1 import *          # models + helpers (loads SAM / DINO)

if __name__ == "__main__":
    frames = subset()[:LIMIT] if LIMIT else subset()
    vb = json.load(open(CMP / "vlm_boxes.json")); vv = json.load(open(CMP / "vlm_vocab.json")); vm = json.load(open(CMP / "vlm_maskcls.json"))
    T = {"vlm_sam": 0.0, "vocab_dino": 0.0, "n": len(frames)}
    for k, (s, f) in enumerate(frames):
        key, img = f"{s}_{f}", rgb(s, f)
        # B: boxes (0-1000 normalised) -> pixels -> SAM
        objs = [o for o in vb[key]["objs"] if isinstance(o, dict) and isinstance(o.get("bbox_2d"), list) and len(o["bbox_2d"]) == 4]
        bx = np.array([o["bbox_2d"] for o in objs], np.float32).reshape(-1, 4) / 1000.0 * np.array([W, H, W, H], np.float32)
        ok = (bx[:, 2] > bx[:, 0] + 2) & (bx[:, 3] > bx[:, 1] + 2); objs = [o for o, g in zip(objs, ok) if g]; bx = bx[ok]
        sync(); t = time.perf_counter(); m, sc = sam_boxes(img, bx); sync(); T["vlm_sam"] += time.perf_counter() - t
        save_pred("vlm_sam", s, f, m, [str(o.get("label", "")) for o in objs], sc, {"boxes": bx.tolist()})
        # C: VLM vocab -> DINO -> SAM
        words = list(dict.fromkeys(vv[key]["words"]))[:40] or ["object"]
        sync(); t = time.perf_counter(); b, lab, ds = dino_boxes(img, words); m, _ = sam_boxes(img, b); sync(); T["vocab_dino"] += time.perf_counter() - t
        save_pred("vocab_dino", s, f, m, lab, ds)
        # A: SAM-auto masks the VLM labelled with an object (not none)
        m, _, sc, _ = load_pred("samauto", s, f); lab = [vm.get(key, {}).get(str(j), "none") for j in range(len(m))]
        keep = [j for j, l in enumerate(lab) if l not in ("none", "")]
        save_pred("sam_vlm", s, f, m[keep], [lab[j] for j in keep], [sc[j] for j in keep], {"n_proposals": len(m)})
        if k % 40 == 0: print(k, key, len(objs), len(lab), len(keep), flush=True)
    json.dump(T, open(CMP / "timing_stage3.json", "w"))
