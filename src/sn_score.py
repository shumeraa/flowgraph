"""Score segmentation+labeling options against the GT 2D masks on the dev comparison subset (no eval split).
Matching: one-to-one greedy, IoU>0.5, GT instances and predictions with area >= MIN_AREA (1500 px at 640x480).
 recall      : matched / GT *objects* (labelled, not wall/floor/ceiling)          recall_all : matched / all GT instances (incl. unlabelled fragments, structure)
 precision   : matched predictions / predictions (match against any GT instance incl. wall/floor/unlabelled)
 label acc   : among matched pairs with a labelled GT object: predicted word -> NYU40 (or ScanNet20) == GT; unmapped words count as wrong
 e2e recall  : matched AND NYU40 label correct / GT objects"""
import json, sys
import numpy as np
from sn_common import *

SC20 = {c: i + 1 for i, c in enumerate(SCANNET20)}
MERGES = {"B+C": ["vlm_sam", "vocab_dino"], "A+B": ["sam_vlm", "vlm_sam"], "A+B+C": ["sam_vlm", "vlm_sam", "vocab_dino"],
          "B+C+DINOfixed": ["vlm_sam", "vocab_dino", "dino_fixed"]}
SAM3 = len(sys.argv) > 1 and sys.argv[1] == "sam3"        # python sn_score.py sam3 -> SAM 3 versions, results_sam3.json
CUTS = {"sam3_fixed@.5": ("sam3_fixed", .5), "vocab_sam3@.5": ("vocab_sam3", .5)}      # text-prompt methods re-scored with a higher score cut
NAMES = {"dino_fixed": "Baseline: Grounding DINO (fixed vocab) + SAM", "sam_vlm": "A: SAM-auto, VLM per mask", "vlm_sam": "B: VLM boxes, SAM per box",
         "vocab_dino": "C: VLM vocab -> DINO + SAM"}

if SAM3:
    MERGES = {"B+D": ["vlm_sam3", "vocab_sam3"], "A+B+D": ["sam_vlm3", "vlm_sam3", "vocab_sam3"]}
    NAMES = {"dino_fixed3": "Baseline: Grounding DINO (fixed vocab) + SAM 3 masks", "sam3_fixed": "Baseline-T: SAM 3 text prompts, fixed vocab",
             "sam_vlm3": "A: SAM 3 auto masks, VLM per mask", "vlm_sam3": "B: VLM boxes, SAM 3 per box", "vocab_dino3": "C: VLM vocab -> DINO + SAM 3",
             "vocab_sam3": "D: VLM vocab -> SAM 3 text prompts", "sam3_fixed@.5": "Baseline-T, score >= 0.5", "vocab_sam3@.5": "D, score >= 0.5"}
    CALLS = {"dino_fixed3": 0, "sam3_fixed": 0, "vlm_sam3": 1, "vocab_dino3": 1, "vocab_sam3": 1, "sam3_fixed@.5": 0, "vocab_sam3@.5": 1}


def small_iou(a, b):
    A = a[:, ::2, ::2].reshape(len(a), -1).astype(np.float32); B = b[:, ::2, ::2].reshape(len(b), -1).astype(np.float32)
    inter = A @ B.T; return inter / (A.sum(1)[:, None] + B.sum(1)[None] - inter + 1e-9)


def merge(parts, thr=0.5):
    """parts: list of (masks, labels, scores) in priority order. Add a mask only if IoU<=thr with every accepted one."""
    M, L, S = np.zeros((0, H, W), bool), [], []
    for m, l, s in parts:
        for j in range(len(m)):
            if len(M) and small_iou(m[j:j + 1], M).max() > thr: continue
            M = np.concatenate([M, m[j:j + 1]]); L.append(l[j]); S.append(s[j])
    return M, L, S


def main():
    frames = subset(); methods = list(NAMES); acc = {k: dict(npred=0, tp=0, ngt_obj=0, tp_obj=0, ngt_all=0, tp_all=0, lab_n=0, lab_ok=0, lab20_ok=0, unmapped=0, e2e=0, calls=0, per_scene={}) for k in methods + list(MERGES)}
    vm = json.load(open(CMP / "vlm_maskcls.json"))
    for k, (s, f) in enumerate(frames):
        ins, info = gt(s, f)
        objs = {g for g, (n, a) in info.items() if a >= MIN_AREA and n > 0 and n not in STRUCT}
        allg = {g for g, (n, a) in info.items() if a >= MIN_AREA}
        preds = {}
        for m in methods:
            src, cut = CUTS.get(m, (m, None)); ms, lab, sc, ex = load_pred(src, s, f)
            if cut is not None:
                kp = [j for j in range(len(sc)) if sc[j] >= cut]; ms = ms[kp]; lab = [lab[j] for j in kp]; sc = [sc[j] for j in kp]
            preds[m] = (ms, lab, sc)
            acc[m]["calls"] += ex.get("n_proposals", 0) if m.startswith("sam_vlm") else (CALLS[m] if SAM3 else {"dino_fixed": 0, "vlm_sam": 1, "vocab_dino": 1}[m])
        for name, parts in MERGES.items():
            preds[name] = merge([preds[p] for p in parts])      # VLM calls of a merge = sum of its parts (set after the loop)
        for name, (ms, lab, sc) in preds.items():
            a = acc[name]; keep = [j for j in range(len(ms)) if ms[j].sum() >= MIN_AREA]; ms = ms[keep]; lab = [lab[j] for j in keep]
            mt = match(ms, ins, info); a["npred"] += len(ms); a["tp"] += len(mt); a["ngt_obj"] += len(objs); a["ngt_all"] += len(allg)
            a["tp_all"] += sum(1 for _, g, _ in mt if g in allg)
            for j, g, _ in mt:
                if g not in objs: continue
                a["tp_obj"] += 1; gn = info[g][0]; pn = word_to_nyu(lab[j]); a["lab_n"] += 1
                a["lab_ok"] += pn == gn; a["unmapped"] += pn == 0; a["e2e"] += pn == gn
                a["lab20_ok"] += SC20.get(pn, 0) == SC20.get(gn, 0)
            ps = a["per_scene"].setdefault(s, [0, 0]); ps[0] += sum(1 for _, g, _ in mt if g in objs); ps[1] += len(objs)
        if k % 40 == 0: print(k, s, f, flush=True)
    # calls of merges = sum of parts
    for name, parts in MERGES.items(): acc[name]["calls"] = sum(acc[p]["calls"] for p in parts if p not in ("dino_fixed", "dino_fixed3"))
    T = {}
    for fn in (("timing_sam3_s1.json", "timing_sam3_s3.json", "timing_vlm.json", "timing_vlm3.json") if SAM3 else ("timing_stage1.json", "timing_stage3.json", "timing_vlm.json")):
        try: T.update(json.load(open(CMP / fn)))
        except FileNotFoundError: pass
    n = len(frames); t = lambda *k: sum(T.get(x, 0) for x in k) / n
    sec = {"dino_fixed": t("dino_fixed"), "vlm_sam": t("boxes_s", "vlm_sam"), "vocab_dino": t("vocab_s", "vocab_dino"), "sam_vlm": t("samauto", "maskcls_s")}
    if SAM3:
        sec = {"dino_fixed3": t("dino_fixed3"), "sam3_fixed": t("sam3_fixed"), "vlm_sam3": t("boxes_s", "vlm_sam3"), "vocab_dino3": t("vocab_s", "vocab_dino3"),
               "vocab_sam3": t("vocab_s", "vocab_sam3"), "sam_vlm3": t("samauto3", "maskcls_s"), "sam3_fixed@.5": t("sam3_fixed"), "vocab_sam3@.5": t("vocab_s", "vocab_sam3")}
    for name, parts in MERGES.items(): sec[name] = sum(sec[p] for p in parts)
    res = {}
    for name, a in acc.items():
        res[name] = dict(recall_obj=a["tp_obj"] / max(a["ngt_obj"], 1), recall_all=a["tp_all"] / max(a["ngt_all"], 1), precision=a["tp"] / max(a["npred"], 1),
                         nyu40_acc=a["lab_ok"] / max(a["lab_n"], 1), sc20_acc=a["lab20_ok"] / max(a["lab_n"], 1), unmapped=a["unmapped"] / max(a["lab_n"], 1),
                         e2e_recall=a["e2e"] / max(a["ngt_obj"], 1), preds_per_frame=a["npred"] / n, calls_per_frame=a["calls"] / n, s_per_frame=sec[name],
                         recall_scene_std=float(np.std([x / max(y, 1) for x, y in a["per_scene"].values()])), ngt_obj=a["ngt_obj"], n_frames=n)
    json.dump(res, open(CMP / ("results_sam3.json" if SAM3 else "results.json"), "w"), indent=1)
    print("| Option | recall | recall (all GT) | precision | NYU40 acc | ScanNet20 acc | e2e recall | masks/frame | VLM calls/frame | s/frame |\n|---|---|---|---|---|---|---|---|---|---|")
    for name, r in res.items():
        print(f"| {NAMES.get(name, name)} | {r['recall_obj']:.2f} | {r['recall_all']:.2f} | {r['precision']:.2f} | {r['nyu40_acc']:.2f} | {r['sc20_acc']:.2f} | {r['e2e_recall']:.2f} | {r['preds_per_frame']:.1f} | {r['calls_per_frame']:.1f} | {r['s_per_frame']:.1f} |")


if __name__ == "__main__":
    main()
