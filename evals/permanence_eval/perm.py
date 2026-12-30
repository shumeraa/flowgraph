"""Object permanence eval on ScanNet: give every detection an object ID with each arm (perm_score.py scores the IDs).
All arms get the same VLM + SAM 3 detections and the same WAFT linking (gap <= 3 frames); they differ in how an object that was away gets
its old ID back. M1 and M3 are off; an "unsure" VLM answer means a new ID.
  waft      nothing more (baseline)
  gap8      WAFT links over gaps of up to 8 frames (one direct flow from the last-seen frame)
  m2        the pipeline's M2: the VLM compares with the <= 4 most recently seen objects of the same type
  dino_XX   the earlier object with the most similar crop (DINOv2 CLS, cosine, best over its sightings) if similarity >= 0.XX. All
            thresholds are run; the scorer picks one on the dev scenes and reports only that one
  dino_vlm  the 4 most similar earlier objects of any type, then the VLM decides as in M2
Scenes: sn_common.EVAL (all arms) and sn_common.DEV (waft and dino_XX only, to pick the threshold). Every frame is used.
ScanNet: splits/eval.txt + dev.txt, output here in out/. ScanNet++ (FLOWGRAPH_DATASET=scannetpp): spp_test + spp_select, output in
$FLOWGRAPH_DATA/scannetpp/evals/permanence_eval/.
Detector answers are read from ../vlm_sam_eval/out/<scene>/vlm.jsonl when there (asked again otherwise).
Output out/<scene>/: dets.npz/.json, vlm.jsonl (answer cache), pred.json (IDs; written last = scene done). GT is not used here.
Usage: python perm.py work | status"""
import json, os, re, sys, threading, time, traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vlm_sam_eval"))
import run as vs                                                           # VLM client, SAM loader, scene locks of the first eval
from sg_pipeline import LETTERS, MAX_CAND, MAXGAP, MIN_IOU, Builder, P_DET, P_REID, json_obj, mask_box, red_box
from sn_common import DEV, EVAL, SN, SPP, W, H, frames_of, rgb
from sn_flowlib import splat

DET_CACHE = vs.OUT                                                         # detector answers of the VLM + SAM eval
OUT = vs.OUT = Path(os.environ.get("PERM_OUT", SN / "evals/permanence_eval" if SPP else HERE / "out"))              # vs.claim / vs.done look in vs.OUT
THRS = [40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95]
P_REID_ANY = P_REID.replace("each with one previously seen {type} in a red box", "each with one previously seen object in a red box")
assert P_REID_ANY != P_REID


# ---- detections (shared by all arms) ----
def detections(s, imgs, get_sam, vlm):
    """list (frames) of list of {name, type, mask, src}, made by the pipeline's own Builder.detect"""
    p = OUT / s / "dets.npz"
    if (OUT / s / "dets.json").exists():
        nm = json.load(open(OUT / s / "dets.json")); k = 0; out = []
        ms = np.unpackbits(np.load(p)["masks"], axis=1)[:, :H * W].astype(bool).reshape(-1, H, W)
        for f in nm: out.append([dict(name=a, type=b, mask=ms[k + j], src="vlm") for j, (a, b) in enumerate(f)]); k += len(f)
        return out
    pool = ThreadPoolExecutor(vs.THREADS); fut = [pool.submit(vlm.ask, "detect", [im], P_DET.format(), 3000) for im in imgs]
    try:
        B = Builder(imgs, lambda *a: cur["text"], get_sam(), None, m1=False, m2=False)
        for i in range(len(imgs)): cur = fut[i].result(); B.detect(i)
    finally: pool.shutdown(cancel_futures=True)
    np.savez_compressed(p, masks=np.stack([np.packbits(d["mask"]) for f in B.dets for d in f]))
    json.dump([[(d["name"], d["type"]) for d in f] for f in B.dets], open(OUT / s / "dets.json", "w"))
    return B.dets


def obj_crop(img, m):
    """square 224 crop of the object, everything that is not the object grey"""
    x0, y0, x1, y1 = mask_box(m); a = np.where(m[..., None], np.array(img), 124).astype(np.uint8)[y0:y1 + 1, x0:x1 + 1]
    q = max(a.shape[:2]); c = np.full((q, q, 3), 124, np.uint8); oy, ox = (q - a.shape[0]) // 2, (q - a.shape[1]) // 2
    c[oy:oy + a.shape[0], ox:ox + a.shape[1]] = a
    return np.array(Image.fromarray(c).resize((224, 224), Image.BICUBIC))


def load_dino():
    import torch
    from transformers import Dinov2Model
    m = Dinov2Model.from_pretrained("facebook/dinov2-base").cuda().eval()
    mean, std = (torch.tensor(v, device="cuda")[None, :, None, None] for v in ([.485, .456, .406], [.229, .224, .225]))

    @torch.no_grad()
    def emb(crops):
        out = []
        for k in range(0, len(crops), 64):
            x = torch.from_numpy(np.stack(crops[k:k + 64])).cuda().permute(0, 3, 1, 2).float() / 255
            out.append(torch.nn.functional.normalize(m((x - mean) / std).last_hidden_state[:, 0], dim=1).cpu().numpy())
        return np.concatenate(out)
    return emb


# ---- arms ----
class Warps:
    """IoU of detection (q, b) warped into frame i with every detection of frame i. Shared by all arms, so each warp is done once."""
    def __init__(self, dets, flow): self.dets, self.flow, self.lock, self.memo, self.i = dets, flow, threading.RLock(), {}, -1

    def __call__(self, q, b, i):
        with self.lock:
            if i != self.i:
                self.i, self.memo = i, {}; self.G = np.stack([d["mask"] for d in self.dets[i]]).reshape(len(self.dets[i]), -1); self.area = self.G.sum(1)
            if (q, b) not in self.memo:
                m = splat(self.dets[q][b]["mask"], self.flow(q, i)).reshape(-1); inter = self.G[:, m].sum(1)
                self.memo[q, b] = inter / np.maximum(self.area + m.sum() - inter, 1)
            return self.memo[q, b]


class Arm(Builder):
    """Pipeline tracker on given detections. gap: longest WAFT link in frames. mode: None | m2 | dino (thr) | dino_vlm"""
    def __init__(self, imgs, dets, emb, warps, vlm=None, gap=MAXGAP, mode=None, thr=None):
        super().__init__(imgs, vlm, None, None, m1=False, m2=mode in ("m2", "dino_vlm"), m3=False, human="queue")
        self.given, self.emb, self.warps, self.gap, self.mode, self.thr = dets, emb, warps, gap, mode, thr

    def detect(self, i): self.dets.append(self.given[i]); self.assign.append([None] * len(self.given[i]))

    def track(self, i):                                                   # Builder.track with shared warps and its own gap
        cand = [t for t, tr in self.tracks.items() if 1 <= i - tr["last_i"] <= self.gap]
        if cand and self.dets[i]:
            S = np.stack([self.warps(self.tracks[t]["last_i"], self.tracks[t]["last_b"], i) for t in cand])
            for a, b in zip(*linear_sum_assignment(-S)):
                if S[a, b] >= MIN_IOU: self.link(cand[a], i, b, "waft")
        if self.mode == "dino": self.link_similar(i)

    def sims(self, i, b, ts): return [float((np.stack([self.emb[q][c] for q, c in self.tracks[t]["seen"]]) @ self.emb[i][b]).max()) for t in ts]

    def link_similar(self, i):
        """most similar pairs first; one object per detection and the other way round"""
        free = [b for b, t in enumerate(self.assign[i]) if t is None]; ts = [t for t, tr in self.tracks.items() if tr["last_i"] < i]
        pairs = sorted(((v, b, t) for b in free for t, v in zip(ts, self.sims(i, b, ts)) if v >= self.thr), reverse=True); used = set()
        for v, b, t in pairs:
            if self.assign[i][b] is None and t not in used: used.add(t); self.link(t, i, b, "dino")

    def reidentify(self, i, b):
        if self.mode == "m2": return super().reidentify(i, b)
        here = {t for t in self.assign[i] if t is not None}; ts = [t for t in self.tracks if t not in here]
        if not ts: return None
        cands = [ts[k] for k in np.argsort(-np.array(self.sims(i, b, ts)), kind="stable")[:MAX_CAND]]
        imgs = [red_box(self.imgs[i], self.mask(i, b))] + [red_box(self.imgs[self.tracks[t]["last_i"]], self.last_mask(t)) for t in cands]
        desc = ", ".join(f"image {k + 2} = candidate {LETTERS[k]}" for k in range(len(cands)))
        a = str(json_obj(self.vlm("dino_vlm", imgs, P_REID_ANY.format(type=self.dets[i][b]["type"], cands=desc), 200)).get("answer")).strip()
        m = re.fullmatch(r"(?:candidate\s+)?([A-D])[.)]?", a, re.I); k = LETTERS.index(m.group(1).upper()) if m else 99
        self.stats["same" if k < len(cands) else "unsure" if "unsure" in a.lower() else "new_answer" if a.lower() == "new" else "unparsed"] += 1
        return cands[k] if k < len(cands) else None


def run_scene(s, get_sam, emb_of, flow_of, url):
    t0 = time.time(); imgs = [rgb(s, f) for f in frames_of(s)]; n = len(imgs); vlm = vs.VLM(url, OUT / s / "vlm.jsonl")
    src = DET_CACHE / s / "vlm.jsonl"
    if src.exists():
        for l in open(src):
            try: r = json.loads(l)
            except json.JSONDecodeError: continue
            if r.get("kind") == "detect": vlm.cache.setdefault(r["key"], r)
    dets = detections(s, imgs, get_sam, vlm); flat = [(i, b) for i in range(n) for b in range(len(dets[i]))]
    E = emb_of([obj_crop(imgs[i], dets[i][b]["mask"]) for i, b in flat]); emb = [[None] * len(d) for d in dets]
    for (i, b), e in zip(flat, E): emb[i][b] = e
    print(f"{time.strftime('%T')} {s} {n} frames, {len(flat)} detections ready after {time.time() - t0:.0f}s", flush=True)
    flows = {}
    def flow(a, b):
        if (a, b) not in flows: flows[a, b] = flow_of(imgs[a], imgs[b])
        return flows[a, b]
    w = Warps(dets, flow)
    def mk(**k): return Arm(imgs, dets, emb, w, **k)
    arms = dict(waft=mk(), **{f"dino_{t}": mk(mode="dino", thr=t / 100) for t in THRS}); asked = {}
    if s in EVAL or SPP: arms["gap8"] = mk(gap=8); asked = dict(m2=mk(mode="m2", vlm=vs.Asker(vlm)), dino_vlm=mk(mode="dino_vlm", vlm=vs.Asker(vlm)))
    with ThreadPoolExecutor(2) as ex:                                     # the two VLM arms wait for answers at the same time
        for i in range(n):
            fs = [ex.submit(a.step, i) for a in asked.values()]
            for a in arms.values(): a.step(i)
            for f in fs: f.result()
            flows.clear()                                                 # flows into frame i are not needed again
            if i % 40 == 0: print(f"{time.strftime('%T')} {s} {i}/{n} {time.time() - t0:.0f}s calls { {k: a.vlm.calls for k, a in asked.items()} }", flush=True)
    vlm.f.close(); arms.update(asked)
    met = dict(scene=s, frames=n, ids={k: a.assign for k, a in arms.items()}, stats={k: dict(a.stats) for k, a in arms.items()},
               calls={k: a.vlm.calls if a.vlm else 0 for k, a in arms.items()}, seconds=round(time.time() - t0))
    tmp = OUT / s / "pred.json.tmp"; json.dump(met, open(tmp, "w")); os.replace(tmp, OUT / s / "pred.json")
    print(f"DONE {s} {n} frames {met['seconds']}s objects { {k: len(a.tracks) for k, a in arms.items()} } stats { {k: met['stats'][k] for k in asked} }", flush=True)


def work():
    import torch
    from waft_flow import load_waft, flow
    wm = load_waft("cuda"); emb_of = load_dino(); url = os.environ.get("VLM_URL", "http://localhost:8000/v1/chat/completions"); box = []; fails = 0
    def get_sam():
        if not box: box.append(vs.load_sam())
        return box[0]
    def flow_of(a, b): return flow(wm, np.array(a), np.array(b)).cpu().numpy()
    order = sorted(DEV, key=lambda s: -len(frames_of(s))) + sorted(EVAL, key=lambda s: -len(frames_of(s)))
    for rnd in range(2):                                                  # second round retries failed scenes
        for s in order:
            if vs.done(s): continue
            rel = vs.claim(s)
            if not rel: continue
            try:
                if not vs.done(s): run_scene(s, get_sam, emb_of, flow_of, url)
            except Exception: fails += 1; print("FAILED", s, flush=True); traceback.print_exc()
            finally: rel(); torch.cuda.empty_cache()
    print("worker finished,", fails, "failures", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "work": work()
    else:
        a = DEV + EVAL; k = sum(map(vs.done, a)); print(f"{k}/{len(a)} scenes done"); sys.exit(k < len(a))
