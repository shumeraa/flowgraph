"""VLM + SAM eval on ScanNet: make the predictions of every arm (score.py scores them). One worker loops over the eval scenes.
Arms (all contain the same base masks; an arm only adds masks):
  base   the pipeline's own detector (sg_pipeline.Builder.detect): 1 VLM call -> SAM 3 mask per box
  m1     base + Builder.recover_missing (asks about objects tracked at t-1 and not linked at t), run on every frame of the scene
  pass2  base + a second call: found boxes are drawn, "what is not marked yet?"
  tiles  base + 4 overlapping zoomed crops (60% of each side, x2)
  fill   base + base masks of t-1 / t+1 warped into t with WAFT, if they overlap no base mask (IoU < 0.3)
Scored frames: N_SCORED per scene, evenly spaced, never the first or last (m1 and fill need neighbours).
Output out/<scene>/: vlm.jsonl (answer cache, resumable), pred.npz (bit-packed masks "<arm>_<i>"; non-base arms hold only the ADDED
masks), pred.json (names, calls, seconds), written last = scene done.
Several workers / jobs can run at once: scenes are claimed with a lock file that is stale when not touched for 5 min.
ScanNet++ (FLOWGRAPH_DATASET=scannetpp): scenes splits/spp_test.txt, N_SCORED 30, output $FLOWGRAPH_DATA/scannetpp/evals/vlm_sam_eval/.
Usage: python run.py work | status"""
import hashlib, json, os, subprocess, sys, threading, time, traceback, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, cv2
from PIL import Image
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from sg_pipeline import Builder, P_DET, MODEL, DUP_IOU, box_px, jpeg_b64, json_list, word
from sn_common import DEV, EVAL, SN, SPP, W, H, MIN_AREA, frames_of, rgb
from sn_flowlib import iou, splat

cv2.setNumThreads(4)
OUT = Path(os.environ.get("VSE_OUT", SN / "evals/vlm_sam_eval" if SPP else HERE / "out"))   # ScanNet++: kept with the data
SCENES = EVAL + (DEV if SPP else [])                # ScanNet: splits/eval.txt; ScanNet++: spp_test (graded) + spp_select (to pick the winner)
ARMS = ["base", "m1", "pass2", "tiles", "fill"]
N_SCORED = int(os.environ.get("VSE_SCORED", 30 if SPP else 20))   # ScanNet++ videos are longer
THREADS = int(os.environ.get("VSE_THREADS", 4))     # VLM calls in flight per worker
STALE = 300
STRUCT_NAMES = {"wall", "floor", "ceiling"}
JSON_FMT = '[{"name": "chair", "bbox_2d": [x1, y1, x2, y2]}, ...]'
P_PASS2 = ("The yellow rectangles mark objects that were already found. List every object in this image that is NOT yet marked by its own "
           "yellow rectangle. Ignore walls, floor and ceiling. Give each one a short lowercase name and a tight bounding box in coordinates "
           "normalised to 0-1000 (x1,y1,x2,y2; origin top-left). Answer with a JSON list only: " + JSON_FMT +
           ". One entry per instance. If nothing is missing, answer [].")
P_TILE = ("This image is a close-up crop of a larger scene; ignore objects that are cut off by the border of the image. " + P_DET.format())
TW, TH = int(0.6 * W), int(0.6 * H)
ORIGINS = [(0, 0), (W - TW, 0), (0, H - TH), (W - TW, H - TH)]


def scored(n): return sorted(set(np.linspace(1, n - 2, N_SCORED).round().astype(int).tolist()))


class VLM:
    """Same request as sg_pipeline.VLM, plus latency per call, retries and an append-only cache (survives a killed job)."""
    def __init__(self, url, path):
        self.url, self.path, self.lock, self.cache = url, Path(path), threading.Lock(), {}
        if self.path.exists():
            for l in open(self.path):
                try: r = json.loads(l); self.cache[r["key"]] = r
                except (json.JSONDecodeError, KeyError): pass                # last line cut off by a kill
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "a"); self.f.write("\n")

    def ask(self, kind, images, text, max_tokens=1500):
        enc = [jpeg_b64(im) for im in images]
        key = hashlib.sha1(json.dumps([MODEL, text, max_tokens] + enc).encode()).hexdigest()
        with self.lock:
            if key in self.cache: return self.cache[key]
        content = []
        for k, e in enumerate(enc):
            if len(enc) > 1: content.append({"type": "text", "text": f"Image {k + 1}:"})
            content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + e}})
        content.append({"type": "text", "text": text})
        body = json.dumps({"model": MODEL, "temperature": 0, "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False},
                           "messages": [{"role": "user", "content": content}]}).encode()
        for k in range(4):
            try:
                t = time.time()
                c = json.load(urllib.request.urlopen(urllib.request.Request(self.url, body, {"Content-Type": "application/json"}), timeout=600))["choices"][0]
                break
            except Exception:
                if k == 3: raise
                time.sleep(5 * (k + 1))
        r = dict(key=key, kind=kind, sec=round(time.time() - t, 3), finish=c.get("finish_reason"), text=c["message"]["content"] or "")
        with self.lock: self.cache[key] = r; self.f.write(json.dumps(r) + "\n"); self.f.flush()
        return r


class Asker:
    """vlm(kind, images, text, max_tokens) -> str for Builder; counts calls and seconds."""
    def __init__(self, vlm): self.vlm, self.calls, self.sec, self.cut = vlm, 0, 0.0, 0
    def __call__(self, *a):
        r = self.vlm.ask(*a); self.calls += 1; self.sec += r["sec"]; self.cut += r["finish"] == "length"; return r["text"]


def parse(text):
    """VLM answer -> [(name, pixel box)], same rules as Builder.detect"""
    out = []
    for o in json_list(text):
        if not isinstance(o, dict): continue
        bx = box_px(o.get("bbox_2d")); nm = word(o.get("name")) or word(o.get("label")) or word(o.get("type")) or "object"
        if bx is not None: out.append((nm, bx))
    return out


def draw_found(img, base_text):
    a = np.array(img).copy()
    for nm, b in parse(base_text):
        if nm in STRUCT_NAMES: continue                   # their boxes cover most of the image
        x = b.astype(int); cv2.rectangle(a, (x[0], x[1]), (x[2], x[3]), (255, 255, 0), 2)
    return Image.fromarray(a)


def tile(img, o): return img.crop((o[0], o[1], o[0] + TW, o[1] + TH)).resize((TW * 2, TH * 2), Image.BICUBIC)


def untile(objs, o):
    """boxes parsed as if the crop were the whole image -> full-image pixels; boxes cut by an inner crop border are dropped"""
    out = []
    for nm, b in objs:
        x0, y0, x1, y1 = b * np.array([TW / W, TH / H] * 2, np.float32)
        if (o[0] > 0 and x0 < 6) or (o[1] > 0 and y0 < 6) or (o[0] + TW < W and x1 > TW - 6) or (o[1] + TH < H and y1 > TH - 6): continue
        out.append((nm, np.array([x0 + o[0], y0 + o[1], x1 + o[0], y1 + o[1]], np.float32)))
    return out


def ask_frame(vlm, img, extra):
    """All calls of one frame that do not depend on tracking -> {base: r, pass2: r, tiles: [r x 4]}"""
    r = {"base": vlm.ask("detect", [img], P_DET.format(), 3000)}
    if extra:
        r["pass2"] = vlm.ask("pass2", [draw_found(img, r["base"]["text"])], P_PASS2, 3000)
        r["tiles"] = [vlm.ask("tile", [tile(img, o)], P_TILE, 3000) for o in ORIGINS]
    return r


def add_masks(img, objs, base, sam):
    """SAM masks of the extra boxes that are big enough and no duplicate of a base or earlier extra mask (rule of Builder.detect)"""
    new = []
    for (nm, _), m in zip(objs, sam(img, np.stack([b for _, b in objs])) if objs else []):
        if m.sum() >= MIN_AREA and all(iou(m, k["mask"]) < DUP_IOU for k in base + new): new.append(dict(name=nm, mask=m))
    return new


def fill(i, dets, flow):
    """base masks of i-1 and i+1 warped into i; kept if they match no base mask (IoU < .3) and no earlier fill (< .5)"""
    new = []
    for q in (i - 1, i + 1):
        fl = flow(q, i) if dets[q] else None
        for d in dets[q]:
            m = splat(d["mask"], fl)
            if m.sum() >= MIN_AREA and all(iou(m, k["mask"]) < 0.3 for k in dets[i]) and all(iou(m, k["mask"]) < 0.5 for k in new):
                new.append(dict(name=d["name"], mask=m))
    return new


class M1(Builder):
    """The pipeline's tracker + M1, fed with the base detections instead of calling the detector again"""
    def detect(self, i):
        self.dets.append([dict(d) for d in self.base[i]]); self.assign.append([None] * len(self.base[i]))


def load_sam():
    """sg_pipeline.make_sam (SAM 3, box prompts) that keeps the last image embedding: several arms prompt the same frame"""
    import torch
    from transformers import Sam3TrackerModel, Sam3TrackerProcessor
    p = Sam3TrackerProcessor.from_pretrained("facebook/sam3"); m = Sam3TrackerModel.from_pretrained("facebook/sam3").cuda().eval()
    last = [None, None]

    @torch.no_grad()
    def seg(img, bx):
        if last[0] is not img:
            last[1] = None; torch.cuda.empty_cache()
            last[:] = [img, m.get_image_embeddings(p(images=img, return_tensors="pt")["pixel_values"].cuda())]
        b = torch.tensor(bx * np.array([1008 / W, 1008 / H] * 2, np.float32), device="cuda")[None]
        lg = m(image_embeddings=last[1], input_boxes=b, multimask_output=False).pred_masks[0, :, 0][:, None].float()
        return (torch.nn.functional.interpolate(lg, size=(H, W), mode="bilinear")[:, 0] > 0).cpu().numpy()
    return seg


def run_scene(s, sam, flow_of, url):
    fr = frames_of(s); n = len(fr); imgs = [rgb(s, f) for f in fr]; sc = set(scored(n)); last = max(sc) + 1
    vlm = VLM(url, OUT / s / "vlm.jsonl"); flow = flow_of(imgs); t0 = time.time()
    add = {a: {} for a in ARMS}; cost = {a: {} for a in ARMS}       # arm -> frame index -> added masks / [calls, seconds]
    pool = ThreadPoolExecutor(THREADS); fut = [pool.submit(ask_frame, vlm, imgs[i], i in sc) for i in range(last + 1)]
    cut = 0
    try:
        B = Builder(imgs, lambda *a: cur["base"]["text"], sam, None, m1=False, m2=False)
        ask = Asker(vlm); M = M1(imgs, ask, sam, flow, m1=True, m2=False); M.base = B.dets
        for i in range(last + 1):
            cur = fut[i].result(); t = time.time(); B.detect(i); cost["base"][i] = [1, cur["base"]["sec"] + time.time() - t]; add["base"][i] = B.dets[i]
            cut += cur["base"]["finish"] == "length"
            if i in sc:
                t = time.time(); add["pass2"][i] = add_masks(imgs[i], parse(cur["pass2"]["text"]), B.dets[i], sam)
                cost["pass2"][i] = [1, cur["pass2"]["sec"] + time.time() - t]; t = time.time()
                objs = [x for r, o in zip(cur["tiles"], ORIGINS) for x in untile(parse(r["text"]), o)]
                add["tiles"][i] = add_masks(imgs[i], objs, B.dets[i], sam); cost["tiles"][i] = [4, sum(r["sec"] for r in cur["tiles"]) + time.time() - t]
                cut += sum(r["finish"] == "length" for r in [cur["pass2"]] + cur["tiles"])
            c0, t = ask.calls, time.time(); M.step(i); cost["m1"][i] = [ask.calls - c0, time.time() - t]
            add["m1"][i] = [d for d in M.dets[i] if d["src"] == "m1"]
            if i % 20 == 0: print(f"{time.strftime('%T')} {s} {i}/{last} {time.time() - t0:.0f}s base {len(B.dets[i])} m1 +{len(add['m1'][i])}", flush=True)
        for i in sorted(sc):
            t = time.time(); add["fill"][i] = fill(i, B.dets, flow); cost["fill"][i] = [0, time.time() - t]
    finally: pool.shutdown(cancel_futures=True); vlm.f.close()
    npz = {f"{a}_{i}": np.packbits(np.stack([d["mask"] for d in add[a][i]]).reshape(len(add[a][i]), -1), axis=1) for a in ARMS for i in sorted(sc) if add[a][i]}
    np.savez_compressed(OUT / s / "pred.npz", **npz)
    met = dict(scene=s, frames=n, scored=sorted(sc), frame_ids=[fr[i] for i in sorted(sc)], truncated_answers=cut + ask.cut, m1_stats=dict(M.stats),
               names={a: {i: [d["name"] for d in add[a][i]] for i in sorted(sc)} for a in ARMS}, cost={a: {i: cost[a][i] for i in sorted(sc)} for a in ARMS})
    tmp = OUT / s / "pred.json.tmp"; json.dump(met, open(tmp, "w")); os.replace(tmp, OUT / s / "pred.json")
    print(f"DONE {s} {n} frames {time.time() - t0:.0f}s truncated {met['truncated_answers']} m1 {met['m1_stats']}", flush=True)


def patient(fn):
    """Workers share one GPU and their memory peaks can coincide: on OOM free the cache, wait and try again instead of failing the scene"""
    import torch
    def g(*a):
        for k in range(20):
            try: return fn(*a)
            except torch.OutOfMemoryError:
                if k == 19: raise
            torch.cuda.empty_cache(); time.sleep(2 + 3 * np.random.rand())
    return g


def claim(s):
    """Lock file, refreshed every minute while this worker holds it -> release function, or None if another worker has it"""
    p = OUT / s / "lock"; p.parent.mkdir(parents=True, exist_ok=True)
    try:
        if time.time() - p.stat().st_mtime > STALE: p.unlink()
    except FileNotFoundError: pass
    try: os.close(os.open(p, os.O_CREAT | os.O_EXCL))
    except FileExistsError: return None
    stop = threading.Event()
    def beat():
        while not stop.wait(60): p.touch()
    th = threading.Thread(target=beat, daemon=True); th.start()
    def release(): stop.set(); th.join(); p.unlink(missing_ok=True)
    return release


def done(s): return (OUT / s / "pred.json").exists()


def work():
    import torch
    sam = patient(load_sam()); url = os.environ.get("VLM_URL", "http://localhost:8000/v1/chat/completions"); fails = 0
    from waft_flow import load_waft, flow
    flow = patient(flow); wm = load_waft("cuda")                                                  # loaded once; sg_pipeline.make_flow would reload it per scene
    def flow_of(imgs):
        cache = {}
        def fl(a, b):
            if (a, b) not in cache: cache[a, b] = flow(wm, np.array(imgs[a]), np.array(imgs[b])).cpu().numpy()
            torch.cuda.empty_cache()                                        # several workers share one 40 GB GPU
            return cache[a, b]
        return fl
    order = sorted(SCENES, key=lambda s: -len(frames_of(s)))                # longest first: no long scene left alone at the end
    for rnd in range(2):                                                    # second round retries failed scenes
        for s in order:
            if done(s): continue
            rel = claim(s)
            if not rel: continue
            try:
                if not done(s): run_scene(s, sam, flow_of, url)
            except Exception: fails += 1; print("FAILED", s, flush=True); traceback.print_exc()
            finally: rel(); torch.cuda.empty_cache()
    print("worker finished,", fails, "failures", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "work":
        # M1 waits on one VLM call at a time, so the GPU has room: each "work" command runs VSE_PROCS workers (run.sh starts NW commands)
        extra = [subprocess.Popen([sys.executable, __file__, "work"], env={**os.environ, "VSE_PROCS": "1"}) for _ in range(int(os.environ.get("VSE_PROCS", 2)) - 1)]
        work(); [p.wait() for p in extra]
    else:
        k = sum(map(done, SCENES)); print(f"{k}/{len(SCENES)} scenes done"); sys.exit(k < len(SCENES))
