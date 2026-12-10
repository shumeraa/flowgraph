"""Scene graph from RGB video, final-project architecture: VLM -> SAM 3 -> WAFT -> VLM (sn_graph.py) plus three modifications.
Frames are processed in order. For frame t:
  1  detect : the VLM lists objects with name, type and box. The prompt lists the types seen so far, so "office chair" stays type
              "chair". SAM 3 turns each box into a mask.
  2  track  : WAFT warps each recent track's last mask into t (one direct flow from its last-seen frame, gap <= MAXGAP).
              Hungarian matching on mask IoU links detections to tracks.
  M1 missing: tracks seen at t-1 but not linked at t. The VLM gets frame t-1 (missing objects tagged) and frame t and says whether
              each one is still there and where. SAM 3 turns the box into a mask, linked to that track.
  M2 re-id  : a detection that is still unlinked is compared, by the VLM, with every earlier object of the same type (the frame
              where that object was last seen, with its box). same -> old ID; new -> new ID; unsure -> a human decides (terminal
              if interactive, else review_queue.json and a new ID).
  3  relate : after tracking, the VLM lists relations between the tagged objects of each frame. Each (subject, relation, object) is
              its own edge with the frames it holds in, so one pair can be "next to" in frames 0-14 and "behind" in 15-16. An edge is
              kept if it is stated in >= 2 frames ('a behind b' and 'b in front of a' count as the same edge).
  M3 persist: a kept relation is filled in over frames where one of its objects was out of view, if it was stated just before and
              just after the gap.
Output out/sg/<scene>/<variant>/: scene_graph.json (vertices + edges), frames/, crops/, metrics.json, review_queue.json, review/.
VLM calls are cached in out/sg/<scene>/vlm_cache.json (keyed by prompt + images), so variants and reruns reuse answers.
VLM = OpenAI-compatible vLLM server (VLM_URL) that accepts several images per prompt (--limit-mm-per-prompt '{"image":6}').
Usage: python sg_pipeline.py scene0318_00 [--no-m1] [--no-m2] [--no-m3] [--noflow] [--human auto|ask|queue] [--frames N]"""
import argparse, base64, hashlib, io, json, os, re, signal, socket, sys, threading, urllib.request
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, cv2
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sn_common import W, H, MIN_AREA, OUT, STRUCT, _norm, _sing
from sn_flowlib import iou, splat

MODEL = "Qwen/Qwen3.8-27B"
MAXGAP = int(os.environ.get("SG_MAXGAP", 3))           # WAFT re-links a track missing up to this many frames (direct flow from its last-seen frame)
MIN_IOU = 0.3         # warped-mask / new-mask overlap needed to link
MIN_SEEN = 2          # tracks seen in fewer frames are dropped as detector noise
DUP_IOU = 0.7         # masks overlapping this much in one frame are duplicates
M1_IOU = 0.5          # an M1 mask overlapping an unlinked detection this much is that detection
MAX_CAND = 4          # M2 compares with at most this many earlier objects (most recently seen first): <= 5 images per call
MIN_STATED = 2        # a relation is kept if the VLM states it in at least this many frames
PRED = ["on", "under", "next to", "in front of", "behind", "inside"]
HINT = ("chair, table, desk, sofa, bed, cabinet, shelf, bookshelf, door, window, curtain, picture, mirror, pillow, lamp, tv, box, bag, "
        "books, toilet, sink, bathtub, refrigerator, counter, trash can, whiteboard, towel, clothes, night stand, dresser, paper")

P_DET = ("Detect every distinct object and piece of furniture visible in this image, including small ones (not walls, floor or ceiling). "
         "For each give a name (a short lowercase noun phrase for this instance, e.g. \"office chair\") and a type (its general category, a "
         "singular lowercase noun, e.g. \"chair\"). {types}Give each object its own tight bounding box in coordinates normalised to 0-1000 "
         "(x1,y1,x2,y2; origin top-left). Answer with a JSON list only: "
         '[{{"name": "office chair", "type": "chair", "bbox_2d": [x1, y1, x2, y2]}}, ...]. One entry per object instance.')
P_TYPES_SEEN = ("Types already used in this video: {seen}. Reuse one of these whenever it fits; do not make a new type for a variant of one "
                "(an office chair is a chair). For other objects prefer one of: " + HINT + ". ")
P_TYPES_NEW = "Prefer one of these types: " + HINT + ". "
P_MISS = ("Image 1 is a frame of a video of a room. Image 2 is the next frame; the camera may have moved. The objects tagged with numbers "
          "in image 1 were not found again in image 2 automatically. For each tagged object, say whether the same physical object is "
          "visible in image 2, and if it is, give its tight bounding box in image 2, normalised to 0-1000 (x1,y1,x2,y2; origin top-left). "
          'Answer with a JSON list only: [{{"id": 3, "visible": true, "bbox_2d": [x1, y1, x2, y2]}}, {{"id": 5, "visible": false}}]. '
          "Tagged objects: {tags}")
P_REID = ("Image 1 is the current frame of a video of a room; the {type} in the red box was just detected. The other images are earlier "
          "frames of the same video, each with one previously seen {type} in a red box: {cands}. The camera moves, so the same object can "
          "look different from another viewpoint; use its shape, colour and surroundings. Is the boxed {type} in image 1 the same physical "
          'object as one of the candidates? Answer with JSON only: {{"answer": "A"}} (the candidate\'s letter) if it is the same object, '
          '{{"answer": "new"}} if it is a different object, or {{"answer": "unsure"}} if you cannot tell.')
LETTERS = "ABCD"      # M2 candidates are named by letter, so the VLM cannot confuse an image number with an object number
P_REL = ("The objects in this image are marked with numbered tags. List the clearly visible spatial relations between pairs of tagged "
         "objects. Use only these predicates: " + ", ".join(PRED) + ". 'on' = resting on top of; 'inside' = contained in. Only state relations "
         "you are confident about, and do not repeat a relation in both directions. Answer with a JSON list only: "
         '[{"s": 3, "p": "on", "o": 5}, ...] where s and o are tag numbers. Tags: ')
# v1 (relations round, 2026-12-09): predicate definitions, ask per object for its close neighbours, no "only if confident" hedge.
P_REL1 = ("The objects in this image are marked with numbered tags. Describe the spatial relations between the tagged objects: for every "
          "tagged object, give its relation to each tagged object that is close to it. Use only these predicates:\n"
          "- on: the subject rests on top of the object and is held up by it (a lamp on a desk, a pillow on a sofa).\n"
          "- under: the subject is below the object, beneath it (a chair pushed under a table, a bin under a desk).\n"
          "- inside: the subject is contained in the object (books inside a bookshelf, a cup inside a sink).\n"
          "- next to: the two are beside each other and close together (within about half a metre), at a similar height, neither on the other.\n"
          "- in front of / behind: as seen from the camera.\n"
          "Do not relate objects that are far apart in the room, even if they look close in the image. State each pair once. Answer with a "
          'JSON list only: [{"s": 3, "p": "on", "o": 5}, ...] where s and o are tag numbers. Tags: ')
REL_PROMPTS = {"v0": (P_REL, 800), "v1": (P_REL1, 1500)}
REL_THREADS = int(os.environ.get("SG_REL_THREADS", 16))   # relation calls in flight at once (the server batches them)


# ---- VLM ------------------------------------------------------------------------------------------------------------------------------
def jpeg_b64(img):
    b = io.BytesIO(); img.save(b, "JPEG", quality=92); return base64.b64encode(b.getvalue()).decode()


class VLM:
    """Chat call with one or more images. Answers are cached on disk by a hash of prompt + images; calls are counted per kind."""
    def __init__(self, url, cache_path):
        self.url, self.path = url, Path(cache_path)
        self.cache = json.load(open(self.path)) if self.path.exists() else {}
        self.calls, self.hits, self.new = Counter(), Counter(), 0
        self.lock = threading.RLock()                                 # relation calls come from several threads

    def __call__(self, kind, images, text, max_tokens=1500):
        enc = [jpeg_b64(im) for im in images]
        key = hashlib.sha1(json.dumps([MODEL, text, max_tokens] + enc).encode()).hexdigest()
        with self.lock:
            self.calls[kind] += 1
            if key in self.cache: self.hits[kind] += 1; return self.cache[key]
        content = []
        for k, e in enumerate(enc):
            if len(enc) > 1: content.append({"type": "text", "text": f"Image {k + 1}:"})
            content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + e}})
        content.append({"type": "text", "text": text})
        body = {"model": MODEL, "temperature": 0, "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": content}]}
        r = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        out = json.load(urllib.request.urlopen(r, timeout=600))["choices"][0]["message"]["content"]
        with self.lock:
            self.cache[key] = out; self.new += 1
            if self.new % 20 == 0: self.save()
        return out

    def save(self):
        """Merge with what is on disk (another job may have added answers), then replace the file atomically."""
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists():
                try: disk = json.load(open(self.path))
                except (OSError, json.JSONDecodeError): disk = {}
                for k, v in disk.items(): self.cache.setdefault(k, v)
            tmp = self.path.with_name(f"{self.path.name}.{socket.gethostname()}.{os.getpid()}.tmp")     # unique per process
            json.dump(self.cache, open(tmp, "w")); os.replace(tmp, self.path)


def json_list(t):
    """The JSON list in a VLM reply. If it is broken or cut off (no closing ']'), keep the complete {...} entries."""
    t = t or ""; m = re.search(r"\[.*\]", t, re.S)
    if m:
        try:
            v = json.loads(m.group(0))
            if isinstance(v, list): return v
        except json.JSONDecodeError: pass
    return [json.loads(o) for o in re.findall(r"\{[^{}]*\}", t) if _loads_ok(o)]


def truthy(v):
    """JSON true, or the strings "true" / "yes" (a VLM sometimes quotes booleans)."""
    return v is True or (isinstance(v, str) and v.strip().lower() in ("true", "yes"))


def json_obj(t):
    for o in re.findall(r"\{[^{}]*\}", t or ""):
        if _loads_ok(o): return json.loads(o)
    return {}


def _loads_ok(s):
    try: json.loads(s); return True
    except json.JSONDecodeError: return False


KEEP_PLURAL = {"clothes", "eyeglasses", "sunglasses", "pants", "jeans", "shorts", "trousers", "scissors", "bus", "lens", "series", "species", "news", "headphones"}


def word(s):
    """Lower-case, strip and singularise a name or type ("Chairs" -> "chair"); plural-only nouns stay ("clothes")."""
    w = _norm(str(s or ""))
    if not w: return ""
    return w if w.split(" ")[-1] in KEEP_PLURAL else _sing(w)


def box_px(b):
    """0-1000 normalised [x1,y1,x2,y2] -> pixel box, or None if malformed / degenerate."""
    if not (isinstance(b, list) and len(b) == 4): return None
    try: x = np.array(b, np.float32) / 1000 * np.array([W, H, W, H], np.float32)
    except (TypeError, ValueError): return None
    x = np.clip(x, 0, [W, H, W, H])
    return x if x[2] > x[0] + 2 and x[3] > x[1] + 2 else None


def canon(s, p, o):
    """One key per fact: 'a next to b' == 'b next to a', 'a behind b' == 'b in front of a'."""
    if p == "next to": return (min(s, o), p, max(s, o))
    if p == "behind": return (o, "in front of", s)
    return (s, p, o)


def ranges(ts):
    """[0,1,2,5,6,9] -> '0-2, 5-6, 9'"""
    out, ts = [], sorted(ts)
    for k, t in enumerate(ts):
        if k and t == ts[k - 1] + 1: out[-1][1] = t
        else: out.append([t, t])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


def mask_box(m):
    ys, xs = np.nonzero(m); return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


# ---- drawing --------------------------------------------------------------------------------------------------------------------------
def tag_image(img, items):
    """items: [(track_id, mask)] -> image with a box outline and an ID tag per object (same look as sn_graph.py)."""
    a = np.array(img).copy()
    for tid, m in items:
        x0, y0, x1, y1 = mask_box(m); ys, xs = np.nonzero(m)
        cv2.rectangle(a, (x0, y0), (x1, y1), (255, 255, 0), 1)
        cx, cy = int(xs.mean()), int(ys.mean()); s = str(tid); (tw, th), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(a, (cx - 3, cy - th - 3), (cx + tw + 3, cy + 4), (0, 0, 0), -1)
        cv2.putText(a, s, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    return Image.fromarray(a)


def red_box(img, m, caption=None):
    a = np.array(img).copy(); x0, y0, x1, y1 = mask_box(m)
    cv2.rectangle(a, (x0, y0), (x1, y1), (255, 0, 0), 3)
    if caption: cv2.putText(a, caption, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    return Image.fromarray(a)


def crop(img, m, pad=0.1):
    x0, y0, x1, y1 = mask_box(m); px, py = int((x1 - x0) * pad) + 2, int((y1 - y0) * pad) + 2
    return img.crop((max(0, x0 - px), max(0, y0 - py), min(img.width, x1 + px + 1), min(img.height, y1 + py + 1)))


# ---- the online builder ---------------------------------------------------------------------------------------------------------------
class Builder:
    """imgs: list of PIL frames (W x H). vlm(kind, images, text, max_tokens) -> str. sam(img, boxes (N,4) px) -> (N,H,W) bool.
    flow(a, b) -> (2,H,W) pixel motion from frame a to frame b, or None for no flow. human: 'ask' (terminal), 'queue' (log, new ID)."""
    def __init__(self, imgs, vlm, sam, flow=None, m1=True, m2=True, m3=True, human="queue", answers=None, review_dir=None, log=print,
                 rel_prompts=("v0",), m2_strict=False):
        self.imgs, self.n, self.vlm, self.sam, self.flow = imgs, len(imgs), vlm, sam, flow
        self.m2_strict = m2_strict                                        # M2 merges only if a second ask, candidates reversed, agrees
        self.rel_prompts = list(rel_prompts)                              # the first builds the graph; all are kept in self.raw_rel
        self.raw_rel = {k: [[] for _ in imgs] for k in self.rel_prompts}  # prompt -> per frame [(s, p, o)] as parsed (before the vote)
        self.m1, self.m2, self.m3, self.human, self.log = m1, m2, m3, human, log
        self.answers = answers if answers is not None else {}            # human decisions, "frame:det" -> "frame:det" of the chosen object's first sighting, or "new"
        self.review_dir = Path(review_dir) if review_dir else None
        self.dets, self.assign = [], []                                   # dets[i][b] = dict(name, type, mask, src); assign[i][b] = track id
        self.tracks, self.types = {}, []                                  # tracks[id] = dict(id, names, types, last_i, last_b, seen)
        self.stats, self.review = Counter(), []
        self.events = []                                                  # (frame, track id, how it was linked): for the demo / debugging

    # -- bookkeeping
    def ttype(self, t): return self.tracks[t]["types"].most_common(1)[0][0]
    def tname(self, t): return self.tracks[t]["names"].most_common(1)[0][0]
    def mask(self, i, b): return self.dets[i][b]["mask"]
    def last_mask(self, t): tr = self.tracks[t]; return self.mask(tr["last_i"], tr["last_b"])

    def link(self, t, i, b, how):
        d, tr = self.dets[i][b], self.tracks[t]
        self.assign[i][b] = t; tr["last_i"], tr["last_b"] = i, b; tr["seen"].append((i, b))
        tr["names"][d["name"]] += 1; tr["types"][d["type"]] += 1; self.stats[how] += 1; self.events.append((i, t, how))

    def new_track(self, i, b, how="new"):
        t = len(self.tracks) + 1
        self.tracks[t] = dict(id=t, names=Counter(), types=Counter(), last_i=i, last_b=b, seen=[])
        self.link(t, i, b, how); return t

    # -- 1: detection
    def detect(self, i):
        types = P_TYPES_SEEN.format(seen=", ".join(self.types)) if self.types else P_TYPES_NEW
        objs = []
        for o in json_list(self.vlm("detect", [self.imgs[i]], P_DET.format(types=types), 3000)):
            if not isinstance(o, dict): continue
            bx = box_px(o.get("bbox_2d"))
            ty = word(o.get("type")) or word(o.get("name")) or "object"
            if bx is not None: objs.append((word(o.get("name")) or ty, ty, bx))
        ms = self.sam(self.imgs[i], np.stack([o[2] for o in objs])) if objs else []
        keep = []
        for m, (nm, ty, _) in zip(ms, objs):
            m = np.asarray(m, bool)
            if m.sum() >= MIN_AREA and all(iou(m, k["mask"]) < DUP_IOU for k in keep): keep.append(dict(name=nm, type=ty, mask=m, src="vlm"))
        self.dets.append(keep); self.assign.append([None] * len(keep))
        for d in keep:
            if d["type"] not in self.types: self.types.append(d["type"])

    # -- 2: WAFT tracking
    def track(self, i):
        cand = [t for t, tr in self.tracks.items() if 1 <= i - tr["last_i"] <= MAXGAP]
        S = np.zeros((len(cand), len(self.dets[i])))
        for a, t in enumerate(cand):
            tr = self.tracks[t]
            pm = splat(self.last_mask(t), self.flow(tr["last_i"], i)) if self.flow else self.last_mask(t)
            for b, d in enumerate(self.dets[i]): S[a, b] = iou(pm, d["mask"])
        if S.size:
            for a, b in zip(*linear_sum_assignment(-S)):
                if S[a, b] >= MIN_IOU: self.link(cand[a], i, b, "waft")

    # -- M1: ask about objects that were there one frame ago
    def recover_missing(self, i):
        miss = [t for t, tr in self.tracks.items() if tr["last_i"] == i - 1]
        if i == 0 or not miss: return
        tags = ", ".join(f"{t}={self.ttype(t)}" for t in miss)
        img = tag_image(self.imgs[i - 1], [(t, self.last_mask(t)) for t in miss])
        ans = json_list(self.vlm("m1_missing", [img, self.imgs[i]], P_MISS.format(tags=tags), 800))
        self.stats["m1_asked"] += len(miss)
        for o in ans:
            if not isinstance(o, dict): continue
            try: t = int(o.get("id"))
            except (TypeError, ValueError): continue
            bx = box_px(o.get("bbox_2d"))
            if t not in miss or self.tracks[t]["last_i"] == i or not truthy(o.get("visible")) or bx is None: continue
            m = np.asarray(self.sam(self.imgs[i], bx[None])[0], bool)
            if m.sum() < MIN_AREA: self.stats["m1_too_small"] += 1; continue
            ov = [iou(m, d["mask"]) for d in self.dets[i]]
            b = int(np.argmax(ov)) if ov else -1
            if b >= 0 and ov[b] >= M1_IOU and self.assign[i][b] is None:          # it was detected, flow just failed to link it
                self.link(t, i, b, "m1_linked_det")
            elif b >= 0 and ov[b] >= M1_IOU:                                     # that spot already belongs to another object
                self.stats["m1_conflict"] += 1
            else:                                                                # the detector missed it: add the mask
                self.dets[i].append(dict(name=self.tname(t), type=self.ttype(t), mask=m, src="m1")); self.assign[i].append(None)
                self.link(t, i, len(self.dets[i]) - 1, "m1_added")

    # -- M2: is a new detection an object seen before?
    def reidentify(self, i, b):
        d = self.dets[i][b]; here = set(a for a in self.assign[i] if a is not None)
        cands = sorted((t for t in self.tracks if t not in here and self.ttype(t) == d["type"]), key=lambda t: -self.tracks[t]["last_i"])[:MAX_CAND]
        if not cands: return None
        imgs = [red_box(self.imgs[i], d["mask"])] + [red_box(self.imgs[self.tracks[t]["last_i"]], self.last_mask(t)) for t in cands]
        a = self.ask_reid(d["type"], imgs, len(cands))
        m = re.fullmatch(r"(?:candidate\s+)?([A-D])[.)]?", a, re.I)
        if m and LETTERS.index(m.group(1).upper()) < len(cands):
            t = cands[LETTERS.index(m.group(1).upper())]
            if self.m2_strict:                     # ask again with the candidates in reverse order; merge only if the answer names the same object
                a2 = self.ask_reid(d["type"], [imgs[0]] + imgs[1:][::-1], len(cands))
                m2 = re.fullmatch(r"(?:candidate\s+)?([A-D])[.)]?", a2, re.I)
                if not (m2 and LETTERS.index(m2.group(1).upper()) < len(cands) and cands[::-1][LETTERS.index(m2.group(1).upper())] == t):
                    self.stats["m2_strict_reject"] += 1; return None
            self.stats["m2_same"] += 1; return t
        if "unsure" in a.lower(): self.stats["m2_unsure"] += 1; return self.ask_human(i, b, cands, imgs)
        self.stats["m2_new" if a.lower() == "new" else "m2_unparsed"] += 1             # anything else (e.g. a number) is not trusted
        return None

    def ask_reid(self, typ, imgs, nc):
        cdesc = ", ".join(f"image {k + 2} = candidate {LETTERS[k]}" for k in range(nc))
        return str(json_obj(self.vlm("m2_reid", imgs, P_REID.format(type=typ, cands=cdesc), 200)).get("answer")).strip()

    # Human decisions are stored as "<frame>:<det>" (the question) -> "<frame>:<det>" of the chosen object's first sighting, or "new".
    # Object IDs are not stored: they are numbered in order of creation and shift when an earlier decision changes.
    def ref(self, t):
        f, b = self.tracks[t]["seen"][0]; return f"{f}:{b}"

    def from_ref(self, r, i):
        m = re.fullmatch(r"\s*(\d+)\s*:\s*(\d+)\s*", str(r))
        if not m: return None
        f, b = int(m.group(1)), int(m.group(2))
        return self.assign[f][b] if f < i and b < len(self.assign[f]) else None

    def ask_human(self, i, b, cands, imgs):
        key = f"{i}:{b}"; path = None
        if self.review_dir:
            self.review_dir.mkdir(parents=True, exist_ok=True); path = self.review_dir / f"frame{i}_det{b}.jpg"
            tiles = [np.array(red_box(im, self.mask(i, b) if k == 0 else self.last_mask(cands[k - 1]), "NEW" if k == 0 else f"{LETTERS[k - 1]}: object {cands[k - 1]}").resize((320, 240)))
                     for k, im in enumerate(imgs)]
            Image.fromarray(np.concatenate(tiles, 1)).save(path, quality=90)
        ans = self.answers.get(key)
        if isinstance(ans, str) and ans.strip().lower() == "new": ans = "new"
        t = self.from_ref(ans, i) if ans not in (None, "new") else None
        valid = ans == "new" or (t in cands and t not in self.assign[i])
        if ans is not None and not valid: self.stats["human_stale"] += 1   # a saved answer that no longer names a candidate
        if not valid and self.human == "ask":
            print(f"\nFrame {i}: is the new {self.dets[i][b]['type']} the same as an earlier one? Picture: {path}\n  candidates: "
                  + ", ".join(f"{LETTERS[k]} = object {c}" for k, c in enumerate(cands)) + ". Type a letter, or press Enter for a new object.", flush=True)
            r = input("> ").strip().upper()
            ans = self.ref(cands[LETTERS.index(r)]) if len(r) == 1 and r in LETTERS[:len(cands)] else "new"
            self.answers[key] = ans; t = self.from_ref(ans, i) if ans != "new" else None; valid = True
        if not valid:                                       # no answer yet, or a saved answer that no longer names a candidate
            self.review.append(dict(frame=i, det=b, type=self.dets[i][b]["type"], picture=str(path) if path else None,
                                    candidates=[dict(letter=LETTERS[k], object=c, ref=self.ref(c)) for k, c in enumerate(cands)]))
            self.stats["human_pending"] += 1; return None
        if ans == "new": self.stats["human_new"] += 1; return None
        self.stats["human_same"] += 1; return t

    def step(self, i):
        self.detect(i); self.track(i)
        if self.m1: self.recover_missing(i)
        for b in range(len(self.dets[i])):
            if self.assign[i][b] is not None: continue
            t = self.reidentify(i, b) if self.m2 else None
            if t is not None: self.link(t, i, b, "m2_linked")
            else: self.new_track(i, b)

    # -- 3: relations, voting, M3
    def relations(self):
        keep = {t for t, tr in self.tracks.items() if len(tr["seen"]) >= MIN_SEEN}
        vis = [set(t for t in self.assign[i] if t in keep) for i in range(self.n)]
        stated, said = defaultdict(list), defaultdict(Counter)
        jobs = []                                                        # (frame, prompt key, image, text): independent calls, sent in parallel
        for i in range(self.n):
            items = [(t, self.mask(i, b)) for b, t in enumerate(self.assign[i]) if t in keep]
            if len(items) < 2: continue
            tags = ", ".join(f"{t}={self.ttype(t)}" for t, _ in items); img = tag_image(self.imgs[i], items)
            jobs += [(i, pk, img, tags) for pk in self.rel_prompts]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(REL_THREADS) as ex:
            answers = list(ex.map(lambda j: self.vlm("relate" if j[1] == "v0" else f"relate_{j[1]}", [j[2]], REL_PROMPTS[j[1]][0] + j[3], REL_PROMPTS[j[1]][1]), jobs))
        for (i, pk, _, _), ans in zip(jobs, answers):                    # in frame order, as before
            seen = set()
            for r in json_list(ans):
                if not isinstance(r, dict): continue
                try: s, p, o = int(r["s"]), str(r["p"]).lower().strip(), int(r["o"])
                except (KeyError, ValueError, TypeError): continue
                if p not in PRED or s == o or s not in vis[i] or o not in vis[i]: continue
                key = canon(s, p, o)
                if key in seen: continue
                seen.add(key); self.raw_rel[pk][i].append((s, p, o))
                if pk == self.rel_prompts[0]: stated[key].append(i); said[key][(s, p, o)] += 1
        edges = []                                                       # one edge per (subject, relation, object), several per pair allowed
        for key, frs in stated.items():
            if len(frs) < MIN_STATED: continue                           # stated in a single frame: treated as VLM noise
            s, p, o = said[key].most_common(1)[0][0]                     # written the way the VLM said it most often
            edges.append(dict(source=s, target=o, relation=p, observed=frs))
        edges.sort(key=lambda e: (min(e["source"], e["target"]), max(e["source"], e["target"]), e["observed"][0]))
        for e in edges:
            e["timesteps"] = list(e["observed"])
            if self.m3:
                fill = []
                for a, b in zip(e["observed"], e["observed"][1:]):
                    gap = range(a + 1, b)
                    if gap and all(not (e["source"] in vis[k] and e["target"] in vis[k]) for k in gap): fill += list(gap)
                e["timesteps"] = sorted(e["observed"] + fill); self.stats["m3_filled_frames"] += len(fill)
        return keep, edges, vis

    def run(self):
        for i in range(self.n):
            self.step(i)
            self.log(f"frame {i + 1}/{self.n}: {len(self.dets[i])} objects, {len(self.tracks)} IDs so far")
        return self.relations()


def write_outputs(B, keep, edges, frame_names, D, scene=""):
    """scene_graph.json + the last frame and crop of every object."""
    D = Path(D); (D / "frames").mkdir(parents=True, exist_ok=True); (D / "crops").mkdir(exist_ok=True)
    verts = []
    for t in sorted(keep):
        tr = B.tracks[t]; i, b = tr["last_i"], tr["last_b"]; label = f"{B.ttype(t).replace(' ', '_')}_{t}"; fn = frame_names[i]
        fp, cp = f"frames/{fn}.jpg", f"crops/{label}_frame_{fn}.png"
        if not (D / fp).exists(): B.imgs[i].save(D / fp, quality=92)
        crop(B.imgs[i], B.mask(i, b)).save(D / cp)
        verts.append(dict(id=t, label=label, type=B.ttype(t), name=B.tname(t), last_frame=fp, crop=cp, frames_seen=[s for s, _ in tr["seen"]]))
    g = dict(scene=scene, frame_interval_s=0.5, frames=[str(f) for f in frame_names], vertices=verts,
             edges=[dict(source=e["source"], target=e["target"], relation=e["relation"], timesteps=e["timesteps"], observed=e["observed"]) for e in edges])
    json.dump(g, open(D / "scene_graph.json", "w"), indent=1)
    lab = {v["id"]: v["label"] for v in verts}
    txt = [f"Scene graph of {scene} ({B.n} frames, {B.n * 0.5:.0f} s)", "", "Objects:"] + \
          [f"  {v['label']}  ({v['name']}; seen in {len(v['frames_seen'])} frames, last in frame {v['last_frame']})" for v in verts] + ["", "Relations:"] + \
          [f"  {lab[e['source']]} {e['relation']} {lab[e['target']]}   frames {ranges(e['timesteps'])}   (stated in {len(e['observed'])})" for e in edges]
    open(D / "graph.txt", "w").write("\n".join(txt) + "\n")
    json.dump(B.review, open(D / "review_queue.json", "w"), indent=1)
    return g, "\n".join(txt)


# ---- real models (cluster) ------------------------------------------------------------------------------------------------------------
def make_sam(sam1=False):
    import torch
    if not sam1:                                                  # SAM 3 interactive head (box prompts), as in the report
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


def make_flow(imgs):
    from waft_flow import load_waft, flow
    wm = load_waft("cuda"); cache = {}
    def fl(a, b):
        if (a, b) not in cache: cache[(a, b)] = flow(wm, np.array(imgs[a]), np.array(imgs[b])).cpu().numpy()
        return cache[(a, b)]
    return fl


def gt_metrics(B, keep, scene, frame_names):
    """Identity quality against ScanNet GT, same definitions as sn_graph.py (so the numbers compare with the report's table)."""
    from sn_common import gt
    G = [gt(scene, f) for f in frame_names]
    def best_gt(i, m):
        ins, info = G[i]; best, bi = 0, None
        for g, (nyu, a) in info.items():
            if a >= MIN_AREA and nyu > 0 and nyu not in STRUCT:
                v = iou(m, ins == g)
                if v > best: best, bi = v, g
        return bi if best > 0.5 else None
    frags, pure, tot, matched = defaultdict(set), 0, 0, 0
    for t in keep:
        votes = Counter(g for g in (best_gt(i, B.mask(i, b)) for i, b in B.tracks[t]["seen"]) if g is not None)
        if votes: g = votes.most_common(1)[0][0]; frags[g].add(t); pure += votes[g]; tot += sum(votes.values()); matched += 1
    ngt = len({g for ins, info in G for g, (nyu, a) in info.items() if a >= MIN_AREA and nyu > 0 and nyu not in STRUCT})
    track_gt = {str(t): int(Counter(g for g in (best_gt(i, B.mask(i, b)) for i, b in B.tracks[t]["seen"]) if g is not None).most_common(1)[0][0])
                for t in keep if any(best_gt(i, B.mask(i, b)) is not None for i, b in B.tracks[t]["seen"])}   # track id -> GT instance (2D id = objectId + 1)
    return dict(track_gt=track_gt, tracks_matched_to_gt=matched, gt_objects=ngt, gt_objects_covered=len(frags),
                tracks_per_covered_gt=float(np.mean([len(v) for v in frags.values()])) if frags else None, track_purity=pure / max(tot, 1))


def write_dump(B, keep, scene, frame_names, D):
    """dump.json for offline analysis (relations round): per frame the detections (type, name, track, kept?, and, for scoring only, the
    best-matching GT instance and IoU), the GT objects in view, and every parsed relation statement per prompt before the vote."""
    from sn_common import gt
    frames = []
    for i, f in enumerate(frame_names):
        ins, info = gt(scene, f); objs = [g for g, (nyu, a) in info.items() if a >= MIN_AREA and nyu > 0 and nyu not in STRUCT]
        dets = []
        for b, d in enumerate(B.dets[i]):
            best, bg = 0.0, None                                      # best over any GT instance; and over non-structural objects
            for g, (nyu, a) in info.items():
                v = iou(d["mask"], ins == g)
                if v > best: best, bg = v, g
            ob = max(((iou(d["mask"], ins == g), g) for g in objs), default=(0, None))
            dets.append(dict(type=d["type"], name=d["name"], src=d["src"], track=B.assign[i][b], kept=B.assign[i][b] in keep,
                             gt_any=bg, iou_any=round(best, 3), gt_obj=ob[1] if ob[0] > 0.5 else None, iou_obj=round(ob[0], 3)))
        frames.append(dict(frame=str(f), gt_objects=objs, dets=dets, rel={k: [list(r) for r in v[i]] for k, v in B.raw_rel.items()}))
    json.dump(dict(scene=scene, prompts=B.rel_prompts, frames=frames), open(D / "dump.json", "w"))
    # masks too (bit-packed, compressed; ~a few kB per detection), so tagged frames can be redrawn for a manual audit
    np.savez_compressed(D / "masks.npz", **{f"{i}_{b}": np.packbits(d["mask"]) for i in range(len(B.dets)) for b, d in enumerate(B.dets[i])})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scene"); ap.add_argument("--no-m1", action="store_true"); ap.add_argument("--no-m2", action="store_true")
    ap.add_argument("--no-m3", action="store_true"); ap.add_argument("--noflow", action="store_true"); ap.add_argument("--sam1", action="store_true")
    ap.add_argument("--human", choices=["auto", "ask", "queue"], default="auto", help="who decides when the VLM is unsure (auto: ask if interactive)")
    ap.add_argument("--frames", type=int, default=0, help="only the first N frames (0 = all)")
    ap.add_argument("--variant", default="", help="output folder name (default: from the flags)")
    ap.add_argument("--rel-prompts", default="v0", help="comma list of relation prompts (REL_PROMPTS); the first builds the graph")
    ap.add_argument("--m2-strict", action="store_true", help="M2 merges only if a second ask with the candidates reversed names the same object")
    ap.add_argument("--dump", action="store_true", help="also write dump.json (per-frame detections with GT ids, raw relation statements)")
    a = ap.parse_args(argv)
    from sn_common import frames_of, rgb
    fr = frames_of(a.scene); fr = fr[:a.frames] if a.frames else fr; imgs = [rgb(a.scene, f) for f in fr]
    variant = a.variant or ("_".join(k for k, v in [("no-m1", a.no_m1), ("no-m2", a.no_m2), ("no-m3", a.no_m3), ("noflow", a.noflow), ("sam1", a.sam1)] if v) or "full")
    SD = OUT / "sg" / a.scene; D = SD / variant; D.mkdir(parents=True, exist_ok=True)
    human = ("ask" if sys.stdin.isatty() else "queue") if a.human == "auto" else a.human
    ap_path = D / "human_answers.json"; answers = json.load(open(ap_path)) if ap_path.exists() else {}
    print(a.scene, len(fr), "frames, variant", variant, "| human:", human, flush=True)
    vlm = VLM(os.environ.get("VLM_URL", "http://localhost:8000/v1/chat/completions"), SD / "vlm_cache.json")
    B = Builder(imgs, vlm, make_sam(a.sam1), None if a.noflow else make_flow(imgs), m1=not a.no_m1, m2=not a.no_m2, m3=not a.no_m3,
                human=human, answers=answers, review_dir=D / "review", rel_prompts=a.rel_prompts.split(","),
                m2_strict=a.m2_strict)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))           # Slurm time limit: still save the VLM cache and human answers
    try: keep, edges, _ = B.run()
    finally:
        vlm.save(); tmp = ap_path.with_name(f"{ap_path.name}.{os.getpid()}.tmp")
        json.dump(B.answers, open(tmp, "w"), indent=1); os.replace(tmp, ap_path)
    _, txt = write_outputs(B, keep, edges, fr, D, a.scene); print(txt)
    met = dict(scene=a.scene, variant=variant, frames=len(fr), ids_created=len(B.tracks), ids_kept=len(keep), edges=len(edges),
               vlm_calls=dict(B.vlm.calls), vlm_calls_total=sum(B.vlm.calls.values()), vlm_calls_cached=dict(B.vlm.hits), events=dict(B.stats), review_pending=len(B.review))
    try: met.update(gt_metrics(B, keep, a.scene, fr))
    except Exception as e: print("GT metrics skipped:", e)
    if a.dump: write_dump(B, keep, a.scene, fr, D)
    json.dump(met, open(D / "metrics.json", "w"), indent=1); print(json.dumps(met, indent=1))


if __name__ == "__main__":
    main()
