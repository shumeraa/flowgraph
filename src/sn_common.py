"""ScanNet helpers: extracted frames, GT 2D masks, label map (raw id -> NYU40 / ScanNet20), matching + metrics."""
import json, os, re
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
# Dataset: FLOWGRAPH_DATASET=scannet (default) or scannetpp. Data root (raw/, extracted/): FLOWGRAPH_DATA=<dir containing scannet/ or scannetpp/>.
# With scannetpp, extracted/ has the same layout (rgb/, instance/, meta.json) plus ignore/ and objects.json (made by spp_data.py),
# DEV = the scenes used to pick settings, EVAL = the graded scenes, and every output goes to $FLOWGRAPH_DATA/scannetpp/out/ (kept with the data).
DATASET = os.environ.get("FLOWGRAPH_DATASET", "scannet")
assert DATASET in ("scannet", "scannetpp", "replica"), DATASET
SPP = DATASET != "scannet"           # rendered GT layout (instance = id+1, ignore/, objects.json): ScanNet++ or Replica
REPLICA = DATASET == "replica"
SN = Path(os.environ.get("FLOWGRAPH_DATA", "/work/11808/shumera/ls6/flowgraph_shared_resources")) / DATASET
EXT = SN / "extracted"
OUT = SN / "out" if SPP else ROOT / "out"
W, H = 640, 480
MIN_AREA = 1500                      # px at 640x480 (0.5% of the image), same as the SceneNN test
def _split(name): p = ROOT / "splits" / name; return p.read_text().split() if p.exists() else []
DEV = [] if REPLICA else _split("spp_select.txt" if SPP else "dev.txt")      # Replica: nothing tuned, every scene graded
EVAL = _split("replica.txt" if REPLICA else "spp_test.txt" if SPP else "eval.txt")
if os.environ.get("FLOWGRAPH_SCENES"): EVAL = os.environ["FLOWGRAPH_SCENES"].split(",")   # smoke tests: a subset of the graded scenes
NYU40 = ["wall", "floor", "cabinet", "bed", "chair", "sofa", "table", "door", "window", "bookshelf", "picture", "counter",
         "blinds", "desk", "shelves", "curtain", "dresser", "pillow", "mirror", "floor mat", "clothes", "ceiling", "books",
         "refrigerator", "television", "paper", "towel", "shower curtain", "box", "whiteboard", "person", "night stand",
         "toilet", "sink", "lamp", "bathtub", "bag", "otherstructure", "otherfurniture", "otherprop"]   # index = nyu40id-1
SCANNET20 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39]
STRUCT = {1, 2, 22}                  # wall, floor, ceiling: not "objects" for the scene graph


def frames_of(scene):
    return [f["idx"] for f in json.load(open(EXT / scene / "meta.json"))["frames"]]


def subset(per_scene=20):
    """Dev comparison subset: `per_scene` evenly spaced frames of each dev scene (list of (scene, frame))."""
    out = []
    for s in DEV:
        fr = frames_of(s)
        out += [(s, fr[i]) for i in np.linspace(0, len(fr) - 1, per_scene).round().astype(int).tolist()]
    return out


def rgb_path(s, f): return EXT / s / f"rgb/{f}.jpg"
def rgb(s, f): return Image.open(rgb_path(s, f)).convert("RGB")


# ---- label map ----
def _norm(w):
    w = re.sub(r"[^a-z0-9 ]", " ", w.lower()).strip()
    w = re.sub(r"\s+", " ", w)
    return w

def _sing(w):
    return w[:-3] + "y" if w.endswith("ies") else (w[:-2] if w.endswith(("ses", "xes", "ches", "shes")) else (w[:-1] if w.endswith("s") and not w.endswith("ss") else w))

_LM = None
def label_map():
    """(id2nyu: raw label id -> nyu40id, word2nyu: normalised name -> nyu40id)."""
    global _LM
    if _LM: return _LM
    rows = [l.rstrip("\n").split("\t") for l in open(SN.parent / "scannet/raw/scannetv2-labels.combined.tsv")][1:]   # ScanNet's map, also for ScanNet++ labels
    id2nyu, cnt = {}, {}
    for r in rows:
        i, raw, cat, c, nyu = int(r[0]), r[1], r[2], int(r[3] or 0), int(r[4] or 0)
        id2nyu[i] = nyu
        for name in {_norm(raw), _norm(cat), _sing(_norm(raw)), _sing(_norm(cat))}:
            cnt.setdefault(name, Counter())[nyu] += c + 1
    word2nyu = {k: v.most_common(1)[0][0] for k, v in cnt.items()}
    for i, n in enumerate(NYU40): word2nyu[_norm(n)] = i + 1            # official NYU40 names win
    word2nyu.update({"couch": 6, "tv": 25, "monitor": 25, "screen": 25, "computer monitor": 25, "trash can": 40, "trashcan": 40,
                     "garbage bin": 40, "bin": 40, "rubbish bin": 40, "bookcase": 10, "bookshelf": 10, "shelf": 15, "drawer": 39,
                     "nightstand": 32, "cushion": 18, "carpet": 20, "rug": 20, "fridge": 24, "painting": 11, "poster": 11,
                     "frame": 11, "wardrobe": 39, "closet": 39, "stool": 5, "armchair": 5, "bench": 39, "ottoman": 39})
    _LM = (id2nyu, word2nyu)
    return _LM


def word_to_nyu(word):
    """Predicted free-text label -> nyu40id (0 = unmapped / 'none')."""
    _, w2n = label_map()
    w = _norm(word)
    for cand in (w, _sing(w), w.split(" ")[-1] if w else "", _sing(w.split(" ")[-1]) if w else ""):
        if cand in w2n: return w2n[cand]
    return 0


# ---- GT ----
_OBJ = {}
def spp_objects(s):
    """ScanNet++: {instance id: dict(label, nyu)} of a scene (objects.json from spp_data.py)."""
    if s not in _OBJ: _OBJ[s] = {int(k): v for k, v in json.load(open(EXT / s / "objects.json")).items()}
    return _OBJ[s]


def gt_ignore(s, f):
    """(H,W) bool: pixels no GT can judge. ScanNet: unannotated (instance 0). ScanNet++: no mesh hit, unannotated mesh, anonymized."""
    if SPP: return np.array(Image.open(EXT / s / f"ignore/{f}.png")) > 0
    return np.array(Image.open(EXT / s / f"instance/{f}.png")) == 0


def gt(s, f):
    """-> inst (H,W int) and {inst_id: (nyu40id, area)} from the filtered 2D GT (0 = unannotated)."""
    if SPP:                                                      # rendered from the annotated laser-scan mesh; id = objectId + 1
        ins = np.array(Image.open(EXT / s / f"instance/{f}.png")).astype(np.int32); obj = spp_objects(s)
        ids, cnt = np.unique(ins, return_counts=True)
        return ins, {int(i): (obj[int(i)]["nyu"], int(c)) for i, c in zip(ids, cnt) if i and int(i) in obj}
    ins = np.array(Image.open(EXT / s / f"instance/{f}.png")).astype(np.int32)
    lab = np.array(Image.open(EXT / s / f"label/{f}.png")).astype(np.int32)
    id2nyu, _ = label_map()
    nyu = np.vectorize(lambda x: id2nyu.get(int(x), 0))(np.unique(lab))
    lut = dict(zip(np.unique(lab).tolist(), nyu.tolist()))
    info = {}
    for i in np.unique(ins):
        if i == 0: continue
        m = ins == i
        ls = lab[m]; ls = ls[ls > 0]
        maj = Counter(ls.tolist()).most_common(1)
        info[int(i)] = (lut.get(maj[0][0], 0) if maj else 0, int(m.sum()))
    return ins, info


# ---- matching / metrics ----
def match(pred, ins, info, min_area=MIN_AREA):
    """One-to-one greedy IoU matching (IoU>0.5) of predicted masks (N,H,W bool) to GT instances with area>=min_area.
    Returns list of (pred_idx, gt_id, iou) for matches."""
    gids = [g for g, (_, a) in info.items() if a >= min_area]
    if len(pred) == 0 or not gids: return []
    P = pred.reshape(len(pred), -1).astype(np.float32)
    G = np.stack([(ins == g).reshape(-1) for g in gids]).astype(np.float32)
    inter = P @ G.T
    iou = inter / (P.sum(1)[:, None] + G.sum(1)[None] - inter + 1e-9)
    pairs = sorted(((iou[i, j], i, j) for i, j in zip(*np.where(iou > 0.5))), reverse=True)
    up, ug, res = set(), set(), []
    for v, i, j in pairs:
        if i in up or j in ug: continue
        up.add(i); ug.add(j); res.append((i, gids[j], float(v)))
    return res


# ---- prediction storage: out/seg_cmp/<method>/<scene>_<frame>.npz  (packed bool masks + json meta) ----
CMP = OUT / "seg_cmp"

def save_pred(method, s, f, masks, labels, scores, extra=None):
    d = CMP / method; d.mkdir(parents=True, exist_ok=True)
    masks = np.asarray(masks, bool).reshape(-1, H, W)
    np.savez_compressed(d / f"{s}_{f}.npz", masks=np.packbits(masks.reshape(len(masks), H * W), axis=1),
                        meta=json.dumps({"labels": list(labels), "scores": [float(x) for x in scores], "extra": extra or {}}))

def load_pred(method, s, f):
    z = np.load(CMP / method / f"{s}_{f}.npz")
    meta = json.loads(str(z["meta"]))
    m = np.unpackbits(z["masks"], axis=1)[:, :H * W].astype(bool).reshape(-1, H, W) if len(z["masks"]) else np.zeros((0, H, W), bool)
    return m, meta["labels"], meta["scores"], meta["extra"]
