"""Pictures and the extra-object count for the results slides, from the saved VLM + SAM predictions (evals/vlm_sam_eval/out)
and the tracking predictions (evals/permanence_eval/out). CPU only.
Extra object = baseline mask that is no labeled ScanNet object: either < 10% of it lies on labeled objects, or it lies inside a much bigger
labeled object of another class (a book on a shelf). Walls, floors, ceilings and furniture parts (PART) are not counted.
Usage: .venv/bin/python slides/make_eval_images.py"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "evals/vlm_sam_eval")]
from sn_common import frames_of
from score import H, MIN_AREA, SCENES, STRUCT, W, gt, load, rgb, word_to_nyu
O = ROOT / "slides/img"; S = 2; ORANGE, BLUE = (255, 120, 0), (30, 130, 210)
PART = set("drawer door shelf shelve shelves counter countertop handle knob burner faucet cabinet desk table leg armrest seat cushion oven panel frame tap".split())


def labeled(s, f):
    ins, info = gt(s, f); return ins, {g: v for g, v in info.items() if v[0] > 0 and v[0] not in STRUCT}


def extras(s, i, f, ms, nm):
    ins, lab = labeled(s, f); flat = ins.reshape(-1); out = []
    for j, (m, n) in enumerate(zip(ms, nm)):
        w = n.split()[-1]
        if word_to_nyu(n) in STRUCT or w in ("wall", "floor", "ceiling"): continue
        c = np.bincount(flat[m], minlength=int(flat.max()) + 1); a = m.sum()
        if not lab: out.append(j); continue
        if max(c[g] / (a + v[1] - c[g]) for g, v in lab.items()) > .5: continue
        g = max(lab, key=lambda k: c[k])
        if sum(c[k] for k in lab) / a < .1 or (c[g] / a > .8 and a < .5 * lab[g][1] and word_to_nyu(n) != lab[g][0] and w not in PART): out.append(j)
    return out


def count(s):
    meta, get = load(s); return s, [len(extras(s, i, f, *get("base", i))) for i, f in zip(meta["scored"], meta["frame_ids"])]


def draw(im, ms, c):
    x = cv2.resize(np.array(im), (W * S, H * S), interpolation=cv2.INTER_CUBIC)
    for m in ms:
        b = cv2.resize(m.reshape(H, W).astype(np.uint8), None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST); x[b > 0] = x[b > 0] * .6 + np.array(c) * .4
        cv2.drawContours(x, [k for k in cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0] if cv2.contourArea(k) > 400], -1, c, 6)
    return x


def fill_picture(s="scene0461_00", f=315):
    """WAFT fill, source side: the frame after f with the table found there, and the WAFT flow (recomputed on CPU, about 10 s) that moves it into f"""
    from sn_flowlib import iou, splat
    from waft_flow import load_waft, flow
    fs = frames_of(s); i = [int(x) for x in fs].index(f); q = i + 1; d = ROOT / "evals/permanence_eval/out" / s; nm = json.load(open(d / "dets.json"))
    M = np.load(d / "dets.npz")["masks"][sum(len(x) for x in nm[:q]):][:len(nm[q])]; M = np.unpackbits(M, axis=1)[:, :H * W].astype(bool); nm = [n for n, _ in nm[q]]; t = nm.index("table")
    fl = flow(load_waft("cpu"), np.array(rgb(s, fs[q])), np.array(rgb(s, f)), "cpu").numpy()
    meta, get = load(s); w = splat(M[t].reshape(H, W), fl); print("overlap of the moved mask with the saved fill mask:", iou(w, get("fill", i)[0][0].reshape(H, W)))
    x = draw(rgb(s, fs[q]), [M[k] for k, n in enumerate(nm) if word_to_nyu(n) not in STRUCT and k != t], BLUE)
    x = draw(Image.fromarray(cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA)), [M[t]], ORANGE); m = M[t].reshape(H, W)
    print("median flow on the table, px:", np.median(fl[:, m], 1))
    for c, th in (((0, 0, 0), 11), ((255, 255, 255), 6)):
        for y in range(40, H, 80):
            for u in range(40, W, 80):
                if m[y, u]: cv2.arrowedLine(x, (u * S, y * S), (int((u + fl[0, y, u]) * S), int((y + fl[1, y, u]) * S)), c, th, cv2.LINE_AA, tipLength=.3)
    Image.fromarray(x).save(O / "fill_next.jpg", quality=92)


def track_pictures(s="scene0329_00", g=10, i=5, j=42):
    """one object before it leaves the view and after it comes back: the baseline gives it a new ID, DINOv2 + VLM the old one"""
    d = ROOT / "evals/permanence_eval/out" / s; fr = json.load(open(d / "gt.json"))["frames"]; ids = json.load(open(d / "pred.json"))["ids"]
    n = [len(x) for x in json.load(open(d / "dets.json"))]; M = np.load(d / "dets.npz")["masks"]
    for k, t, c in ((i, "before", BLUE), (j, "back", ORANGE)):
        b = fr[k]["best"][str(g)][0]; m = np.unpackbits(M[sum(n[:k]) + b])[:H * W].astype(bool)
        Image.fromarray(draw(rgb(s, frames_of(s)[k]), [m], c)).save(O / f"track_{t}.jpg", quality=92)
        print(s, "frame", k, t, {a: ids[a][k][b] for a in ("waft", "dino_vlm")})
    print("visible pixels in between", [x["area"].get(str(g), 0) for x in fr[i:j + 1]])


def graph_pictures(s="scene0318_00"):
    """the same table in two frames with the ID that the baseline (7, then 8) and WAFT fill + DINOv2 (7, 7) give it; IDs and boxes as in the walkthrough pictures (relate_boxes)"""
    from PIL import ImageDraw, ImageFont
    import matplotlib
    ft = ImageFont.truetype(matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans-Bold.ttf", 130); fs = frames_of(s)
    for name, i, b, t in (("a", 11, (223, 49, 437, 244), "7"), ("b_base", 15, (61, 173, 389, 479), "8"), ("b_best", 15, (61, 173, 389, 479), "7")):
        im = Image.fromarray(np.array(rgb(s, fs[i]))).resize((W * S, H * S), Image.BICUBIC); d = ImageDraw.Draw(im); b = [v * S for v in b]; d.rectangle(b, outline=ORANGE, width=14)
        x, y = (b[0] + b[2]) // 2, (b[1] + min(b[3], b[1] + 400)) // 2; d.rounded_rectangle((x - 85, y - 85, x + 85, y + 85), 24, fill=ORANGE); d.text((x, y), t, font=ft, fill="white", anchor="mm")
        im.save(O / f"graph_{name}.jpg", quality=92)


if __name__ == "__main__":
    s, f = "scene0565_00", 720; meta, get = load(s); i = meta["scored"][meta["frame_ids"].index(f)]; ms, nm = get("base", i); ins, lab = labeled(s, f)
    L = [ins == g for g, (_, a) in lab.items() if a >= MIN_AREA]; X = extras(s, i, f, ms, nm)
    Image.fromarray(draw(rgb(s, f), L, BLUE)).save(O / "eval_gt.jpg", quality=92)
    Image.fromarray(draw(rgb(s, f), [ms[j] for j in X], ORANGE)).save(O / "eval_extra.jpg", quality=92)
    print(s, f, "labeled", len(L), "extra", len(X), [nm[j] for j in X])
    s, f = "scene0461_00", 315; meta, get = load(s); i = meta["scored"][meta["frame_ids"].index(f)]; ms, nm = get("base", i); ad, an = get("fill", i)
    k = [j for j, n in enumerate(nm) if word_to_nyu(n) not in STRUCT]; b = draw(rgb(s, f), ms[k], BLUE); Image.fromarray(b).save(O / "eval_base.jpg", quality=92)
    kk = [j for j, n in enumerate(an) if word_to_nyu(n) not in STRUCT]
    a = draw(Image.fromarray(cv2.resize(b, (W, H), interpolation=cv2.INTER_AREA)), ad[kk], ORANGE); Image.fromarray(a).save(O / "eval_fill.jpg", quality=92)
    print(s, f, "base", nm, "fill adds", an)
    fill_picture(); track_pictures(); graph_pictures()
    with ProcessPoolExecutor(8) as e: R = dict(e.map(count, SCENES))
    v = np.concatenate([R[q] for q in SCENES]); print("extra objects per frame", v.mean(), "frames", len(v))
    json.dump(R, open(O / "extra_objects.json", "w"))
