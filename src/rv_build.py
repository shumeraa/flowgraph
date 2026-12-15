"""Human review dataset, step 2 (CPU): turn the saved runs (rv_run.py) into pictures + answer sheets.
Usage: python rv_build.py [--sets 24] [--out DIR]     Reads out/review/runs/, writes review/ (git-ignored). Never overwrites answers.

review/set_NN/ (about 30 minutes each)
  1_baseline/  001.jpg ...  answers.csv
  2_m1/        001.jpg ...  answers.csv   m1_says/001.jpg (look only after answering still_visible)
  3_m2/  4_m3/ 001.jpg ...  answers.csv
review/key/    what the models answered (used by rv_score.py; do not open before grading)"""
import argparse, csv, json, math, os, pickle, random, textwrap
from functools import lru_cache
from pathlib import Path
import numpy as np, cv2
from PIL import Image, ImageDraw
from sn_common import ROOT, OUT, DEV, W, H, STRUCT, rgb, word_to_nyu
from sg_walkthrough import font, color, centroid

cv2.setNumThreads(1)                                                     # login nodes limit processes
RV, RUNS = Path(os.environ.get("REVIEW_DIR", ROOT / "review")), OUT / "review/runs"
PER_SET = {"1_baseline": 7, "2_m1": 27, "3_m2": 27, "4_m3": 10}
COLS = {"1_baseline": ["image", "wrong_label", "not_an_object", "wrong_relations", "missed_count", "notes"],
        "2_m1": ["image", "still_visible", "outline_correct", "notes"], "3_m2": ["image", "same_as", "notes"], "4_m3": ["image", "still_true", "notes"]}
MAX_REL, SEC = 8, 0.5
RED, BLUE, GREEN = (255, 60, 60), (70, 150, 255), (60, 230, 90)
structural = lru_cache(None)(lambda t: word_to_nyu(t) in STRUCT)          # wall, floor, ceiling
unpack = lambda m: np.unpackbits(m)[:W * H].reshape(H, W).astype(bool)


# ---- drawing ----
def outline(img, m, c, th=3):
    a = np.array(img); cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(a, cs, -1, (0, 0, 0), th + 2); cv2.drawContours(a, cs, -1, c, th); return Image.fromarray(a)


def label(im, xy, text, c, sz):
    d = ImageDraw.Draw(im); f = font(sz); l, t, r, b = d.textbbox((0, 0), text, font=f); w, h = r - l, b - t
    x, y = min(max(3, xy[0] - w // 2), im.width - w - 5), min(max(3, xy[1] - h // 2), im.height - h - 6)
    d.rectangle((x - 3, y - 3, x + w + 3, y + h + 3), fill=(0, 0, 0)); d.text((x - l, y - t), text, font=f, fill=c)


def sheet(title, tiles, cols):
    """tiles: [(caption, image)], all the same size, under one title line."""
    w, h = tiles[0][1].size; cols = min(cols, len(tiles)); n = math.ceil(len(tiles) / cols)
    im = Image.new("RGB", (max(cols * (w + 8) - 8, int(font(21).getlength(title)) + 16), 44 + n * (h + 34)), "white"); d = ImageDraw.Draw(im)
    d.text((6, 8), title, font=font(21), fill=(0, 0, 0))
    for k, (c, t) in enumerate(tiles):
        x, y = k % cols * (w + 8), 44 + k // cols * (h + 34); d.text((x + 6, y + 4), c, font=font(17), fill=(40, 40, 40)); im.paste(t, (x, y + 28))
    return im


# ---- one scene: list its cases ----
class Run:
    def __init__(self, s, name):
        r = pickle.load(open(RUNS / s / f"{name}.pkl", "rb")); self.__dict__.update(r); self.s, self.name = s, name
        self.at = [{t: b for b, t in enumerate(A)} for A in self.assign]           # per frame: object ID -> detection
    def img(self, i): return rgb(self.s, self.frames[i])
    def mask(self, i, b): return unpack(self.dets[i][b]["mask"])


def cases(s):
    B, M = Run(s, "base"), Run(s, "m2"); c = pickle.load(open(RUNS / s / "cases.pkl", "rb")); out = {k: [] for k in PER_SET}
    out["1_baseline"] = [dict(B=B, i=i) for i in range(len(B.dets)) if any(t in B.keep for t in B.at[i])]
    out["2_m1"] = [dict(q, B=B) for q in c["m1"] if not structural(q["type"])]
    out["3_m2"] = [dict(q, B=B) for q in c["m2"] if not structural(q["type"])]
    seen = set()
    for R in (B, M):                                                       # a gap found in both runs is listed once, as 'base'
        for e in R.edges:
            x, o = e["source"], e["target"]
            if structural(R.types[x]) or structural(R.types[o]): continue
            for a, b in zip(e["observed"], e["observed"][1:]):
                if b - a < 2 or a + 1 not in e["timesteps"]: continue      # no gap, or M3 did not fill it
                k = (a, b, e["relation"], *sorted([R.at[a][x], R.at[a][o]]))
                if k not in seen: seen.add(k); out["4_m3"].append(dict(B=R, s=x, o=o, p=e["relation"], a=a, b=b))
    return out


# ---- pictures: each returns (picture, key entry, M1-says picture or None) ----
def pic_baseline(c, rng):
    B, i = c["B"], c["i"]; im = B.img(i).resize((960, 720), Image.BICUBIC); obs, pos = [], []
    for t, b in sorted(B.at[i].items()):
        if t not in B.keep: continue
        m = cv2.resize(B.mask(i, b).astype(np.uint8), (960, 720), interpolation=cv2.INTER_NEAREST).astype(bool)
        im = outline(im, m, color(t), 2); obs.append((t, B.types[t])); pos.append((centroid(m), t))
    for xy, t in pos: label(im, xy, str(t), color(t), 20)
    E = [e for e in B.edges if i in e["observed"]]; tot = len(E); E = rng.sample(E, MAX_REL) if tot > MAX_REL else E
    rel = [(f"r{k + 1}", f"{B.types[e['source']]} {e['source']}  {e['relation'].upper()}  {B.types[e['target']]} {e['target']}") for k, e in enumerate(E)]
    L = [("OBJECTS (number in the picture)", None)] + [(f"{t:>3}  {n}", color(t)) for t, n in obs] + [("", None), ("RELATIONS" + (f" ({MAX_REL} of {tot}, random)" if tot > MAX_REL else ""), None)]
    L += [(x, (235, 235, 235)) for k, r in rel for x in textwrap.wrap(f"{k}  {r}", 42, subsequent_indent="    ")] or [("(none)", (170, 170, 170))]
    out = Image.new("RGB", (960 + 480, max(720, 24 + 25 * len(L))), (25, 25, 28)); out.paste(im, (0, 0)); d = ImageDraw.Draw(out)
    for k, (x, col) in enumerate(L): d.text((976, 12 + 25 * k), x, font=font(17, mono=col is not None), fill=col or (255, 255, 255))
    return out, dict(objects=obs, relations=rel), None


def pic_m1(c, _):
    B, i = c["B"], c["i"]; pi, pb = c["prev"]; left = outline(B.img(pi), B.mask(pi, pb), RED); t = c["type"]
    q = sheet(f'Is the outlined "{t}" still visible in the next frame?', [("previous frame", left), ("next frame (0.5 s later)", B.img(i))], 2)
    found = c["result"] == "found"; right = outline(B.img(i), unpack(c["mask"]), GREEN) if found else B.img(i)
    says = f'M1 FOUND the "{t}" (green). Is the outline on the same object?' if found else f'M1 did NOT add the "{t}" ({c["result"]}). Leave outline_correct empty.'
    return q, dict(found=found, result=c["result"], type=t), sheet(says, [("previous frame", left), ("next frame: M1's answer", right)], 2)


def pic_m2(c, _):
    B, i, t = c["B"], c["i"], c["type"]
    tiles = [("NEW object", outline(B.img(i), B.mask(i, c["b"]), RED))]
    tiles += [(f"{'ABCD'[k]}   (seen {(i - j) * SEC:g} s earlier)", outline(B.img(j), B.mask(j, b), BLUE)) for k, (_, j, b) in enumerate(c["cands"])]
    ans = c["answer"]
    return sheet(f'Which earlier "{t}" is the same physical object as the NEW one? (or none)', tiles, 3), dict(answer="ABCD"[ans] if isinstance(ans, int) else ans, n=len(c["cands"]), type=t), None


def pic_m3(c, _):
    B, a, b, x, o = c["B"], c["a"], c["b"], c["s"], c["o"]; g = list(range(a + 1, b)); tiles = []
    if len(g) > 4: g = [g[int(k)] for k in np.linspace(0, len(g) - 1, 4).round()]
    for i in [a] + g + [b]:
        im = B.img(i)
        for t, col in ((x, RED), (o, BLUE)):
            if t in B.at[i]: im = outline(im, B.mask(i, B.at[i][t]), col)
        tiles.append((("BEFORE: relation seen" if i == a else "AFTER: relation seen" if i == b else "during the gap") + f"  ({(i - a) * SEC:g} s)", im))
    txt = f"{B.types[x]} (red)  {c['p'].upper()}  {B.types[o]} (blue)"
    return sheet(f"Did this stay true during the gap?   {txt}", tiles, 3), dict(relation=txt, gap=b - a - 1, source={"base": "baseline", "m2": "baseline + M2"}[B.name]), None


PIC = {"1_baseline": pic_baseline, "2_m1": pic_m1, "3_m2": pic_m2, "4_m3": pic_m3}
README = """# Human review

Each `set_NN/` takes about 30 minutes and has all four parts. Start at `set_01` and stop whenever you like. Answers are plain CSV files.

## Option 1: grade in VS Code
1. Open a folder, e.g. `set_01/2_m1/`. Click `001.jpg`, then right-click `answers.csv` > Open to the Side.
2. Each picture has one row. Type your answer in that row and save.

If several people grade, each copies `answers.csv` to `answers_<name>.csv` and fills in the copy.

## Option 2: grade in the browser
From the project folder run `.venv/bin/python src/rv_serve.py` in the VS Code terminal and open the link it prints.
It writes to the same CSV files, so you can switch between the two.

## What to type
`y` = yes, `n` = no, `u` = cannot tell.

| Folder | Column | Answer |
|---|---|---|
| `1_baseline` | `wrong_label` | numbers of objects whose name is wrong, e.g. `3 7` |
| | `not_an_object` | numbers that are not a real object, have a badly wrong outline, or repeat another outline |
| | `wrong_relations` | relations that are wrong, e.g. `r2 r5` |
| | `missed_count` | how many obvious objects have no outline (`0` if none). **Always fill this in: it marks the picture as done** |
| `2_m1` | `still_visible` | is the outlined object still visible in the next frame? |
| | `outline_correct` | then open the same file name in `m1_says/`. If M1 found the object: is the green outline on the same object? |
| `3_m2` | `same_as` | every earlier picture that shows the same object, e.g. `A` or `A C`; or `none`; or `u` |
| `4_m3` | `still_true` | did the relation stay true during the gap? Also `n` if it was never true, or if the objects before and after are not the same ones |

Please do not open `key/` before grading: it holds the models' answers.

## Results
`.venv/bin/python src/rv_score.py` prints the results of everything graded so far.
"""


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sets", type=int, default=24); a = ap.parse_args(); rng = random.Random(0)
    old = [p for p in RV.glob("set_*/*/answers*.csv") if any(v for r in csv.DictReader(open(p)) for k, v in r.items() if k != "image")]
    if old: raise SystemExit(f"Not rebuilding: {len(old)} answer files already have answers (e.g. {old[0]}). Move review/ away first.")
    sc = [s for s in DEV if (RUNS / s / "m2.pkl").exists()]; pool = {k: [] for k in PER_SET}
    for s in sc:
        for k, v in cases(s).items(): rng.shuffle(v); pool[k] += [(n, rng.random(), c) for n, c in enumerate(v)]
    print(f"{len(sc)} scenes; cases available:", {k: len(v) for k, v in pool.items()}, flush=True)
    for k, v in pool.items():                                              # random within a scene; scenes take turns, so every set covers many scenes
        v = [c for _, _, c in sorted(v, key=lambda x: x[:2])]
        for n in range(a.sets):
            part = v[n * PER_SET[k]:(n + 1) * PER_SET[k]]
            if not part: break
            D = RV / f"set_{n + 1:02d}" / k; D.mkdir(parents=True, exist_ok=True); key = {}
            for j, c in enumerate(part):
                f = f"{j + 1:03d}.jpg"; im, kk, says = PIC[k](c, rng); im.save(D / f, quality=88)
                if says: (D / "m1_says").mkdir(exist_ok=True); says.save(D / "m1_says" / f, quality=88)
                key[f] = dict(kk, scene=c["B"].s, frame=c.get("i", c.get("a")))
            (RV / "key").mkdir(exist_ok=True); json.dump(key, open(RV / "key" / f"set_{n + 1:02d}_{k}.json", "w"), indent=1)
            with open(D / "answers.csv", "w", newline="") as fh:
                w = csv.writer(fh, lineterminator="\n"); w.writerow(COLS[k]); w.writerows([f] + [""] * (len(COLS[k]) - 1) for f in key)
        print(k, "done", flush=True)
    (RV / "README.md").write_text(README)


if __name__ == "__main__":
    main()
