"""Compact walkthroughs (base pipeline + M1 + M2, M3 off) of the 30 ScanNet scenes with the fewest objects (ties: fewest frames).
  python sg_walk30.py init                 (CPU: choose the scenes, write index.csv and README.md)
  python sg_walk30.py run <scene> [--mock] (GPU + vLLM server; --mock = CPU test of the plumbing, written to out/walk30/mock)
  python sg_walk30.py split <n>            (print the unfinished scenes as n lines, balanced by frame count)
  --base with any of them: the baseline (M1 and M2 off too) on the same scenes -> walkthroughs/base/, work files in out/walk30/base/.
                           It starts from the VLM answers of the M1 + M2 run, so both runs have the same detections.
Output: $FLOWGRAPH_DATA/walkthroughs/base_m1_m2/<rank>_obj<count>_<length>s_<scene>/{rgb,detect_boxes,relate_boxes,graph.txt}
A finished scene (graph.txt exists) is skipped. VLM caches stay in out/walk30/<scene>/."""
import csv, datetime, json, os, re, shutil, signal, subprocess, sys, tempfile
from pathlib import Path
from PIL import ImageDraw
import sg_pipeline as SG
import sg_walkthrough as WT
from sn_common import EXT, OUT, SN, frames_of, rgb

BASE = "--base" in sys.argv
ROOT30 = SN.parent / "walkthroughs" / ("base" if BASE else "base_m1_m2"); WORK_M = OUT / "walk30"; WORK = WORK_M / "base" if BASE else WORK_M; N = 30
FPS25 = {"scene0306_00", "scene0417_00", "scene0164_00", "scene0559_00"}      # these .sens files drop every 5th frame (25 fps effective)
STRUCT = {"wall", "floor", "ceiling"}

README = """# 30 scene walkthroughs: base pipeline + M1 + M2

Scene graphs built from RGB video only, for the 30 ScanNet scenes with the fewest objects out of the 70 we have locally
(20 dev + 50 eval). Sorted by object count, then by fewest frames. `index.csv` lists them, with each scene's split.

Folder name: `01_obj05_15s_scene0318_00` = rank 1, 5 objects, 15 seconds of video, ScanNet scene id.
Object count = objects annotated in ScanNet, not counting wall, floor and ceiling.

| In each folder | What it is |
|---|---|
| `rgb/NNN.jpg` | Input frames, one every 15th video frame (about 0.5 s) |
| `detect_boxes/NNN.jpg` | Boxes the VLM (Qwen3.8-27B) found in that frame, with names. Green = used, red = dropped (tiny or duplicate) |
| `relate_boxes/NNN.jpg` | The same frame after tracking, with a box and ID number per object. This is the image the VLM sees when asked for relations |
| `graph.txt` | Final scene graph: the objects, and the relations (on, under, inside, next to) with the frames they were stated in |

`NNN` is the same frame in all three image folders and in `graph.txt`. ID 4 in `relate_boxes` is `<name>_4` in `graph.txt`.

How it works: the VLM lists boxes, SAM 3 turns them into masks, and WAFT optical flow carries object IDs from frame to frame.
- **M1**: if an object from the previous frame was lost, the VLM is asked whether it is still there. Objects recovered this way are
  in `relate_boxes` but not in `detect_boxes`.
- **M2**: if a new object has the same name as an earlier one, the VLM is asked whether it is the same object, so it can keep its old ID.

Objects seen in only one frame, and relations stated in only one frame, are left out. Frames with fewer than 2 tagged objects get no
relation call. These are raw model outputs and contain mistakes. Scenes marked `eval` in `index.csv` should not be used for tuning.

Made by `src/sg_walk30.py` and `scripts/run_walk30.sh` in the flowgraph repo.
"""


if BASE:                                                                      # same README without the M1 / M2 parts
    README = README.replace("base pipeline + M1 + M2", "base pipeline")
    README = re.sub(r"- \*\*M1\*\*.*?old ID\.\n", "M1 and M2 are off: an object that is lost for more than 3 frames gets a new ID when it comes back.\n"
                    "`../base_m1_m2/` has the same scenes, with the same detections, with M1 and M2 on.\n", README, flags=re.S)


def choose():
    split = {s: f for f in ("dev", "eval") for s in (SN / "splits" / f"{f}.txt").read_text().split()}; rows = []
    for s in split:
        agg = next((SN / "raw" / "scans" / s).glob("*.aggregation.json")); groups = json.load(open(agg))["segGroups"]
        sec = json.load(open(EXT / s / "meta.json"))["n_src_frames"] / (25 if s in FPS25 else 30)
        rows.append(dict(objects=sum(g["label"] not in STRUCT for g in groups), frames=len(frames_of(s)), scene=s, seconds=round(sec), split=split[s]))
    rows.sort(key=lambda r: (r["objects"], r["frames"], r["scene"])); rows = rows[:N]
    for k, r in enumerate(rows, 1): r["rank"] = k; r["folder"] = f"{k:02d}_obj{r['objects']:02d}_{r['seconds']}s_{r['scene']}"
    return rows


def init():
    ROOT30.mkdir(parents=True, exist_ok=True); (ROOT30 / "README.md").write_text(README)
    with open(ROOT30 / "index.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, ["rank", "scene", "objects", "seconds", "frames", "split", "folder"]); w.writeheader(); w.writerows(choose())


class Rec(WT.WTBuilder):
    """Records the VLM and SAM calls, but tracks exactly like the pipeline (the walkthrough's extra tracking trace is not needed)."""
    def track(self, i): SG.Builder.track(self, i)


def draw_detect(B, i, tmp):
    im = B.imgs[i].copy(); d = ImageDraw.Draw(im); items, used = [], []
    for e in WT.emit_detect(B, i, tmp):
        if not e.get("box_px"): continue
        ok = e["status"] == "kept"; c = (60, 255, 60) if ok else (255, 70, 70); d.rectangle(e["box_px"], outline=c, width=3)
        nm = e["name"] if ok else f"x {e['name']}"; wd, ht = 11 * len(nm) + 6, 22     # approximate label size
        x, y = min(e["box_px"][0] + 3, im.width - wd), min(e["box_px"][1] + 3, im.height - ht)
        while any(abs(y - y2) < ht and x < x2 + w2 and x2 < x + wd for x2, y2, w2 in used) and y < im.height - 2 * ht: y += ht     # do not cover another name
        used.append((x, y, wd)); items.append((x, y, nm, c))
    return WT.put(im, items, 12)


def claim(scene, work, frames):
    """Several jobs may hold the same scene list: one job per scene, and none starts a scene it cannot finish in its time limit."""
    me = os.environ.get("SLURM_JOB_ID")
    if not me: return True
    sq = lambda *a: subprocess.run(["squeue", "-h", *a], capture_output=True, text=True)
    try: left = (datetime.datetime.fromisoformat(sq("-j", me, "-o", "%e").stdout.strip()) - datetime.datetime.now()).total_seconds()
    except ValueError: left = 1e9
    if left < 300 + (6 if BASE else 15) * frames: print(f"{scene}: only {left / 60:.0f} min left in this job, skipped", flush=True); return False
    f = work / "claim"
    try:
        with open(f, "x") as fh: fh.write(me)
        return True
    except FileExistsError: pass
    other = f.read_text().strip()
    if other != me:
        r = sq("-j", other, "-t", "R", "-o", "%i")
        if r.stdout.strip() or (r.returncode and "Invalid job id" not in r.stderr): print(f"{scene}: job {other} is doing it, skipped", flush=True); return False
    f.write_text(me); return True                                            # left over from a job that ended


def run(scene, mock=False):
    row = next((r for r in choose() if r["scene"] == scene), None)
    if row is None: sys.exit(f"{scene} is not one of the {N} scenes")
    work = WORK / ("mock" if mock else "") / scene; work.mkdir(parents=True, exist_ok=True)
    final = (WORK / "mock" if mock else ROOT30) / row["folder"]
    if (final / "graph.txt").exists(): print(scene, "done already, skipped"); return
    if not mock and not claim(scene, work, row["frames"]): return
    fr = frames_of(scene); imgs = [rgb(scene, f) for f in fr]; url = os.environ.get("VLM_URL", "http://localhost:8000/v1/chat/completions")
    print(f"{scene}: {len(fr)} frames -> {final}", flush=True)
    if mock: sam, flow = WT.mock_models(imgs); vlm = WT.MockVLM(url, work / "vlm_cache.json")
    else: sam, flow = SG.make_sam(), SG.make_flow(imgs); vlm = WT.RecVLM(url, work / "vlm_cache.json")
    if BASE:                                                     # reuse the detections of the M1 + M2 run
        for k, v in json.load(open(WORK_M / scene / "vlm_cache.json")).items(): vlm.cache.setdefault(k, v)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))                   # Slurm time limit: still save the VLM cache
    B = Rec(imgs, vlm, sam, flow, m1=not BASE, m2=not BASE, m3=False, human="queue", rel_prompts=["v1"], log=lambda s: print(f"{scene} {s}", flush=True))
    try: keep, edges, _ = B.run()
    finally: vlm.save()
    names = [f"{i:03d}" for i in range(B.n)]                                  # graph.txt then refers to rgb/NNN.jpg
    _, txt = SG.write_outputs(B, keep, edges, names, work, scene)
    txt = txt.replace("last in frame frames/", "last in rgb/").replace(f"({B.n} frames, {B.n * 0.5:.0f} s)", f"({B.n} frames, {row['seconds']} s)")
    part = work / "part"; shutil.rmtree(part, ignore_errors=True)
    with tempfile.TemporaryDirectory() as tmp:
        for i, nm in enumerate(names):
            WT.save(imgs[i], part / "rgb" / f"{nm}.jpg"); WT.save(draw_detect(B, i, Path(tmp)), part / "detect_boxes" / f"{nm}.jpg")
            WT.save(SG.tag_image(imgs[i], [(t, B.mask(i, b)) for b, t in enumerate(B.assign[i]) if t in keep]), part / "relate_boxes" / f"{nm}.jpg")
    (part / "graph.txt").write_text(txt + "\n")
    json.dump(dict(scene=scene, m1=not BASE, m2=not BASE, m3=False, rel_prompt="v1", mock=mock, ids=len(B.tracks), ids_kept=len(keep), edges=len(edges),
                   vlm_calls=dict(B.vlm.calls), vlm_calls_cached=dict(B.vlm.hits), events=dict(B.stats)), open(work / "metrics.json", "w"), indent=1)
    final.parent.mkdir(parents=True, exist_ok=True); os.rename(part, final)  # appears only when complete
    print(scene, "finished:", (work / "metrics.json").read_text(), flush=True)


def split(n):
    bins = [[0, []] for _ in range(n)]
    for r in sorted((r for r in choose() if not (ROOT30 / r["folder"] / "graph.txt").exists()), key=lambda r: -r["frames"]):
        b = min(bins, key=lambda b: b[0]); b[0] += r["frames"]; b[1].append(r["scene"])
    for _, s in bins: print(*s)


if __name__ == "__main__":
    c, *a = [x for x in sys.argv[1:] if x != "--base"]
    {"init": init, "run": lambda: run(a[0], "--mock" in a), "split": lambda: split(int(a[0]))}[c]()
