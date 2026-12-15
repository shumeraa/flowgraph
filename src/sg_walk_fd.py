"""Compact walkthroughs of the same 30 scenes as sg_walk30.py, with WAFT fill instead of M1 and DINOv2 instead of M2 (M3 off).
  python sg_walk_fd.py init | run <scene> [--mock] | split <n> | status
Detect: the saved VLM boxes of the base + M1 + M2 run, so all walkthrough sets start from the same detections.
Fill:   masks of the frame before and after warped into this one with WAFT, added where nothing was detected (evals/vlm_sam_eval, arm "fill").
Track:  WAFT links over <= 3 frames, then the most similar earlier object by DINOv2 if cosine >= 0.60 (evals/permanence_eval, arm "dino_60").
--vlm with any of them: DINOv2 + VLM instead ("dino_vlm" in evals/permanence_eval): DINOv2 picks the <= 4 most similar earlier objects of any
        type, no threshold, and the VLM says which one it is, or none -> walkthroughs/waftfill_dinov2_vlm/, work files in out/walk_fd_vlm/.
An object is kept only if the VLM detected it in >= 2 frames: filled copies do not count, otherwise every one-frame detection would pass.
Output: $FLOWGRAPH_DATA/walkthroughs/waftfill_dinov2/ ; work files in out/walk_fd/<scene>/."""
import json, sys
from pathlib import Path
import sg_walk30 as W30                                                    # scene list, drawing, job claims and output writing are shared
import sg_pipeline as SG
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evals/permanence_eval"))
import perm

VLM_ID = "--vlm" in sys.argv; NAME = "waftfill_dinov2_vlm" if VLM_ID else "waftfill_dinov2"
THR = 0.60                                                                 # best IDF1 on the 20 dev scenes
W30.ROOT30 = W30.SN.parent / "walkthroughs" / NAME; WORK_FD = W30.OUT / "walk_fd"; W30.WORK = W30.OUT / "walk_fd_vlm" if VLM_ID else WORK_FD
W30.BASE = True                                                            # in W30.run: M1 and M2 off, start from the M1 + M2 run's VLM answers

i0, i1 = W30.README.index("- **M1**"), W30.README.index("Objects seen in only one frame")
README = (W30.README[:i0] + f"""- **WAFT fill** (instead of M1): masks from the frame before and the frame after are moved into this frame with WAFT. Where nothing was
  detected, the moved mask is added with its name. Objects added this way are in `relate_boxes` but not in `detect_boxes`.
- **DINOv2** (instead of M2): if WAFT cannot link an object, it is compared by looks (DINOv2) with all earlier objects. It gets the ID of
  the most similar one if the similarity is at least {THR:.2f}, otherwise a new ID. This can also give an object the wrong old ID.

`../base/` and `../base_m1_m2/` have the same scenes, starting from the same detections.

""" + W30.README[i1:]).replace("base pipeline + M1 + M2", "base pipeline + WAFT fill + DINOv2") \
    .replace("Objects seen in only one frame,", "Objects the VLM detected in only one frame (filled copies do not count),") \
    .replace("`src/sg_walk30.py` and `scripts/run_walk30.sh`", "`src/sg_walk_fd.py` and `scripts/run_walk_fd.sh`")
if VLM_ID:
    j0, j1 = README.index("- **DINOv2**"), README.index("`../base/` and")
    README = (README[:j0] + """- **DINOv2 + VLM** (instead of M2): if WAFT cannot link an object, DINOv2 picks the 4 earlier objects that look most similar, and the VLM
  is asked if it is one of them. If so it gets that object's ID, otherwise (also when the VLM is unsure) a new ID. This can also give an
  object the wrong old ID.

`../waftfill_dinov2/` is the same without the VLM check. """ + README[j1:]).replace("WAFT fill + DINOv2", "WAFT fill + DINOv2 + VLM") \
        .replace("`src/sg_walk_fd.py` and `scripts/run_walk_fd.sh`", "`src/sg_walk_fd.py --vlm` and `FLAGS=--vlm scripts/run_walk_fd.sh`")
    assert "DINOv2 picks" in README and "FLAGS=--vlm" in README
assert "sg_walk_fd.py" in README and "filled copies" in README and "WAFT fill + DINOv2" in README
W30.README = README


class FD(W30.Rec):
    link_similar, sims, thr = perm.Arm.link_similar, perm.Arm.sims, THR
    if VLM_ID: reidentify, mode = perm.Arm.reidentify, "dino_vlm"          # called by Builder.step for every detection WAFT did not link

    def detect(self, i): pass                                              # done for all frames in prepare(), because fill needs the next frame

    def prepare(self):
        for i in range(self.n): self.cur = self.vlm.frame = i; super().detect(i)
        base = [[dict(name=(d["name"], d["type"]), mask=d["mask"]) for d in f] for f in self.dets]
        for i in range(self.n):
            q = [k for k in (i - 1, i + 1) if 0 <= k < self.n]
            near = {k: base[k] for k in (i - 1, i, i + 1) if 0 <= k < self.n}; near.setdefault(i - 1, []); near.setdefault(i + 1, [])
            for d in perm.vs.fill(i, near, self.flow) if q else []:
                self.dets[i].append(dict(name=d["name"][0], type=d["name"][1], mask=d["mask"], src="fill")); self.assign[i].append(None); self.stats["filled"] += 1
        flat = [(i, b) for i in range(self.n) for b in range(len(self.dets[i]))]; self.emb = [[None] * len(f) for f in self.dets]
        if flat:
            for (i, b), e in zip(flat, EMB()([perm.obj_crop(self.imgs[i], self.mask(i, b)) for i, b in flat])): self.emb[i][b] = e
        self.log(f"detected {len(flat) - self.stats['filled']}, filled {self.stats['filled']}")

    def track(self, i):
        super().track(i)
        if not VLM_ID: self.link_similar(i)

    def run(self): self.m2 = VLM_ID; self.prepare(); return super().run()   # m2 on = Builder.step calls reidentify

    def relations(self):
        self.stats["ids_created"] = len(self.tracks)
        for t in [t for t, tr in self.tracks.items() if sum(self.dets[i][b]["src"] == "vlm" for i, b in tr["seen"]) < SG.MIN_SEEN]: del self.tracks[t]
        return super().relations()


EMB = perm.load_dino
W30.Rec = FD


def mock_dino():
    import numpy as np
    def emb(crops): v = np.stack([c[::28, ::28].reshape(-1).astype(float) - 124 for c in crops]); return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    return emb


def run(scene, mock):
    global EMB
    if mock: EMB = mock_dino
    old = (WORK_FD if VLM_ID else W30.WORK_M / "base") / scene / "vlm_cache.json"; new = W30.WORK / ("mock" if mock else "") / scene / "vlm_cache.json"
    if old.exists() and not new.exists(): new.parent.mkdir(parents=True, exist_ok=True); new.write_text(old.read_text())   # relation answers for identical pictures
    W30.run(scene, mock)


def status():
    rows = W30.choose(); left = [r["scene"] for r in rows if not (W30.ROOT30 / r["folder"] / "graph.txt").exists()]
    print(f"{len(rows) - len(left)}/{len(rows)} scenes done", *left); sys.exit(bool(left))


if __name__ == "__main__":
    c, *a = [x for x in sys.argv[1:] if x != "--vlm"]
    {"init": W30.init, "run": lambda: run(a[0], "--mock" in a), "split": lambda: W30.split(int(a[0])), "status": status}[c]()
